"""Fair speed test: comparison models as int8 (ONNX Runtime dynamic int8 for the HF transformers, torch dynamic int8 for
GLiNER), timed with the identical recipe of analysis/comp_night.py 'lat' (1 thread, 1 warm-up + 2 timed calls per text,
process CPU ms). The tokenizer / pipeline / post-processing code is unchanged; only model.forward is replaced.
usage: fair.py convert KEY | fair.py lat KEY IN OUT | fair.py check KEY OUT"""
import json, os, resource, sys, time
mode, key = sys.argv[1:3]
os.environ["OMP_NUM_THREADS"] = "1"
import torch, numpy as np
torch.set_num_threads(1)
HF = {"detox_original": ("unitary/toxic-bert", "seq"), "detox_unbiased": ("unitary/unbiased-toxic-roberta", "seq"),
      "snlp_roberta": ("s-nlp/roberta_toxicity_classifier", "seq"), "intent_bert": ("cartesinus/bert-base-uncased-amazon-massive-intent", "seq"),
      "intent_xlmr": ("cartesinus/slurp-intent_baseline-xlm_r-en", "seq"), "bert_ner": ("dslim/bert-base-NER", "tok")}
MD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", key)

def load_torch():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification
    repo, kind = HF[key]; C = AutoModelForSequenceClassification if kind == "seq" else AutoModelForTokenClassification
    return AutoTokenizer.from_pretrained(repo), C.from_pretrained(repo).eval()

if mode == "convert":
    from onnxruntime.quantization import quantize_dynamic, QuantType
    tok, m = load_torch(); os.makedirs(MD, exist_ok=True)
    e = tok("hello there this is a sample sentence for export", return_tensors="pt"); names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in e]
    torch.onnx.export(m, tuple(e[k] for k in names), f"{MD}/fp32.onnx", input_names=names, output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={**{k: {0: "b", 1: "s"} for k in names}, "logits": {0: "b", 1: "s"}})
    quantize_dynamic(f"{MD}/fp32.onnx", f"{MD}/int8.onnx", weight_type=QuantType.QInt8, per_channel=True)
    import onnxruntime as ort
    s = ort.InferenceSession(f"{MD}/int8.onnx", providers=["CPUExecutionProvider"])
    with torch.inference_mode(): ref = m(**e).logits.numpy()
    out = s.run(None, {k: e[k].numpy() for k in names})[0]
    print(key, "fp32 MB", round(os.path.getsize(f"{MD}/fp32.onnx") / 2**20), "int8 MB", round(os.path.getsize(f"{MD}/int8.onnx") / 2**20), "max|diff| logits", float(np.abs(ref - out).max()))
    os.remove(f"{MD}/fp32.onnx"); sys.exit()

# ---- build call(t) exactly as comp_night.py, with the model swapped for int8
t_load = time.time()
if key in HF:
    import onnxruntime as ort
    class Out(dict):   # works as out.logits and out["logits"] / out[0], like a transformers ModelOutput
        __getattr__ = dict.__getitem__
        def __getitem__(self, k): return list(self.values())[k] if isinstance(k, int) else dict.__getitem__(self, k)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(f"{MD}/int8.onnx", so, providers=["CPUExecutionProvider"]); IN = [i.name for i in sess.get_inputs()]
    tok, m = load_torch(); wbytes = os.path.getsize(f"{MD}/int8.onnx")
    def fwd(**kw):
        return Out(logits=torch.from_numpy(sess.run(None, {k: kw[k].numpy() for k in IN})[0]))
    FP = os.environ.get("FP32") == "1"
    if not FP: m.forward = fwd   # nn.Module.__call__ -> instance attribute
    if key == "bert_ner":
        from transformers import pipeline
        pp = pipeline("ner", model=m, tokenizer=tok, aggregation_strategy="first", device=-1)
        call = lambda t: {"spans": [(e["start"], e["end"], e["entity_group"], float(e["score"])) for e in pp(t)]}
    else:
        SAFE = {"detox_original": "toxic", "detox_unbiased": "toxicity", "snlp_roberta": "toxic"}
        col = {v: k for k, v in m.config.id2label.items()}.get(SAFE.get(key))
        def call(t):
            e = tok(t, truncation=True, max_length=512 if key in SAFE else 128, return_tensors="pt")
            with torch.inference_mode(): z = m(**e).logits[0]
            if key in SAFE: return {"score": float((z.softmax(-1) if key == "snlp_roberta" else z.sigmoid())[col])}
            return {"pred": m.config.id2label[int(z.argmax())]}
    del_params = True
else:  # gliner, gliner_pii: torch dynamic int8 on Linear layers
    torch.backends.quantized.engine = "qnnpack" if "qnnpack" in torch.backends.quantized.supported_engines else torch.backends.quantized.engine
    from gliner import GLiNER
    PIIL = ["person", "email", "phone number", "street address", "credit card number", "bank account number", "social security number",
            "national id number", "tax id", "url", "username", "date of birth"]
    g = GLiNER.from_pretrained("urchade/gliner_multi_pii-v1" if key == "gliner_pii" else "urchade/gliner_medium-v2.1"); g.eval()
    if os.environ.get("FP32") != "1": g.model = torch.ao.quantization.quantize_dynamic(g.model, {torch.nn.Linear}, dtype=torch.qint8)
    import io; buf = io.BytesIO(); torch.save(g.model.state_dict(), buf); wbytes = buf.getbuffer().nbytes
    labs = PIIL if key == "gliner_pii" else ["person", "location", "corporation", "group", "creative work", "product"]
    call = lambda t: {"spans": [(e["start"], e["end"], e["label"], float(e["score"])) for e in g.predict_entities(t, labs, threshold=0.5)]}
t_load = time.time() - t_load
cpu = time.process_time; call("hello there this is a warm up call")

if mode == "lat":
    inp, outp = sys.argv[3:5]; res = []
    for r in map(json.loads, open(inp)):
        t = " ".join(r["words"]); call(t)
        for rep in range(2):
            c = cpu(); a = time.perf_counter(); call(t)
            res.append({"id": r["id"], "n": r["n"], "rep": rep, "cpu_ms": round(1000 * (cpu() - c), 3), "ms": round(1000 * (time.perf_counter() - a), 3)})
    json.dump({"model": key + "_int8", "threads": 1, "load_s": round(t_load, 2), "weights_bytes": wbytes,
               "rss_peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1), "res": res}, open(outp, "w"))
    print(key, "lat done")
elif mode == "check":   # same items as the accuracy runs, outputs for comparison with the fp32 runs
    outp = sys.argv[3]; D = os.path.expanduser("~/arc_eval_local/testset/data")
    SUB = {"detox_original": "toxicchat", "detox_unbiased": "toxicchat", "snlp_roberta": "toxicchat", "intent_bert": "slurp", "intent_xlmr": "slurp",
           "bert_ner": "wnut17", "gliner": "wnut17", "gliner_pii": "nemopii"}[key]
    rows = [json.loads(l) for l in open(f"{D}/{SUB}.jsonl")][:int(os.environ.get("NCHECK", "100000"))]
    with open(outp, "w") as f:
        for r in rows: f.write(json.dumps({"id": r["id"], "text": call(r["text"])}) + "\n")
    print(key, "check done", len(rows))
