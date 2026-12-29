"""Comparison models, CPU, batch 1 (port of recipes/arc_tagger/eval/benchpub/streaming/comp_stream.py).  usage: comp_night.py KEY MODE IN OUT THREADS
  lat  : IN = latency texts; per text 1 warm-up call then 2 timed calls; process CPU ms + wall ms (comp_stream 'lat')
  pfx  : IN = test-v1 subset name; streaming by re-scoring every prefix of the asr_style words (comp_stream 'ttd' method).
         PII models: label-mapped word spans per prefix (same maps / trimming / 150-word windows as run_baselines.py).
         safety models: score per prefix.  Also CPU ms per call.
Labels, thresholds and models exactly as run_baselines.py / run_baselines2.py (Karan's settings)."""
import json, os, re, resource, sys, time
key, mode, inp, outp, th = sys.argv[1:6]; th = int(th)
os.environ["OMP_NUM_THREADS"] = str(th)
import torch
torch.set_num_threads(th)
D = os.environ.get('NIGHT_DATA') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'testset/data')
SAFE = {"detox_original": ("unitary/toxic-bert", "toxic"), "detox_unbiased": ("unitary/unbiased-toxic-roberta", "toxicity"), "snlp_roberta": ("s-nlp/roberta_toxicity_classifier", "toxic")}
INT = {"intent_bert": "cartesinus/bert-base-uncased-amazon-massive-intent", "intent_xlmr": "cartesinus/slurp-intent_baseline-xlm_r-en"}
PIIMAP = {"gliner_pii": {"person": "private_name", "email": "email", "phone number": "phone_number", "street address": "street_address", "credit card number": "card_account_number",
                         "bank account number": "card_account_number", "social security number": "gov_id", "national id number": "gov_id", "tax id": "gov_id", "url": "url_handle",
                         "username": "url_handle", "date of birth": "date_of_birth"},
          "presidio": {"PERSON": "private_name", "EMAIL_ADDRESS": "email", "PHONE_NUMBER": "phone_number", "CREDIT_CARD": "card_account_number", "IBAN_CODE": "card_account_number",
                       "US_BANK_NUMBER": "card_account_number", "US_SSN": "gov_id", "US_ITIN": "gov_id", "US_PASSPORT": "gov_id", "UK_NHS": "gov_id", "URL": "url_handle"}}
t_load = time.time(); nparam = None
if key in SAFE or key in INT:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    repo = SAFE[key][0] if key in SAFE else INT[key]
    tok = AutoTokenizer.from_pretrained(repo); m = AutoModelForSequenceClassification.from_pretrained(repo).eval(); nparam = sum(p.numel() for p in m.parameters())
    col = {v: k for k, v in m.config.id2label.items()}.get(SAFE[key][1]) if key in SAFE else None
    def call(t):
        e = tok(t, truncation=True, max_length=512 if key in SAFE else 128, return_tensors="pt")
        with torch.inference_mode(): z = m(**e).logits[0]
        if key in SAFE: return {"score": float((z.softmax(-1) if key == "snlp_roberta" else z.sigmoid())[col])}
        return {"pred": m.config.id2label[int(z.argmax())]}
elif key in ("gliner_pii", "gliner"):
    from gliner import GLiNER
    g = GLiNER.from_pretrained("urchade/gliner_multi_pii-v1" if key == "gliner_pii" else "urchade/gliner_medium-v2.1"); g.eval(); nparam = sum(p.numel() for p in g.parameters())
    labs = list(PIIMAP["gliner_pii"]) if key == "gliner_pii" else ["person", "location", "corporation", "group", "creative work", "product"]
    raw = lambda t: [(e["start"], e["end"], e["label"], float(e["score"])) for e in g.predict_entities(t, labs, threshold=0.5)]
    call = lambda t: {"spans": raw(t)}
elif key == "presidio":
    from presidio_analyzer import AnalyzerEngine
    an = AnalyzerEngine(); raw = lambda t: [(r.start, r.end, r.entity_type, float(r.score)) for r in an.analyze(text=t, language="en")]
    call = lambda t: {"spans": raw(t)}
elif key == "bert_ner":
    from transformers import pipeline
    pp = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="first", device=-1); nparam = sum(p.numel() for p in pp.model.parameters())
    call = lambda t: {"spans": [(e["start"], e["end"], e["entity_group"], float(e["score"])) for e in pp(t)]}
elif key == "spacy":
    import spacy
    nlp = spacy.load("en_core_web_lg"); call = lambda t: {"spans": [(e.start_char, e.end_char, e.label_, 1.0) for e in nlp(t).ents]}
else:
    raise SystemExit("unknown " + key)
t_load = time.time() - t_load
TRIM = re.compile(r"^(?:[^\w]+|'s|'S|n't|')$")


def pii_words(W):
    """label-mapped PII word spans for the word list W (150-word windows, edge trimming), as run_baselines.py"""
    sp = []
    for w0 in range(0, len(W), 150):
        ch = W[w0:w0 + 150]; off, k = [], 0
        for w in ch: off.append((k, k + len(w))); k += len(w) + 1
        for a, b, lab, sc in raw(" ".join(ch)):
            ix = [i for i, (x, y) in enumerate(off) if x < b and y > a]
            if lab not in PIIMAP[key] or not ix: continue
            i, j = ix[0], ix[-1] + 1
            while i < j and TRIM.match(ch[i]): i += 1
            while j > i and TRIM.match(ch[j - 1]): j -= 1
            if j > i: sp.append(["safety.pii." + PIIMAP[key][lab], w0 + i, w0 + j])
    return sp


cpu = time.process_time; call("hello there this is a warm up call"); t0 = time.time()
if mode == "lat":
    res = []
    for r in map(json.loads, open(inp)):
        t = " ".join(r["words"]); call(t)
        for rep in range(2):
            c = cpu(); a = time.perf_counter(); call(t)
            res.append({"id": r["id"], "n": r["n"], "rep": rep, "cpu_ms": round(1000 * (cpu() - c), 3), "ms": round(1000 * (time.perf_counter() - a), 3)})
    json.dump({"model": key, "threads": th, "load_s": round(t_load, 2), "n_params": nparam, "rss_peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1), "res": res}, open(outp, "w"))
else:
    done = set()
    if os.path.exists(outp): done = {json.loads(l)["id"] for l in open(outp)}          # resumable
    rows = [json.loads(l) for l in open(f"{D}/{inp}.jsonl")]
    with open(outp, "a") as f:
        for n, r in enumerate(rows):
            if r["id"] in done: continue
            W = r["asr_style"]["words"]; pre, ms = [], []
            for k in range(1, len(W) + 1):
                c = cpu()
                if key in PIIMAP: pre.append(pii_words(W[:k]))
                else: pre.append(round(call(" ".join(W[:k]))["score"], 5))
                ms.append(round(1000 * (cpu() - c), 2))
            f.write(json.dumps({"id": r["id"], "pre": pre, "ms": ms}) + "\n"); f.flush()
            if n % 100 == 0: print(key, inp, n, len(rows), f"{time.time()-t0:.0f}s", flush=True)
print(key, mode, inp, "done", f"{time.time()-t0:.0f}s", flush=True)
