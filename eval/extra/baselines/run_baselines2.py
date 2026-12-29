"""Entity (wnut17) and intent (slurp) comparison models on arc-tagger-test-v1, CPU. Models, GLiNER labels, threshold, windows and label maps
from recipes/arc_tagger/eval/benchpub (ent/comp_ner.py, ent/score.py, nlu/comp.py).  usage: run_baselines2.py KEY DATA_DIR OUT_DIR [LIMIT]"""
import json, re, sys, time
import torch
torch.set_num_threads(4)
key, data, out = sys.argv[1:4]; lim = int(sys.argv[4]) if len(sys.argv) > 4 else None
rows = lambda s: [json.loads(l) for l in open(f"{data}/data/{s}.jsonl")][:lim]; t0 = time.time()
INT = {"intent_bert": "cartesinus/bert-base-uncased-amazon-massive-intent", "intent_xlmr": "cartesinus/slurp-intent_baseline-xlm_r-en"}
if key in INT:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(INT[key]); m = AutoModelForSequenceClassification.from_pretrained(INT[key]).eval(); id2 = m.config.id2label
    R = rows("slurp"); res = {r["id"]: {} for r in R}
    gold = {r["utt"]["intent"].split("discourse.intent.")[1] for r in R}; print("gold intents the model cannot output:", sorted(gold - set(id2.values())), "labels", len(id2))
    for c in ("text", "asr_style", "asr_deepgram", "asr_nemotron_stream"):
        T = []
        for r in R:
            a = r.get("asr") or {}
            t = {"text": r["text"], "asr_style": " ".join(r["asr_style"]["words"]), "asr_deepgram": " ".join(a.get("deepgram_nova3_batch", {}).get("words", [])) if "deepgram_nova3_batch" in a else None,
                 "asr_nemotron_stream": " ".join(a["nemotron35_stream"]["final_words"]) if "nemotron35_stream" in a else None}[c]
            if t is not None: T.append((r["id"], t))
        for i in range(0, len(T), 32):
            b = T[i:i + 32]; e = tok([x[1] for x in b], truncation=True, max_length=128, padding=True, return_tensors="pt")
            with torch.inference_mode(): p = m(**e).logits.softmax(-1)
            for (d, _), q in zip(b, p): k = int(q.argmax()); res[d][c] = [id2[k], round(float(q[k]), 6)]
    json.dump(res, open(f"{out}/{key}__slurp.json", "w"))
else:
    M = "entity.mention."; TRIM = re.compile(r"^(?:[^\w]+|'s|'S|n't|')$")
    if key == "bert_ner":
        from transformers import pipeline
        p = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="first", device=-1); MAP = {"PER": "person", "LOC": "place", "ORG": "organization"}
        fn = lambda t: [(e["start"], e["end"], e["entity_group"], float(e["score"])) for e in p(t)]
    elif key == "gliner":
        from gliner import GLiNER
        g = GLiNER.from_pretrained("urchade/gliner_medium-v2.1"); g.eval(); L = ["person", "location", "corporation", "group", "creative work", "product"]
        MAP = {"person": "person", "location": "place", "corporation": "organization", "group": "organization", "creative work": "work_product"}
        fn = lambda t: [(e["start"], e["end"], e["label"], float(e["score"])) for e in g.predict_entities(t, L, threshold=0.5)]
    else:
        import spacy
        nlp = spacy.load("en_core_web_lg"); MAP = {"PERSON": "person", "GPE": "place", "LOC": "place", "FAC": "place", "ORG": "organization", "NORP": "organization", "WORK_OF_ART": "work_product"}
        fn = lambda t: [(e.start_char, e.end_char, e.label_, 1.0) for e in nlp(t).ents]
    with open(f"{out}/{key}__wnut17.jsonl", "w") as f:
        for r in rows("wnut17"):
            rec = {"id": r["id"]}
            for c, W in (("text", r["words"]), ("asr_style", r["asr_style"]["words"])):
                sp = []
                for w0 in range(0, len(W), 150):
                    ch = W[w0:w0 + 150]; off, k = [], 0
                    for w in ch: off.append((k, k + len(w))); k += len(w) + 1
                    for a, b, lab, sc in fn(" ".join(ch)):
                        ix = [i for i, (x, y) in enumerate(off) if x < b and y > a]
                        if lab not in MAP or not ix: continue
                        i, j = ix[0], ix[-1] + 1
                        while i < j and TRIM.match(ch[i]): i += 1
                        while j > i and TRIM.match(ch[j - 1]): j -= 1
                        if j > i: sp.append([M + MAP[lab], w0 + i, w0 + j, round(sc, 6)])
                rec[c] = {"spans": sp}
            f.write(json.dumps(rec) + "\n")
print(key, "done", f"{time.time()-t0:.0f}s")
