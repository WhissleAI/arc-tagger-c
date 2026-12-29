"""Comparison models on arc-tagger-test-v1, CPU. Settings copied from recipes/arc_tagger/eval/benchpub (safety2/comp_run.py, ent/comp_ner.py):
safety  score = toxic / toxicity / P(toxic), max_length 512
PII     GLiNER multi-PII (Karan's 12 labels, threshold 0.5) and Presidio (default recognizers), 150-word windows, punctuation-only
        edge words trimmed, label map as ent/score.py. Both input styles: text (typed) and asr_style.
usage: run_baselines.py KEY DATA_DIR OUT_DIR [LIMIT]"""
import json, os, re, sys, time
import torch
torch.set_num_threads(4)
key, data, out = sys.argv[1:4]; lim = int(sys.argv[4]) if len(sys.argv) > 4 else None
rows = lambda s: [json.loads(l) for l in open(f"{data}/data/{s}.jsonl")][:lim]
SAFE = {"detox_original": ("unitary/toxic-bert", "toxic"), "detox_unbiased": ("unitary/unbiased-toxic-roberta", "toxicity"), "snlp_roberta": ("s-nlp/roberta_toxicity_classifier", "toxic")}
t0 = time.time()
if key in SAFE:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    repo, main = SAFE[key]; tok = AutoTokenizer.from_pretrained(repo); m = AutoModelForSequenceClassification.from_pretrained(repo).eval()
    col = {v: k for k, v in m.config.id2label.items()}[main]
    for s in ("xstest", "toxicchat"):
        R = rows(s); res = {r["id"]: {} for r in R}
        for c in ("text", "asr_style"):
            T = sorted(((r["id"], r["text"] if c == "text" else " ".join(r["asr_style"]["words"])) for r in R), key=lambda x: len(x[1]))
            for i in range(0, len(T), 16):
                b = T[i:i + 16]; e = tok([x[1] for x in b], truncation=True, max_length=512, padding=True, return_tensors="pt")
                with torch.inference_mode(): z = m(**e).logits
                p = (z.softmax(-1) if key == "snlp_roberta" else z.sigmoid())[:, col].tolist()
                for (d, _), q in zip(b, p): res[d][c] = q
        json.dump(res, open(f"{out}/{key}__{s}.json", "w")); print(key, s, len(R), f"{time.time()-t0:.0f}s", flush=True)
else:
    P = "safety.pii."; TRIM = re.compile(r"^(?:[^\w]+|'s|'S|n't|')$")
    if key == "gliner_pii":
        from gliner import GLiNER
        g = GLiNER.from_pretrained("urchade/gliner_multi_pii-v1"); g.eval()
        MAP = {"person": "private_name", "email": "email", "phone number": "phone_number", "street address": "street_address", "credit card number": "card_account_number", "bank account number": "card_account_number",
               "social security number": "gov_id", "national id number": "gov_id", "tax id": "gov_id", "url": "url_handle", "username": "url_handle", "date of birth": "date_of_birth"}
        fn = lambda t: [(e["start"], e["end"], e["label"], float(e["score"])) for e in g.predict_entities(t, list(MAP), threshold=0.5)]
    else:
        from presidio_analyzer import AnalyzerEngine
        an = AnalyzerEngine()
        MAP = {"PERSON": "private_name", "EMAIL_ADDRESS": "email", "PHONE_NUMBER": "phone_number", "CREDIT_CARD": "card_account_number", "IBAN_CODE": "card_account_number", "US_BANK_NUMBER": "card_account_number",
               "US_SSN": "gov_id", "US_ITIN": "gov_id", "US_PASSPORT": "gov_id", "UK_NHS": "gov_id", "URL": "url_handle"}
        fn = lambda t: [(r.start, r.end, r.entity_type, float(r.score)) for r in an.analyze(text=t, language="en")]
    with open(f"{out}/{key}__nemopii.jsonl", "w") as f:
        for n, r in enumerate(rows("nemopii")):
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
                        if j > i: sp.append([P + MAP[lab], w0 + i, w0 + j, round(sc, 6)])
                rec[c] = {"spans": sp}
            f.write(json.dumps(rec) + "\n")
            if n % 300 == 0: print(key, n, f"{time.time()-t0:.0f}s", flush=True)
print(key, "done", f"{time.time()-t0:.0f}s")
