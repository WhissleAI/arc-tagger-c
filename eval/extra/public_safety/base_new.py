"""Baseline zero-shot scores on deepset / toxigen, same heads as score_compare_lib.base_X (local Dec 2 model dirs, CPU).
usage: PY base_new.py EVAL_DIR DATA_DIR OUT_DIR"""
import json, sys, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
EV, DD, OUT = sys.argv[1:4]; torch.set_num_threads(8)
BASE = {"detoxify_original": "toxic-bert", "detoxify_unbiased": "unbiased-toxic-roberta", "snlp_roberta": "roberta_toxicity_classifier", "protectai_injection": "deberta-v3-base-prompt-injection-v2"}
for s in ("deepset", "toxigen"):
    R = [json.loads(l) for l in open(f"{DD}/{s}.jsonl")]; res = {}
    for key, d in BASE.items():
        tok = AutoTokenizer.from_pretrained(f"{EV}/baselines/models/{d}"); m = AutoModelForSequenceClassification.from_pretrained(f"{EV}/baselines/models/{d}").eval(); out = []
        for i in range(0, len(R), 16):
            e = tok([str(r["text"]) for r in R[i:i+16]], truncation=True, max_length=512, padding=True, return_tensors="pt")
            with torch.inference_mode(): L = m(**e).logits.double().numpy()
            z = L[:, 1] - L[:, 0] if key in ("snlp_roberta", "protectai_injection") else L[:, 0]; out += list(1 / (1 + np.exp(-z)))
        res[key] = {str(r["id"]): float(p) for r, p in zip(R, out)}; print(s, key, flush=True)
    json.dump(res, open(f"{OUT}/base_{s}.json", "w"))
