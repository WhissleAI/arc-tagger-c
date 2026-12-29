"""Summarise the fair speed test + int8 accuracy check -> fair/out/fair.json (counts only)."""
import json, os, numpy as np
from sklearn.metrics import average_precision_score as AP
os.chdir(os.path.expanduser("~/arc_eval_local")); O = "fair/out"; T = "testset/data"
J = lambda p: [json.loads(l) for l in open(p)]
R = {"speed": {}, "accuracy": {}}
def lat(p):
    d = json.load(open(p)); w = [x for x in d["res"] if x.get("kind", "whole") == "whole"]
    med = {n: round(float(np.median([x["cpu_ms"] for x in w if x["n"] == n])), 2) for n in (10, 30, 60, 120)}
    return {"cpu_ms_median": med, "rss_peak_mb": d["rss_peak_mb"], "weights_mb": round(d["weights_bytes"] / 2**20, 1) if "weights_bytes" in d else None,
            "n_params": d.get("n_params")}
R["speed"]["arc"] = lat(f"{O}/lat__arc.json"); R["speed"]["arc_dec16"] = lat("night/out/lat__arc.json")
for k in ("detox_original", "detox_unbiased", "snlp_roberta", "intent_bert", "intent_xlmr", "bert_ner", "gliner", "gliner_pii"):
    R["speed"][k] = {"fp32": lat(f"{O}/lat__{k}_fp32.json"), "int8": lat(f"{O}/lat__{k}_int8.json"), "fp32_dec16": lat(f"night/out/lat__{k}.json")}
    a, b = R["speed"][k]["fp32"]["cpu_ms_median"][120], R["speed"][k]["int8"]["cpu_ms_median"][120]
    R["speed"][k]["int8_speedup_120w"] = round(a / b, 2); R["speed"][k]["arc_speedup_vs_int8_120w"] = round(b / R["speed"]["arc"]["cpu_ms_median"][120], 1)
# accuracy: classifiers on full sets vs saved fp32 runs
G = lambda s: {g["id"]: g for g in J(f"{T}/{s}.jsonl")}
gt = G("toxicchat")
for k in ("detox_original", "detox_unbiased", "snlp_roberta"):
    fp = json.load(open(f"baselines/{k}__toxicchat.json")); q = {r["id"]: r["text"]["score"] for r in J(f"{O}/chk__{k}_int8.jsonl")}
    ids = list(q); y = [gt[i]["utt"]["binary"]["unsafe"] for i in ids]; a = [fp[i]["text"] for i in ids]; b = [q[i] for i in ids]
    R["accuracy"][k] = {"set": "ToxicChat (typed)", "n": len(ids), "AUPRC_fp32": round(AP(y, a), 4), "AUPRC_int8": round(AP(y, b), 4),
                        "score_corr": round(float(np.corrcoef(a, b)[0, 1]), 4), "same_side_of_0.5": round(float(np.mean([(x >= .5) == (z >= .5) for x, z in zip(a, b)])), 4)}
gs = G("slurp")
for k in ("intent_bert", "intent_xlmr"):
    fp = json.load(open(f"baselines/{k}__slurp.json")); q = {r["id"]: r["text"]["pred"] for r in J(f"{O}/chk__{k}_int8.jsonl")}
    ids = list(q); g = [gs[i]["utt"]["intent"].replace("discourse.intent.", "") for i in ids]
    R["accuracy"][k] = {"set": "SLURP (typed)", "n": len(ids), "acc_fp32": round(float(np.mean([fp[i]["text"][0] == x for i, x in zip(ids, g)])), 4),
                        "acc_int8_raw_label": round(float(np.mean([q[i] == x for i, x in zip(ids, g)])), 4), "same_pred_as_fp32": round(float(np.mean([fp[i]["text"][0] == q[i] for i in ids])), 4)}
for k in ("bert_ner", "gliner", "gliner_pii"):
    a = {r["id"]: {tuple(s[:3]) for s in r["text"]["spans"]} for r in J(f"{O}/chk__{k}_fp32.jsonl")}
    b = {r["id"]: {tuple(s[:3]) for s in r["text"]["spans"]} for r in J(f"{O}/chk__{k}_int8.jsonl")}
    tp = sum(len(a[i] & b[i]) for i in a); na = sum(map(len, a.values())); nb = sum(map(len, b.values()))
    R["accuracy"][k] = {"set": "first 600 items, typed", "spans_fp32": na, "spans_int8": nb, "exact_span_agreement_F1": round(2 * tp / max(na + nb, 1), 4)}
json.dump(R, open(f"{O}/fair.json", "w"), indent=1)
print("arc", R["speed"]["arc"], "| dec16", R["speed"]["arc_dec16"]["cpu_ms_median"])
for k, v in R["speed"].items():
    if "int8" in v: print(f'{k:15s} fp32 {v["fp32"]["cpu_ms_median"]} (dec16 {v["fp32_dec16"]["cpu_ms_median"][120]})  int8 {v["int8"]["cpu_ms_median"]}  x{v["int8_speedup_120w"]}  arc faster x{v["arc_speedup_vs_int8_120w"]}  rss {v["fp32"]["rss_peak_mb"]}->{v["int8"]["rss_peak_mb"]}  w {v["int8"]["weights_mb"]}MB')
for k, v in R["accuracy"].items(): print(k, v)
