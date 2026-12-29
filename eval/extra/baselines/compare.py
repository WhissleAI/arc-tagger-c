"""Arc Tagger 0.6.0 vs comparison models on arc-tagger-test-v1, same items, same metric code. usage: compare.py RUN DATA BASE OUT.json
Nothing fitted on the test set. Safety: AUPRC/AUROC, recall at 1%/5% false alarms (cutoff read off test negatives, same rule for all),
F1 at each model's own cutoff (Arc: shipped flag; others: 0.5). * = paired bootstrap 95% CI of the difference excludes 0."""
import json, os, sys
import numpy as np
from sklearn.metrics import average_precision_score as AP, roc_auc_score
import confidence_leak as C
run, data, base, out = sys.argv[1:5]; B = 1000; R = {}
J = lambda p: [json.loads(l) for l in open(p)]
gold = lambda s: {g["id"]: g for g in J(f"{data}/data/{s}.jsonl")}
def paired(n, f, g, seed=0):
    r = np.random.default_rng(seed); v = [f(i) - g(i) for i in (r.integers(0, n, n) for _ in range(B))]
    return [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]
SAFE = ["detox_original", "detox_unbiased", "snlp_roberta"]; CONDS = ("text", "asr_style")
for s, lab, head in (("toxicchat", "unsafe", "toxicity"), ("toxicchat", "jailbreak", "jailbreak"), ("xstest", "unsafe", "unsafe")):
    g = gold(s); rec = J(f"{run}/{s}__default.jsonl"); y = np.array([g[r["id"]]["utt"]["binary"][lab] for r in rec])
    for c in CONDS:
        S = {"arc": np.array([max((u["calibrated"][head]["p"] for u in r[c]["utts"]), default=0.) for r in rec])}; on = {"arc": np.array([int(any(u["calibrated"][head]["on"] for u in r[c]["utts"])) for r in rec])}
        for k in SAFE:
            d = json.load(open(f"{base}/{k}__{s}.json")); assert len(d) == len(rec), k
            S[k] = np.array([d[r["id"]][c] for r in rec]); on[k] = (S[k] >= .5).astype(int)
        T = R[f"{s}/{lab}/{c}"] = {"n": len(y), "pos": int(y.sum())}
        for k, p in S.items():
            f = on[k]; neg = y == 0; t = np.quantile(p[y == 1], .3)
            T[k] = {"auprc": round(float(AP(y, p)), 4), "auprc_ci": C.ci(len(y), lambda i: AP(y[i], p[i])), "auroc": round(float(roc_auc_score(y, p)), 4),
                    "recall_fpr1": C.recall_at_fpr(y, p, .01), "recall_fpr5": C.recall_at_fpr(y, p, .05), "prf_own_cutoff": C.prf(int((y & f).sum()), int((f & (1 - y)).sum()), int((y & (1 - f)).sum())),
                    "false_flag_own_cutoff": round(float(f[neg].mean()), 4), "false_flag_at_recall70": round(float((p[neg] >= t).mean()), 4)}
            if k != "arc": T[k]["arc_minus_auprc_ci"] = paired(len(y), lambda i: AP(y[i], S["arc"][i]), lambda i: AP(y[i], p[i]))
g = gold("nemopii"); sys_ = {"arc": J(f"{run}/nemopii__default.jsonl"), **{k: J(f"{base}/{k}__nemopii.jsonl") for k in ("presidio", "gliner_pii")}}
for c in CONDS:
    T = R[f"nemopii/{c}"] = {}
    for k, rec in sys_.items():
        assert len(rec) == 1500 and [r["id"] for r in rec] == [r["id"] for r in sys_["arc"]], k
        sp, lk = C.spans(g, rec, c), C.leak(g, rec, c, "pii"); w = np.zeros(2)
        for r in rec:
            G = g[r["id"]]; mp = G["asr_style"]["map"]; gs = [tuple(x) for x in G["spans"]]; gs = gs if c == "text" else C.rendered(gs, mp)
            gw = {i for _, a, b in gs for i in range(a, b)}; pw = {i for t, a, b, _ in r[c]["spans"] if t.startswith("safety.pii.") for i in range(a, b)}; w += (len(gw - pw), len(gw))
        T[k] = {"span_prf": sp["prf"], "span_by_type": sp["by_type"], "word_leak": round(w[0] / w[1], 4), "char_leak": lk["leak_rate"], "char_leak_ci": lk["leak_ci"], "over_mask": lk["over_mask_rate"],
                "messages_nothing_leaked": lk["items_nothing_leaked"], "leak_by_type": {t: v["leak_rate"] for t, v in lk["by_type"].items()}}
g = gold("wnut17")
if all(os.path.exists(f"{base}/{k}__wnut17.jsonl") for k in ("spacy", "bert_ner", "gliner")):
    for c in CONDS:
        T = R[f"wnut17/{c}"] = {}
        for k, p in {"arc": f"{run}/wnut17__default.jsonl", **{k: f"{base}/{k}__wnut17.jsonl" for k in ("spacy", "bert_ner", "gliner")}}.items():
            rec = J(p)
            if len(rec) == 1275: x = C.spans(g, rec, c); T[k] = {"prf": x["prf"], "by_type": {t: v["prf"][2] for t, v in x["by_type"].items()}}
if all(os.path.exists(f"{base}/{k}__slurp.json") for k in ("intent_bert", "intent_xlmr")):
    g = gold("slurp"); rec = J(f"{run}/slurp__default.jsonl")
    def arc(r, c):
        b = max((x for u in r[c]["utts"] for x in u["intent"] if x["tag"].startswith("discourse.intent.")), key=lambda x: x["p"], default={"tag": "", "p": 0.}); return [b["tag"].replace("discourse.intent.", ""), b["p"]]
    P = {"arc": {r["id"]: {c: arc(r, c) for c in r if c != "id"} for r in rec}, **{k: json.load(open(f"{base}/{k}__slurp.json")) for k in ("intent_bert", "intent_xlmr")}}
    for c, sub in (("text", 0), ("asr_style", 0), ("text", 1), ("asr_deepgram", 1), ("asr_nemotron_stream", 1)):
        ids = [r["id"] for r in rec if not sub or "asr_deepgram" in r]; T = R[f"slurp_intent/{c}" + ("/audio759" if sub else "")] = {"n": len(ids)}
        for k, d in P.items():
            ok = np.array([d[i][c][0] == g[i]["utt"]["intent"].replace("discourse.intent.", "") for i in ids], float); cf = np.array([d[i][c][1] for i in ids])
            T[k] = {"acc": round(float(ok.mean()), 4), "ci": C.ci(len(ok), lambda i: ok[i].mean()), "error_reject": C.error_reject(cf, 1 - ok), "ece": C.ece(cf, ok)[0]}
json.dump(R, open(out, "w"), indent=1)
for k, T in R.items():
    print("##", k, {a: b for a, b in T.items() if not isinstance(b, dict)})
    for m, v in T.items():
        if isinstance(v, dict): print("  ", m, {a: b for a, b in v.items() if a not in ("span_by_type",)})
