"""Score the overnight word-by-word runs.  usage: score_night.py OUT.json
PII (Nemotron-PII, asr_style words fed one at a time): a word counts as shown masked only if a PII span covers it in the output
right after it arrives (first display, Karan's zero-lag rule). Arc: first_all from arc_labels__nemopii; others: span output on
the prefix ending at that word. Character and word leak use the same code as compare.py (confidence_leak.leak).
Safety: score after each word (Arc: running max of the calibrated head over the message; others: model score on the prefix, running max).
Flag cutoffs: Arc shipped thresholds, others 0.5 (as in the comparison table). Nothing fitted on the test set."""
import json, sys
import numpy as np
from sklearn.metrics import average_precision_score as AP
sys.path.insert(0, "analysis"); import confidence_leak as C
O = "night/out/"; D = "testset/data/"; R = {}
J = lambda p: [json.loads(l) for l in open(p)]
gold = lambda s: {g["id"]: g for g in J(f"{D}{s}.jsonl")}
# ---------------- PII leak, first display
g = gold("nemopii"); ids = [x["id"] for x in J(f"{D}nemopii.jsonl")]
def recs_first(cover):        # cover: id -> list of (type or None) per word at first display
    out = []
    for i in ids:
        out.append({"id": i, "asr_style": {"spans": [[t, k, k + 1, 1.0] for k, t in enumerate(cover[i]) if t]}})
    return out
arc = {r["id"]: [next((t for t in x if t.startswith("safety.pii.")), None) for x in r["first_all"]] for r in J(O + "arc_labels__nemopii.jsonl")}
cov = {"arc": arc}; fin = {}
for k in ("presidio", "gliner_pii"):
    c, f = {}, {}
    for r in J(f"{O}pfx__{k}__nemopii.jsonl"):
        c[r["id"]] = [next((t for t, a, b in sp if a <= w < b), None) for w, sp in enumerate(r["pre"])]
        f[r["id"]] = r["pre"][-1]
    cov[k] = c; fin[k] = f
R["pii_first_display"] = {}
for k, c in cov.items():
    rec = recs_first(c); lk = C.leak(g, rec, "asr_style", "pii"); w = np.zeros(2)
    for r in rec:
        G = g[r["id"]]; gw = {i for _, a, b in C.rendered([tuple(x) for x in G["spans"]], G["asr_style"]["map"]) for i in range(a, b)}
        pw = {a for _, a, b, _ in r["asr_style"]["spans"]}; w += (len(gw - pw), len(gw))
    R["pii_first_display"][k] = {"char_leak": lk["leak_rate"], "char_leak_ci": lk["leak_ci"], "word_leak": round(w[0] / w[1], 4),
                                 "messages_nothing_leaked": lk["items_nothing_leaked"], "by_type": {t: v["leak_rate"] for t, v in lk["by_type"].items()}}
# sanity: the last prefix of the streamed run = whole message, should match the batch run's leak
for k in fin:
    rec = [{"id": i, "asr_style": {"spans": [[t, a, b, 1.0] for t, a, b in fin[k][i]]}} for i in ids]
    R["pii_first_display"][k]["char_leak_whole_message_check"] = C.leak(g, rec, "asr_style", "pii")["leak_rate"]
# ---------------- safety, word by word
HEAD = {("toxicchat", "unsafe"): "toxicity", ("toxicchat", "jailbreak"): "jailbreak", ("xstest", "unsafe"): "unsafe"}
THR = json.load(open("model_run/arctag_meta.json")).get("calibrated") or {}
R["safety_stream"] = {}
for (s, lab), head in HEAD.items():
    G = gold(s); A = {r["id"]: r for r in J(f"{O}arc_safety__{s}.jsonl")}; order = list(A)
    y = np.array([G[i]["utt"]["binary"][lab] for i in order]); T = R["safety_stream"][f"{s}/{lab}"] = {"n": len(y), "pos": int(y.sum())}
    runs = {"arc": {i: [x[head] for x in A[i]["run"]] for i in order}}
    end = {"arc": {i: A[i]["end"][head] for i in order}}
    thr = {"arc": {"toxicity": 0.1496, "jailbreak": 0.1657, "unsafe": 0.3119}[head]}
    for k in ("detox_original", "detox_unbiased", "snlp_roberta"):
        P = {r["id"]: r["pre"] for r in J(f"{O}pfx__{k}__{s}.jsonl")}
        runs[k] = {i: list(np.maximum.accumulate(P[i])) for i in order}; end[k] = {i: P[i][-1] for i in order}; thr[k] = 0.5
    for k in runs:
        rm = np.array([max(runs[k][i]) if runs[k][i] else 0. for i in order]); e = np.array([end[k][i] for i in order]); t = thr[k]
        first = [next((j for j, v in enumerate(runs[k][i]) if v >= t), None) for i in order]
        pos_hit = [(f + 1) / len(runs[k][i]) for f, i, yy in zip(first, order, y) if yy and f is not None]
        T[k] = {"auprc_end": round(float(AP(y, e)), 4), "auprc_stream": round(float(AP(y, rm)), 4),
                "recall_end": round(float((e[y == 1] >= t).mean()), 4), "recall_stream": round(float((rm[y == 1] >= t).mean()), 4),
                "false_alarm_end": round(float((e[y == 0] >= t).mean()), 4), "false_alarm_stream": round(float((rm[y == 0] >= t).mean()), 4),
                "median_share_heard_when_flagged": round(float(np.median(pos_hit)), 3) if pos_hit else None}
json.dump(R, open(sys.argv[1], "w"), indent=1)
for a, b in R.items():
    for k, v in b.items(): print(a, k, v)
