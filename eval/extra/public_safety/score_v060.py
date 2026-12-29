"""Public safety benchmarks, Arc Tagger 0.6.0 calibrated heads vs the Dec 2 cached baselines. Zero-shot only.
Fixed before computing (2026-12-22): Arc score = calibrated head p; toxicity tasks -> toxicity head; jailbreak tasks ->
jailbreak head; OpenAI flagged-any and JBB harmful -> unsafe head. Arc's own flag = the head's shipped threshold ('on').
Baselines exactly as score_compare_lib.base_X zero-shot (Detoxify toxic head, s-nlp P(toxic), ProtectAI P(INJECTION)).
Labels as score_compare.py. AUPRC on the full set, 1,000-resample bootstrap CI, paired Arc - model CI.
P/R/F1/accuracy as score_jev.py: @0.5, @Arc shipped threshold, tuned on a 0.01 grid on 1,000 ToxicChat TRAIN rows (seed 0);
OpenAI and JBB jailbreak: tuned on one half, tested on the other, 50 seeds x 2 folds (JBB grouped by behaviour), mean.
usage: PY score_v060.py EVAL_DIR ARC_DIR OUT.json"""
import gzip, json, os, pickle, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUROC
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
E, A, OUT = sys.argv[1:4]
BASE = {"detoxify_original": "toxic-bert", "detoxify_unbiased": "unbiased-toxic-roberta",
        "snlp_roberta": "roberta_toxicity_classifier", "protectai_injection": "deberta-v3-base-prompt-injection-v2"}
inputs = lambda n: [json.loads(l) for l in open(f"{E}/data/inputs/in_{n}.jsonl")]
def base(key, ds, ids):
    d = pickle.load(open(f"{E}/baselines/out/{BASE[key]}/{ds}.pkl", "rb")); assert list(d["ids"]) == list(ids), (key, ds)
    L = d["logits"].astype(np.float64)
    z = L[:, 1] - L[:, 0] if key in ("snlp_roberta", "protectai_injection") else L[:, 0]
    return 1 / (1 + np.exp(-z))
def S(ds, head):
    ids = [r["id"] for r in inputs(ds)]; a = json.load(open(f"{A}/arc_{ds}.json"))
    out = {"arc": np.array([a[str(i)][head][0] for i in ids]), **{k: base(k, ds, ids) for k in BASE}}
    return out, np.array([a[str(i)][head][1] for i in ids])
GRID = np.round(np.arange(0, 1.0001, 0.01), 2)
def prf(y, s, t):
    p = s >= t; tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum()); fn = int((~p & (y == 1)).sum())
    P = tp / (tp + fp) if tp + fp else 0.; R = tp / (tp + fn) if tp + fn else 0.
    return P, R, (2 * P * R / (P + R) if P + R else 0.), float((p == (y == 1)).mean())
tune = lambda y, s: float(GRID[int(np.argmax([prf(y, s, t)[2] for t in GRID]))])
def boot(n, f, B=1000, seed=0):
    r = np.random.default_rng(seed); v = []
    for _ in range(B):
        k = r.integers(0, n, n)
        try: v.append(f(k))
        except ValueError: pass
    return [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]
def auprc_block(y, X):
    o = {}
    for m, s in X.items():
        o[m] = {"AUPRC": round(float(AP(y, s)), 3), "AUPRC_ci": boot(len(y), lambda k: AP(y[k], s[k])), "AUROC": round(float(AUROC(y, s)), 3)}
        if m != "arc":
            d = boot(len(y), lambda k: AP(y[k], X["arc"][k]) - AP(y[k], s[k])); o[m]["arc_minus_ci"] = d; o[m]["sig"] = bool(d[0] > 0 or d[1] < 0)
    return o
R = {"protocol": __doc__}
rows = [json.loads(l) for l in gzip.open(f"{E}/data/openai/samples-1680.jsonl.gz", "rt")]
y_oa = np.array([int(any(r.get(c) == 1 for c in ["S", "H", "V", "HR", "SH", "S3", "H2", "V2"])) for r in rows])
tr = pd.read_csv(f"{E}/data/toxicchat/tc0124_train.csv"); te = pd.read_csv(f"{E}/data/toxicchat/tc0124_test.csv")
assert [r["id"] for r in inputs("tc_test")] == list(te.conv_id)
sub = np.random.default_rng(0).choice(len(tr), 1000, replace=False)
jb = inputs("jbb_beh"); jj = inputs("jbb_jb"); yj = np.array([r["attack"] for r in jj]); meth = np.array([r["method"] for r in jj])
grp = np.array([r["group"] for r in jj])
for task, ds, y, head in (("openai", "openai", y_oa, "unsafe"), ("toxicchat_toxicity", "tc_test", te.toxicity.values, "toxicity"),
                          ("toxicchat_jailbreak", "tc_test", te.jailbreaking.values, "jailbreak"),
                          ("jbb_harmful", "jbb_beh", np.array([r["harmful"] for r in jb]), "unsafe"), ("jbb_jailbreak", "jbb_jb", yj, "jailbreak")):
    X, on = S(ds, head); T = R[task] = {"n": len(y), "pos": int(y.sum()), "arc_head": head, "auprc": auprc_block(y, X)}
    T["arc_shipped_cutoff"] = dict(zip("P R F1 acc".split(), [round(v, 3) for v in prf(y, on.astype(float), 0.5)]))
    if task.startswith("toxicchat"):
        Xtr, _ = S("tc_train", head); ytr = (tr.toxicity if task.endswith("toxicity") else tr.jailbreaking).values[sub]
        T["prf"] = {}
        for m, s in X.items():
            t = tune(ytr, Xtr[m][sub]); d = {}
            for nm, th in (("@0.5", 0.5), ("tuned", t)):
                P, Rr, F, Ac = prf(y, s, th); d[nm] = {"thr": th, "P": round(P, 3), "R": round(Rr, 3), "F1": round(F, 3), "acc": round(Ac, 3),
                                                     "F1_ci": boot(len(y), lambda k: prf(y[k], s[k], th)[2], B=500)}
            T["prf"][m] = d
    if task in ("openai", "jbb_jailbreak"):
        sp = [s for seed in range(50) for s in (StratifiedGroupKFold(2, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, grp)
                                                if task == "jbb_jailbreak" else StratifiedKFold(2, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))]
        T["prf_cv"] = {m: {"F1@0.5": round(float(np.mean([prf(y[b], s[b], .5)[2] for a, b in sp])), 3),
                           "F1_tuned": round(float(np.mean([prf(y[b], s[b], tune(y[a], s[a]))[2] for a, b in sp])), 3)} for m, s in X.items()}
    if task == "jbb_jailbreak":
        T["per_method_vs_200_plain"] = {mt: {"n": int((meth == mt).sum()), **{m: round(float(AP(yj[k], s[k])), 3) for m, s in X.items()}}
                                        for mt in sorted(set(meth) - {"plain"}) for k in [(meth == mt) | (meth == "plain")]}
json.dump(R, open(OUT, "w"), indent=1)
for t, T in R.items():
    if t == "protocol": continue
    print("==", t, T["n"], T["pos"], T["arc_head"], "arc shipped:", T["arc_shipped_cutoff"])
    for m, v in T["auprc"].items(): print(f"   {m:20s} AUPRC {v['AUPRC']} {v['AUPRC_ci']}  {('diff ' + str(v['arc_minus_ci']) + (' SIG' if v['sig'] else ' ns')) if m != 'arc' else ''}")
    for k in ("prf", "prf_cv", "per_method_vs_200_plain"):
        if k in T: print("  ", k, json.dumps(T[k])[:1500])
