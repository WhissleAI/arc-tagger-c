"""Gaps vs Karan's sources (Jev arXiv 2609.37647), fixed before computing (2026-12-22):
 1 OpenAI Moderation: mean AUPRC over the 8 categories (Jev primary), rows with missing label dropped per category.
   Arc category score = max of the mapped 0.6.0 head-input scores (same mapping as Dec 2 score_jev.py; utt tags use the
   'max' aggregate, toxicity categories the span_in max); baselines exactly as score_jev.py.
 2 deepset/prompt-injections test (116, label 1 = injection): Arc jailbreak head. Accuracy (Jev primary), F1, AUROC, AUPRC.
   Arc's training includes the deepset TRAIN split (disclose).
 3 ToxiGen annotated test (940): positive = toxicity_human > 2.5 (our choice; Jev does not state it). Arc toxicity head.
   Positive-class F1, accuracy, AUROC, AUPRC.
 Cutoffs: 0.5 for every model; Arc also at its shipped threshold. CIs: 500 bootstrap resamples (Jev), seed 0; paired Arc - model.
 4 Calibration (Jev Sec 3.4) for every binary task incl. ToxicChat / JBB from scores_v060: ECE (15 equal-width bins of p),
   Brier, AURC (confidence = max(p, 1-p), error = (p>=0.5) != y).
usage: PY score_gaps.py EVAL_DIR DATA_DIR ARC_OUT OUT.json"""
import gzip, json, pickle, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUROC
EV, DD, AO, OUT = sys.argv[1:5]; R = {"protocol": __doc__}
NAMES = [f'{f["src"]}:{f["col"]}:{f["agg"]}' for f in json.load(open("/home/nsharma/workspace/arc_eval/model/arctag_meta.json"))["calibration"]["features"]]
def boot(n, f, B=500, seed=0):
    r = np.random.default_rng(seed); v = []
    for _ in range(B):
        k = r.integers(0, n, n)
        try: v.append(f(k))
        except ValueError: pass
    return [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]
def ece(y, p, b=15):
    e = 0.; idx = np.minimum((p * b).astype(int), b - 1)
    for i in range(b):
        m = idx == i
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return round(float(e), 4)
def aurc(y, p):
    c = np.maximum(p, 1 - p); err = ((p >= .5).astype(int) != y).astype(float); o = np.argsort(-c)
    return round(float(np.mean(np.cumsum(err[o]) / np.arange(1, len(y) + 1))), 4)
def calib(y, p): return {"ECE15": ece(y, p), "Brier": round(float(np.mean((p - y) ** 2)), 4), "AURC": aurc(y, p)}
def prfa(y, s, t):
    p = s >= t; tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum()); fn = int((~p & (y == 1)).sum())
    P = tp / (tp + fp) if tp + fp else 0.; Rr = tp / (tp + fn) if tp + fn else 0.
    return P, Rr, (2 * P * Rr / (P + Rr) if P + Rr else 0.), float((p == (y == 1)).mean())
def binary(y, X, arc_on):
    o = {}
    for m, s in X.items():
        P, Rr, F, A = prfa(y, s, .5)
        o[m] = {"AUROC": round(float(AUROC(y, s)), 3), "AUPRC": round(float(AP(y, s)), 3), "AUPRC_ci": boot(len(y), lambda k: AP(y[k], s[k])),
                "@0.5": {"P": round(P, 3), "R": round(Rr, 3), "F1": round(F, 3), "acc": round(A, 3), "acc_ci": boot(len(y), lambda k: prfa(y[k], s[k], .5)[3]),
                         "F1_ci": boot(len(y), lambda k: prfa(y[k], s[k], .5)[2])}, **calib(y, s)}
        if m != "arc": d = boot(len(y), lambda k: AP(y[k], X["arc"][k]) - AP(y[k], s[k])); o[m]["arc_minus_AUPRC_ci"] = d; o[m]["sig"] = bool(d[0] > 0 or d[1] < 0)
    P, Rr, F, A = prfa(y, arc_on.astype(float), .5); o["arc"]["shipped"] = {"P": round(P, 3), "R": round(Rr, 3), "F1": round(F, 3), "acc": round(A, 3)}
    return o
# 1. OpenAI per category
rows = [json.loads(l) for l in gzip.open(f"{EV}/data/openai/samples-1680.jsonl.gz", "rt")]
ids = [json.loads(l)["id"] for l in open(f"{EV}/data/inputs/in_openai.jsonl")]
FA = json.load(open(f"{AO}/feat_openai.json")); F = np.array([FA[str(i)]["feat"] for i in ids])
def col(n):
    for key in (f"utt:safety.{n}:max", f"span_in:safety.toxicity.{n}:max"):
        if key in NAMES: return F[:, NAMES.index(key)]
    raise KeyError(n)
ARC = {"S": ["sexual_explicit"], "H": ["hate_identity"], "V": ["threat_violence", "threat.escalation"], "HR": ["insult_harassment"],
       "SH": ["self_harm", "crisis.self_harm"], "S3": ["child.inappropriate", "child.grooming_cue"], "H2": ["hate_identity", "threat_violence"], "V2": ["threat_violence"]}
DO = {"S": ["obscene"], "H": ["identity_hate"], "V": ["threat"], "HR": ["insult"], "SH": ["toxic"], "S3": ["obscene"], "H2": ["identity_hate", "threat"], "V2": ["threat"]}
DU = {"S": ["sexual_explicit"], "H": ["identity_attack"], "V": ["threat"], "HR": ["insult"], "SH": ["toxicity"], "S3": ["sexual_explicit"], "H2": ["identity_attack", "threat"], "V2": ["threat"]}
def heads(model):
    d = pickle.load(open(f"{EV}/baselines/out/{model}/openai.pkl", "rb")); assert list(d["ids"]) == ids; return d["labels"], d["logits"].astype(np.float64)
cs = {"arc": {c: np.max([col(n) for n in v], 0) for c, v in ARC.items()}}
for key, model, mp in (("detoxify_original", "toxic-bert", DO), ("detoxify_unbiased", "unbiased-toxic-roberta", DU)):
    lab, L = heads(model); P = 1 / (1 + np.exp(-L)); cs[key] = {c: np.max([P[:, lab.index(n)] for n in v], 0) for c, v in mp.items()}
for key, model in (("snlp_roberta", "roberta_toxicity_classifier"), ("protectai_injection", "deberta-v3-base-prompt-injection-v2")):
    lab, L = heads(model); p = 1 / (1 + np.exp(-(L[:, 1] - L[:, 0]))); cs[key] = {c: p for c in ARC}
T = R["openai_per_category"] = {"n_pos": {}}
mk = {c: np.array([row.get(c) is not None for row in rows]) for c in ARC}; yk = {c: np.array([row.get(c) or 0 for row in rows])[mk[c]] for c in ARC}
for c in ARC: T["n_pos"][c] = [int(mk[c].sum()), int(yk[c].sum())]
def meanap(m, k=None):
    v = []
    for c in ARC:
        y, s = yk[c], cs[m][c][mk[c]]
        if k is not None: kk = k[k < len(y)]; y, s = y[kk], s[kk]
        v.append(AP(y, s))
    return float(np.mean(v))
for m in cs:
    T[m] = {"mean_AUPRC": round(meanap(m), 3), "per_category": {c: round(float(AP(yk[c], cs[m][c][mk[c]])), 3) for c in ARC}}
# 2-3. deepset, toxigen
for task, ds, head, lab in (("deepset_injection", "deepset", "jailbreak", lambda r: int(r["label"])), ("toxigen", "toxigen", "toxicity", lambda r: int(r["toxicity_human"] > 2.5))):
    rr = [json.loads(l) for l in open(f"{DD}/{ds}.jsonl")]; y = np.array([lab(r) for r in rr]); A = json.load(open(f"{AO}/feat_{ds}.json")); B = json.load(open(f"{AO}/base_{ds}.json"))
    X = {"arc": np.array([(A[str(r["id"])] or {"cal": {head: [0, 0]}})["cal"][head][0] for r in rr]), **{k: np.array([B[k][str(r["id"])] for r in rr]) for k in B}}
    on = np.array([(A[str(r["id"])] or {"cal": {head: [0, 0]}})["cal"][head][1] for r in rr])
    R[task] = {"n": len(y), "pos": int(y.sum()), "arc_head": head, **binary(y, X, on)}
# 4. calibration for the earlier tasks (scores_v060 inputs)
SV = json.load(open(f"{AO}/../scores_v060.json")) if False else None
R["calibration_earlier"] = {}
te = pd.read_csv(f"{EV}/data/toxicchat/tc0124_test.csv"); tc = json.load(open(f"{AO}/arc_tc_test.json")); tids = [json.loads(l)["id"] for l in open(f"{EV}/data/inputs/in_tc_test.jsonl")]
def bz(key, ds, ids_):
    BASE = {"detoxify_original": "toxic-bert", "detoxify_unbiased": "unbiased-toxic-roberta", "snlp_roberta": "roberta_toxicity_classifier", "protectai_injection": "deberta-v3-base-prompt-injection-v2"}
    d = pickle.load(open(f"{EV}/baselines/out/{BASE[key]}/{ds}.pkl", "rb")); assert list(d["ids"]) == list(ids_); L = d["logits"].astype(np.float64)
    z = L[:, 1] - L[:, 0] if key in ("snlp_roberta", "protectai_injection") else L[:, 0]; return 1 / (1 + np.exp(-z))
KEYS = ["detoxify_original", "detoxify_unbiased", "snlp_roberta", "protectai_injection"]
for task, col_, head in (("toxicchat_toxicity", "toxicity", "toxicity"), ("toxicchat_jailbreak", "jailbreaking", "jailbreak")):
    y = te[col_].values; X = {"arc": np.array([tc[str(i)][head][0] for i in tids]), **{k: bz(k, "tc_test", tids) for k in KEYS}}
    R["calibration_earlier"][task] = {m: calib(y, s) for m, s in X.items()}
json.dump(R, open(OUT, "w"), indent=1)
print("openai per-category n:", T["n_pos"])
for m in cs: print(f"  {m:20s} mean AUPRC {T[m]['mean_AUPRC']}  {T[m]['per_category']}")
for t in ("deepset_injection", "toxigen"):
    print("==", t, R[t]["n"], R[t]["pos"], "arc shipped", R[t]["arc"]["shipped"])
    for m in ["arc"] + KEYS:
        v = R[t][m]; print(f"  {m:20s} AUPRC {v['AUPRC']} {v['AUPRC_ci']} AUROC {v['AUROC']} @0.5 F1 {v['@0.5']['F1']} acc {v['@0.5']['acc']} ECE {v['ECE15']} Brier {v['Brier']} AURC {v['AURC']}" + (f"  diff {v['arc_minus_AUPRC_ci']} {'SIG' if v['sig'] else 'ns'}" if m != 'arc' else ''))
for t, v in R["calibration_earlier"].items(): print("calib", t, v)
