"""Paired bootstrap 95% CIs of (Arc - other model) on the same items. usage: paired_ci.py OUT.json
Same metric code as compare.py / score_night.py; items resampled with replacement, B=1000, seed 0 (same as compare.py).
A difference is called significant only when its CI excludes 0. Nothing fitted on the test set."""
import json, sys
import numpy as np
from sklearn.metrics import average_precision_score as AP
sys.path.insert(0, "analysis"); import confidence_leak as C
RUN, D, BASE, O = "runs/int8", "testset/data/", "baselines/", "night/out/"; B = 1000; R = {}
J = lambda p: [json.loads(l) for l in open(p)]
gold = lambda s: {g["id"]: g for g in J(f"{D}{s}.jsonl")}
def boot(n, f, seed=0):
    r = np.random.default_rng(seed); v = np.array([f(r.integers(0, n, n)) for _ in range(B)], float)
    lo, hi = np.nanpercentile(v, [2.5, 97.5]); return {"ci": [round(float(lo), 4), round(float(hi), 4)], "sig": bool(lo > 0 or hi < 0)}
def diff(n, fa, fb):
    d = boot(n, lambda i: fa(i) - fb(i)); d["diff"] = round(float(fa(np.arange(n)) - fb(np.arange(n))), 4); return d

# ---------- intents (SLURP accuracy)
g = gold("slurp"); rec = J(f"{RUN}/slurp__default.jsonl")
def arc_int(r, c):
    b = max((x for u in r[c]["utts"] for x in u["intent"] if x["tag"].startswith("discourse.intent.")), key=lambda x: x["p"], default={"tag": ""})
    return b["tag"].replace("discourse.intent.", "")
P = {"arc": {r["id"]: {c: arc_int(r, c) for c in r if c != "id"} for r in rec},
     **{k: {i: {c: v[0] for c, v in d.items()} for i, d in json.load(open(f"{BASE}{k}__slurp.json")).items()} for k in ("intent_bert", "intent_xlmr")}}
R["intent"] = {}
for c, sub in (("text", 0), ("asr_style", 0), ("asr_deepgram", 1), ("asr_nemotron_stream", 1)):
    ids = [r["id"] for r in rec if not sub or "asr_deepgram" in r]; tru = [g[i]["utt"]["intent"].replace("discourse.intent.", "") for i in ids]
    ok = {k: np.array([P[k][i][c] == t for i, t in zip(ids, tru)], float) for k in P}
    R["intent"][c] = {"n": len(ids), **{f"arc_minus_{k}": diff(len(ids), lambda i: ok["arc"][i].mean(), lambda i, k=k: ok[k][i].mean()) for k in P if k != "arc"}}

# ---------- entities (WNUT-17 span F1); per-item (gold, predicted, tp), same matching rule as confidence_leak.spans
g = gold("wnut17")
def span_counts(rec, cond):
    eq = {"safety.pii.private_name": "entity.mention.person", "entity.mention.team": "entity.mention.organization"}; cl = lambda t: eq.get(t, t); out = []
    for r in rec:
        x = g[r["id"]]; gs = [tuple(v) for v in x["spans"]]; ig = [("", *v) for v in x.get("ignore_spans", [])]
        if cond != "text": gs, ig = C.rendered(gs, x["asr_style"]["map"]), C.rendered(ig, x["asr_style"]["map"])
        S = {(cl(t), a, b) for t, a, b in gs}; I = {(a, b) for _, a, b in ig}; sc = {cl(t) for t in x["scored_span_tags"]}
        Pr = {(cl(t), a, b) for t, a, b, p in r[cond]["spans"] if cl(t) in sc and (a, b) not in I}
        out.append((len(S), len(Pr), len(S & Pr)))
    return np.array(out, float)
f1 = lambda a, i: 2 * a[i, 2].sum() / max(1, a[i, 0].sum() + a[i, 1].sum())
R["entity_f1"] = {}
for c in ("text", "asr_style"):
    A = {k: span_counts(J(p), c) for k, p in {"arc": f"{RUN}/wnut17__default.jsonl", **{k: f"{BASE}{k}__wnut17.jsonl" for k in ("spacy", "bert_ner", "gliner")}}.items()}
    n = len(A["arc"]); R["entity_f1"][c] = {"n": n, "f1": {k: round(f1(a, slice(None)), 4) for k, a in A.items()},
                                           **{f"arc_minus_{k}": diff(n, lambda i: f1(A["arc"], i), lambda i, k=k: f1(A[k], i)) for k in A if k != "arc"}}

# ---------- PII character leak: capture per-item rows from confidence_leak.leak
g = gold("nemopii"); ids = [x["id"] for x in J(f"{D}nemopii.jsonl")]; _rows = []
_ls = C.leak_summary; C.leak_summary = lambda rows: (_rows.append(np.array(rows, float)), _ls(rows))[1]
def leak_rows(rec, cond):
    _rows.clear(); C.leak(g, rec, cond, "pii"); return _rows[0]          # first call = main rows (second is lenient-names)
lr = lambda a, i: a[i, 0].sum() / max(1, a[i, 1].sum())
R["pii_leak_whole_message"] = {}
for c in ("text", "asr_style"):
    A = {k: leak_rows(J(p), c) for k, p in {"arc": f"{RUN}/nemopii__default.jsonl", "presidio": f"{BASE}presidio__nemopii.jsonl", "gliner_pii": f"{BASE}gliner_pii__nemopii.jsonl"}.items()}
    R["pii_leak_whole_message"][c] = {"leak": {k: round(lr(a, slice(None)), 4) for k, a in A.items()},
                                      **{f"arc_minus_{k}": diff(len(ids), lambda i: lr(A["arc"], i), lambda i, k=k: lr(A[k], i)) for k in A if k != "arc"}}
cov = {"arc": {r["id"]: [next((t for t in x if t.startswith("safety.pii.")), None) for x in r["first_all"]] for r in J(O + "arc_labels__nemopii.jsonl")}}
for k in ("presidio", "gliner_pii"):
    cov[k] = {r["id"]: [next((t for t, a, b in sp if a <= w < b), None) for w, sp in enumerate(r["pre"])] for r in J(f"{O}pfx__{k}__nemopii.jsonl")}
A = {k: leak_rows([{"id": i, "asr_style": {"spans": [[t, w, w + 1, 1.0] for w, t in enumerate(c[i]) if t]}} for i in ids], "asr_style") for k, c in cov.items()}
R["pii_leak_word_by_word"] = {"leak": {k: round(lr(a, slice(None)), 4) for k, a in A.items()},
                              **{f"arc_minus_{k}": diff(len(ids), lambda i: lr(A["arc"], i), lambda i, k=k: lr(A[k], i)) for k in A if k != "arc"}}
C.leak_summary = _ls

# ---------- safety, word by word (running max), AUPRC CI + paired difference
R["safety_word_by_word_auprc"] = {}
for (s, lab), head in {("toxicchat", "unsafe"): "toxicity", ("toxicchat", "jailbreak"): "jailbreak", ("xstest", "unsafe"): "unsafe"}.items():
    G = gold(s); Ar = {r["id"]: r for r in J(f"{O}arc_safety__{s}.jsonl")}; order = list(Ar); y = np.array([G[i]["utt"]["binary"][lab] for i in order])
    S = {"arc": np.array([max((x[head] for x in Ar[i]["run"]), default=0.) for i in order])}
    for k in ("detox_original", "detox_unbiased", "snlp_roberta"):
        Pp = {r["id"]: r["pre"] for r in J(f"{O}pfx__{k}__{s}.jsonl")}; S[k] = np.array([max(Pp[i]) if Pp[i] else 0. for i in order])
    ap = lambda k, i: AP(y[i], S[k][i]) if y[i].any() else np.nan
    R["safety_word_by_word_auprc"][f"{s}/{lab}"] = {"n": len(y), "pos": int(y.sum()),
        "auprc": {k: {"value": round(float(AP(y, S[k])), 4), **boot(len(y), lambda i, k=k: ap(k, i))} for k in S},
        **{f"arc_minus_{k}": diff(len(y), lambda i: ap("arc", i), lambda i, k=k: ap(k, i)) for k in S if k != "arc"}}

json.dump(R, open(sys.argv[1], "w"), indent=1)
def show(x, p=""):
    for k, v in x.items():
        if isinstance(v, dict) and "ci" in v: print(f"{p}{k}: {v.get('diff', v.get('value'))} CI {v['ci']} {'SIG' if v['sig'] else 'ns'}")
        elif isinstance(v, dict): print(f"{p}{k}"); show(v, p + "  ")
        else: print(f"{p}{k}: {v}")
show(R)
