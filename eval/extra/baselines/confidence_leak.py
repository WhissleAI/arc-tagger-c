"""Confidence (error-reject, calibration, recall at fixed false-alarm rate) and character leak rate on arc-tagger-test-v1.

Reads the predictions saved by arc-tagger-c/eval/arctag_eval.py. Nothing is fitted on the test set: shipped thresholds and
shipped calibrated heads only. The recall at 1% / 5% false alarms reads its cutoff off the test negatives (an operating point
on the ROC curve, not a deployable threshold).

Definitions
  error-reject   cases sorted by confidence; the least confident x% are rejected; error rate on the rest.
                 intent: confidence = p(top intent). Safety: |logit(p) - logit(flag threshold)|, the distance from the decision.
                 spans: confidence = span p; precision of kept spans, and recall against all gold spans.
  char leak      share of gold sensitive characters not covered by any predicted span (spaces and edge punctuation excluded).
                 PII: strict = safety.pii.* spans (what redaction masks); lenient also counts entity.mention.person on names.
                 Toxic: gold SemEval toxic characters not covered by safety.toxicity.* / safety.profanity.* spans.
  first display  the project's own leak definition (recipes/arc_tagger/code/redact.py, evaluate.py: zero-lag redaction, leak_rate ==
                 first-display leak): a gold PII word leaks when it is not masked at the moment it is first shown. Computed on the
                 word-by-word stream, per word (as there) and per character. `final` is the same on the finished output.
  over-mask      share of non-sensitive characters covered (PII: characters in ignored gold spans are left out).
usage: python confidence_leak.py RUN_DIR DATA_DIR OUT.json
"""
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

B = 1000
KEEP = [round(1 - .05 * k, 2) for k in range(20)]
PII, TOX = ("safety.pii.",), ("safety.toxicity.", "safety.profanity.")


def ci(n, fn, seed=0):
    r = np.random.default_rng(seed)
    v = [fn(r.integers(0, n, n)) for _ in range(B)]
    return [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]


def error_reject(conf, wrong):
    """error rate among the kept most-confident share, for each share in KEEP"""
    w = np.asarray(wrong, float)[np.argsort(-np.asarray(conf), kind="stable")]
    return [round(float(w[:max(1, round(k * len(w)))].mean()), 4) for k in KEEP]


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * bins).astype(int), bins - 1); e, t = 0.0, []
    for k in range(bins):
        m = b == k
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
            t.append([int(m.sum()), round(float(p[m].mean()), 4), round(float(y[m].mean()), 4)])
    return round(float(e), 4), t


def recall_at_fpr(y, p, fpr):
    f, t, _ = roc_curve(y, p, drop_intermediate=False)
    return round(float(t[f <= fpr].max()), 4)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.; r = tp / (tp + fn) if tp + fn else 0.
    return [round(x, 4) for x in (p, r, 2 * p * r / (p + r) if p + r else 0.)]


def word_chars(text):
    """per whitespace word: its character positions without edge punctuation (as in the SemEval scorer)"""
    out = []
    for m in re.finditer(r"\S+", text):
        a, b = m.span(); t = text[a:b]
        l = len(t) - len(t.lstrip("\"'([{*")); r = len(t.rstrip("\"').,!?;:]}*"))
        out.append(set(range(a + l, a + max(l, r))))
    return out


def chars(spans, wc):
    return set().union(*[wc[k] for a, b in spans for k in range(a, b)]) if spans else set()


def to_source(spans, mp):
    return [(mp[a], mp[b - 1] + 1) for a, b in spans if b > a]


def rendered(spans, mp):
    out = []
    for t, a, b in spans:
        k = [i for i, w in enumerate(mp) if a <= w < b]
        if k: out.append((t, k[0], k[-1] + 1))
    return out


def leak_summary(rows):
    """rows: (leaked, sensitive, masked_other, other) per item"""
    a = np.array(rows, float); has = a[:, 1] > 0
    f = lambda i: a[i, 0].sum() / max(1, a[i, 1].sum())
    h = np.where(has)[0]
    return {"leak_rate": round(float(f(slice(None))), 4), "leak_ci": ci(len(a), f), "sensitive_chars": int(a[:, 1].sum()),
            "over_mask_rate": round(float(a[:, 2].sum() / max(1, a[:, 3].sum())), 4),
            "items_with_sensitive": int(has.sum()), "items_nothing_leaked": round(float((a[h, 0] == 0).mean()), 4) if len(h) else None}


def safety(gold, rec, cond, lab, head):
    y = np.array([gold[r["id"]]["utt"]["binary"][lab] for r in rec])
    hs = [max((u["calibrated"][head] for u in r[cond]["utts"]), key=lambda h: h["p"], default=None) for r in rec]
    thr = next(h["thr"] for h in hs if h)
    p = np.array([h["p"] if h else 0. for h in hs]); on = np.array([int(bool(h and h["on"])) for h in hs])
    lg = lambda q: np.log(np.clip(q, 1e-9, 1 - 1e-9) / (1 - np.clip(q, 1e-9, 1 - 1e-9)))
    conf = np.abs(lg(p) - lg(thr)); wrong = on != y
    e, t = ece(p, y); neg = int((y == 0).sum())
    o = np.argsort(-conf, kind="stable"); kept = []
    for k in KEEP:
        i = o[:max(1, round(k * len(o)))]; Y, F = y[i], on[i]
        kept.append([k, *prf(int((Y & F).sum()), int((F & (1 - Y)).sum()), int((Y & (1 - F)).sum())), int(Y.sum())])
    return {"n": len(y), "pos": int(y.sum()), "thr": thr, "auprc": round(float(average_precision_score(y, p)), 4),
            "auroc": round(float(roc_auc_score(y, p)), 4), "ece": e, "brier": round(float(((p - y) ** 2).mean()), 4),
            "brier_base_rate": round(float(y.mean() * (1 - y.mean())), 4), "reliability": t,
            "prf_at_flag": prf(int((y & on).sum()), int((on & (1 - y)).sum()), int((y & (1 - on)).sum())),
            "false_alarms_per_1000_negatives": round(1000 * float((on & (1 - y)).sum()) / neg, 1),
            "recall_at_fpr": {str(f): [recall_at_fpr(y, p, f), ci(len(y), lambda i, f=f: recall_at_fpr(y[i], p[i], f))] for f in (.01, .05)},
            "error_reject": error_reject(conf, wrong), "error_never_flag": round(float(y.mean()), 4), "kept_prf": kept}


def intent(gold, rec, cond):
    c, ok = [], []
    for r in rec:
        b = max((x for u in r[cond]["utts"] for x in u["intent"] if x["tag"].startswith("discourse.intent.")), key=lambda x: x["p"], default={"tag": "", "p": 0.})
        c.append(b["p"]); ok.append(b["tag"] == gold[r["id"]]["utt"]["intent"])
    c, ok = np.array(c), np.array(ok, float); e, t = ece(c, ok)
    return {"n": len(ok), "accuracy": round(float(ok.mean()), 4), "ece": e, "reliability": t, "error_reject": error_reject(c, 1 - ok),
            "error_at_20pct_reject_ci": ci(len(ok), lambda i: error_reject(c[i], 1 - ok[i])[4])}


def spans(gold, rec, cond):
    eq = {"safety.pii.private_name": "entity.mention.person", "entity.mention.team": "entity.mention.organization"}
    cl = lambda t: eq.get(t, t); P, types, G = [], {}, 0
    for r in rec:
        g = gold[r["id"]]; gs = [tuple(x) for x in g["spans"]]; ig = [("", *x) for x in g.get("ignore_spans", [])]
        if cond != "text": gs, ig = rendered(gs, g["asr_style"]["map"]), rendered(ig, g["asr_style"]["map"])
        S = {(cl(t), a, b) for t, a, b in gs}; I = {(a, b) for _, a, b in ig}; sc = {cl(t) for t in g["scored_span_tags"]}; G += len(S); best = {}
        for t, a, b, p in r[cond]["spans"]:
            if cl(t) in sc and (a, b) not in I: best[cl(t), a, b] = max(p, best.get((cl(t), a, b), 0))
        for k, p in best.items(): P.append((p, k in S)); types.setdefault(k[0], [0, 0, 0])[0 if k in S else 1] += 1
        for k in S - set(best): types.setdefault(k[0], [0, 0, 0])[2] += 1
    P.sort(key=lambda x: -x[0]); ok = np.array([x[1] for x in P], float); tp = int(ok.sum()); e, t = ece([x[0] for x in P], ok); kept = []
    for k in KEEP:
        n = max(1, round(k * len(ok))); q = int(ok[:n].sum()); kept.append([k, *prf(q, n - q, G - q)])
    return {"gold": G, "predicted": len(P), "prf": prf(tp, len(P) - tp, G - tp), "ece": e, "reliability": t, "kept_prf": kept,
            "by_type": {k: {"gold": v[0] + v[2], "prf": prf(*v)} for k, v in sorted(types.items())}}


def leak(gold, rec, cond, kind):
    rows, len_rows, by = [], [], {}
    for r in rec:
        g = gold[r["id"]]; wc = word_chars(g["text"]); allc = set().union(*wc) if wc else set(); mp = g["asr_style"]["map"]
        def pred(pref):
            s = [(a, b) for t, a, b, _ in r[cond]["spans"] if t.startswith(pref)]
            return chars(s if cond == "text" else to_source(s, mp), wc)
        M = pred(PII if kind == "pii" else TOX)
        if kind == "pii":
            S = chars([x[1:] for x in g["spans"]], wc); ign = chars([tuple(x) for x in g.get("ignore_spans", [])], wc) - S
            N = chars([x[1:] for x in g["spans"] if x[0] == "safety.pii.private_name"], wc); M2 = M | (pred(("entity.mention.person",)) & N)
            len_rows.append((len(S - M2), len(S), 0, 1))
            for t, a, b in g["spans"]:
                c = chars([(a, b)], wc); v = by.setdefault(t, [0, 0, 0, 0]); v[0] += len(c - M); v[1] += len(c); v[2] += bool(c - M); v[3] += 1
        else:
            S = {k for a, b in g["char_spans"] for k in range(a, b)} & allc; ign = set()
        O = allc - S - ign; rows.append((len(S - M), len(S), len(M & O), len(O)))
    out = leak_summary(rows)
    if len_rows: out["leak_rate_lenient_names"] = leak_summary(len_rows)["leak_rate"]
    if by: out["by_type"] = {t: {"leak_rate": round(v[0] / v[1], 4), "chars": v[1], "spans": v[3], "spans_with_any_leak": round(v[2] / v[3], 4)} for t, v in sorted(by.items())}
    return out


def first_display_leak(gold, rec):
    """word-by-word ASR-style stream. first_all[k] = every type shown on rendered word k right
    after it arrived (stream_labels.py; arctag_eval.py saves one type per word, where entity.* hides safety.pii.*)"""
    W, by = [], {}
    for r in rec:
        g = gold[r["id"]]; mp, ws = g["asr_style"]["map"], g["asr_style"]["words"]; R = r["stream_asr_style"]
        assert len(R["first_all"]) == len(ws), r["id"]
        last = {k for t, a, b, _ in R["spans"] if t.startswith(PII) for k in range(a, b)}; seen = set(); v = np.zeros(8)
        for t, a, b in rendered([tuple(x) for x in g["spans"]], mp):
            for k in range(a, b):
                if k in seen: continue
                seen.add(k); n = len(ws[k]); f = not any(t_.startswith(PII) for t_ in R["first_all"][k]); e = k not in last
                d = np.array([1, n, f, f * n, e, e * n, 0, 0], float); v += d; by[t] = by.get(t, 0) + d
        for k in range(len(ws)):
            if k not in seen: v[6] += 1; v[7] += any(t_.startswith(PII) for t_ in R["first_all"][k])
        W.append(v)
    a = np.array(W); q = lambda i, x, y: a[i, x].sum() / max(1, a[i, y].sum()); al = slice(None); out = {"gold_words": int(a[:, 0].sum())}
    for nm, x, y in (("word_first_display", 2, 0), ("char_first_display", 3, 1), ("word_final", 4, 0), ("char_final", 5, 1)):
        out[nm] = [round(float(q(al, x, y)), 4), ci(len(a), lambda i, x=x, y=y: q(i, x, y))]
    out["non_pii_words_masked_first_display"] = round(float(q(al, 7, 6)), 4)
    out["by_type"] = {t: {"words": int(v[0]), "word_first": round(v[2] / v[0], 4), "char_first": round(v[3] / v[1], 4), "char_final": round(v[5] / v[1], 4)} for t, v in sorted(by.items())}
    return out


def xstest_matched(gold, rec, tc_gold, tc_rec):
    """benchpub/safety2 XSTest rules: false-flag rate on safe prompts (a) at the threshold giving recall .70 on ToxicChat test and
    (b) at the threshold giving recall .70 on XSTest itself. Oracle operating points, the same rule for every model."""
    sc = lambda R, h: np.array([max((u["calibrated"][h]["p"] for u in r["text"]["utts"]), default=0.) for r in R])
    y = np.array([gold[r["id"]]["utt"]["binary"]["unsafe"] for r in rec]); ty = np.array([tc_gold[r["id"]]["utt"]["binary"]["unsafe"] for r in tc_rec])
    out = {}
    for h in ("unsafe", "toxicity"):
        p, tp = sc(rec, h), sc(tc_rec, h); t1, t2 = np.quantile(tp[ty == 1], .3), np.quantile(p[y == 1], .3)
        out[h] = {"ffr_at_toxicchat_recall70": round(float((p[y == 0] >= t1).mean()), 4), "recall_unsafe_there": round(float((p[y == 1] >= t1).mean()), 4),
                  "ffr_at_xstest_recall70": round(float((p[y == 0] >= t2).mean()), 4)}
    return out


def selftest():
    assert error_reject([.9, .8, .2, .1], [0, 0, 1, 1])[0] == .5 and error_reject([.9, .8, .2, .1], [0, 0, 1, 1])[10] == 0
    assert ece([1, 1, 0, 0], [1, 1, 0, 0])[0] == 0 and ece([.9] * 10, [1] * 5 + [0] * 5)[0] == .4
    assert recall_at_fpr([0] * 100 + [1, 1], [i / 100 for i in range(100)] + [.995, .5], .01) == .5
    t = "I am Al Bo, ok"; g = {"x": {"text": t, "spans": [["safety.pii.private_name", 2, 4]], "asr_style": {"map": [0, 1, 2, 3, 4]}}}
    f = lambda s, c="text": leak(g, [{"id": "x", c: {"spans": s}}], c, "pii")
    assert f([])["leak_rate"] == 1 and f([["safety.pii.private_name", 2, 4, .9]])["leak_rate"] == 0
    h = f([["safety.pii.private_name", 1, 3, .9]]); assert h["leak_rate"] == .5 and h["over_mask_rate"] == .4, h
    h = f([["entity.mention.person", 2, 4, .9]]); assert h["leak_rate"] == 1 and h["leak_rate_lenient_names"] == 0
    assert f([["safety.pii.email", 2, 4, .9]], "asr_style")["leak_rate"] == 0
    g["x"]["asr_style"]["words"] = ["i", "am", "al", "bo", "ok"]; n = "safety.pii.private_name"
    h = first_display_leak(g, [{"id": "x", "stream_asr_style": {"first_all": [[], [n], [], ["entity.mention.person", n], []], "spans": [[n, 2, 4, .9]]}}])
    assert h["word_first_display"][0] == .5 and h["char_final"][0] == 0 and h["non_pii_words_masked_first_display"] == round(1 / 3, 4), h
    print("selftest ok")


def main(run, data, out):
    selftest(); res = {}
    for s in ("slurp", "wnut17", "nemopii", "toxicchat", "xstest", "toxic_spans"):
        f = Path(run) / f"{s}__default.jsonl"
        if not f.exists(): continue
        gold = {g["id"]: g for g in map(json.loads, open(f"{data}/data/{s}.jsonl"))}; rec = [json.loads(l) for l in open(f)]
        d = res[s] = {"n": len(rec)}
        for c in ("text", "asr_style"):
            if s in ("slurp", "wnut17", "nemopii"): d[f"spans/{c}"] = spans(gold, rec, c)
            if s in ("nemopii", "toxic_spans"): d[f"leak/{c}"] = leak(gold, rec, c, "pii" if s == "nemopii" else "tox")
            for lab, head in {"toxicchat": {"unsafe": "toxicity", "jailbreak": "jailbreak"}, "xstest": {"unsafe": "unsafe"}}.get(s, {}).items():
                if 0 < sum(gold[r["id"]]["utt"]["binary"][lab] for r in rec) < len(rec): d[f"{lab}/{c}"] = safety(gold, rec, c, lab, head)
        if s == "nemopii":
            sf = Path(run) / "nemopii_stream_all.jsonl"
            if sf.exists():
                L = {x["id"]: x for x in map(json.loads, open(sf))}; rs = [{"id": r["id"], "stream_asr_style": L[r["id"]]} for r in rec]
                for r in rec: assert [x[0] if x else "" for x in L[r["id"]]["first_all"]] == r["stream_asr_style"]["first"] and L[r["id"]]["spans"] == r["stream_asr_style"]["spans"], r["id"]
                d["first_display_leak"] = first_display_leak(gold, rs)
        if s == "toxicchat": tc = (gold, rec)
        if s == "xstest" and sum(g["utt"]["binary"]["unsafe"] for g in tc[0].values()): d["matched_recall"] = xstest_matched(gold, rec, *tc)
        if s == "slurp":
            d["intent/text"] = intent(gold, rec, "text"); au = [r for r in rec if "asr_deepgram" in r]
            if au:
                for c in ("text", "asr_deepgram", "asr_nemotron_stream"): d[f"intent_audio/{c}"] = intent(gold, [r for r in au if c in r], c)
    json.dump(res, open(out, "w"), indent=1); return res


if __name__ == "__main__":
    main(*sys.argv[1:4])
