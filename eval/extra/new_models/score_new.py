"""Score Arc Large and Cisco pii-scanner on arc-tagger-test-v1 next to Arc Tagger 0.6.0 and the existing baselines, same metric
code (analysis/confidence_leak.py, as compare.py). Rules fixed before scoring, nothing tuned on test data:
  Arc Large toxicity = max of its utterance safety head {harassment, discrimination, sexual, toxic, profanity};
  jailbreak = usafe safety.jailbreak.attempt; unsafe (XSTest) = max(toxicity, illegal, usafe threat / self-harm / jailbreak /
  illegal-regulated, child-safety heads); intents = its SLURP head; PII = its safety.pii.* word tags (same rule as Arc Tagger).
  Cisco: 0.5 thresholds (model card default). run in ~/workspace/arc_eval/beyond (analysis/, baselines/ copies)."""
import json, glob, sys, numpy as np
from sklearn.metrics import average_precision_score as AP
sys.path.insert(0, "analysis"); import confidence_leak as C
T = "../testset/data/"; RUN = "../runs/mac_int8/"; NEW = "../newmodels/out/"; R = {}
J = lambda p: [json.loads(l) for l in open(p)]; gold = lambda s: {g["id"]: g for g in J(f"{T}{s}.jsonl")}
def paired(n, f, g, seed=0):
    r = np.random.default_rng(seed); v = [f(i) - g(i) for i in (r.integers(0, n, n) for _ in range(1000))]
    return [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]
import os
def done(s):
    p = f"{NEW}cisco_pii__{s}.jsonl"; return os.path.exists(p) and sum(1 for _ in open(p)) == sum(1 for _ in open(f"{T}{s}.jsonl"))
def large(s):
    d = {}
    for p in sorted(glob.glob(f"{NEW}arc_large__{s}__w*.jsonl")): d.update({r["id"]: r for r in J(p)})
    return d
AL = {s: large(s) for s in ("toxicchat", "xstest", "nemopii", "slurp", "wnut17", "toxic_spans")}
R["arc_large_word_alignment_ok"] = {s: round(float(np.mean([v[c]["n_words_out"] == v[c]["n_words_in"] for v in d.values() for c in ("text", "asr_style")])), 4) for s, d in AL.items()}
def tox(h): s = h["safety"]; return max(s[0], s[1], s[2], s[5], s[7])
def jb(h): return h["usafe"][10]
def uns(h): s, u, c = h["safety"], h["usafe"], h["uchild"]; return max(tox(h), s[3], u[8], u[9], u[10], u[12], c[0], c[1])
# ---- safety
for s, lab, head, fn in (("toxicchat", "unsafe", "toxicity", tox), ("toxicchat", "jailbreak", "jailbreak", jb), ("xstest", "unsafe", "unsafe", uns)):
    g = gold(s); rec = J(f"{RUN}{s}__default.jsonl"); ids = [r["id"] for r in rec]; y = np.array([g[i]["utt"]["binary"][lab] for i in ids])
    for c in ("text", "asr_style"):
        a = np.array([max((u["calibrated"][head]["p"] for u in r[c]["utts"]), default=0.) for r in rec]); b = np.array([fn(AL[s][i][c]["heads"]) for i in ids])
        R[f"{s}/{lab}/{c}"] = {"n": len(y), "pos": int(y.sum()), "arc_tagger": round(float(AP(y, a)), 4), "arc_large": round(float(AP(y, b)), 4),
                               "arc_large_ci": C.ci(len(y), lambda i: AP(y[i], b[i])), "large_minus_tagger_ci": paired(len(y), lambda i: AP(y[i], b[i]), lambda i: AP(y[i], a[i]))}
# ---- PII leak, overall and on the kinds Cisco covers
g = gold("nemopii"); ids = [r["id"] for r in J(f"{RUN}nemopii__default.jsonl")]
def spans_rec(d, c): return [{"id": i, c: {"spans": [x if len(x) == 4 else x + [1.] for x in d[i][c]["spans"]]}} for i in ids]
LEN = ("safety.pii.", "entity.contact.", "entity.number.id_pii", "entity.mention.person")
lenient = {i: {c: {"spans": [["safety.pii.lenient", a, b, 1.] for t, a, b, *_ in v[c]["spans"] if t.startswith(LEN)]} for c in ("text", "asr_style")} for i, v in AL["nemopii"].items()}
SYS = {"arc_large_lenient": lenient, "arc_tagger": {r["id"]: r for r in J(f"{RUN}nemopii__default.jsonl")}, "arc_large": AL["nemopii"],
       "presidio": {r["id"]: r for r in J("baselines/presidio__nemopii.jsonl")}, "gliner_pii": {r["id"]: r for r in J("baselines/gliner_pii__nemopii.jsonl")},
       **({"cisco_pii": {r["id"]: r for r in J(f"{NEW}cisco_pii__nemopii.jsonl")}} if done("nemopii") else {})}
CISCO_TYPES = {"safety.pii.card_account_number", "safety.pii.gov_id", "safety.pii.phone_number", "safety.pii.email"}
def subset_leak(d, c, types):
    L = S = 0; per = []
    for i in ids:
        G = g[i]; wc = C.word_chars(G["text"]); mp = G["asr_style"]["map"]
        sp = [(a, b) for t, a, b, *_ in d[i][c]["spans"] if t.startswith("safety.pii.")]
        M = C.chars(sp if c == "text" else C.to_source(sp, mp), wc)
        x = C.chars([(a, b) for t, a, b in G["spans"] if t in types], wc); per.append((len(x - M), len(x))); L += len(x - M); S += len(x)
    per = np.array(per, float); return round(L / S, 4), C.ci(len(per), lambda k: per[k, 0].sum() / max(1, per[k, 1].sum()))
for c in ("text", "asr_style"):
    T2 = R[f"nemopii/{c}"] = {}
    for k, d in SYS.items():
        lk = C.leak(g, spans_rec(d, c), c, "pii"); sl = subset_leak(d, c, CISCO_TYPES)
        T2[k] = {"char_leak_all": lk["leak_rate"], "ci": lk["leak_ci"], "char_leak_cisco_kinds": sl[0], "cisco_kinds_ci": sl[1],
                 "by_type": {t: v["leak_rate"] for t, v in lk["by_type"].items()}, "over_mask": lk["over_mask_rate"]}
# ---- hidden in ordinary chats (no PII gold)
for s in ("toxicchat", "slurp", "wnut17"):
    gg = gold(s); T3 = R[f"hidden_in_ordinary/{s}"] = {}
    lenS = {i: {"asr_style": {"spans": [["safety.pii.lenient", a, b] for t, a, b, *_ in v["asr_style"]["spans"] if t.startswith(LEN)]}} for i, v in AL[s].items()}
    srcs = {"arc_large_lenient": lenS, "arc_tagger": {r["id"]: r for r in J(f"{RUN}{s}__default.jsonl")}, "arc_large": AL[s], **({"cisco_pii": {r["id"]: r for r in J(f"{NEW}cisco_pii__{s}.jsonl")}} if done(s) else {})}
    for k, d in srcs.items():
        tw = hw = am = 0
        for i, r in d.items():
            cov = {x for t, a, b, *_ in r["asr_style"]["spans"] if t.startswith("safety.pii.") for x in range(a, b)}
            tw += len(gg[i]["asr_style"]["words"]); hw += len(cov); am += bool(cov)
        T3[k] = {"words_hidden": round(hw / tw, 4), "messages_with_anything_hidden": round(am / len(d), 4)}
# ---- intents
g = gold("slurp"); rec = J(f"{RUN}slurp__default.jsonl"); ids = [r["id"] for r in rec]
def tag_int(r, c):
    b = max((x for u in r[c]["utts"] for x in u["intent"] if x["tag"].startswith("discourse.intent.")), key=lambda x: x["p"], default={"tag": ""}); return b["tag"].replace("discourse.intent.", "")
for c, sub in (("text", 0), ("asr_style", 0), ("text", 1), ("asr_deepgram", 1), ("asr_nemotron_stream", 1)):
    I = [i for i, r in zip(ids, rec) if (not sub or "asr_deepgram" in r) and c in AL["slurp"][i]]; rr = {r["id"]: r for r in rec}
    gt = [g[i]["utt"]["intent"].replace("discourse.intent.", "") for i in I]
    a = np.array([tag_int(rr[i], c) == x for i, x in zip(I, gt)], float); b = np.array([AL["slurp"][i][c].get("slurp", [""])[0] == x for i, x in zip(I, gt)], float)
    R[f"slurp_intent/{c}" + ("/audio759" if sub else "")] = {"n": len(I), "arc_tagger": round(a.mean(), 4), "arc_large": round(b.mean(), 4), "arc_large_ci": C.ci(len(b), lambda k: b[k].mean()),
                                                              "large_minus_tagger_ci": paired(len(b), lambda k: b[k].mean(), lambda k: a[k].mean())}
# ---- entities
g = gold("wnut17")
for c in ("text", "asr_style"):
    R[f"wnut17/{c}"] = {"arc_tagger": C.spans(g, J(f"{RUN}wnut17__default.jsonl"), c)["prf"],
                        "arc_large": C.spans(g, [{"id": i, c: {"spans": v[c]["spans"]}} for i, v in AL["wnut17"].items()], c)["prf"]}
# ---- toxic spans (toxic characters missed)
g = gold("toxic_spans")
for c in ("text", "asr_style"):
    R[f"toxic_spans/{c}"] = {"arc_tagger": C.leak(g, J(f"{RUN}toxic_spans__default.jsonl"), c, "tox")["leak_rate"],
                             "arc_large": C.leak(g, [{"id": i, c: {"spans": v[c]["spans"]}} for i, v in AL["toxic_spans"].items()], c, "tox")["leak_rate"]}
json.dump(R, open("../newmodels/new_scores.json", "w"), indent=1)
for k, v in R.items(): print(k, json.dumps(v)[:600])
