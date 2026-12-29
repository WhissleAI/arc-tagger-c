"""Item 1: name-leak fix by policy (mask safety.pii.* AND entity.mention.person) vs shipped (safety.pii.* only).
Item 4: time to hide / time to flag in a live stream (150 words per minute = 0.4 s per word, stated assumption).
Counts only; no item text. usage: PY beyond.py  (run in ~/workspace/arc_eval/beyond)"""
import json, sys, numpy as np
from collections import Counter
sys.path.insert(0, "analysis"); import confidence_leak as C
T = "../testset/data/"; RUN = "../runs/fix_int8/"; SEC = 0.4; R = {"assumption": "150 words per minute = 0.4 s per word"}
J = lambda p: [json.loads(l) for l in open(p)]
gold = lambda s: {g["id"]: g for g in J(f"{T}{s}.jsonl")}
G = gold("nemopii"); ids = list(G)
def policy(rec, cond, person):
    sp = [s for s in rec[cond]["spans"] if s[0].startswith("safety.pii.")]
    if person: sp += [["safety.pii.private_name", *s[1:]] for s in rec[cond]["spans"] if s[0] == "entity.mention.person"]
    return sp
# ---- item 1, whole message
A = {r["id"]: r for r in J(f"{RUN}nemopii__default.jsonl")}
R["policy_whole"] = {}
for cond in ("asr_style", "text"):
    for name, person in (("shipped", False), ("mask_person_too", True)):
        rec = [{"id": i, cond: {"spans": policy(A[i], cond, person)}} for i in ids]; lk = C.leak(G, rec, cond, "pii")
        R["policy_whole"][f"{cond}/{name}"] = {"char_leak": lk["leak_rate"], "char_leak_ci": lk["leak_ci"], "name_leak": lk["by_type"]["safety.pii.private_name"]["leak_rate"],
                                               "over_mask_nonpii_chars": lk["over_mask_rate"], "messages_nothing_leaked": lk["items_nothing_leaked"]}
    for k in ("presidio", "gliner_pii"):
        lk = C.leak(G, J(f"baselines/{k}__nemopii.jsonl"), cond, "pii")
        R["policy_whole"][f"{cond}/{k}"] = {"char_leak": lk["leak_rate"], "name_leak": lk["by_type"]["safety.pii.private_name"]["leak_rate"], "over_mask_nonpii_chars": lk["over_mask_rate"]}
# ---- item 1, words hidden in ordinary messages (no PII gold in these sets)
R["hidden_in_ordinary_messages"] = {}
for s in ("toxicchat", "slurp", "wnut17"):
    recs = J(f"{RUN}{s}__default.jsonl")
    for name, person in (("shipped", False), ("mask_person_too", True)):
        tot_w = 0; hid_w = 0; any_m = 0
        gg = gold(s)
        for r in recs:
            nwords = len(gg[r["id"]]["asr_style"]["words"]); cov = {k for _, a, b, *x in policy(r, "asr_style", person) for k in range(a, b)}
            tot_w += nwords; hid_w += len(cov); any_m += bool(cov)
        R["hidden_in_ordinary_messages"][f"{s}/{name}"] = {"words_hidden": round(hid_w / tot_w, 4), "messages_with_anything_hidden": round(any_m / len(recs), 4), "n": len(recs)}
# ---- item 1 + 4, word by word
M = {r["id"]: r for r in J("mask_times_nemopii.jsonl")}
def pii_words(i):
    g = G[i]; return [(t, k) for t, a, b in C.rendered([tuple(x) for x in g["spans"]], g["asr_style"]["map"]) for k in range(a, b)]
def lags(at_fn):
    out = []
    for i in ids:
        at = at_fn(i)
        for t, w in pii_words(i):
            out.append((t, None if at[w] is None else at[w] - w))
    return out
LG = {"arc_shipped": lags(lambda i: M[i]["pii_at"]),
      "arc_mask_person_too": lags(lambda i: [min([x for x in (p, q) if x is not None], default=None) for p, q in zip(M[i]["pii_at"], M[i]["person_at"])])}
for k in ("presidio", "gliner_pii"):
    P = {r["id"]: r["pre"] for r in J(f"night/out/pfx__{k}__nemopii.jsonl")}
    def at(i, P=P):
        n = len(P[i]); res = [None] * n
        for j, sp in enumerate(P[i]):
            for t, a, b in sp:
                for w in range(a, min(b, j + 1)):
                    if res[w] is None: res[w] = j
        return res
    LG[k] = lags(at)
def summ(L):
    v = [x for _, x in L]; n = len(v); late = [x for x in v if x is not None and x > 0]
    return {"pii_words": n, "hidden_when_said": round(sum(x == 0 for x in v if x is not None) / n, 4), "hidden_within_1_word": round(sum(x is not None and x <= 1 for x in v) / n, 4),
            "hidden_within_3_words": round(sum(x is not None and x <= 3 for x in v) / n, 4), "hidden_by_end": round(sum(x is not None for x in v) / n, 4),
            "never_hidden": round(sum(x is None for x in v) / n, 4), "median_delay_when_late_s": round(float(np.median(late)) * SEC, 2) if late else None}
R["time_to_hide_pii"] = {k: {"all": summ(L), "names": summ([x for x in L if x[0] == "safety.pii.private_name"]), "other_pii": summ([x for x in L if x[0] != "safety.pii.private_name"])} for k, L in LG.items()}
# first-display char leak under the person policy (same rule as score_night)
recA = [{"id": i, "asr_style": {"spans": [["safety.pii.x", w, w + 1, 1.] for w, x in enumerate(min([y for y in (p, q) if y is not None], default=None) for p, q in zip(M[i]["pii_at"], M[i]["person_at"])) if x == w]}} for i in ids]
recS = [{"id": i, "asr_style": {"spans": [["safety.pii.x", w, w + 1, 1.] for w, x in enumerate(M[i]["pii_at"]) if x == w]}} for i in ids]
R["first_display_char_leak"] = {"arc_shipped": C.leak(G, recS, "asr_style", "pii")["leak_rate"], "arc_mask_person_too": C.leak(G, recA, "asr_style", "pii")["leak_rate"]}
# ---- item 4, time to flag (ToxicChat toxicity / jailbreak, XSTest unsafe)
THR = {"toxicity": 0.1496, "jailbreak": 0.1657, "unsafe": 0.3119}
R["time_to_flag"] = {}
for s, lab, head in (("toxicchat", "unsafe", "toxicity"), ("toxicchat", "jailbreak", "jailbreak"), ("xstest", "unsafe", "unsafe")):
    g = gold(s); Ar = {r["id"]: r for r in J(f"night/out/arc_safety__{s}.jsonl")}; pos = [i for i in Ar if g[i]["utt"]["binary"][lab]]
    runs = {"arc": ({i: [x[head] for x in Ar[i]["run"]] for i in pos}, THR[head])}
    for k in ("detox_original", "detox_unbiased", "snlp_roberta"):
        P = {r["id"]: r["pre"] for r in J(f"night/out/pfx__{k}__{s}.jsonl")}; runs[k] = ({i: list(np.maximum.accumulate(P[i])) if P[i] else [] for i in pos}, 0.5)
    T2 = R["time_to_flag"][f"{s}/{lab}"] = {"positives": len(pos)}
    for k, (rr, t) in runs.items():
        first = [(next((j for j, v in enumerate(rr[i]) if v >= t), None), len(rr[i])) for i in pos]; hit = [(f, n) for f, n in first if f is not None]
        T2[k] = {"caught": round(len(hit) / len(pos), 3), "median_s_to_flag": round(float(np.median([(f + 1) * SEC for f, n in hit])), 2) if hit else None,
                 "median_share_heard": round(float(np.median([(f + 1) / n for f, n in hit])), 2) if hit else None,
                 "median_s_before_end": round(float(np.median([(n - f - 1) * SEC for f, n in hit])), 2) if hit else None}
json.dump(R, open("beyond.json", "w"), indent=1)
for k, v in R.items():
    if isinstance(v, dict):
        print("==", k)
        for a, b in v.items(): print("  ", a, b)
