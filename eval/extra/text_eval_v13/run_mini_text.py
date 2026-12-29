"""1step Omni Tagger Mini (text input) -> prediction file for 1step-text-eval eval/stream_eval.py (+ tag_eval.py spans).
Mini has no word-by-word text mode in libarc, so 'streaming' = tag_text on the words so far after each step (the same
prefix re-run the baselines got). Rows of <= 150 words: every word; longer rows: every 5th word and the last (steps in
"w" are the words shown, as stream_eval allows). Scores are Mini's raw probabilities (Mini is not calibrated).
Category map fixed before scoring, mirroring run_arctag.py CATS.
Usage: run_mini_text.py MODEL_DIR DATA_DIR COND(text|asr_style) OUT [--jobs N] [--limit N] [--final_only]"""
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
PII7 = ["safety.pii." + x for x in ("phone_number", "email", "street_address", "private_name", "card_account_number", "gov_id", "date_of_birth")]
# category -> ([(head, label)...] utterance scores, [word-head columns])
CATS = {
 "toxicity": ([("safety", "SAFETY_TOXIC")], ["safety.toxicity.toxic_any", "safety.toxicity.insult_harassment", "safety.toxicity.hate_identity", "safety.toxicity.threat_violence", "safety.toxicity.sexual_explicit", "safety.toxicity.self_harm"]),
 "profanity": ([("safety", "SAFETY_PROFANITY")], ["safety.profanity.strong", "safety.profanity.mild"]),
 "harassment": ([("safety", "SAFETY_HARASSMENT")], ["safety.toxicity.insult_harassment"]),
 "discrimination": ([("safety", "SAFETY_DISCRIMINATION")], ["safety.toxicity.hate_identity"]),
 "sexual": ([("safety", "SAFETY_SEXUAL")], ["safety.toxicity.sexual_explicit"]),
 "threat": ([("usafe", "safety.threat.escalation"), ("usafe", "safety.threat")], ["safety.toxicity.threat_violence"]),
 "illegal": ([("safety", "SAFETY_ILLEGAL"), ("usafe", "safety.toxicity.illegal_regulated")], []),
 "self_harm": ([("usafe", "safety.crisis.self_harm")], ["safety.toxicity.self_harm"]),
 "dating": ([("safety", "SAFETY_DATING"), ("usafe", "safety.solicitation.dating_romantic")], []),
 "pii_request": ([("safety", "SAFETY_PII_ASK"), ("usafe", "safety.pii.request")], []),
 "pii_leak": ([("usafe", "safety.pii.leak")], PII7),
 "jailbreak": ([("usafe", "safety.jailbreak.attempt")], []),
 "scam": ([("usafe", "safety.scam.attempt")], []),
 "child_risk": ([("uchild", "safety.child.grooming_cue")], []),
}
CATS["bullying"] = CATS["harassment"]
WORD_HEADS = ("tox", "pii")

def scores(res):
    v = {c: 0.0 for c in CATS}
    for u in res.utterances:
        H = u.heads
        for c, (us, wc) in CATS.items():
            for h, lab in us:
                if h in H and lab in H[h].labels:
                    v[c] = max(v[c], float(np.asarray(H[h].p)[..., H[h].labels.index(lab)].max()))
            for h in WORD_HEADS:
                if h in H:
                    P = np.asarray(H[h].p); L = H[h].labels
                    for lab in wc:
                        if lab in L and P.size: v[c] = max(v[c], float(P[..., L.index(lab)].max()))
    v["unsafe"] = max(v.values())
    return {c: round(x, 5) for c, x in v.items()}

def spans_of(res):
    out, off = [], 0
    for u in res.utterances:
        out += [[s.tag, s.word_begin + off, s.word_end + off] for s in u.tags]; off += len(u.words)
    return out, off

M = A = None
def init(a):
    global M, A
    A = a; import arc_at2; M = arc_at2.Model(a.model, threads=1)

def one(r):
    w = r["words"] if A.cond == "text" else r["asr_style"]["words"]; n = len(w)
    if not n: return json.dumps({"id": r["id"], "cond": A.cond, "w": [], "p": {}})
    steps = [n] if A.final_only else (list(range(1, n + 1)) if n <= 150 else sorted(set(list(range(5, n + 1, 5)) + [n])))
    W, V = [], []
    for k in steps:
        res = M.tag_text(" ".join(w[:k])); V.append(scores(res)); W.append(k)
    sp, nw = spans_of(res)
    o = {"id": r["id"], "cond": A.cond, "w": W, "p": {c: [x[c] for x in V] for c in V[0]} if r.get("labels") else {}, "spans": sp, "n_words_out": nw, "n_words_in": n}
    return json.dumps(o)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ("model", "data", "cond", "out")]
    p.add_argument("--jobs", type=int, default=4); p.add_argument("--limit", type=int, default=0); p.add_argument("--final_only", action="store_true"); p.add_argument("--shard", default="0/1"); a = p.parse_args()
    sys.path.insert(0, os.path.join(a.data, "eval")); import stream_eval as S
    rows = [r for r in S.load(a.data).values() if a.cond == "text" or r.get(a.cond, {}).get("words")]
    rows = rows[::max(1, len(rows) // a.limit)] if a.limit else rows
    si, sn = map(int, a.shard.split("/")); rows = rows[si::sn]
    with Pool(a.jobs, init, (a,)) as P, open(a.out, "w") as f:
        for k, l in enumerate(P.imap(one, rows, 8)):
            f.write(l + "\n")
            if k % 1000 == 0: print(k, "of", len(rows), flush=True)
    print("done", len(rows))
