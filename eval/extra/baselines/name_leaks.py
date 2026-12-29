"""Why does Arc leak names? Counts only, no item text.  usage: name_leaks.py OUT.json
Unit = one word inside a gold safety.pii.private_name span (Nemotron-PII, 1,500 items). A word is 'masked' if a safety.pii.* span
covers it in the finished output (whole message); for Arc we also record whether it was tagged entity.mention.person instead.
Breakdowns: words in the name, place in the name, word length, capitalised in the original text, position in the message, domain,
and whether the message has other PII. Speech-style (asr_style) and typed (text)."""
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "analysis"); import confidence_leak as C
D = "testset/data/"; J = lambda p: [json.loads(l) for l in open(p)]
G = {g["id"]: g for g in J(f"{D}nemopii.jsonl")}
SYS = {"arc": "runs/int8/nemopii__default.jsonl", "presidio": "baselines/presidio__nemopii.jsonl", "gliner_pii": "baselines/gliner_pii__nemopii.jsonl"}
REC = {k: {r["id"]: r for r in J(p)} for k, p in SYS.items()}
def cover(spans, pref): return {k for t, a, b, *_ in spans if t.startswith(pref) for k in range(a, b)}
R = {}
for cond in ("asr_style", "text"):
    rows = []
    for i, g in G.items():
        mp = g["asr_style"]["map"]; nw = len(g["asr_style"]["words"]) if cond != "text" else len(g["words"])
        names = [tuple(x) for x in g["spans"] if x[0] == "safety.pii.private_name"]
        if not names: continue
        other_pii = any(x[0] != "safety.pii.private_name" for x in g["spans"])
        sp = names if cond == "text" else C.rendered(names, mp)
        cov = {k: cover(REC[k][i][cond]["spans"], "safety.pii.") for k in SYS}
        person = cover(REC["arc"][i][cond]["spans"], "entity.mention.person")
        for _, a, b in sp:
            L = b - a
            for j, w in enumerate(range(a, b)):
                src = w if cond == "text" else mp[w]; word = g["words"][src]
                rows.append({"name_words": "1" if L == 1 else "2" if L == 2 else "3+",
                             "place_in_name": "only" if L == 1 else "first" if j == 0 else "last" if j == L - 1 else "middle",
                             "word_len": "1-3" if len(word) <= 3 else "4-6" if len(word) <= 6 else "7+",
                             "capitalised_in_original": str(word[:1].isupper()),
                             "message_position": "first word" if w == 0 else ("first third" if w < nw / 3 else "middle third" if w < 2 * nw / 3 else "last third"),
                             "domain": g.get("domain") or "?", "other_pii_in_message": str(other_pii),
                             **{f"m_{k}": w in cov[k] for k in SYS}, "arc_person_only": (w not in cov["arc"]) and (w in person)})
    T = R[cond] = {"name_words_total": len(rows),
                   "overall": {k: round(1 - np.mean([r[f"m_{k}"] for r in rows]), 4) for k in SYS},
                   "arc_missed_split": {"tagged_person_not_private": round(np.mean([r["arc_person_only"] for r in rows]), 4),
                                        "nothing_at_all": round(np.mean([not r["m_arc"] and not r["arc_person_only"] for r in rows]), 4)}}
    for f in ("name_words", "place_in_name", "word_len", "capitalised_in_original", "message_position", "domain", "other_pii_in_message"):
        g2 = defaultdict(list)
        for r in rows: g2[r[f]].append(r)
        T[f] = {v: {"n": len(rs), **{f"leak_{k}": round(1 - np.mean([r[f"m_{k}"] for r in rs]), 3) for k in SYS},
                    "arc_person_only": round(np.mean([r["arc_person_only"] for r in rs]), 3)}
                for v, rs in sorted(g2.items(), key=lambda x: -len(x[1])) if len(rs) >= 20}
json.dump(R, open(sys.argv[1], "w"), indent=1)
for c, T in R.items():
    print("=====", c, "name words:", T["name_words_total"], "leak:", T["overall"], "arc missed split:", T["arc_missed_split"])
    for f, v in T.items():
        if isinstance(v, dict) and f not in ("overall", "arc_missed_split"):
            print(" ", f)
            for k, x in v.items(): print(f"    {k:14s} n={x['n']:5d}  arc {x['leak_arc']:.2f}  presidio {x['leak_presidio']:.2f}  gliner {x['leak_gliner_pii']:.2f}  arc-person-only {x['arc_person_only']:.2f}")
