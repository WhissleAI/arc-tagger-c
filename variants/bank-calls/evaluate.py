"""Score labelled calls: {"calls": [{"id", "kind": "scam"|"legit", "turns": [{"spk", "text"}]}]}, or one call a line.

    python evaluate.py tests/short_calls.json
"""

import json
import sys
from pathlib import Path

from arctag_bank_calls import BankCallTagger


def evaluate(calls: list[dict]) -> list[dict]:
    tagger, rows = BankCallTagger(), []
    for call in calls:
        tagger.reset()
        outs = [tagger.say(t["text"], t["spk"]) for t in call["turns"] if t["text"].strip()]
        rows.append({"id": call["id"], "kind": call["kind"], "scam": outs[-1]["scam"], "on": outs[-1]["scam_on"]})
    tagger.close()
    return rows


def auc(rows: list[dict]) -> float:
    """How often a scam call scores above an ordinary one."""
    yes, no = ([r["scam"] for r in rows if r["kind"] == k] for k in ("scam", "legit"))
    return sum((a > b) + (a == b) / 2 for a in yes for b in no) / (len(yes) * len(no))


if __name__ == "__main__":
    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    data = [json.loads(x) for x in text.splitlines() if x.strip()] if sys.argv[1].endswith("l") else json.loads(text)["calls"]
    rows = evaluate(data)
    for r in sorted(rows, key=lambda r: -r["scam"]):
        print(f"{r['scam']:.3f} {'ON ' if r['on'] else '   '} {r['kind']:5} {r['id']}")
    for kind, what in (("scam", "scams caught"), ("legit", "ordinary calls flagged")):
        of = [r for r in rows if r["kind"] == kind]
        print(f"{what}: {sum(r['on'] for r in of)} of {len(of)}")
    print(f"AUC {auc(rows):.2f}")
