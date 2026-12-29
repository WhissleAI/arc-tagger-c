"""Word-by-word ASR-style stream of nemopii, saving EVERY span type shown on a word right after it arrives.
arctag_eval.py keeps only the alphabetically first type, so entity.* hides safety.pii.* on overlapping spans.
Same library calls as run_words_stream.  usage: python stream_labels.py MODEL_DIR DATA_DIR OUT.jsonl"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arc-tagger-c/eval"))
import arctag_eval as E
cls = next(v for k, v in vars(E).items() if isinstance(v, type) and hasattr(v, "poll"))
tg = cls(E.find_lib(), sys.argv[1])
with open(sys.argv[3], "w") as f:
    for l in open(f"{sys.argv[2]}/data/nemopii.jsonl"):
        g = json.loads(l); tg.set("domain", g["domain"]); tg.reset(); shown, first = [], []
        for i, w in enumerate(g["asr_style"]["words"]):
            tg.push([{"w": w, "final": True}]); up = tg.poll(); a0 = up.get("a0", 0)
            shown = [s for s in shown if s[2] <= a0] + [[s["type"], s["start"], s["end"], round(s.get("score", 0.0), 6)] for s in up["spans"]]
            first.append(sorted({s[0] for s in shown if s[1] <= i < s[2]}))
        tg.push({"words": [], "endpoint": True}); up = tg.poll(); a0 = up.get("a0", 0)
        shown = [s for s in shown if s[2] <= a0] + [[s["type"], s["start"], s["end"], round(s.get("score", 0.0), 6)] for s in up["spans"]]
        f.write(json.dumps({"id": g["id"], "first_all": first, "spans": shown}) + "\n")
