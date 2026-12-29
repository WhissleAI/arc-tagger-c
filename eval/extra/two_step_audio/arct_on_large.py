"""Arc Tagger on Arc Large's own audio transcript (isolates the tagger: same recognizer). Run in arc-tagger-c/eval."""
import json, glob, os, sys
sys.path.insert(0, "."); import arctag_eval as E
H = os.path.expanduser("~/workspace/arc_eval/")
tg = E.Tagger("../build/libarctag.so", H + "model")
with open(H + "twostep/arct_on_large.jsonl", "w") as f:
    for p in sorted(glob.glob(H + "newmodels/out_audio/large_audio__*.jsonl")):
        for l in open(p):
            r = json.loads(l); sp, us = E.run_words_batch(tg, r["audio"]["words"])
            f.write(json.dumps({"id": r["id"], "spans": sp, "utts": us}) + "\n")
print("done")
