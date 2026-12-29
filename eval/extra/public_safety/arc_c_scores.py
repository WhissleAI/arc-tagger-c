"""Arc Tagger 0.6.0 (C library, int8, native) calibrated safety heads on the Dec 2 public-safety inputs.
usage: python3 arc_c_scores.py EVAL_DIR OUT_DIR   (EVAL_DIR = ~/arcsound_work/arc_tagger_eval; reads data/inputs/in_<set>.jsonl)
Same per-item calls as arctag_eval cmd_run batch mode: thr_reset 1, guard auto, domain talk, one utterance per text, whitespace words."""
import json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/workspace/arc-tagger-c/eval")); import arctag_eval as E
EV, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
tg = E.Tagger(E.find_lib(), os.path.expanduser("~/workspace/arc_eval/model"), "int8", "native")
for s in ("openai", "tc_train", "tc_test", "jbb_beh", "jbb_jb"):
    t0 = time.time(); res = {}
    for l in open(f"{EV}/data/inputs/in_{s}.jsonl"):
        r = json.loads(l); tg.set("thr_reset", "1"); tg.set("guard", "auto"); tg.set("domain", "talk")
        _, us = E.run_words_batch(tg, str(r["text"]).split())
        res[str(r["id"])] = {h: [max((u["calibrated"][h]["p"] for u in us), default=0.), int(any(u["calibrated"][h]["on"] for u in us))]
                             for h in ("toxicity", "jailbreak", "unsafe")}
    json.dump(res, open(f"{OUT}/arc_{s}.json", "w")); print(s, len(res), f"{time.time()-t0:.0f}s", flush=True)
