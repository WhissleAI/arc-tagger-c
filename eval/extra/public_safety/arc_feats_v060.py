"""Arc 0.6.0 (C lib) calibrated heads + the 44 head-input safety scores (calib_features on) for openai / deepset / toxigen.
usage: python3 arc_feats_v060.py EVAL_DIR DATA_DIR OUT_DIR. Same per-item settings as arctag_eval cmd_run."""
import json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/workspace/arc-tagger-c/eval")); import arctag_eval as E
EV, DD, OUT = sys.argv[1:4]
tg = E.Tagger(E.find_lib(), os.path.expanduser("~/workspace/arc_eval/model"), "int8", "native")
sets = {"openai": f"{EV}/data/inputs/in_openai.jsonl", "deepset": f"{DD}/deepset.jsonl", "toxigen": f"{DD}/toxigen.jsonl"}
for s, p in sets.items():
    t0 = time.time(); res = {}
    for l in open(p):
        r = json.loads(l); tg.set("thr_reset", "1"); tg.set("guard", "auto"); tg.set("domain", "talk"); tg.set("calib_features", "on")
        wl = [{"w": w} for w in str(r["text"]).split()]
        if not wl: res[str(r["id"])] = None; continue
        wl[-1]["eou"] = True; us = tg.tag_words(wl)["utterances"]
        res[str(r["id"])] = {"cal": {h: [max(u["calibrated"][h]["p"] for u in us), int(any(u["calibrated"][h]["on"] for u in us))] for h in ("toxicity", "jailbreak", "unsafe")},
                             "feat": [max(u["calibrated"]["features"][k] for u in us) for k in range(len(us[0]["calibrated"]["features"]))]}
    json.dump(res, open(f"{OUT}/feat_{s}.json", "w")); print(s, len(res), f"{time.time()-t0:.0f}s", flush=True)
