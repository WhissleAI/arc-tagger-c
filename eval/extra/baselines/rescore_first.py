"""First-display word F1 (arctag_eval.score_run, stream_asr_style) as published vs with the scored label kept.
published: label = sorted(types covering the word)[0]  (run_words_stream);  fixed: first scored type among them.
Parity: the published labels recomputed from first_all must equal stream_asr_style.first of the main run, item by item.
usage: rescore_first.py RUN_DIR NIGHT_OUT DATA_DIR SUBSET..."""
import json, sys
import numpy as np
run, night, data = sys.argv[1:4]; R = {}
def micro(st):
    tp, fp, fn = map(sum, zip(*st)); return 2 * tp / max(1, 2 * tp + fp + fn)
for s in sys.argv[4:]:
    gold = {g["id"]: g for g in map(json.loads, open(f"{data}/data/{s}.jsonl"))}
    main = {r["id"]: r for r in map(json.loads, open(f"{run}/{s}__default.jsonl"))}
    new = {r["id"]: r for r in map(json.loads, open(f"{night}/arc_labels__{s}.jsonl"))}
    assert set(new) == set(gold)
    mism = sum(1 for i, r in new.items() if "stream_asr_style" in main[i] and [x[0] if x else "" for x in r["first_all"]] != main[i]["stream_asr_style"]["first"])
    st = {"published": [], "fixed": []}
    for i, r in new.items():
        g = gold[i]; mp = g["asr_style"]["map"]; gl = [""] * len(mp); sc = set(g["scored_span_tags"])
        for t, a, b in g["spans"]:
            for k, w in enumerate(mp):
                if a <= w < b: gl[k] = t
        for name, fl in (("published", [x[0] if x and x[0] in sc else "" for x in r["first_all"]]),
                         ("fixed", [next((y for y in x if y in sc), "") for x in r["first_all"]])):
            tp = sum(1 for x, y in zip(fl, gl) if x and x == y); st[name].append((tp, sum(1 for x in fl if x) - tp, sum(1 for y in gl if y) - tp))
    rng = np.random.default_rng(0); n = len(st["fixed"])
    R[s] = {"items": n, "parity_mismatches": mism}
    for name, v in st.items():
        bs = [micro([v[j] for j in rng.integers(0, n, n)]) for _ in range(1000)]
        R[s][name] = [round(micro(v), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
    print(s, R[s], flush=True)
json.dump(R, open(f"{night}/first_display_rescore.json", "w"), indent=1)
