"""Overlap of arc-tagger-test-v1 SLURP items with the comparison intent models' training data.
BERT (cartesinus/bert-base-uncased-amazon-massive-intent): MASSIVE en-US train (+ validation, used for model selection).
XLM-R (cartesinus/slurp-intent_baseline-xlm_r-en): SLURP train (+ train_synthetic, + devel) -- the model card does not list which; all counted.
Match = Karan's contam_nlu.py exact-utterance key (lowercase alnum tokens, numbers kept), plus the number-dropped key (contam.py norm).
usage: contam_intent.py DATA_DIR TRAIN_DIR OUT.json"""
import json, re, sys
import pandas as pd
data, tr, out = sys.argv[1:4]
APOS = re.compile(r"[’'`‘]"); TOK = re.compile(r"[a-z0-9]+")
NUMW = set("zero oh one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion trillion first second third fourth fifth sixth seventh eighth ninth tenth point".split())
ek = lambda s: " ".join(TOK.findall(APOS.sub("", s.lower())))
nk = lambda s: " ".join(t for t in TOK.findall(APOS.sub("", s.lower())) if t not in NUMW and not any(c.isdigit() for c in t))
src = {"massive_train": list(pd.read_parquet(f"{tr}/massive/en-US/train/0000.parquet")["utt"]), "massive_validation": list(pd.read_parquet(f"{tr}/massive/en-US/validation/0000.parquet")["utt"])}
for s in ("train", "train_synthetic", "devel"): src["slurp_" + s] = [json.loads(l)["sentence"] for l in open(f"{tr}/slurp/{s}.jsonl")]
K = {k: ({ek(t) for t in v}, {nk(t) for t in v if nk(t)}) for k, v in src.items()}
rows = [json.loads(l) for l in open(f"{data}/data/slurp.jsonl")]
res = {"n": len(rows), "sources": {k: len(v) for k, v in src.items()}, "hits": {}}
for k, (E, N) in K.items():
    res["hits"][k] = {"exact": sorted(r["id"] for r in rows if ek(r["text"]) in E), "no_numbers": sorted(r["id"] for r in rows if nk(r["text"]) and nk(r["text"]) in N)}
res["dirty"] = {"intent_bert": sorted(set().union(*(set(res["hits"][k]["exact"]) for k in ("massive_train", "massive_validation")))),
                "intent_xlmr": sorted(set().union(*(set(res["hits"][k]["exact"]) for k in ("slurp_train", "slurp_train_synthetic", "slurp_devel"))))}
json.dump(res, open(out, "w"), indent=1)
print({k: {a: len(b) for a, b in v.items()} for k, v in res["hits"].items()}, {k: len(v) for k, v in res["dirty"].items()})
