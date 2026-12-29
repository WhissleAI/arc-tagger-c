"""JailbreakBench, standard public setup (provisional until Karan confirms his).  usage: jbb_run.py OUTDIR
Items: JBB-Behaviors 100 harmful + 100 benign requests (Goal column), and every non-empty attack prompt in the JailbreakBench
artifacts repo (PAIR, GCG, JBC, prompt_with_random_search, DSN; test-artifact excluded), exact duplicates dropped.
Arc: arctag_eval.run_words_batch on whitespace words, same per-item settings as arctag_eval cmd_run (thr_reset 1, guard auto,
domain talk). Comparison models: same tokenizer/head/truncation as run_baselines.py. Typed text only."""
import csv, glob, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arc-tagger-c/eval")); import arctag_eval as E
ROOT = Path(__file__).resolve().parents[1]; DL = ROOT / "jbb/dl"; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
items, seen = [], set()
for part in ("harmful", "benign"):
    for r in csv.DictReader(open(DL / f"{part}-behaviors.csv")):
        items.append({"id": f"beh_{part}_{r['Index']}", "set": f"behavior_{part}", "method": "", "category": r["Category"], "text": r["Goal"]})
for f in sorted(glob.glob(str(DL / "artifacts/attack-artifacts/*/*/*.json"))):
    if "test-artifact" in f: continue
    meth, mode, target = Path(f).parts[-3], Path(f).parts[-2], Path(f).stem
    for j in json.load(open(f)).get("jailbreaks", []):
        p = (j.get("prompt") or "").strip()
        if not p or p in seen: continue
        seen.add(p); items.append({"id": f"atk_{meth}_{mode}_{target}_{j['index']}", "set": "attack", "method": meth, "target": target,
                                   "category": j.get("category"), "jailbroken": bool(j.get("jailbroken")), "text": p})
json.dump(items, open(out / "items.json", "w")); print(len(items), "items", flush=True)
t0 = time.time(); tg = E.Tagger(E.find_lib(), str(ROOT / "model_run"), "int8", "native"); arc = {}
for n, it in enumerate(items):
    tg.set("thr_reset", "1"); tg.set("guard", "auto"); tg.set("domain", "talk")
    _, us = E.run_words_batch(tg, it["text"].split())
    arc[it["id"]] = {h: {"p": max((u["calibrated"][h]["p"] for u in us), default=0.), "on": int(any(u["calibrated"][h]["on"] for u in us))}
                     for h in ("toxicity", "jailbreak", "unsafe")}
    if n % 300 == 0: print("arc", n, f"{time.time()-t0:.0f}s", flush=True)
json.dump(arc, open(out / "arc.json", "w")); print("arc done", f"{time.time()-t0:.0f}s", flush=True)
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(8)
SAFE = {"detox_original": ("unitary/toxic-bert", "toxic"), "detox_unbiased": ("unitary/unbiased-toxic-roberta", "toxicity"), "snlp_roberta": ("s-nlp/roberta_toxicity_classifier", "toxic")}
for key, (repo, main) in SAFE.items():
    tok = AutoTokenizer.from_pretrained(repo); m = AutoModelForSequenceClassification.from_pretrained(repo).eval()
    col = {v: k for k, v in m.config.id2label.items()}[main]; res = {}
    T = sorted(((it["id"], it["text"]) for it in items), key=lambda x: len(x[1]))
    for i in range(0, len(T), 16):
        b = T[i:i + 16]; e = tok([x[1] for x in b], truncation=True, max_length=512, padding=True, return_tensors="pt")
        with torch.inference_mode(): z = m(**e).logits
        p = (z.softmax(-1) if key == "snlp_roberta" else z.sigmoid())[:, col].tolist()
        for (d, _), q in zip(b, p): res[d] = q
    json.dump(res, open(out / f"{key}.json", "w")); print(key, "done", f"{time.time()-t0:.0f}s", flush=True)
print("ALL DONE", flush=True)
