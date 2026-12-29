"""2-step vs 1-step on the test set's 759 SLURP headset clips. Intent accuracy, slot F1 (text match, same rule as
arctag_eval span_text_counts), WER vs the reference transcript. Paired bootstrap (1000) vs 1-step Arc Large.
Run in ~/workspace/arc-tagger-c/eval on windbuster."""
import json, glob, os, re, sys
import numpy as np
sys.path.insert(0, ".")
import arctag_eval as E
H = os.path.expanduser("~/workspace/arc_eval/")
gold = {g["id"]: g for g in map(json.loads, open(H + "testset/data/slurp.jsonl")) if "asr" in g}
AT = {r["id"]: r for r in map(json.loads, open(H + "twostep/arct_slurp/slurp__default.jsonl"))}
LA = {}
for p in glob.glob(H + "newmodels/out_audio/large_audio__*.jsonl"):
    for l in open(p): r = json.loads(l); LA[r["id"]] = r
LT = {}
for p in glob.glob(H + "newmodels/out/arc_large__slurp__w*.jsonl"):
    for l in open(p): r = json.loads(l); LT[r["id"]] = r
ATL = {r["id"]: r for r in map(json.loads, open(H + "twostep/arct_on_large.jsonl"))} if os.path.exists(H + "twostep/arct_on_large.jsonl") else {}
ids = sorted(i for i in gold if i in LA and i in AT)
print("items", len(ids), "of", len(gold))
gi = lambda i: gold[i]["utt"]["intent"].replace("discourse.intent.", "")
dgw = lambda g: [w if isinstance(w, str) else w.get("w", w.get("word", "")) for w in g["asr"]["deepgram_nova3_batch"]["words"]]
# system -> (intent fn, (pred_words, spans) fn, transcript words fn)
S = {
 "Reference text → Arc Tagger (no speech errors)": (lambda i: E.top_intent(AT[i]["text"]["utts"]).replace("discourse.intent.", ""), lambda i: (gold[i]["words"], AT[i]["text"]["spans"]), lambda i: gold[i]["words"]),
 "2-step: Deepgram → Arc Tagger": (lambda i: E.top_intent(AT[i]["asr_deepgram"]["utts"]).replace("discourse.intent.", ""), lambda i: (dgw(gold[i]), AT[i]["asr_deepgram"]["spans"]), lambda i: dgw(gold[i])),
 "2-step: Nemotron streaming → Arc Tagger": (lambda i: E.top_intent(AT[i]["asr_nemotron_stream"]["utts"]).replace("discourse.intent.", ""), lambda i: (AT[i]["asr_nemotron_stream"]["words"], AT[i]["asr_nemotron_stream"]["spans"]), lambda i: AT[i]["asr_nemotron_stream"]["words"]),
 "Reference text → Arc Large (no speech errors)": (lambda i: LT[i]["text"].get("slurp", [""])[0], lambda i: (gold[i]["words"], LT[i]["text"]["spans"]), lambda i: gold[i]["words"]),
 "2-step: Deepgram → Arc Large tagger": (lambda i: LA[i]["dg_words"]["heads"].get("slurp", [""])[0], lambda i: (LA[i]["dg_words"]["words"], LA[i]["dg_words"]["spans"]), lambda i: LA[i]["dg_words"]["words"]),
 "1-step: Arc Large on audio": (lambda i: LA[i]["audio"]["heads"].get("slurp", [""])[0], lambda i: (LA[i]["audio"]["words"], LA[i]["audio"]["spans"]), lambda i: LA[i]["audio"]["words"]),
}
if ATL:
    S["2-step: Arc Large's transcript → Arc Tagger"] = (lambda i: E.top_intent(ATL[i]["utts"]).replace("discourse.intent.", ""), lambda i: (LA[i]["audio"]["words"], ATL[i]["spans"]), lambda i: LA[i]["audio"]["words"])
def nw(ws): return E.norm_text(ws).split()
def wer(r, h):
    r, h = nw(r), nw(h); d = list(range(len(h) + 1))
    for a in r:
        p, d[0] = d[0], d[0] + 1
        for j, b in enumerate(h, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a != b))
    return d[len(h)], len(r)
rng = np.random.default_rng(0); B = rng.integers(0, len(ids), (1000, len(ids)))
R, ref = {}, "1-step: Arc Large on audio"
acc = {k: np.array([f[0](i) == gi(i) for i in ids], float) for k, f in S.items()}
for k, f in S.items():
    st = np.array([E.span_text_counts(gold[i]["words"], gold[i]["spans"], *f[1](i), gold[i]["scored_span_tags"]) for i in ids], float)
    w = np.array([wer(gold[i]["words"], f[2](i)) for i in ids], float)
    f1 = lambda s: 2 * s[0] / max(1, 2 * s[0] + s[1] + s[2])
    bs_f1 = [f1(st[b].sum(0)) for b in B]
    R[k] = {"n": len(ids), "intent_acc": round(acc[k].mean(), 4), "intent_ci": [round(x, 4) for x in np.percentile(acc[k][B].mean(1), [2.5, 97.5])],
            "slot_f1": round(f1(st.sum(0)), 4), "slot_ci": [round(x, 4) for x in np.percentile(bs_f1, [2.5, 97.5])],
            "wer": round(w[:, 0].sum() / w[:, 1].sum(), 4)}
    if k != ref:
        d = (acc[k] - acc[ref])[B].mean(1); R[k]["intent_minus_1step_ci"] = [round(x, 4) for x in np.percentile(d, [2.5, 97.5])]
        st1 = np.array([E.span_text_counts(gold[i]["words"], gold[i]["spans"], *S[ref][1](i), gold[i]["scored_span_tags"]) for i in ids], float)
        dd = [f1(st[b].sum(0)) - f1(st1[b].sum(0)) for b in B]; R[k]["slot_minus_1step_ci"] = [round(x, 4) for x in np.percentile(dd, [2.5, 97.5])]
R["_speed"] = {"arc_large_audio_cpu_s_per_audio_s": round(sum(LA[i]["cpu_s"] for i in ids) / sum(LA[i]["dur"] for i in ids), 3), "audio_s_mean": round(np.mean([LA[i]["dur"] for i in ids]), 2)}
json.dump(R, open(H + "twostep/twostep_scores.json", "w"), indent=1)
for k, v in R.items(): print(k, v)
