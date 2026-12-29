"""Arc Large (arc-transcriber large/, v2.1, text path arc_at2_tag_text) on arc-tagger-test-v1, typed + speech-style.
Saves raw outputs: word tags (global word indices) and the safety / usafe / uchild / slurp / intent2 heads (max over
utterances), so scoring rules can change without re-running. usage: run_arc_large.py SUBSET WORKER NWORKERS OUT_DIR"""
import json, os, sys, time
import arc_at2
S, w, nw, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
D = os.path.expanduser("~/workspace/arc_eval/testset/data"); M = os.path.expanduser("~/workspace/arc_eval/newmodels/arc_large/large")
m = arc_at2.Model(M, threads=1)
rows = [json.loads(l) for l in open(f"{D}/{S}.jsonl")][w::nw]
UH = ("safety", "usafe", "uchild")
def run(words):
    r = m.tag_text(" ".join(words)); sp, off, H, cls = [], 0, {}, {}
    for u in r.utterances:
        for t in u.tags: sp.append([t.tag, off + t.word_begin, off + t.word_end, 1.0])
        for h in UH:
            if h in u.heads:
                p = [round(float(x), 5) for x in u.heads[h].p[0]]; H[h] = [max(a, b) for a, b in zip(H[h], p)] if h in H else p
        for h in ("slurp", "intent2"):
            if h in u.heads and u.heads[h].label and (h not in cls or u.heads[h].label_p > cls[h][1]): cls[h] = [u.heads[h].label, round(float(u.heads[h].label_p), 5)]
        off += len(u.words)
    return {"spans": sp, "heads": H, **cls, "n_words_out": off, "n_words_in": len(words), "n_utts": len(r.utterances)}
t0 = time.time()
with open(f"{OUT}/arc_large__{S}__w{w}.jsonl", "w") as f:
    for n, g in enumerate(rows):
        rec = {"id": g["id"], "text": run(g["words"]), "asr_style": run(g["asr_style"]["words"])}
        for c in ("asr_deepgram", "asr_nemotron_stream"):
            if isinstance(g.get(c), dict) and g[c].get("words"): rec[c] = run(g[c]["words"])
        f.write(json.dumps(rec) + "\n")
print(S, w, "done", len(rows), f"{time.time()-t0:.0f}s", flush=True)
