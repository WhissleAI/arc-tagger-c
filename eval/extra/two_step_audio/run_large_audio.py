"""1-step: Arc Large on SLURP headset audio (the test set's 759 clips) -> transcript, spans, SLURP intent.
Also Arc Large's tagger on Deepgram's words (tag_words). Usage: run_large_audio.py WORKER NWORKERS OUT"""
import sys, os, json, time
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.expanduser("~/workspace/arc_transcriber/bindings/python"))
import arc_at2
W, NW, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
H = os.path.expanduser("~/workspace/arc_eval/")
AUD = H + "newmodels/slurp_audio/"
files = {os.path.basename(r): os.path.join(r0, r) for r0, _, fs in os.walk(AUD) for r in fs if r.endswith(".flac")}
items = [json.loads(l) for l in open(H + "testset/data/slurp.jsonl")]
import glob
done = {json.loads(l)["id"] for q in glob.glob(f"{OUT}/large_audio__*.jsonl") for l in open(q)}
items = [g for g in items if "asr" in g and g["asr"]["recording"] in files and g["id"] not in done][W::NW]
TAG = os.environ.get("TAG", "")
m = arc_at2.Model(H + "newmodels/arc_large/large", threads=1)
def pack(res):
    words, spans, heads, off = [], [], {}, 0
    for u in res.utterances:
        for s in u.tags: spans.append([s.tag, s.word_begin + off, s.word_end + off])
        for k in ("slurp", "intent2"):
            h = u.heads.get(k) if hasattr(u.heads, "get") else (u.heads[k] if k in u.heads else None)
            if h is not None and (k not in heads or h.label_p > heads[k][1]): heads[k] = [h.label, float(h.label_p)]
        ws = [w.text for w in u.words]; words += ws; off += len(ws)
    return {"words": words, "spans": spans, "heads": heads}
with open(f"{OUT}/large_audio__{TAG}w{W}.jsonl", "w") as f:
    for g in items:
        a, sr = sf.read(files[g["asr"]["recording"]], dtype="float32")
        if a.ndim > 1: a = a.mean(1)
        assert sr == 16000, sr
        t = time.process_time(); r1 = pack(m.transcribe(a)); dt = time.process_time() - t
        dg = [w if isinstance(w, str) else w.get("w", w.get("word", "")) for w in g["asr"]["deepgram_nova3_batch"]["words"]]
        r2 = pack(m.tag_words(dg)) if dg else {"words": [], "spans": [], "heads": {}}
        f.write(json.dumps({"id": g["id"], "dur": len(a) / sr, "cpu_s": dt, "audio": r1, "dg_words": r2}) + "\n"); f.flush()
print("done", W, len(items))
