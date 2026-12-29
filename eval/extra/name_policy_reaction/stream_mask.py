"""Word-by-word Nemotron-PII (asr_style), Arc 0.6.0 C lib: for every word, the first poll (word index) at which it is shown
covered by a safety.pii.* span and by an entity.mention.person span (None = never, final display included as poll n).
Same push/poll/merge calls as arctag_eval.run_words_stream.  usage: python3 stream_mask.py TESTSET_DIR OUT.jsonl"""
import json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/workspace/arc-tagger-c/eval")); import arctag_eval as E
D, OUT = sys.argv[1:3]
tg = E.Tagger(E.find_lib(), os.path.expanduser("~/workspace/arc_eval/model"), "int8", "native")
def merge(shown, up):
    a0 = up.get("a0", 0); return [s for s in shown if s[2] <= a0] + [[s["type"], s["start"], s["end"]] for s in up["spans"]]
t0 = time.time()
with open(OUT, "w") as f:
    for n, l in enumerate(open(f"{D}/data/nemopii.jsonl")):
        g = json.loads(l); words = g["asr_style"]["words"]; tg.set("thr_reset", "1"); tg.set("guard", "auto"); tg.set("domain", g["domain"]); tg.reset()
        shown = []; fp = [None] * len(words); fn = [None] * len(words)
        def mark(i):
            for t, a, b in shown:
                for w in range(a, min(b, i + 1)):
                    if t.startswith("safety.pii.") and fp[w] is None: fp[w] = i
                    if t == "entity.mention.person" and fn[w] is None: fn[w] = i
        for i, w in enumerate(words):
            tg.push([{"w": w, "final": True}]); shown = merge(shown, tg.poll()); mark(i)
        tg.push({"words": [], "endpoint": True}); shown = merge(shown, tg.poll()); mark(len(words))
        f.write(json.dumps({"id": g["id"], "pii_at": fp, "person_at": fn}) + "\n")
        if n % 500 == 0: print(n, f"{time.time()-t0:.0f}s", flush=True)
print("done", f"{time.time()-t0:.0f}s", flush=True)
