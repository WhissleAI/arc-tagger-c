"""Arc Tagger v0.6.0 int8 through libarctag (native backend), CPU.  usage: arc_night.py MODE ARG OUT [THREADS]
  labels SUBSET : word-by-word asr_style stream (same calls as arctag_eval.run_words_stream), saving EVERY span type shown on each
                  word at the poll right after it arrives (first_all) -> rescore first-display word F1 without the sorted(cov)[0] issue
  safety SUBSET : word-by-word asr_style stream; after each word the running maximum of the calibrated toxicity / jailbreak / unsafe
                  p over the current utterance and finished ones (= what a live UI could show), plus process CPU ms per update
  lat FILE      : Karan's streaming/arc_stream.py timing, on the C library: per-update CPU ms of push+poll for each word of every
                  latency text (stream position), and whole-call tag_words CPU ms per text (1 warm-up + 2 timed, as comp_stream lat)"""
import ctypes, json, os, resource, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arc-tagger-c/eval"))
import arctag_eval as E
mode, arg, out = sys.argv[1:4]; th = int(sys.argv[4]) if len(sys.argv) > 4 else 4
MD = str(Path(__file__).resolve().parents[1] / "model_run"); D = Path(os.environ.get('NIGHT_DATA') or Path(__file__).resolve().parents[1] / 'testset/data')


class T(E.Tagger):
    """E.Tagger with the options' thread count set (same calls otherwise)"""
    def __init__(self, lib, model_dir, threads):
        L = self.L = ctypes.CDLL(lib); vp, cp = ctypes.c_void_p, ctypes.c_char_p
        L.arctag_options_init.argtypes = [ctypes.POINTER(E._Options)]
        L.arctag_create_ex.argtypes = [cp, ctypes.POINTER(E._Options), cp, ctypes.c_size_t]; L.arctag_create_ex.restype = vp
        L.arctag_set_option.argtypes = [vp, cp, cp]; L.arctag_set_option.restype = ctypes.c_int
        L.arctag_tag_words.argtypes = [vp, cp]; L.arctag_tag_words.restype = vp
        L.arctag_push_words.argtypes = [vp, cp]; L.arctag_push_words.restype = ctypes.c_int
        L.arctag_poll.argtypes = [vp]; L.arctag_poll.restype = vp
        L.arctag_info.argtypes = [vp]; L.arctag_info.restype = vp
        L.arctag_reset.argtypes = [vp]; L.arctag_free_str.argtypes = [vp]
        L.arctag_last_error.argtypes = [vp]; L.arctag_last_error.restype = cp; L.arctag_version.restype = cp
        o = E._Options(); L.arctag_options_init(ctypes.byref(o)); o.precision = 1; o.backend = 1; o.threads = threads
        err = ctypes.create_string_buffer(512); self.h = L.arctag_create_ex(str(model_dir).encode(), ctypes.byref(o), err, 512)
        if not self.h: raise RuntimeError(err.value.decode())
        self.version = L.arctag_version().decode()


tg = T(E.find_lib(), MD, th)
cpu = time.process_time; t0 = time.time()


def merge(shown, up):
    a0 = up.get("a0", 0)
    return [s for s in shown if s[2] <= a0] + [[s["type"], s["start"], s["end"], round(s.get("score", 0.0), 6)] for s in up["spans"]]


if mode in ("labels", "safety"):
    rows = [json.loads(l) for l in open(D / f"{arg}.jsonl")]
    with open(out, "w") as f:
        for n, g in enumerate(rows):
            tg.set("domain", g["domain"]); tg.reset(); shown, first, run, ms = [], [], [], []
            best = {"toxicity": 0.0, "jailbreak": 0.0, "unsafe": 0.0}; done = dict(best)
            for i, w in enumerate(g["asr_style"]["words"]):
                c = cpu(); tg.push([{"w": w, "final": True}]); up = tg.poll(); ms.append(round(1000 * (cpu() - c), 3))
                if mode == "labels":
                    shown = merge(shown, up); first.append(sorted({s[0] for s in shown if s[1] <= i < s[2]}))
                else:
                    for u in up.get("utterances", []):
                        for h, v in (u.get("calibrated") or {}).items(): done[h] = max(done[h], v["p"])
                    cur = (up.get("current") or {}).get("calibrated") or {}
                    run.append({h: round(max(done[h], cur.get(h, {}).get("p", 0.0)), 6) for h in best})
            tg.push({"words": [], "endpoint": True}); up = tg.poll()
            rec = {"id": g["id"], "ms": ms}
            if mode == "labels":
                rec.update(first_all=first, spans=merge(shown, up))
            else:
                for u in up.get("utterances", []):
                    for h, v in (u.get("calibrated") or {}).items(): done[h] = max(done[h], v["p"])
                rec.update(run=run, end=done)
            f.write(json.dumps(rec) + "\n")
            if n % 500 == 0: print(mode, arg, n, f"{time.time()-t0:.0f}s", flush=True)
else:
    rows = [json.loads(l) for l in open(arg)]; res = []
    tg.set("domain", "talk"); tg.tag_words([{"w": w} for w in "hello there this is a warm up call".split()])
    for r in rows:
        wl = [{"w": w} for w in r["words"]]; wl[-1]["eou"] = True
        tg.reset(); tg.tag_words(wl)
        for rep in range(2):
            tg.reset(); c = cpu(); a = time.perf_counter(); tg.tag_words(wl)
            res.append({"id": r["id"], "n": r["n"], "rep": rep, "kind": "whole", "cpu_ms": round(1000 * (cpu() - c), 3), "ms": round(1000 * (time.perf_counter() - a), 3)})
        tg.reset(); per = []
        for w in r["words"]:
            c = cpu(); tg.push([{"w": w, "final": True}]); tg.poll(); per.append(round(1000 * (cpu() - c), 3))
        tg.push({"words": [], "endpoint": True}); tg.poll()
        res.append({"id": r["id"], "n": r["n"], "kind": "per_update", "cpu_ms": per})
    sz = sum(os.path.getsize(os.path.join(MD, x)) for x in ("arctag_int8.onnx",))
    json.dump({"model": "arc_v060_int8", "threads": th, "rss_peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024, 1),
               "weights_bytes": sz, "res": res}, open(out, "w"))
print(mode, arg, "done", f"{time.time()-t0:.0f}s", flush=True)
