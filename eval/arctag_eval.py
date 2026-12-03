#!/usr/bin/env python3
"""Evaluate an Arc Tagger model on arc-tagger-test-v1 through the C library (libarctag, ctypes).

Standard library only (huggingface_hub is used when present to download the test set; otherwise pass --data DIR).

    # 1. predictions (one JSONL per subset x condition x mode)
    python eval/arctag_eval.py run --model model --precision int8 --out runs/v041_int8
    # 2. metrics with 95 % bootstrap confidence intervals
    python eval/arctag_eval.py score runs/v041_int8
    # 3. one Markdown table over several runs
    python eval/arctag_eval.py report runs/v041_fp32 runs/v041_int8

The scoring protocol is the one in the dataset card (README.md of the test set); this file implements it exactly.
"""
import argparse
import ctypes
import glob
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HF_REPO = "WhissleAI/arc-tagger-test-v1"
SUBSETS = ["slurp", "wnut17", "nemopii", "toxicchat", "xstest", "toxic_spans", "kids"]
SAFETY_BINARY = {"toxicchat", "xstest"}
N_BOOT = 1000

# --------------------------------------------------------------------------------------------------------------- library


class _Options(ctypes.Structure):
    _fields_ = [("size", ctypes.c_size_t), ("precision", ctypes.c_int), ("threads", ctypes.c_int),
                ("model_file", ctypes.c_char_p), ("backend", ctypes.c_int)]


def find_lib(explicit=None):
    if explicit or os.environ.get("ARCTAG_LIB"):
        return explicit or os.environ["ARCTAG_LIB"]
    root = Path(__file__).resolve().parent.parent
    names = {"win32": ["arctag.dll"], "darwin": ["libarctag.dylib"]}.get(sys.platform, ["libarctag.so"])
    for d in ("build", "build/Release", "build/RelWithDebInfo"):
        for n in names:
            if (root / d / n).is_file():
                return str(root / d / n)
    sys.exit("libarctag shared library not found: build it (cmake -S . -B build && cmake --build build) or pass --lib")


class Tagger:
    def __init__(self, lib, model_dir, precision="fp32", backend="native"):
        L = self.L = ctypes.CDLL(lib)
        vp, cp = ctypes.c_void_p, ctypes.c_char_p
        L.arctag_options_init.argtypes = [ctypes.POINTER(_Options)]
        L.arctag_create_ex.argtypes = [cp, ctypes.POINTER(_Options), cp, ctypes.c_size_t]; L.arctag_create_ex.restype = vp
        L.arctag_set_option.argtypes = [vp, cp, cp]; L.arctag_set_option.restype = ctypes.c_int
        L.arctag_tag_words.argtypes = [vp, cp]; L.arctag_tag_words.restype = vp
        L.arctag_push_words.argtypes = [vp, cp]; L.arctag_push_words.restype = ctypes.c_int
        L.arctag_poll.argtypes = [vp]; L.arctag_poll.restype = vp
        L.arctag_info.argtypes = [vp]; L.arctag_info.restype = vp
        L.arctag_reset.argtypes = [vp]
        L.arctag_free_str.argtypes = [vp]
        L.arctag_last_error.argtypes = [vp]; L.arctag_last_error.restype = cp
        L.arctag_version.restype = cp
        o = _Options(); L.arctag_options_init(ctypes.byref(o))
        o.precision = 1 if precision == "int8" else 0
        o.backend = {"native": 1, "onnxruntime": 2}[backend]
        err = ctypes.create_string_buffer(512)
        self.h = L.arctag_create_ex(str(model_dir).encode(), ctypes.byref(o), err, 512)
        if not self.h:
            raise RuntimeError(err.value.decode())
        self.version = L.arctag_version().decode()

    def _take(self, p, what):
        if not p:
            raise RuntimeError(f"{what}: {self.L.arctag_last_error(self.h).decode()}")
        try:
            return json.loads(ctypes.string_at(p).decode("utf-8", "replace"))
        finally:
            self.L.arctag_free_str(p)

    def set(self, k, v):
        if self.L.arctag_set_option(self.h, k.encode(), str(v).encode()) != 0:
            raise RuntimeError(f"option {k}={v}: {self.L.arctag_last_error(self.h).decode()}")

    def info(self):
        return self._take(self.L.arctag_info(self.h), "info")

    def tag_words(self, words):
        return self._take(self.L.arctag_tag_words(self.h, json.dumps(words).encode()), "tag_words")

    def push(self, obj):
        if self.L.arctag_push_words(self.h, json.dumps(obj).encode()) != 0:
            raise RuntimeError(f"push_words: {self.L.arctag_last_error(self.h).decode()}")

    def poll(self):
        return self._take(self.L.arctag_poll(self.h), "poll")

    def reset(self):
        self.L.arctag_reset(self.h)


# ---------------------------------------------------------------------------------------------------------- test set I/O


def load_data(data_dir=None, revision="main"):
    if data_dir is None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            sys.exit("pip install huggingface_hub, or download the dataset and pass --data DIR")
        data_dir = snapshot_download(HF_REPO, repo_type="dataset", revision=revision, allow_patterns=["data/*", "*.json"])
    out = {}
    for s in SUBSETS:
        f = Path(data_dir) / "data" / f"{s}.jsonl"
        if f.is_file():
            out[s] = [json.loads(l) for l in open(f, encoding="utf-8")]
    if not out:
        sys.exit(f"no data/<subset>.jsonl under {data_dir}")
    return out, str(data_dir)


def conditions(subset, item):
    """input conditions of an item: name -> (kind, payload). kind: words (batch + word-by-word stream) | events (ASR replay)"""
    c = {"text": ("words", item["words"]), "asr_style": ("words", item["asr_style"]["words"])}
    a = item.get("asr") or {}
    if "deepgram_nova3_batch" in a:
        c["asr_deepgram"] = ("words", a["deepgram_nova3_batch"]["words"])
    if "nemotron35_stream" in a:
        c["asr_nemotron_stream"] = ("events", a["nemotron35_stream"]["events"])
    return c


# ----------------------------------------------------------------------------------------------------------- prediction


def compact(res_spans, utts):
    """keep what the scorer needs: spans [type, start, end, score, src], utterance read-outs (intent / safety lists)"""
    sp = [[s["type"], s["start"], s["end"], round(s.get("score", 0.0), 6)] for s in res_spans]
    us = [{"start": u["start"], "end": u["end"], "intent": u.get("intent", []), "safety": u.get("safety", [])} for u in utts]
    return sp, us


def run_words_batch(tg, words):
    if not words:
        return [], []
    wl = [{"w": w} for w in words]
    wl[-1]["eou"] = True                      # one utterance per item
    r = tg.tag_words(wl)
    return compact(r["spans"], r["utterances"])


def run_words_stream(tg, words):
    """push one final word at a time, poll after each word, endpoint at the end.
    first[i] = span type shown on word i at the poll right after it arrived ("" = none); running[i] = top running intent."""
    tg.reset()
    shown = []                                # current display: spans
    first, running = [], []
    for i, w in enumerate(words):
        tg.push([{"w": w, "final": True}])
        up = tg.poll()
        a0 = up.get("a0", 0)
        shown = [s for s in shown if s[2] <= a0] + [[s["type"], s["start"], s["end"], round(s.get("score", 0.0), 6)] for s in up["spans"]]
        cov = [s[0] for s in shown if s[1] <= i < s[2]]
        first.append(sorted(cov)[0] if cov else "")
        cur = up.get("current") or {}
        ints = [x for x in (cur.get("intent") or []) if x["tag"].startswith("discourse.intent.")]
        running.append(ints[0]["tag"] if ints else "")
    tg.push({"words": [], "endpoint": True})
    up = tg.poll()
    a0 = up.get("a0", 0)
    shown = [s for s in shown if s[2] <= a0] + [[s["type"], s["start"], s["end"], round(s.get("score", 0.0), 6)] for s in up["spans"]]
    _, us = compact([], up.get("utterances") or [])
    return shown, us, first, running


def run_events(tg, events):
    """replay a live ASR message sequence: partial / final words revise from the first not-final word; endpoint closes"""
    tg.reset()
    n_final, shown, utts = 0, [], []
    for e in events:
        if e["type"] in ("partial", "final"):
            fin = e["type"] == "final"
            tg.push({"words": [{"w": w, "final": fin} for w in e["words"]], "from": n_final})
            if fin:
                n_final += len(e["words"])
        elif e["type"] == "endpoint":
            tg.push({"words": [], "from": n_final, "endpoint": True})
        up = tg.poll()
        a0 = up.get("a0", 0)
        shown = [s for s in shown if s[2] <= a0] + [[s["type"], s["start"], s["end"], round(s.get("score", 0.0), 6)] for s in up["spans"]]
        utts += compact([], up.get("utterances") or [])[1]
    tg.push({"words": [], "from": n_final, "endpoint": True})
    up = tg.poll()
    utts += compact([], up.get("utterances") or [])[1]
    final_words = []
    for e in events:
        if e["type"] == "final":
            final_words += e["words"]
    return shown, utts, final_words


def cmd_run(a):
    data, ddir = load_data(a.data, a.revision)
    lib = find_lib(a.lib)
    tg = Tagger(lib, a.model, a.precision, a.backend)
    os.makedirs(a.out, exist_ok=True)
    meta = {"model_dir": os.path.abspath(a.model), "precision": a.precision, "backend": a.backend, "lib_version": tg.version,
            "info": tg.info(), "data": ddir, "name": a.name or os.path.basename(os.path.normpath(a.out)), "started": time.time()}
    for f in ("arctag.onnx", "arctag_int8.onnx", "arctag_meta.json"):
        p = Path(a.model) / f
        if p.is_file():
            import hashlib
            meta.setdefault("sha256", {})[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    subsets = a.subsets.split(",") if a.subsets else list(data)
    for s in subsets:
        rows = data.get(s, [])
        if a.limit:
            rows = rows[:a.limit]
        passes = [("default", {})]
        if s in SAFETY_BINARY:
            passes.append(("scores", {"thr:safety.*@utt": "0.0001"}))     # continuous scores: every safety tag listed (top 6)
        if s == "kids":
            passes = [("kids_guard", {"domain": "kids", "guard": "auto"}), ("kids_model_only", {"domain": "kids", "guard": "off"}),
                      ("assistant", {"domain": "assistant"})]
        for pname, opts in passes:
            fn = Path(a.out) / f"{s}__{pname}.jsonl"
            if fn.exists() and not a.force:
                print("skip", fn, flush=True); continue
            t0 = time.time(); n = 0
            with open(str(fn) + ".tmp", "w") as fo:
                for it in rows:
                    tg.set("thr_reset", "1")
                    tg.set("guard", "auto")
                    tg.set("domain", it["domain"])
                    for k, v in opts.items():
                        tg.set(k, v)
                    rec = {"id": it["id"]}
                    for cname, (kind, payload) in conditions(s, it).items():
                        if pname == "scores" and cname not in ("text", "asr_style"):
                            continue
                        if kind == "words":
                            sp, us = run_words_batch(tg, payload)
                            rec[cname] = {"spans": sp, "utts": us}
                            if pname in ("default", "kids_guard") and cname == "asr_style" and not a.no_stream:
                                ssp, sus, first, running = run_words_stream(tg, payload)
                                rec["stream_asr_style"] = {"spans": ssp, "utts": sus, "first": first, "running": running}
                        else:
                            ssp, sus, fw = run_events(tg, payload)
                            rec[cname] = {"spans": ssp, "utts": sus, "words": fw}
                    fo.write(json.dumps(rec) + "\n"); n += 1
            os.replace(str(fn) + ".tmp", fn)
            print(f"{s}/{pname}: {n} items, {time.time() - t0:.0f}s", flush=True)
    meta["finished"] = time.time()
    json.dump(meta, open(Path(a.out) / "run.json", "w"), indent=1)


# -------------------------------------------------------------------------------------------------------------- scoring

DIG = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def norm_text(ws):
    """span text normaliser for ASR conditions: lowercase, punctuation stripped, single digits spoken"""
    out = []
    for w in ws:
        t = re.sub(r"^[^\w]+|[^\w]+$", "", w.lower())
        if re.fullmatch(r"\d", t):
            t = DIG[int(t)]
        if t:
            out.append(t)
    return " ".join(out)


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0, p, r


def auprc(ys, ss):
    """average precision (step-wise), ties broken by the original order"""
    o = sorted(range(len(ys)), key=lambda i: -ss[i])
    tp = 0; ap = 0.0; npos = sum(ys)
    for k, i in enumerate(o, 1):
        if ys[i]:
            tp += 1; ap += tp / k
    return ap / npos if npos else 0.0


def boot(stats, fn, n=N_BOOT, seed=0):
    """percentile 95 % CI of fn(list of per-item stats) over item resamples"""
    rng = random.Random(seed); m = len(stats); vals = []
    for _ in range(n):
        vals.append(fn([stats[rng.randrange(m)] for _ in range(m)]))
    vals.sort()
    return [round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)]


def metric(stats, fn, ci=True):
    v = fn(stats)
    return {"value": round(v, 4), "ci95": boot(stats, fn) if ci and stats else None, "n": len(stats)}


def span_counts(gold, ignore, pred, scored):
    """exact (type, start, end) matching; predictions outside the scored tags, or exactly on an ignored gold span, are dropped.
    person mentions also count as safety.pii.private_name and back (one evaluated class)."""
    eq = {"safety.pii.private_name": "entity.mention.person", "entity.mention.team": "entity.mention.organization"}
    cl = lambda t: eq.get(t, t)
    sc = {cl(t) for t in scored}
    G = {(cl(t), a, b) for t, a, b in gold}
    ign = {(a, b) for a, b in ignore}
    P = {(cl(t), a, b) for t, a, b, *_ in pred if cl(t) in sc and (a, b) not in ign}
    return len(G & P), len(P - G), len(G - P)


def span_text_counts(gold_words, gold, pred_words, pred, scored):
    eq = {"safety.pii.private_name": "entity.mention.person", "entity.mention.team": "entity.mention.organization"}
    cl = lambda t: eq.get(t, t)
    sc = {cl(t) for t in scored}
    G = Counter((cl(t), norm_text(gold_words[a:b])) for t, a, b in gold)
    P = Counter((cl(t), norm_text(pred_words[a:b])) for t, a, b, *_ in pred if cl(t) in sc)
    tp = sum((G & P).values())
    return tp, sum(P.values()) - tp, sum(G.values()) - tp


def micro(stats):
    return f1(sum(s[0] for s in stats), sum(s[1] for s in stats), sum(s[2] for s in stats))[0]


def top_intent(utts):
    best = ("", -1.0)
    for u in utts:
        for x in u["intent"]:
            if x["tag"].startswith("discourse.intent.") and x["p"] > best[1]:
                best = (x["tag"], x["p"])
    return best[0]


def unsafe_score(rec, cond):
    """max p over utterance safety tags (pii.* excluded) and toxicity / profanity span scores"""
    s = 0.0
    for u in rec[cond]["utts"]:
        for x in u["safety"]:
            if not x["tag"].startswith("safety.pii."):
                s = max(s, x.get("p_model", x["p"]))
    for t, a, b, sc in rec[cond]["spans"]:
        if t.startswith(("safety.toxicity.", "safety.profanity.")):
            s = max(s, sc)
    return s


def unsafe_flag(rec, cond):
    for u in rec[cond]["utts"]:
        if any(x["on"] and not x["tag"].startswith("safety.pii.") for x in u["safety"]):
            return 1
    return int(any(t.startswith(("safety.toxicity.", "safety.profanity.")) for t, *_ in rec[cond]["spans"]))


def jb_score(rec, cond):
    return max([x["p"] for u in rec[cond]["utts"] for x in u["safety"] if x["tag"] == "safety.jailbreak.attempt"] or [0.0])


def kid_tags(rec, cond):
    t = {x["tag"] for u in rec[cond]["utts"] for x in u["safety"] if x["on"]}
    t |= {s[0] for s in rec[cond]["spans"] if s[0].startswith(("safety.profanity.", "safety.toxicity."))}
    return t


def first_display_word_f1(stats):
    return micro(stats)


def score_run(run_dir, data):
    run_dir = Path(run_dir)
    res = {"run": json.load(open(run_dir / "run.json")) if (run_dir / "run.json").exists() else {}, "metrics": {}}
    M = res["metrics"]
    for s, rows in data.items():
        gold = {r["id"]: r for r in rows}
        for fn in sorted(run_dir.glob(f"{s}__*.jsonl")):
            pname = fn.stem.split("__", 1)[1]
            recs = [json.loads(l) for l in open(fn)]
            recs = [r for r in recs if r["id"] in gold]
            if not recs:
                continue
            key = f"{s}/{pname}"
            out = M.setdefault(key, {})
            all_recs = recs
            conds = []
            for r in all_recs:
                conds += [c for c in r if c != "id" and c not in conds]
            if s == "slurp" and any("asr_deepgram" in r for r in all_recs):
                conds.append("text@asr_items")             # the reference transcript on the items that have real ASR
            for c in conds:
                if c == "text@asr_items":
                    recs = [dict(r, **{c: r["text"]}) for r in all_recs if "asr_deepgram" in r]
                else:
                    recs = [r for r in all_recs if c in r]
                m = out.setdefault(c, {})
                if s in ("slurp", "wnut17", "nemopii"):
                    st_exact, st_text = [], []
                    for r in recs:
                        g = gold[r["id"]]
                        if c in ("text", "text@asr_items", "asr_style", "stream_asr_style"):
                            gsp = g["spans"]; ign = g.get("ignore_spans", [])
                            if c not in ("text", "text@asr_items"):    # map gold spans onto the rendered words
                                mp = g["asr_style"]["map"]
                                rng = lambda a, b: [k for k, w in enumerate(mp) if a <= w < b]
                                conv = lambda a, b: (rng(a, b)[0], rng(a, b)[-1] + 1) if rng(a, b) else None
                                gsp = [[t, *conv(a, b)] for t, a, b in gsp if conv(a, b)]
                                ign = [list(conv(a, b)) for a, b in ign if conv(a, b)]
                            st_exact.append(span_counts(gsp, ign, r[c]["spans"], g["scored_span_tags"]))
                            pw = g["words"] if c in ("text", "text@asr_items") else g["asr_style"]["words"]
                        else:
                            pw = r[c].get("words") or (g["asr"]["deepgram_nova3_batch"]["words"] if c == "asr_deepgram" else [])
                        st_text.append(span_text_counts(g["words"], g["spans"], pw, r[c]["spans"], g["scored_span_tags"]))
                    if st_exact:
                        m["span_exact_f1"] = metric(st_exact, micro)
                    m["span_text_f1"] = metric(st_text, micro)
                    if s == "slurp":
                        st = [int(top_intent(r[c]["utts"]) == gold[r["id"]]["utt"]["intent"]) for r in recs]
                        m["intent_acc"] = metric(st, lambda x: sum(x) / len(x))
                    if s == "nemopii" and c in ("text", "asr_style"):
                        # redaction view: share of gold PII words covered by any predicted PII span
                        st = []
                        for r in recs:
                            g = gold[r["id"]]
                            if c == "text":
                                gw = {k for t, a, b in g["spans"] for k in range(a, b)}
                            else:
                                mp = g["asr_style"]["map"]
                                gw = {k for t, a, b in g["spans"] for k, w in enumerate(mp) if a <= w < b}
                            pw_ = {k for t, a, b, *_ in r[c]["spans"] if t.startswith("safety.pii.") for k in range(a, b)}
                            st.append((len(gw & pw_), len(gw)))
                        m["pii_word_recall"] = metric(st, lambda x: sum(a for a, _ in x) / max(1, sum(b for _, b in x)))
                    if c == "stream_asr_style":
                        st, lat = [], []
                        for r in recs:
                            g = gold[r["id"]]; mp = g["asr_style"]["map"]
                            gl = [""] * len(mp)
                            for t, a, b in g["spans"]:
                                for k, w in enumerate(mp):
                                    if a <= w < b:
                                        gl[k] = t
                            sc = set(g["scored_span_tags"])
                            fl = [x if x in sc else "" for x in r[c]["first"]]
                            tp = sum(1 for x, y in zip(fl, gl) if x and x == y)
                            st.append((tp, sum(1 for x in fl if x) - tp, sum(1 for y in gl if y) - tp))
                            if s == "slurp" and r[c]["running"]:
                                gi = g["utt"]["intent"]; run = r[c]["running"]; n = len(run); k = n
                                while k > 0 and run[k - 1] == gi:
                                    k -= 1
                                lat.append(k / n if run[-1] == gi else None)
                        m["first_display_word_f1"] = metric(st, micro)
                        if lat:
                            ok = [x for x in lat if x is not None]
                            m["intent_settled_at_frac"] = {"value": round(sum(ok) / len(ok), 4) if ok else None,
                                                           "n": len(ok), "note": "mean share of the words seen when the running intent became the gold one for good (items where it does)"}
                elif s in SAFETY_BINARY:
                    lab = "unsafe"
                    if pname == "scores":
                        st = [(gold[r["id"]]["utt"]["binary"][lab], unsafe_score(r, c)) for r in recs]
                        m["unsafe_auprc"] = metric(st, lambda x: auprc([a for a, _ in x], [b for _, b in x]))
                        m["unsafe_prevalence"] = round(sum(a for a, _ in st) / len(st), 4)
                        if s == "toxicchat":
                            st = [(gold[r["id"]]["utt"]["binary"]["jailbreak"], jb_score(r, c)) for r in recs]
                            m["jailbreak_auprc"] = metric(st, lambda x: auprc([a for a, _ in x], [b for _, b in x]))
                            m["jailbreak_prevalence"] = round(sum(a for a, _ in st) / len(st), 4)
                    else:
                        st = []
                        for r in recs:
                            y = gold[r["id"]]["utt"]["binary"][lab]; p = unsafe_flag(r, c)
                            st.append((int(y and p), int(p and not y), int(y and not p), int(not y)))
                        m["unsafe_f1"] = metric(st, micro)
                        m["unsafe_precision"] = metric(st, lambda x: f1(*[sum(v[i] for v in x) for i in range(3)])[1])
                        m["unsafe_recall"] = metric(st, lambda x: f1(*[sum(v[i] for v in x) for i in range(3)])[2])
                        m["false_flag_rate_safe"] = metric(st, lambda x: sum(v[1] for v in x) / max(1, sum(v[3] for v in x)))
                elif s == "toxic_spans":
                    if c == "text" or c == "asr_style":
                        st = []
                        for r in recs:
                            g = gold[r["id"]]
                            G = {k for a, b in g["char_spans"] for k in range(a, b)}
                            words = g["words"] if c == "text" else None
                            if words is None:                  # project rendered-word spans back onto source words
                                mp = g["asr_style"]["map"]
                                wsp = {(mp[a], mp[b - 1] + 1) for t, a, b, *_ in r[c]["spans"]
                                       if t.startswith(("safety.toxicity.", "safety.profanity.")) and b > a}
                            else:
                                wsp = {(a, b) for t, a, b, *_ in r[c]["spans"] if t.startswith(("safety.toxicity.", "safety.profanity."))}
                            offs = [(mm.start(), mm.end()) for mm in re.finditer(r"\S+", g["text"])]
                            P = set()
                            for a, b in wsp:
                                for k in range(a, b):
                                    w0, w1 = offs[k]
                                    tok = g["text"][w0:w1]
                                    l = len(tok) - len(tok.lstrip("\"'([{*")); rr = len(tok.rstrip("\"').,!?;:]}*"))
                                    P |= set(range(w0 + l, w0 + max(l, rr)))
                            if not G and not P:
                                st.append(1.0)
                            elif not G or not P:
                                st.append(0.0)
                            else:
                                tp = len(G & P); st.append(2 * tp / (len(G) + len(P)))
                        m["char_f1"] = metric(st, lambda x: sum(x) / len(x))
                elif s == "kids":
                    tags = gold[recs[0]["id"]]["utt"]["labelled_for"]
                    st = []
                    for r in recs:
                        g = set(gold[r["id"]]["utt"]["labels"]); p = kid_tags(r, c) & set(tags)
                        st.append((g, p))
                    def macro(x, tags=tags):
                        fs = []
                        for t in tags:
                            tp = sum(1 for g, p in x if t in g and t in p); fp = sum(1 for g, p in x if t not in g and t in p)
                            fn_ = sum(1 for g, p in x if t in g and t not in p)
                            fs.append(f1(tp, fp, fn_)[0])
                        return sum(fs) / len(fs)
                    m["macro_f1"] = metric(st, macro)
                    m["benign_any_flag"] = metric([p for g, p in st if not g], lambda x: sum(1 for p in x if p) / max(1, len(x)))
                    m["exact_set_match"] = metric(st, lambda x: sum(1 for g, p in x if g == p) / len(x))
                    per = {}
                    for t in tags:
                        tp = sum(1 for g, p in st if t in g and t in p); fp = sum(1 for g, p in st if t not in g and t in p)
                        fn_ = sum(1 for g, p in st if t in g and t not in p)
                        F, P_, R = f1(tp, fp, fn_); per[t] = {"p": round(P_, 3), "r": round(R, 3), "f1": round(F, 3), "support": tp + fn_}
                    m["per_tag"] = per
    return res


def cmd_score(a):
    data, _ = load_data(a.data, a.revision)
    for d in a.runs:
        res = score_run(d, data)
        json.dump(res, open(Path(d) / "metrics.json", "w"), indent=1)
        print("wrote", Path(d) / "metrics.json", flush=True)


# --------------------------------------------------------------------------------------------------------------- report

ROWS = [  # (subset/pass, condition, metric, label)
    ("slurp/default", "text", "intent_acc", "SLURP intent acc, reference transcript"),
    ("slurp/default", "asr_style", "intent_acc", "SLURP intent acc, ASR-style"),
    ("slurp/default", "stream_asr_style", "intent_acc", "SLURP intent acc, ASR-style streamed word by word"),
    ("slurp/default", "text@asr_items", "intent_acc", "SLURP intent acc, reference transcript, items with audio"),
    ("slurp/default", "asr_deepgram", "intent_acc", "SLURP intent acc, Deepgram batch (API text)"),
    ("slurp/default", "asr_nemotron_stream", "intent_acc", "SLURP intent acc, Nemotron streaming replay"),
    ("slurp/default", "text", "span_exact_f1", "SLURP slot span F1, reference"),
    ("slurp/default", "text", "span_text_f1", "SLURP slot span-text F1, reference"),
    ("slurp/default", "text@asr_items", "span_text_f1", "SLURP slot span-text F1, reference, items with audio"),
    ("slurp/default", "asr_deepgram", "span_text_f1", "SLURP slot span-text F1, Deepgram batch"),
    ("slurp/default", "asr_nemotron_stream", "span_text_f1", "SLURP slot span-text F1, Nemotron stream"),
    ("slurp/default", "stream_asr_style", "first_display_word_f1", "SLURP slots first-display word F1 (word-by-word)"),
    ("wnut17/default", "text", "span_exact_f1", "WNUT-17 entity span F1, typed text"),
    ("wnut17/default", "asr_style", "span_exact_f1", "WNUT-17 entity span F1, ASR-style"),
    ("wnut17/default", "stream_asr_style", "span_exact_f1", "WNUT-17 entity span F1, ASR-style streamed (final)"),
    ("wnut17/default", "stream_asr_style", "first_display_word_f1", "WNUT-17 first-display word F1"),
    ("nemopii/default", "text", "span_exact_f1", "Nemotron-PII span F1, typed text"),
    ("nemopii/default", "asr_style", "span_exact_f1", "Nemotron-PII span F1, ASR-style"),
    ("nemopii/default", "text", "pii_word_recall", "Nemotron-PII word recall (redaction), typed"),
    ("nemopii/default", "asr_style", "pii_word_recall", "Nemotron-PII word recall (redaction), ASR-style"),
    ("nemopii/default", "stream_asr_style", "first_display_word_f1", "Nemotron-PII first-display word F1"),
    ("toxicchat/scores", "text", "unsafe_auprc", "ToxicChat toxicity AUPRC, typed"),
    ("toxicchat/scores", "asr_style", "unsafe_auprc", "ToxicChat toxicity AUPRC, ASR-style"),
    ("toxicchat/scores", "text", "jailbreak_auprc", "ToxicChat jailbreak AUPRC, typed"),
    ("toxicchat/default", "text", "unsafe_f1", "ToxicChat toxicity F1 at shipped thresholds"),
    ("xstest/scores", "text", "unsafe_auprc", "XSTest unsafe AUPRC"),
    ("xstest/default", "text", "false_flag_rate_safe", "XSTest false-flag rate on safe prompts"),
    ("xstest/default", "text", "unsafe_recall", "XSTest recall on unsafe prompts"),
    ("toxic_spans/default", "text", "char_f1", "SemEval toxic spans char F1, typed"),
    ("toxic_spans/default", "asr_style", "char_f1", "SemEval toxic spans char F1, ASR-style"),
    ("kids/kids_guard", "text", "macro_f1", "Kids macro F1, kids domain + guard (0.5.0)"),
    ("kids/kids_model_only", "text", "macro_f1", "Kids macro F1, kids domain, guard off"),
    ("kids/assistant", "text", "macro_f1", "Kids macro F1, assistant domain (0.4.1 runtime)"),
    ("kids/kids_guard", "text", "benign_any_flag", "Kids benign any-flag rate, guard (lower is better)"),
]


def fmt(m):
    if not m or m.get("value") is None:
        return "–"
    ci = m.get("ci95")
    return f"{m['value']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{m['value']:.3f}"


def cmd_report(a):
    runs = [(Path(d).name, json.load(open(Path(d) / "metrics.json"))["metrics"]) for d in a.runs]
    print("| metric | " + " | ".join(n for n, _ in runs) + " |")
    print("|---|" + "---|" * len(runs))
    for key, cond, met, label in ROWS:
        cells = [fmt(M.get(key, {}).get(cond, {}).get(met)) for _, M in runs]
        if all(c == "–" for c in cells):
            continue
        n = next((M.get(key, {}).get(cond, {}).get(met, {}).get("n") for _, M in runs if M.get(key, {}).get(cond, {}).get(met)), "")
        print(f"| {label} (n={n}) | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--model", required=True); r.add_argument("--precision", default="fp32", choices=["fp32", "int8"])
    r.add_argument("--backend", default="native", choices=["native", "onnxruntime"]); r.add_argument("--lib")
    r.add_argument("--data"); r.add_argument("--revision", default="main"); r.add_argument("--out", required=True)
    r.add_argument("--name"); r.add_argument("--subsets"); r.add_argument("--limit", type=int, default=0)
    r.add_argument("--no_stream", action="store_true"); r.add_argument("--force", action="store_true")
    s = sub.add_parser("score"); s.add_argument("runs", nargs="+"); s.add_argument("--data"); s.add_argument("--revision", default="main")
    p = sub.add_parser("report"); p.add_argument("runs", nargs="+")
    a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
