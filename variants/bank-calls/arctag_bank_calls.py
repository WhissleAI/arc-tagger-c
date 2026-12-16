"""Arc Tagger for bank calls: a running scam score for the whole call, updated on every word.

Arc Tagger reads each word. This small add-on reads Arc's output and a learned table of words,
and keeps one state per call. Needs numpy and onnxruntime.

    from arctag_bank_calls import BankCallTagger

    tagger = BankCallTagger()                       # libarctag and ./model of this checkout
    tagger.say("Thanks for calling. How can I help?", speaker="agent")
    out = tagger.say("A man says my money is at risk. He told me to move it.", speaker="caller")
    out["scam"], out["scam_on"]                     # 0..1, and whether it crossed the threshold
    tagger.reset()                                  # next call

    python arctag_bank_calls.py call.txt            # lines like "caller: ..." and "agent: ..."

Already running Arc yourself? Use ``BankCalls``: push one word, ``poll()``, and hand it the word and
the update. Personal data is never looked up: a word Arc marks as such, or one you already masked
(``[NAME]``), counts only as "personal data".
When speech recognition revises words, ``restore`` the ``snapshot`` taken before them and step again.
"""

from __future__ import annotations

import json
import math
import re
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

FAMILIES = ("intent", "act", "safety", "emotion", "valence", "role")
CALIBRATED = ("toxicity", "jailbreak", "unsafe")
SPEAKERS = ("caller", "agent", "scammer", "victim")  # + "other"
SPAN_GROUPS = {
    # one flag per PII type, then coarse groups
    "pii.phone_number": ("safety.pii.phone_number",),
    "pii.email": ("safety.pii.email",),
    "pii.street_address": ("safety.pii.street_address",),
    "pii.private_name": ("safety.pii.private_name",),
    "pii.card_account_number": ("safety.pii.card_account_number",),
    "pii.gov_id": ("safety.pii.gov_id",),
    "pii.url_handle": ("safety.pii.url_handle",),
    "pii.date_of_birth": ("safety.pii.date_of_birth",),
    "pii.public_contact": ("safety.pii.public_contact",),
    "pii.request": ("safety.pii.request",),
    "pii.leak": ("safety.pii.leak",),
    "number.id_pii": ("entity.number.id_pii",),
    "number.money": ("entity.number.money",),
    "profanity": ("safety.profanity.",),
    "toxicity": ("safety.toxicity.",),
    "number": ("entity.number.", "entity.numeral"),
    "entity": ("entity.mention.",),
}
EVENTS = ("speaker.change", "discourse.interruption", "discourse.turn_yield",
          "discourse.assistant.command_complete", "content.story_start")


class Featurizer:
    """Stateful: keeps Arc's span list and the position in the turn. Cheap to snapshot."""

    def __init__(self, vocab: dict):
        self.vocab = vocab
        self.index: dict[str, int] = {}
        names: list[str] = []
        for f in FAMILIES:
            for t in vocab["families"][f]:
                self.index[f + "|" + t] = len(names)
                names.append(t)
        self.n_tags = len(names)
        names += ["calibrated." + c for c in CALIBRATED]
        names += ["span." + g for g in SPAN_GROUPS]
        names += ["event." + e for e in EVENTS]
        names += ["spk." + s for s in vocab["speakers"]]
        names += ["pos.lin", "pos.log", "turn.log", "turn_end", "readout_closed"]
        self.names = names
        self.dim = len(names)
        self._o_cal = self.n_tags
        self._o_span = self._o_cal + len(CALIBRATED)
        self._o_ev = self._o_span + len(SPAN_GROUPS)
        self._o_spk = self._o_ev + len(EVENTS)
        self._o_pos = self._o_spk + len(vocab["speakers"])
        self.unknown_tags: set[str] = set()
        self.reset()

    # -- state ------------------------------------------------------------------------------
    def reset(self):
        self.spans: list[tuple[str, int, int]] = []  # (type, start, end); text never kept
        self.pos = 0          # words already seen in the current turn
        self.turn = 0         # turns closed so far
        self.last_readout: dict | None = None

    def snapshot(self):
        return (list(self.spans), self.pos, self.turn, self.last_readout)

    def restore(self, s):
        spans, self.pos, self.turn, self.last_readout = s
        self.spans = list(spans)

    # -- one word ---------------------------------------------------------------------------
    def step(self, update: dict, word_index: int, speaker: str | None, turn_end: bool) -> np.ndarray:
        x = np.zeros(self.dim, dtype=np.float32)
        readout = update.get("current")
        closed = 0.0
        if not readout:
            utts = update.get("utterances") or []
            readout = utts[-1] if utts else self.last_readout
            closed = 1.0 if utts else 0.0
        if readout:
            self.last_readout = readout
            for f in FAMILIES:
                for e in readout.get(f) or []:
                    if not isinstance(e, dict):
                        continue
                    j = self.index.get(f + "|" + str(e.get("tag")))
                    if j is None:
                        self.unknown_tags.add(str(e.get("tag")))
                        continue
                    x[j] = float(e.get("p", 0.0))
            cal = readout.get("calibrated") or {}
            for i, c in enumerate(CALIBRATED):
                v = cal.get(c)
                if isinstance(v, dict):
                    x[self._o_cal + i] = float(v.get("p", 0.0))
        # spans: Arc sends the spans ending after a0; replace ours with end > a0
        a0 = int(update.get("a0", 0) or 0)
        if "spans" in update:
            self.spans = [s for s in self.spans if s[2] <= a0] + [
                (str(s.get("type", "")), int(s.get("start", 0)), int(s.get("end", 0)))
                for s in update.get("spans") or [] if isinstance(s, dict)]
        for typ, st, en in self.spans:
            if st <= word_index < en:
                for gi, (g, prefixes) in enumerate(SPAN_GROUPS.items()):
                    if any(typ == p or (p.endswith(".") and typ.startswith(p)) for p in prefixes):
                        x[self._o_span + gi] = 1.0
        for ev in update.get("events") or []:
            if isinstance(ev, dict) and int(ev.get("word", -1)) == word_index and ev.get("type") in EVENTS:
                x[self._o_ev + EVENTS.index(ev["type"])] = 1.0
        spk = speaker if speaker in SPEAKERS else "other"
        x[self._o_spk + self.vocab["speakers"].index(spk)] = 1.0
        o = self._o_pos
        x[o] = min(self.pos, 63) / 63.0
        x[o + 1] = math.log1p(self.pos) / math.log(256.0)
        x[o + 2] = math.log1p(self.turn) / math.log(64.0)
        x[o + 3] = 1.0 if turn_end else 0.0
        x[o + 4] = closed
        if turn_end:
            self.pos = 0
            self.turn += 1
        else:
            self.pos += 1
        return x


#: Features that say Arc marks this word as personal data.
PRIVATE = tuple("span." + g for g in SPAN_GROUPS if g.startswith("pii.") and g not in ("pii.request", "pii.leak"))


def word_row(word: str, rows: int, private: bool = False) -> int:
    """The word's row in the table: a hash, so the table lists no words. Personal data shares one row, and so do digits."""
    if private or re.fullmatch(r"\[[A-Z_\d]+\]\W*", word):
        return rows
    word = re.sub(r"\d+", "<d>", re.sub(r"[^\w']", "", word.lower()))
    return 1 + zlib.crc32(word.encode()) % (rows - 1) if word else 0


class BankCalls:
    """The add-on alone: one ``step`` per word, on the update Arc returned for that word."""

    def __init__(self, directory: str | Path = HERE / "model"):
        import onnxruntime as ort

        d = Path(directory)
        self.meta = json.loads((d / "arctag_bank_calls.json").read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._net = ort.InferenceSession(
            str(d / "arctag_bank_calls.onnx"), options, providers=["CPUExecutionProvider"])
        self.threshold = float(self.meta["threshold"])
        self.featurizer = Featurizer(self.meta["vocab"])
        if self.featurizer.names != self.meta["feature_names"]:
            raise RuntimeError("this code and the model file do not match")
        self._private = [self.featurizer.names.index(n) for n in PRIVATE]
        self.reset()

    def reset(self) -> None:
        """Start a new call (reset Arc too)."""
        self.featurizer.reset()
        self._state = np.zeros((1, self.meta["state_size"]), np.float32)
        self._max = 0.0

    def snapshot(self):
        """The whole state after this word. Nothing is changed in place, so keeping one is safe."""
        return self.featurizer.snapshot(), self._state, self._max

    def restore(self, snapshot) -> None:
        features, self._state, self._max = snapshot
        self.featurizer.restore(features)

    def run(self, x: np.ndarray, row: int):
        """One feature row and word row through the network, advancing the state: raw scam, flow, distress."""
        scam, flow, distress, self._state = self._net.run(None, {"x": x[None], "word": np.array([row], np.int64), "state": self._state})
        return scam[0], flow[0], distress[0]

    def step(self, word: str, update: dict, word_index: int, speaker: str | None, turn_end: bool) -> dict:
        """``scam`` is the highest score so far in the call. ``flow`` and ``distress`` are
        experimental (see README.md), and only set at the end of a caller's turn."""
        x = self.featurizer.step(update, word_index, speaker, turn_end)
        scam, flow, distress = self.run(x, word_row(word, self.meta["word_rows"], bool(x[self._private].any())))
        now = 1 / (1 + math.exp(-float(scam[0])))
        self._max = max(self._max, now)
        out = {"scam": self._max, "scam_now": now, "scam_on": self._max >= self.threshold,
               "flow": None, "flow_p": 0.0, "distress": None, "distress_p": 0.0}
        if turn_end and speaker != "agent":
            for name, logits in (("flow", flow), ("distress", distress)):
                p = np.exp(logits - logits.max())
                p /= p.sum()
                out[name], out[name + "_p"] = self.meta["labels"][name][int(p.argmax())], float(p.max())
        return out


class BankCallTagger:
    """Arc Tagger and the add-on together, for finished text. One object per call at a time."""

    def __init__(self, model_dir: str | Path = ROOT / "model", lib: str | Path | None = None,
                 directory: str | Path = HERE / "model"):
        sys.path.insert(0, str(ROOT / "demo"))
        from arctag_ffi import Handle, Lib, find_lib

        self.bank = BankCalls(directory)
        self.arc = Handle(Lib(find_lib(ROOT, lib)), model_dir)
        self.arc.apply_config(json.loads((ROOT / "configs/contact_center.json").read_text(encoding="utf-8")))
        self.words = 0

    def reset(self) -> None:
        self.arc.reset()
        self.bank.reset()
        self.words = 0

    def say(self, text: str, speaker: str = "caller") -> dict | None:
        """One turn. Returns the result after its last word, with Arc's read-out under ``arc``."""
        out, words = None, text.split()
        for i, word in enumerate(words):
            end = i == len(words) - 1
            self.arc.push({"words": [{"w": word, "spk": speaker}], "from": self.words, "endpoint": end})
            update = self.arc.poll()
            out = {**self.bank.step(word, update, self.words, speaker, end), "arc": update}
            self.words += 1
        return out

    def close(self) -> None:
        self.arc.close()


def main(path: str) -> None:
    tagger = BankCallTagger()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        speaker, _, text = line.partition(":")
        if text.strip():
            out = tagger.say(text, speaker.strip().lower())
            print(f"{out['scam']:.3f} {'SCAM' if out['scam_on'] else '    '}  {line.strip()}")
    tagger.close()


if __name__ == "__main__":
    main(sys.argv[1])
