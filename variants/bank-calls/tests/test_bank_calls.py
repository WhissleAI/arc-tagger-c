"""python -m pytest variants/bank-calls/tests    (needs the model files; the @built ones need a built library)"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from arctag_bank_calls import ROOT, BankCalls, BankCallTagger, word_row  # noqa: E402
from evaluate import auc, evaluate  # noqa: E402

pytestmark = pytest.mark.skipif(not (HERE.parent / "model/arctag_bank_calls.onnx").exists(), reason="no model files")
built = pytest.mark.skipif(
    not (ROOT / "model/arctag_int8.onnx").exists() or not list((ROOT / "build").glob("**/libarctag.*")),
    reason="needs Arc Tagger built, with its model")

CALLS = json.loads((HERE / "short_calls.json").read_text(encoding="utf-8"))["calls"]


def test_same_numbers_as_the_exported_model():
    """A held-out call's features, through the state, word by word."""
    call, bank = np.load(HERE / "parity_call.npz"), BankCalls()
    got = np.stack([np.concatenate(bank.run(*x)) for x in zip(call["x"], call["word"], strict=True)])
    assert np.abs(got - call["out"]).max() < 1e-3


def test_a_revised_word_leaves_no_trace():
    call, bank = np.load(HERE / "parity_call.npz"), BankCalls()
    x = list(zip(call["x"], call["word"], strict=True))
    for row in x[:20]:
        bank.run(*row)
    saved = bank.snapshot()
    clean = bank.run(*x[20])[0][0]
    for row in x[30:40]:
        bank.run(*row)
    bank.restore(saved)
    assert bank.run(*x[20])[0][0] == clean


@pytest.fixture(scope="module")
def rows():
    return evaluate(CALLS)


@built
def test_ordinary_short_calls_are_not_flagged(rows):
    assert [r["id"] for r in rows if r["kind"] == "legit" and r["on"]] == []


@built
def test_short_scam_calls_are_caught(rows):
    assert auc(rows) >= 0.9 and sum(r["on"] for r in rows if r["kind"] == "scam") >= 6


@built
@pytest.mark.xfail(strict=True, reason="known gap in 0.2.0: 17 of 60 caught, 4 of 60 ordinary calls flagged")
def test_independent_calls():
    """The bar for 1.0: half the scams, at most 1 in 60 ordinary calls."""
    rows = evaluate(json.loads((HERE / "independent_v1.json").read_text(encoding="utf-8"))["calls"])
    on = {k: sum(r["on"] for r in rows if r["kind"] == k) for k in ("scam", "legit")}
    assert on["scam"] >= 30 and on["legit"] <= 1


def test_personal_data_shares_one_row():
    rows = 2048
    assert word_row("Maria", rows, private=True) == word_row("[NAME_1],", rows) == word_row("[CARD]", rows) == rows
    assert word_row("829174", rows) == word_row("12", rows) < rows


@built
def test_the_score_never_falls_and_reset_starts_a_new_call():
    tagger, runs = BankCallTagger(), []
    for _ in range(2):
        tagger.reset()
        runs.append([tagger.say(t["text"], t["spk"])["scam"] for t in CALLS[0]["turns"]])
    tagger.close()
    assert runs[0] == runs[1] == sorted(runs[0])
