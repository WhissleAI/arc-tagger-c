# Arc Tagger: bank calls (preview)

An add-on to Arc Tagger for calls to a bank. Arc reads each word. The add-on reads Arc's read-outs, never the words,
and keeps a running scam score for the whole call. It has 94k parameters in a 0.4 MB file, and adds about 0.1 ms per
word. It needs `numpy` and `onnxruntime`, not PyTorch.

**This is a preview. Don't use it on its own to flag or block anyone.** It works on long calls like its training data,
and misses short ones (below).

## Use

Build the library and fetch Arc's model first (see the [main README](../../README.md)). The add-on's own files go in
`variants/bank-calls/model/`. They are not in git.

```bash
pip install numpy onnxruntime
python variants/bank-calls/arctag_bank_calls.py call.txt    # lines like "caller: ..." and "agent: ..."
```

In Python, `BankCallTagger` runs Arc and the add-on together. `BankCalls` is the add-on alone, for code that already
runs Arc, with `snapshot` and `restore` for words that speech recognition revises. Use the `contact_center` config:
the add-on was trained on its output. Redaction can stay on.

| output | meaning |
|---|---|
| `scam` | highest score so far in the call, 0 to 1 |
| `scam_on` | `scam` reached the threshold, 0.987 |
| `flow`, `distress` | **experimental**: the caller's need, and none / upset / crisis. No better than a linear model on Arc's tags. Never use `crisis` for safety: its test set had one example |

## Results

| test | scam calls caught | ordinary calls flagged | AUC |
|---|---|---|---|
| 88 held-out synthetic calls | 31 of 40 | 1 of 48 | 0.98 |
| of those, calls to a bank | 17 of 25 | 1 of 38 | |
| **16 short calls, written separately** ([tests/short_calls.json](tests/short_calls.json)) | **0 of 8** | 0 of 8 | 0.58 |

- **The first row flatters the model.** Its calls came from the same generator as the training calls. Scam calls there
  are also longer: word count alone gives an AUC of 0.72.
- **It is late.** From the first 75 words of the held-out calls it catches 1 of 40 scams. From the first 150, 12 of 40.
- **Not tested** on recorded calls, real customers, accents or languages other than English.

`python evaluate.py FILE` scores any labelled calls. Never train on, or tune to, `short_calls.json`.

## Before 1.0

1. A larger test set from outside the generator: short calls, real speech recognition output, balanced length.
2. Short scam calls in training, and ordinary calls as long as the scam ones.
3. The known-gap test in `tests/` passing. It is marked as an expected failure, and breaks the build once it passes.
