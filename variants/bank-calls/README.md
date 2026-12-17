# Arc Tagger: bank calls (preview)

**Superseded by the [banking model](../../docs/BANKING.md), which has the score inside Arc Tagger.** On 200 new synthetic
calls this head caught 8 of 100 scams and flagged 17 of 100 ordinary calls: no better than chance.

A small extra head for calls to a bank. It reads Arc's output and the words, and keeps a running scam score for the
whole call. It has 127k parameters in a 0.5 MB file. It needs `numpy` and `onnxruntime`, not PyTorch.

**This is a preview. Don't use it to flag or block anyone.** On calls from an independent writer it misses most scams
(below).

## Use

Build the library and fetch Arc's model first (see the [main README](../../README.md)). The head's own files go in
`variants/bank-calls/model/`. They are not in git.

```bash
pip install numpy onnxruntime
python variants/bank-calls/arctag_bank_calls.py call.txt    # lines like "caller: ..." and "agent: ..."
```

In Python, `BankCallTagger` runs Arc and the head together. `BankCalls` is the head alone, for code that already runs
Arc, with `snapshot` and `restore` for words that speech recognition revises. Use the `contact_center` config: the head
was trained on its output.

**Personal data:** words Arc marks as personal data all count as one entry, "personal data". So do words you masked
first, such as `[NAME]`. Other words are looked up by hash, on this machine.

| output | meaning |
|---|---|
| `scam` | highest score so far in the call, 0 to 1 |
| `scam_on` | `scam` reached the threshold set on validation calls |
| `flow`, `distress` | **experimental**: the caller's need, and none / upset / crisis. Never use `crisis` for safety |

## Results

| test | scam calls caught | ordinary calls flagged | AUC |
|---|---|---|---|
| **120 independent calls** ([independent_v1](tests/independent_v1.json)) | **17 of 60** | **4 of 60** | **0.78** |
| of those, under 100 words | 6 of 36 | 1 of 36 | 0.79 |
| 16 short hand-written calls ([short_calls](tests/short_calls.json)) | 6 of 8 | 0 of 8 | 1.00 |
| 280 held-out calls from the training generator | 106 of 112 | 2 of 168 | |

- **Trust the first row.** Its writer never saw the training calls or the model, and call length is balanced. The last
  row shares a generator with training, so it flatters the model.
- **0.1.0** had an AUC of 0.48 on the independent calls, no better than chance.
- **Every call here is synthetic** and in English. Nothing has been tested on recorded calls or real customers.

`independent_v1` has also been used to compare designs, so a later version needs a new independent set for its headline
result. Never train on either file in `tests/`.

## Before 1.0

1. Training calls from several sources, not one generator.
2. A new independent test, with real speech recognition output.
3. Catch at least 30 of 60 independent scams while flagging at most 1 of 60 ordinary calls. The test for this is marked
   as an expected failure, and breaks the build once it passes.
