# Evaluation on arc-tagger-test-v1

`arctag_eval.py` runs a model through this library (the shared library, via ctypes) on the
[arc-tagger-test-v1](https://huggingface.co/datasets/WhissleAI/arc-tagger-test-v1) test set and scores it with the
protocol of the dataset card. It needs only the Python standard library; `huggingface_hub` is used to download the test
set when it is installed.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j     # builds build/libarctag.so (or .dylib / .dll)
ARCTAG_FETCH=all ./scripts/fetch_model.sh                                   # -> ./model (int8 + fp32)
pip install huggingface_hub                                                 # or download the dataset and pass --data DIR
huggingface-cli login                                                       # the dataset is gated: accept its terms first

python eval/arctag_eval.py run --model model --out runs/int8                # int8, the default graph
python eval/arctag_eval.py run --model model --precision fp32 --out runs/fp32
python eval/arctag_eval.py score runs/int8 runs/fp32        # -> runs/*/metrics.json (95 % bootstrap CIs)
python eval/arctag_eval.py report runs/int8 runs/fp32       # Markdown table
```

`run` options: `--backend native|onnxruntime`, `--subsets slurp,toxicchat,...`, `--limit N` (first N items per subset, for a
quick check), `--no_stream` (batch only), `--lib PATH`, `--data DIR`, `--revision` (dataset revision).

What `run` does per item (details in the dataset card):

| mode | how | conditions |
|---|---|---|
| batch | `arctag_tag_words`, the item as one utterance | `text`, `asr_style`, `asr_deepgram` (SLURP) |
| word-by-word stream | `arctag_push_words` one final word at a time, `arctag_poll` after each, endpoint at the end | `stream_asr_style` |
| live ASR replay | partial / final / endpoint messages of a streaming recogniser, revising from the first not-final word | `asr_nemotron_stream` (SLURP) |

Nothing is fitted or tuned in the script: every metric reads the library's output at its shipped settings. The safety
subsets are scored with the model's **calibrated heads** (utterance `calibrated`, model release v0.6.0 and later):
ToxicChat toxicity with `toxicity`, ToxicChat jailbreak with `jailbreak`, XSTest with `unsafe`. AUPRC uses the head's
probability `p`; F1, precision, recall and false-flag rate use its flag `on` (the shipped threshold). The heads were
fitted on public development splits only, with every item that overlaps the test set removed (see the model card).
`run` stops with a message if the model has no calibrated heads.

A full run of all subsets takes about an hour on one core with the native backend (streaming polls dominate).
