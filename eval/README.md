# Evaluation on arc-tagger-test-v1

`arctag_eval.py` runs a model through this library (the shared library, via ctypes) on the
[arc-tagger-test-v1](https://huggingface.co/datasets/WhissleAI/arc-tagger-test-v1) test set and scores it with the
protocol of the dataset card. It needs only the Python standard library; `huggingface_hub` is used to download the test
set when it is installed.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j     # builds build/libarctag.so (or .dylib / .dll)
./scripts/fetch_model.sh                                                    # -> ./model
pip install huggingface_hub                                                 # or download the dataset and pass --data DIR

python eval/arctag_eval.py run --model model --precision fp32 --out runs/fp32
python eval/arctag_eval.py run --model model --precision int8 --out runs/int8
python eval/arctag_eval.py score runs/fp32 runs/int8        # -> runs/*/metrics.json (95 % bootstrap CIs)
python eval/arctag_eval.py report runs/fp32 runs/int8       # Markdown table
```

`run` options: `--backend native|onnxruntime`, `--subsets slurp,kids,...`, `--limit N` (first N items per subset, for a
quick check), `--no_stream` (batch only), `--lib PATH`, `--data DIR`, `--revision` (dataset revision).

What `run` does per item (details in the dataset card):

| mode | how | conditions |
|---|---|---|
| batch | `arctag_tag_words`, the item as one utterance | `text`, `asr_style`, `asr_deepgram` (SLURP) |
| word-by-word stream | `arctag_push_words` one final word at a time, `arctag_poll` after each, endpoint at the end | `stream_asr_style` |
| live ASR replay | partial / final / endpoint messages of a streaming recogniser, revising from the first not-final word | `asr_nemotron_stream` (SLURP) |

Safety subsets get a second batch pass (`scores`) with `thr:safety.*@utt=0.0001`, so every safety tag's probability is
listed and AUPRC can be computed; flags are always taken from the pass at shipped thresholds. The `kids` subset runs
three ways: `kids` domain with the guard, `kids` domain without it, and the `assistant` domain.

A full run of all subsets takes about an hour on one core with the native backend (streaming polls dominate).
