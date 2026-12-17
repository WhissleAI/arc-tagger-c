# arc-tagger-c

A small C library, CLI tools and a server for **Arc Tagger**: a text-only streaming tagger (about 10 M parameters)
that tags words from any ASR, or plain text, as they arrive.

## What you get

- **Spans**: entities, numbers (dates, times, money, scores, IDs), PII (name, phone, email, address, card, gov id,
  DOB, handle), profanity and toxicity.
- **Per-word events**: turn yield, interruption, command complete, speaker change, legal rulings, meeting decisions and
  action items, sports plays.
- **Utterance read-outs**: intent, dialogue act, safety (scam, PII leak / request, threat, crisis, child safety,
  jailbreak), affect, speaker role, topic, content state.
- **Calibrated safety heads**: `toxicity`, `jailbreak` and `unsafe` per utterance, each a calibrated probability
  with a flag threshold, fitted on public development data.
- **Redaction**, per-vertical configs, and a kids / game guard layer.
- **CPU only, no dependencies**: the native C backend loads in under 200 ms and streams at a few ms per word.
  ONNX Runtime is an optional second backend.

284 tags across 10 read-outs. English only. Library 0.6.0, model release v0.6.0 (int8 by default).

## Quickstart

```bash
git clone https://github.com/WhissleAI/arc-tagger-c && cd arc-tagger-c
./scripts/download_onnxruntime.sh        # ONNX Runtime 1.20.1 (skip it and build with -DARCTAG_WITH_ORT=OFF)
HF_TOKEN=hf_... ./scripts/fetch_model.sh # gated repo: accept the terms on the model page; int8 -> ./model (ARCTAG_FETCH=all adds fp32)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure

./build/arctag_cli "Hi, this is Maria Lopez. My number is 555 867 5309."
./build/arctag_cli --redact mask "Email me at jo@example.com or call 415 555 0199."
```

The native backend is the default either way; ONNX Runtime is a second backend. Windows: run
`scripts/download_onnxruntime.ps1`, then the same CMake commands (MSVC).

```c
#include "arctag.h"
char err[256];
arctag_t *h = arctag_create("model", err, sizeof err);
arctag_set_option(h, "domain", "meeting");
char *json = arctag_tag_text(h, "Priya sends the numbers Friday.");
puts(json); arctag_free_str(json);
arctag_destroy(h);
```

## Model files

From the public Hugging Face repo [`WhissleAI/arc-tagger`](https://huggingface.co/WhissleAI/arc-tagger), folder
`onnx/`. `fetch_model.sh` checks every file against `SHA256SUMS`.

| file | what |
|---|---|
| `arctag_int8.onnx` | weight-only int8, 9.4 MB: **the default** (see [docs/int8.md](docs/int8.md)) |
| `arctag.onnx` | fp32 graph, 34 MB (optional: `ARCTAG_FETCH=all` or `fp32`) |
| `arctag_meta.json` | read-out columns, thresholds, calibrated heads, decoding constants |
| `tokenizer.json` | byte-level BPE tokenizer |

### Choose a model

| model | get it | load it |
|---|---|---|
| **standard** v0.6.0 | `./scripts/fetch_model.sh` (a Hugging Face token) | `-m model` |
| **banking** 0.7.0-preview | `ARCTAG_KEY=... ./scripts/fetch_banking.sh` (a key from Whissle) | `-m models/banking` |

Both work with this library, and you can keep both. The banking model has every standard tag, plus a running score
that the customer is being scammed. Its files are in this repository's releases, encrypted.
[docs/BANKING.md](docs/BANKING.md) has its use, results and limits.

Use the files of model release v0.6.0 with this library; `fetch_model.sh` fetches that tag by default. Older releases
load too, without the calibrated heads.

## Evaluation

[`eval/`](eval/README.md) scores a model through this library on the public test set
[`WhissleAI/arc-tagger-test-v1`](https://huggingface.co/datasets/WhissleAI/arc-tagger-test-v1), with nothing fitted in
the script. Results for v0.6.0 (int8) are on the [model card](https://huggingface.co/WhissleAI/arc-tagger).

## Documentation

| doc | covers |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | tools, C API, options, configs, redaction, output JSON |
| [docs/MODEL.md](docs/MODEL.md) | tags, how decoding works, limits, parity with the Python reference |
| [docs/BANKING.md](docs/BANKING.md) | the banking model: key, use, results, limits |
| [docs/int8.md](docs/int8.md) | int8 (default) vs fp32: accuracy, speed, memory |
| [eval/README.md](eval/README.md) | evaluation on arc-tagger-test-v1 |
| [docs/KIDS.md](docs/KIDS.md) | kids / game domain and the guard layer |
| [configs/](configs/README.md) | ready configs per vertical |
| [variants/bank-calls/](variants/bank-calls/README.md) | superseded by the banking model |
| [docs/README.md](docs/README.md) | all docs |

## Deployment

| where | folder | what |
|---|---|---|
| C / C++ apps | [include/arctag.h](include/arctag.h), [examples/](examples/README.md) | the library and example programs |
| Python | [python/](python/README.md), [demo/arctag_ffi.py](demo/arctag_ffi.py) | reference implementation and a ctypes binding |
| Browser demo | [demo/](demo/README.md) | type or speak, watch tags appear word by word |
| Hosted service | [deploy/](deploy/README.md) | `arctag-serve`: HTTP + WebSocket, distroless image |
| Cloud platforms | [deploy/platforms/](deploy/platforms/README.md) | SageMaker / AWS Marketplace, Snowflake, Hugging Face, NVIDIA NIM: status and checklists |
| With speech | [arc_transcriber](https://github.com/WhissleAI/arc_transcriber) | audio in, transcript + tags out (combined image) |

## Licence

Code (including this inference code) and model weights: CC BY-NC 4.0 plus the Whissle terms in [LICENSE](LICENSE),
non-commercial use only. Commercial use needs a separate written licence from Whissle Inc. (https://whissle.ai).
Third-party components keep their own licences: see [NOTICE](NOTICE).

## Links

- Model and model card: https://huggingface.co/WhissleAI/arc-tagger
- Arc Transcriber (speech to tagged text): https://github.com/WhissleAI/arc_transcriber
- SDKs: https://whissle.ai/sdks
