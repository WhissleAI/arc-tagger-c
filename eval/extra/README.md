# Extra evaluation scripts (Dec 2026)

These are the scripts behind the extra Arc Tagger (1step Text Tagger) results reported in December 2026, beyond the card
benchmarks in `eval/arctag_eval.py`. They are committed **as they were run**, so the exact numbers can be reproduced and
re-run on a new model version.

- **Paths:** the scripts expect the folder layout described in each section. Set the paths at the top of each script
  if your layout differs.
- **Not a single command yet:** turning this into one `run_eval.sh <version>` command is a follow-up.
- **Hardware:** everything is CPU only, with no GPU. The Mac is an Apple M4 MacBook Air (24 GB). windbuster is an AMD
  Threadripper 2970WX (48 cores, AVX2, no VNNI), run with `taskset` and `nice -n 19`, using at most 16 cores.
- **Data:** no test-set text, audio, model files or local notes are in this folder.

## Versions used

| item | version |
|---|---|
| Arc Tagger / 1step Text Tagger | v0.6.0 int8 (calibrated heads), native backend, `libarctag` from this repo |
| test set | `WhissleAI/arc-tagger-test-v1` (now `1step-text-eval`), 12,554 rows; v1.3 (40,281 labelled rows) for `text_eval_v13/` |
| scorer | `eval/arctag_eval.py` after PR #17 (every label shown on a word is kept) |
| Arc Large | `WhissleAI/arc-transcriber` `large/` v2.1 int8 (now `1step-omni-tagger`), `libarc` 1.8.1 (text) / 1.8.1 + ONNX Runtime 1.23.2 (audio) |
| Omni Tagger Mini | `1step-omni-tagger` `mini/` 2.1.0, `libarc` 1.8.5 (built without ONNX Runtime) |
| Python env | torch 2.11, transformers 5.19 (windbuster `emotts` env); onnxruntime 1.32 for `fair_speed/` |

## What each folder reproduces

| folder | result | main scripts | reference numbers (v0.6.0) |
|---|---|---|---|
| `baselines/` | the comparison with 10 other models on the same test set: char leak, P / R / F1, paired 95% bootstrap CIs, overlap check | `run_baselines.py`, `run_baselines2.py`, `compare.py`, `paired_ci.py`, `confidence_leak.py`, `name_leaks.py`, `contam_intent.py` | speech-style char leak: Arc 14.5%, Presidio 23.9%, GLiNER 28.7%; ToxicChat jailbreak AUPRC 0.52 vs 0.39 (ProtectAI) |
| `streaming/` | word-by-word (streaming) comparison: every model re-run on the words so far after each word; JailbreakBench early detection | `arc_night.py`, `comp_night.py`, `score_night.py`, `stream_labels.py`, `jbb_run.py`, `jbb_score.py`, `run_night.sh` | |
| `name_policy_reaction/` | name policy (also hide `entity.mention.person`) and reaction time in live speech (150 words per minute) | `beyond.py`, `stream_mask.py`, `run.sh` | char leak 14.5% → 8.3%; 84% of private words hidden as they are said (90% with the policy) |
| `fair_speed/` | speed with every other model compressed the same way (ONNX Runtime dynamic int8), 1 thread, CPU ms | `fair.py`, `fair_score.py`, `run_fair.sh`, `run_windbuster.sh` | Mac: Arc 15 ms per 120 words vs 60–88 ms; windbuster: 42 ms vs ~430 ms |
| `public_safety/` | public safety benchmarks (Jev-paper protocol): ToxicChat, OpenAI Moderation, ToxiGen, prompt injection, JailbreakBench | `arc_feats_v060.py`, `arc_c_scores.py`, `base_new.py`, `score_v060.py`, `score_gaps.py` | |
| `new_models/` | Arc Large (text mode) and Cisco `pii-scanner` on the same test set | `run_arc_large.py`, `run_cisco.py`, `score_new.py`, `*_all.sh` | SLURP intent: Arc Large 76.6% vs 63.0%; numbers / IDs leak, speech-style: Arc 0.1%, Cisco 4.9% |
| `two_step_audio/` | 2-step (recogniser → tagger) vs 1-step (Arc Large on audio) on the test set's 759 SLURP headset clips | `run_large_audio.py`, `arct_on_large.py`, `score_twostep.py` | intent: 1-step 51.1%, Deepgram → Arc 46.1%; slot F1: 0.150 vs 0.353 |
| `text_eval_v13/` | 1step-text-eval v1.3 (40,281 rows): Omni Tagger Mini, text input; Text Tagger with the set's own `eval/run_arctag.py` | `run_mini_text.py`, `run_overnight.sh` | Text Tagger asr_style AP matches the set's published scores on 13/16 categories (the other 3 gained rows in v1.3) |

## Commands

The working folder on windbuster was `~/workspace/arc_eval/` with `testset/` (the test set), `model/` (v0.6.0),
`runs/` and `out/`. The Mac used `~/arc_eval_local/` with the same sub-folders.

**Card benchmarks and the fixed scorer** (this repo):

```bash
python eval/arctag_eval.py run --model model --out runs/int8 && python eval/arctag_eval.py score runs/int8
```

**Name policy and reaction time:**

```bash
cd name_policy_reaction && ./run.sh        # writes beyond.json
```

**Fair speed:**

```bash
cd fair_speed && ./run_fair.sh             # Mac
./run_windbuster.sh                        # windbuster: one core, nice 19
python fair_score.py                       # accuracy after int8
```

**Arc Large and Cisco (text):**

```bash
cd new_models
./run_arc_large_all.sh                     # 8 workers; needs ARC_LIB=<arc_transcriber>/c/build/libarc.so
./run_cisco_all.sh                         # trust_remote_code model; code reviewed (imports torch / transformers only)
python score_new.py                        # run from the folder holding runs/mac_int8/ -> new_scores.json
```

**2-step vs 1-step audio:**

- The SLURP headset clips listed in the test set's `asr.recording` field come from the SLURP release. That audio is
  CC BY-NC 4.0; the Hugging Face mirror `marcel-gohsen/slurp` has the same files.
- Arc Tagger's Deepgram and Nemotron transcripts come from `arctag_eval.py run --subsets slurp`.

```bash
cd two_step_audio
ARC_LIB=<arc_transcriber built with ARC_ORT>/c/build/nft2/libarc.so python run_large_audio.py W 8 out_audio   # W = 0..7
python arct_on_large.py && python score_twostep.py                                                            # from eval/
```

**1step-text-eval v1.3:**

```bash
python <text_eval>/eval/run_arctag.py --repo arc-tagger-c --lib build/libarctag.so --model model --data <text_eval> --cond asr_style --jobs 4 --out tt060__asr_style.jsonl
ARC_LIB=... PYTHONPATH=<arc_transcriber>/bindings/python python text_eval_v13/run_mini_text.py <mini> <text_eval> asr_style mini.jsonl --jobs 4
python <text_eval>/eval/stream_eval.py score --data <text_eval> --pred tt060__asr_style.jsonl --out score.json
```

## Notes

- **Mini on text:** Mini has no word-by-word mode for text, so its "streaming" scores re-run `tag_text` on the words
  so far after each word. Rows longer than 150 words are re-run every 5th word. Its scores are raw probabilities,
  because Mini is not calibrated yet.
- **Category map for Arc Large and Mini:** set before scoring, mirroring `run_arctag.py`'s `CATS`.
- **Licences:** `arc-transcriber` / `1step-omni-tagger` and the SLURP audio are non-commercial (CC BY-NC 4.0).
