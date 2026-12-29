#!/bin/bash
cd ~/arc_eval_local
PY=venv_base/bin/python
( for k in detox_original detox_unbiased snlp_roberta; do $PY -W ignore analysis/run_baselines.py $k testset baselines || echo "FAILED $k"; done > baselines/safety.log 2>&1 ) &
( for k in presidio gliner_pii; do $PY -W ignore analysis/run_baselines.py $k testset baselines || echo "FAILED $k"; done > baselines/pii.log 2>&1 ) &
wait
grep -hE "done|FAILED|Error" baselines/safety.log baselines/pii.log; wc -l baselines/*.jsonl; ls -la baselines
