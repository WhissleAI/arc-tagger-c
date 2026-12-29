#!/bin/bash
cd ~/arc_eval_local
for i in $(seq 1 1440); do pgrep -f "analysis/run_baselines.py" >/dev/null || break; sleep 15; done
for k in spacy bert_ner gliner intent_bert intent_xlmr; do venv_base/bin/python -W ignore analysis/run_baselines2.py $k testset baselines || echo "FAILED $k"; done > baselines/second.log 2>&1
grep -E "done|FAILED|Error|cannot" baselines/second.log | cut -c1-300; ls -la baselines
