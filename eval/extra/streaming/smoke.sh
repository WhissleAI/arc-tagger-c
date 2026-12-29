#!/bin/bash
cd ~/arc_eval_local; S=night/smoke; mkdir -p $S/td/data; head -3 night/data/latency_texts.jsonl > $S/lat3.jsonl
for s in nemopii toxicchat slurp wnut17 xstest; do head -3 testset/data/$s.jsonl > $S/td/data/$s.jsonl; done
PY="venv_base/bin/python -W ignore -I"; export NIGHT_DATA=$S/td/data
$PY analysis/arc_night.py lat $S/lat3.jsonl $S/arc_lat.json 1 2>&1 | tail -1
for m in labels:slurp labels:wnut17 safety:toxicchat; do $PY analysis/arc_night.py ${m%%:*} ${m##*:} $S/arc_${m%%:*}_${m##*:}.jsonl 4 2>&1 | tail -1; done
for k in presidio gliner_pii; do rm -f $S/${k}_pfx.jsonl; $PY analysis/comp_night.py $k pfx nemopii $S/${k}_pfx.jsonl 2 2>&1 | tail -1; done
rm -f $S/detox_original_pfx.jsonl; $PY analysis/comp_night.py detox_original pfx toxicchat $S/detox_original_pfx.jsonl 2 2>&1 | tail -1
for k in spacy intent_bert gliner; do $PY analysis/comp_night.py $k lat $S/lat3.jsonl $S/${k}_lat.json 1 2>&1 | tail -1; done
