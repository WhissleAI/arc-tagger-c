#!/bin/bash
cd ~/arc_eval_local; PY="venv_base/bin/python -W ignore -I"; L=night/data/latency_texts.jsonl; O=fair/out; unset NIGHT_DATA
echo start $(date)
$PY analysis/arc_night.py lat $L $O/lat__arc.json 1 > $O/lat__arc.log 2>&1; echo arc $?
for k in detox_original detox_unbiased snlp_roberta intent_bert intent_xlmr bert_ner gliner gliner_pii; do
  $PY fair/fair.py lat $k $L $O/lat__${k}_int8.json > $O/lat__${k}_int8.log 2>&1; echo $k int8 $?
  $PY analysis/comp_night.py $k lat $L $O/lat__${k}_fp32.json 1 > $O/lat__${k}_fp32.log 2>&1; echo $k fp32 $?
done
echo timing done $(date)
for k in detox_original detox_unbiased snlp_roberta intent_bert intent_xlmr; do $PY fair/fair.py check $k $O/chk__${k}_int8.jsonl > $O/chk__$k.log 2>&1; echo chk $k $?; done
for k in bert_ner gliner gliner_pii; do
  NCHECK=600 $PY fair/fair.py check $k $O/chk__${k}_int8.jsonl > $O/chk__$k.log 2>&1
  FP32=1 NCHECK=600 $PY fair/fair.py check $k $O/chk__${k}_fp32.jsonl >> $O/chk__$k.log 2>&1; echo chk $k $?; done
echo ALL DONE $(date)
