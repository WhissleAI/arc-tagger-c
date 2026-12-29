#!/bin/bash
cd ~/workspace/arc_eval/fairwb; export PYTHONPATH=$PWD/pylib OMP_NUM_THREADS=1; PY="taskset -c 44 nice -n 19 /opt/conda-arc/envs/emotts/bin/python -W ignore"; L=night/data/latency_texts.jsonl
echo start $(date) load $(cut -d" " -f1-3 /proc/loadavg)
$PY analysis/arc_night.py lat $L out/lat__arc.json 1 > out/lat__arc.log 2>&1; echo arc $?
for k in detox_original detox_unbiased snlp_roberta; do
  $PY fair/fair.py lat $k $L out/lat__${k}_int8.json > out/lat__${k}_int8.log 2>&1; echo $k int8 $?
  $PY analysis/comp_night.py $k lat $L out/lat__${k}_fp32.json 1 > out/lat__${k}_fp32.log 2>&1; echo $k fp32 $?
done
$PY analysis/arc_night.py lat $L out/lat__arc_again.json 1 > out/lat__arc_again.log 2>&1; echo arc again $?
echo ALL DONE $(date) load $(cut -d" " -f1-3 /proc/loadavg)
