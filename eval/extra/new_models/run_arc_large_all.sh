#!/bin/bash
cd ~/workspace/arc_eval/newmodels; export ARC_LIB=$HOME/workspace/arc_transcriber/c/build/libarc.so PYTHONPATH=$HOME/workspace/arc_transcriber/bindings/python OMP_NUM_THREADS=1
P=/opt/conda-arc/envs/emotts/bin/python; echo start $(date)
for s in $(ls ~/workspace/arc_eval/testset/data | sed "s/.jsonl//"); do
  for w in 0 1 2 3 4 5 6 7; do taskset -c $((32+w)) nice -n 19 $P run_arc_large.py $s $w 8 out & done; wait; echo arc_large $s done $(date)
done
echo ARC_LARGE_DONE $(date)
