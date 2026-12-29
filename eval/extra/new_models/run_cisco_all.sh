#!/bin/bash
cd ~/workspace/arc_eval/newmodels; P=/opt/conda-arc/envs/emotts/bin/python
for s in nemopii toxicchat slurp wnut17; do taskset -c 40-43 nice -n 19 $P -W ignore run_cisco.py $s out > out/cisco_$s.log 2>&1; echo cisco $s $?; done
echo CISCO_DONE $(date)
