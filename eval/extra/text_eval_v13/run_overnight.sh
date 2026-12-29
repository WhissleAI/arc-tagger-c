#!/bin/bash
# Mini overnight: shard 0 now (cores 36-39); when the 3 Text Tagger runs finish, shards 1-3 (cores 24-35); then text final-only.
cd ~/workspace/arc_eval/v13
export ARC_LIB=$HOME/workspace/arc_transcriber-main/c/build/libarc.so PYTHONPATH=$HOME/workspace/arc_transcriber-main/bindings/python
P="nice -n 19 /opt/conda-arc/envs/emotts/bin/python -W ignore run_mini_text.py omni/mini text_eval"
taskset -c 36-39 $P asr_style out/mini__asr_style__s0.jsonl --jobs 4 --shard 0/4 > out/mini_s0.log 2>&1 &
while pgrep -u nsharma -f run_arctag.py > /dev/null; do sleep 60; done
for i in 1 2 3; do c=$((24+4*(i-1))); taskset -c $c-$((c+3)) $P asr_style out/mini__asr_style__s$i.jsonl --jobs 4 --shard $i/4 > out/mini_s$i.log 2>&1 & done
wait
taskset -c 24-39 $P text out/mini__text__final.jsonl --jobs 16 --final_only > out/mini_text.log 2>&1
echo ALLDONE $(date) > out/OVERNIGHT_DONE
