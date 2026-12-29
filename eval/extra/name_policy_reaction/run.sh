#!/bin/bash
cd ~/workspace/arc_eval
taskset -c 0-7 nice -n 19 python3 stream_mask.py testset beyond/mask_times_nemopii.jsonl
cd ~/workspace/arc-tagger-c && taskset -c 0-7 nice -n 19 python3 eval/arctag_eval.py run --model ~/workspace/arc_eval/model --data ~/workspace/arc_eval/testset --out ~/workspace/arc_eval/runs/fix_int8 --subsets toxicchat --no_stream
echo ALL DONE
