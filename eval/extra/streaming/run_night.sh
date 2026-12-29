#!/bin/bash
# Overnight queue, Dec 16 2026. Outputs night/out, logs night/logs. Resumable: finished outputs are skipped.
cd ~/arc_eval_local; O=night/out; G=night/logs; PY="venv_base/bin/python -W ignore -I"; unset NIGHT_DATA
log() { echo "$(date '+%F %T') $*" >> $G/main.log; }
run() { local out=$1 lg=$2; shift 2; if [ -s "$out" ] && [ "${out##*.}" = json ]; then log "skip $out"; return; fi
        log "start $(basename $lg)"; "$@" >> $lg 2>&1; log "end $(basename $lg) rc=$?"; }
log "=== phase 1: speed test, one job at a time, 1 thread"
run $O/lat__arc.json $G/lat__arc.log $PY analysis/arc_night.py lat night/data/latency_texts.jsonl $O/lat__arc.json 1
for k in detox_original detox_unbiased snlp_roberta presidio gliner_pii gliner bert_ner spacy intent_bert intent_xlmr; do
  run $O/lat__$k.json $G/lat__$k.log $PY analysis/comp_night.py $k lat night/data/latency_texts.jsonl $O/lat__$k.json 1; done
log "=== phase 2: Arc word-by-word labels (bug fix rescoring) and running safety scores"
for s in slurp wnut17 nemopii; do run $O/arc_labels__$s.jsonl $G/arc_labels__$s.log $PY analysis/arc_night.py labels $s $O/arc_labels__$s.jsonl 4; done
for s in toxicchat xstest; do run $O/arc_safety__$s.jsonl $G/arc_safety__$s.log $PY analysis/arc_night.py safety $s $O/arc_safety__$s.jsonl 4; done
log "=== phase 3: comparison models word by word (prefix re-scoring), in parallel"
( $PY analysis/comp_night.py gliner_pii pfx nemopii $O/pfx__gliner_pii__nemopii.jsonl 4 >> $G/pfx__gliner_pii.log 2>&1; log "end gliner_pii pfx rc=$?" ) &
( $PY analysis/comp_night.py presidio pfx nemopii $O/pfx__presidio__nemopii.jsonl 1 >> $G/pfx__presidio.log 2>&1; log "end presidio pfx rc=$?" ) &
for k in detox_original detox_unbiased snlp_roberta; do
  ( for s in xstest toxicchat; do $PY analysis/comp_night.py $k pfx $s $O/pfx__${k}__$s.jsonl 2 >> $G/pfx__$k.log 2>&1; log "end $k pfx $s rc=$?"; done ) &
done
wait
log "=== all done"; touch night/DONE
