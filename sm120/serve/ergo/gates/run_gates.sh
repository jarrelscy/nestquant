#!/bin/bash
# Ergo NQ gates against the running server (ERGO_URL, default :8011). Results -> $OUT. Knobs via $KN (/ergobuild/knobs on host).
set -u
OUT=${OUT:-/data/Jarrel/ergo-nq/serve/gates}; KN=${KN:-/data/Jarrel/ergo-nq/serve/build/knobs}; RL=${RL:?routelog r0.bin path}
NHOT=${NHOT:?hot slots per layer}; PY=/data/Jarrel/nqenv/bin/python; cd "$(dirname "$0")"; mkdir -p $OUT $KN
export ERGO_URL=${ERGO_URL:-http://localhost:8011}
blk() { echo $(( $(stat -c %s $RL 2>/dev/null || echo 0) / (63*256*2 + 63*32) )); }
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a $OUT/gates.log; }
rm -f $KN/pred $KN/lmpf_min
log "probes"; $PY probes.py > $OUT/probes.jsonl 2>&1; cat $OUT/probes.jsonl | cut -c1-120 | tee -a $OUT/gates.log
b0=$(blk); log "bench short (net predictor)"; $PY bench.py short --n 1024 --reps 2 --out $OUT/bench_short_net.json >> $OUT/gates.log 2>&1
b1=$(blk); $PY hot_report.py $RL --nhot $NHOT --from_block $b0 --to_block $b1 | tee -a $OUT/gates.log > $OUT/hot_net.json
echo ema > $KN/pred; log "bench short (EMA predictor)"; $PY bench.py short --n 1024 --reps 2 --out $OUT/bench_short_ema.json >> $OUT/gates.log 2>&1
b2=$(blk); $PY hot_report.py $RL --nhot $NHOT --from_block $b1 --to_block $b2 | tee -a $OUT/gates.log > $OUT/hot_ema.json
rm -f $KN/pred
log "KLD default"; $PY kld_eval.py --k 64 --out $OUT/kld_default.json > $OUT/kld_default.log 2>&1; tail -1 $OUT/kld_default.log | tee -a $OUT/gates.log
echo 256 > $KN/lmpf_min; log "KLD LMPF (lmpf_min 256)"; $PY kld_eval.py --k 64 --out $OUT/kld_lmpf.json > $OUT/kld_lmpf.log 2>&1; tail -1 $OUT/kld_lmpf.log | tee -a $OUT/gates.log
rm -f $KN/lmpf_min
log "bench long 65536"; $PY bench.py long --lens 65536 --skip 700000 --out $OUT/bench_long_64k.json >> $OUT/gates.log 2>&1
log "needle ~1M"; $PY needle.py --len 1000000 --depth 0.5 > $OUT/needle_1m.json 2>&1; tail -c 600 $OUT/needle_1m.json | tee -a $OUT/gates.log
log "done"
