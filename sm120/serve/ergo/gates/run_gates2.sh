#!/bin/bash
# remaining gates: KLD default + LMPF, long bench (needle separately)
set -u
OUT=${OUT:-/data/Jarrel/ergo-nq/serve/gates/g1m}; KN=${KN:-/data/Jarrel/ergo-nq/serve/build/knobs}; PY=/data/Jarrel/nqenv/bin/python
cd "$(dirname "$0")"; export ERGO_URL=${ERGO_URL:-http://localhost:8011}
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a $OUT/gates.log; }
rm -f $KN/pred $KN/lmpf_min
$PY probes.py > /dev/null 2>&1   # first request: slot growth
log "KLD default"; $PY kld_eval.py --k 64 --out $OUT/kld_default.json > $OUT/kld_default.log 2>&1; tail -1 $OUT/kld_default.log | tee -a $OUT/gates.log
echo 256 > $KN/lmpf_min; log "KLD LMPF (lmpf_min 256)"; $PY kld_eval.py --k 64 --out $OUT/kld_lmpf.json > $OUT/kld_lmpf.log 2>&1; tail -1 $OUT/kld_lmpf.log | tee -a $OUT/gates.log
rm -f $KN/lmpf_min
log "bench long 65536"; $PY bench.py long --lens 65536 --skip 700000 --out $OUT/bench_long_64k.json >> $OUT/gates.log 2>&1
log "done2"
