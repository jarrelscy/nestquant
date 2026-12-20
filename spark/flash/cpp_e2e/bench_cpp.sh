#!/bin/bash
# SparkBench challenge tier, 2 repeats (seeds 43, 44 via SPARK_BENCH_SEED_PER_REPEAT=42), against a server that
# bench_serve.sh (official recipe) holds up under the exclusive Spark lock. Releases the hold when done.
#   bench_cpp.sh <label> <notes>
D=/data/Jarrel/nq-flash-sparkbench/dflash2; O=$D/bench_challenge_cpp.log; LABEL=${1:?label}; NOTES=${2:-}
S=(ssh -o BatchMode=yes -o UserKnownHostsFile=$HOME/enverge-spark-watch/known_hosts -o IdentitiesOnly=yes -o ConnectTimeout=25 -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -i $HOME/.ssh/id_ed25519 user@27949c5a15a04169.spark-33.ssh.enverge.dev)
log(){ echo "[$(date -u +%FT%TZ)] $*" >> $O; }
START=$(date +%s)
# only a server that bench_serve.sh started after this script (a stale READY once let a run hit an e2e test server)
until "${S[@]}" "test -f ~/cpp/lead/bench-current/READY && [ \$(stat -c %Y ~/cpp/lead/bench-current/READY) -gt $START ] && docker ps --format '{{.Names}}' | grep -qx nq-spark-flash-dflash2 && curl -sf -o /dev/null -H \"Authorization: Bearer \$(cat ~/.nq_key)\" localhost:8001/v1/models"; do sleep 30; done
log "server holding for bench"
export SPARK_BENCH_API_KEY=$("${S[@]}" 'cat ~/.nq_key')
( while true; do "${S[@]}" -N -L 127.0.0.1:18975:127.0.0.1:8001; sleep 5; done ) & TUN=$!
trap 'kill $TUN; pkill -P $TUN; "${S[@]}" "touch ~/cpp/lead/hold.release"' EXIT; sleep 8
log "tunnel /v1/models $(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $SPARK_BENCH_API_KEY" http://127.0.0.1:18975/v1/models)"
cd /home/jarrelscy/spark-bench-f2ac787
export SPARK_BENCH_FORCE_TEMPERATURE=0.7 SPARK_BENCH_EXTRA_BODY='{"top_p":0.95,"chat_template_kwargs":{"enable_thinking":false}}'
export SPARK_BENCH_CONTEXT=65536 SPARK_BENCH_SEED_PER_REPEAT=${SEED_BASE:-42}; unset SPARK_BENCH_REASONING_EFFORT
log "bench start $LABEL"
PLAYWRIGHT_BROWSERS_PATH=/data/Jarrel/nq-flash-sparkbench/browsers /home/jarrelscy/spark-bench-venv/bin/python -u spark_bench.py eval --endpoint http://127.0.0.1:18975/v1 \
  --model glm-5.3-flash-nq --label "$LABEL" \
  --topology single-dgx-spark-gb10 --parallelism TP1 \
  --spec-decode "${SPEC_LABEL:-dflash2-k5-probabilistic}" --repeats 2 --temperature 0.7 \
  --thinking off --uncapped --tier challenge --skip-throughput \
  --timeout 7200 --out-dir $D/results_cpp \
  --notes "$NOTES" >> $D/sparkbench_challenge_cpp.log 2>&1
log "bench exit $?"
