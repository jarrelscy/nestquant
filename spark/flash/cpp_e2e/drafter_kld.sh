#!/usr/bin/env bash
# gpu-host: drafter on/off KLD check (forced decode vs BF16 teacher), ABBA order, after the Spark is free.
#   drafter_kld.sh <gpu-host worktree> [not-before epoch]
WT=$1; NB=${2:-0}; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); SP=/tmp/claude-1000/-home-jarrelscy-homeassistant/ca20f55c-6e14-4440-b072-adef0dae71ed/scratchpad/sp.sh
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
until (( $(date +%s) >= NB )) && $SP '[ "$(docker ps --format "{{.Names}}")" = nq-spark-flash-dflash2 ] && curl -sf -o /dev/null -H "Authorization: Bearer $(cat ~/.nq_key)" localhost:8001/v1/models && flock -n ~/cpp/locks/spark.lock true' >/dev/null 2>&1; do sleep 60; done
log "spark free"
run(){ local lab=$1; shift; log "start $lab $*"; E2E_TAKEOVER=1 E2E_LABEL=$lab E2E_STEPS=${STEPS:-tps,kld} "$HERE/e2e_run.sh" "$WT" "$@" > "$WT/e2e-$lab.log" 2>&1; log "end $lab: $(tail -1 "$WT/e2e-$lab.log")"; }
run dkON1; run dkOFF1 NUM_SPEC=0; run dkOFF2 NUM_SPEC=0; run dkON2
log done
