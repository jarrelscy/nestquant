#!/usr/bin/env bash
# gpu-host: drafter on/off KLD check after the Spark is free (waits for the not-before time, the official server up
# alone, and the lock free), then runs dr_nq_exposure_ab.sh.
#   drafter_kld.sh <gpu-host worktree> [not-before epoch]
WT=$1; NB=${2:-0}; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); SP=/tmp/claude-1000/-home-jarrelscy-homeassistant/ca20f55c-6e14-4440-b072-adef0dae71ed/scratchpad/sp.sh
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
until (( $(date +%s) >= NB )) && $SP '[ "$(docker ps --format "{{.Names}}")" = nq-spark-flash-dflash2 ] && curl -sf -o /dev/null -H "Authorization: Bearer $(cat ~/.nq_key)" localhost:8001/v1/models && flock -n ~/cpp/locks/spark.lock true' >/dev/null 2>&1; do sleep 60; done
log "spark free"
# dr-nq's exposure A/B (on1 off1 off2 on2 wait1, teacher-forced KLD with per-row 4-bit exposure logging)
E2E_TAKEOVER=1 "$HERE/dr_nq_exposure_ab.sh"
log done
