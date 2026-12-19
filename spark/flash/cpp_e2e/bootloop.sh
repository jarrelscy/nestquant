#!/usr/bin/env bash
# gpu-host: N sequential boot-only e2e runs (one exclusive-lock session each, no retries) to count memory-guard stops.
#   bootloop.sh <worktree> <N> [KEY=VAL ...]
WT=$1;N=$2;shift 2;HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
for i in $(seq 1 $N); do
  E2E_LABEL=${BOOT_PREFIX:-boot}$i E2E_STEPS=none E2E_BOOT_TRIES=1 "$HERE/e2e_run.sh" "$WT" "$@" > "/data/Jarrel/nq-cpp/lead/e2e-${BOOT_PREFIX:-boot}$i.log" 2>&1
  tail -1 "/data/Jarrel/nq-cpp/lead/e2e-${BOOT_PREFIX:-boot}$i.log"
done
