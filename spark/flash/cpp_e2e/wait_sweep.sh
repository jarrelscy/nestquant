#!/usr/bin/env bash
# gpu-host: drafter-on bounded upgrade wait sweep (NQ_FLASH_UPGRADE_WAIT_MS per pass), stepcorr + teacher-forced KLD
#   wait_sweep.sh <ms> ...
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WT=$(cd "$HERE/../../.." && pwd)
for ms in "$@"; do
  echo "[$(date -u +%FT%TZ)] uw$ms"
  E2E_TAKEOVER=1 E2E_STEPS=stepcorr,kld E2E_LABEL=dkuw$ms "$HERE/e2e_run.sh" "$WT" NQ_DR_ROWLOG=/data/kld-sampled-ahead-sentinel/dr_rowlog.bin NQ_FLASH_UPGRADE_WAIT_MS=$ms 2>&1 | tail -1
done
