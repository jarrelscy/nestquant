#!/usr/bin/env bash
# gpu-host: drafter-on free upgrade wait (NQ_FLASH_UPGRADE_WAIT_FREE=k), stepcorr + teacher-forced KLD
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WT=$(cd "$HERE/../../.." && pwd)
for k in "$@"; do
  echo "[$(date -u +%FT%TZ)] uf$k"
  E2E_TAKEOVER=1 E2E_STEPS=stepcorr,kld E2E_LABEL=dkuf$k "$HERE/e2e_run.sh" "$WT" NQ_DR_ROWLOG=/data/kld-sampled-ahead-sentinel/dr_rowlog.bin NQ_FLASH_UPGRADE_WAIT_FREE=$k 2>&1 | tail -1
done
