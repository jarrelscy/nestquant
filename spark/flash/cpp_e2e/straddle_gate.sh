#!/usr/bin/env bash
# gpu-host: NQ_KPOOL_CHUNK_STRADDLE gate: straddle on vs control, each one boot with tps (incl. the 16.8K-token prompt),
# smoke with a 30K-token needle, and teacher-forced KLD.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WT=$(cd "$HERE/../../.." && pwd)
for a in strad1 strad0; do
  v=${a#strad}; echo "[$(date -u +%FT%TZ)] $a"
  NQ_TPS_LONG=1 E2E_NEEDLE_TOKENS=30000 E2E_TAKEOVER=1 E2E_STEPS=tps,smoke,kld E2E_LABEL=$a "$HERE/e2e_run.sh" "$WT" NQ_KPOOL_CHUNK_STRADDLE=$v 2>&1 | tail -1
done
