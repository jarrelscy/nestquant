#!/usr/bin/env bash
# gpu-host: drafter on/off KLD pairs under alternative kernel configurations (teacher-forced KLD + NQ_DR_ROWLOG, logits
# kept for rowcompare.py). One pair per config, on then off.
#   kernel_pairs.sh <cfg> ...     cfg: allold | nomoeb | nofp8 | nobf16 | nohook
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WT=$(cd "$HERE/../../.." && pwd)
RL=NQ_DR_ROWLOG=/data/kld-sampled-ahead-sentinel/dr_rowlog.bin
for c in "$@"; do
  case $c in
    allold) F=("NQ_MOE_KERNEL=" NQ_FP8_SMALLM=0 NQ_BF16_SMALLM=0 NQ_CPP_HOOK=0);;
    nomoeb) F=("NQ_MOE_KERNEL=");; nofp8) F=(NQ_FP8_SMALLM=0);; nobf16) F=(NQ_BF16_SMALLM=0);; nohook) F=(NQ_CPP_HOOK=0);;
    *) echo "unknown cfg $c"; continue;;
  esac
  for arm in on off; do
    ns=(); [[ $arm == off ]] && ns=(NUM_SPEC=0)
    echo "[$(date -u +%FT%TZ)] dk$c-$arm ${F[*]}"
    env "${ns[@]}" E2E_TAKEOVER=1 E2E_STEPS=kld E2E_LABEL=dk$c-$arm "$HERE/e2e_run.sh" "$WT" "$RL" "${F[@]}" 2>&1 | tail -1
  done
done
