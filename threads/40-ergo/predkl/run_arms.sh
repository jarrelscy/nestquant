#!/bin/bash
# predkl: wait for the base2 pilot (no tf_b2.py / ftp_eval_b2.py, every GPU < 8 GiB used), unit test, then 2 replays.
#   run_arms.sh GPU_A GPU_B
set -u
D=/data/Jarrel/ergo-nq/nq-predkl/threads/40-ergo/predkl
O=/data/Jarrel/ergo-nq/decode/predkl
PY=/data/Jarrel/nqenv/bin/python
GA=${1:-0}; GB=${2:-3}
while true; do
  n=$(pgrep -f "tf_b2.py|ftp_eval_b2.py" | wc -l)
  mx=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "$n" -eq 0 ] && [ "$mx" -lt 8192 ] && break
  sleep 30
done
echo "$(date -u +%T) GPUs free (max used ${mx} MiB)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$GA nohup $PY $D/tf_pred.py --gen-cap 768 --streams net_cnt_53,net_sal_53,orc_cnt+4-0.7-0_53 --out $O/P > $O/P1.log 2>&1 &
sleep 20
CUDA_VISIBLE_DEVICES=$GB nohup $PY $D/tf_pred.py --gen-cap 768 --streams orc_sal+4-0.7-0_53,orc_cnt_nocap_53,net_cnt_72 --out $O/P > $O/P2.log 2>&1 &
wait
echo "$(date -u +%T) both replays done"
