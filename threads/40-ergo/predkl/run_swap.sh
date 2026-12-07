#!/bin/bash
# predkl swap-cap curve: 2 replays (GPU_A, GPU_B), plans from plans_swap/
D=/data/Jarrel/ergo-nq/nq-predkl/threads/40-ergo/predkl; O=/data/Jarrel/ergo-nq/decode/predkl; PY=/data/Jarrel/nqenv/bin/python
GA=${1:-0}; GB=${2:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$GA nohup $PY $D/tf_pred.py --plans $O/plans_swap --gen-cap 768 --streams orc_sal+4-0.7-0_53_6,orc_sal+4-0.7-0_53_8,orc_sal+4-0.7-0_53_12,net_sal_53_6 --out $O/S > $O/S1.log 2>&1 &
sleep 20
CUDA_VISIBLE_DEVICES=$GB nohup $PY $D/tf_pred.py --plans $O/plans_swap --gen-cap 768 --streams net_cnt_53_6,net_cnt_53_12,orc_cnt+4-0.7-0_53_6 --out $O/S > $O/S2.log 2>&1 &
wait
echo "$(date -u +%T) swap replays done"
