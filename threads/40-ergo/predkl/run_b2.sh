#!/bin/bash
# predkl batch 2 (after the swap-cap batch): jT +- protection (GPU A); refresh-8 oracles then net_cnt + protection (GPU B)
D=/data/Jarrel/ergo-nq/nq-predkl/threads/40-ergo/predkl; O=/data/Jarrel/ergo-nq/decode/predkl; PY=/data/Jarrel/nqenv/bin/python
GA=${1:-0}; GB=${2:-3}
while pgrep -f "python.*tf_pred.py" >/dev/null; do sleep 30; done
echo "$(date -u +%T) start batch 2"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$GA nohup $PY $D/tf_pred.py --plans $O/plans_b2 --gen-cap 768 --streams jt_53_3,jt_53_6,jt_53_3_g4,jt_53_6_g4 --out $O/T > $O/T1.log 2>&1 &
sleep 20
( CUDA_VISIBLE_DEVICES=$GB $PY $D/tf_pred.py --plans $O/plans_r8 --blk 8 --gen-cap 768 \
    --streams orc_sal+8-0.837-0_53_3,orc_sal+8-0.837-0_53_6,orc_sal+8-0.837-0_53_1 --out $O/R8 > $O/R8.log 2>&1
  CUDA_VISIBLE_DEVICES=$GB $PY $D/tf_pred.py --plans $O/plans_b2 --gen-cap 768 --streams net_cnt_53_3_g4,net_cnt_53_6_g4 --out $O/T > $O/T2.log 2>&1 ) &
wait
echo "$(date -u +%T) batch 2 done"
