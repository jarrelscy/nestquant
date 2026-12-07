#!/bin/bash
# predkl batch 2: each job starts as soon as fewer than 2 tf_pred replays are running (max 2 at once).
#   jobs: T1 jT +- protection | R8 refresh-8 oracles | T2 net_cnt + protection. GPU = the first one with < 8 GiB used.
D=/data/Jarrel/ergo-nq/nq-predkl/threads/40-ergo/predkl; O=/data/Jarrel/ergo-nq/decode/predkl; PY=/data/Jarrel/nqenv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
slot() {   # wait for a free replay slot + an idle GPU -> echo gpu
  while true; do
    n=$(pgrep -f "python.*tf_pred.py" | wc -l)
    if [ "$n" -lt 2 ]; then
      for g in 0 3 2 1; do
        u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
        [ "$u" -lt 8192 ] && { echo $g; return; }
      done
    fi
    sleep 30
  done
}
g=$(slot); echo "$(date -u +%T) T1 on GPU $g"
CUDA_VISIBLE_DEVICES=$g nohup $PY $D/tf_pred.py --plans $O/plans_b2 --gen-cap 768 --streams jt_53_3,jt_53_6,jt_53_3_g4,jt_53_6_g4 --out $O/T > $O/T1.log 2>&1 &
sleep 90
g=$(slot); echo "$(date -u +%T) R8 on GPU $g"
CUDA_VISIBLE_DEVICES=$g nohup $PY $D/tf_pred.py --plans $O/plans_r8 --blk 8 --gen-cap 768 --streams orc_sal+8-0.837-0_53_3,orc_sal+8-0.837-0_53_6,orc_sal+8-0.837-0_53_1 --out $O/R8 > $O/R8.log 2>&1 &
sleep 90
g=$(slot); echo "$(date -u +%T) T2 on GPU $g"
CUDA_VISIBLE_DEVICES=$g nohup $PY $D/tf_pred.py --plans $O/plans_b2 --gen-cap 768 --streams net_cnt_53_3_g4,net_cnt_53_6_g4 --out $O/T > $O/T2.log 2>&1 &
wait
echo "$(date -u +%T) batch 2 done"
