#!/bin/bash
# live knob sweep on the running ergo-nq server: knobsweep.sh <routelog tag> <knob> <v1> [v2 ...]
# per value: write build/knobs/<knob>, warm 1 request, codebench (4 code prompts x t0/t1, 1024 tok), L4 share of activated
# experts on exactly that value's decode blocks (routelog range -> hot_report.py live), streamer swaps delta (log line).
S=/data/Jarrel/ergo-nq/serve; PY=/data/Jarrel/nqenv/bin/python; TAG=$1; K=$2; shift 2
RL=$S/build/routelog_$TAG.r0.bin; REC=$((63*256*2 + 63*32)); O=$S/gates/knobsweep.jsonl
nblk() { echo $(( $(stat -c %s $RL 2>/dev/null || echo 0) / REC )); }
swaps() { docker logs ergo-nq 2>&1 | grep "hot % of activated" | grep TP0 | tail -1 | grep -oE "[0-9]+ blk [0-9]+ swaps"; }
NH=$(docker logs ergo-nq 2>&1 | grep "rank 1: slot pool grown" | tail -1 | grep -oE "> [0-9]+ hot" | grep -oE "[0-9]+")
for v in "$@"; do
  echo "$v" > $S/build/knobs/$K
  ERGO_URL=http://localhost:8011 $PY $S/codebench.py --n 256 --temps 0 > /dev/null 2>&1    # settle the hot set
  b0=$(nblk); s0=$(swaps)
  r=$(ERGO_URL=http://localhost:8011 $PY $S/codebench.py --n 1024 --temps 0,1 --tag "$TAG:$K=$v" 2>&1 | grep code_mean | paste -sd, -)
  b1=$(nblk); s1=$(swaps)
  h=$(cd /data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates && $PY hot_report.py $RL --nhot ${NH:-51} --from_block $b0 --to_block $b1 2>&1 | tail -1)
  echo "{\"tag\":\"$TAG\",\"knob\":\"$K\",\"v\":\"$v\",\"bench\":[$r],\"hot\":$h,\"swaps0\":\"$s0\",\"swaps1\":\"$s1\"}" >> $O
  tail -1 $O
done
rm -f $S/build/knobs/$K
