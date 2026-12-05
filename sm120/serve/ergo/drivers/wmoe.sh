#!/bin/bash
# window-MoE test on snapshot $1 (port agent): boot with WMOE_RES etc., a) 8K x2, b) 64K prof wmoe off, c) 64K prof wmoe on,
# d) plp_eq off/off/on on one fixed 64K slice + cmp. Per-rank stats after each phase. Host RAM guard < 62 GB.
C=$1; S=/data/Jarrel/ergo-nq/serve; PY=/data/Jarrel/nqenv/bin/python; O=$S/gates/wmoe.txt; : > $O
SNAPD=/data/Jarrel/ergo-nq/snap/$C; GE=$SNAPD/sm120/serve/ergo/gates
X="-e ERGO_PF_IMPL=fused -e TORCH_NCCL_HIGH_PRIORITY=1 -e ERGO_MK=1 -e ERGO_MK_RUNS=1 -e ERGO_MK_CFGDN=1,8,4 -e ERGO_LMPFW_WMOE_RES=1 -e ERGO_LMPFW_BORROW_MAX=1.0 -e ERGO_LMPFW_WINDOW=131072 -e ERGO_PF_EVT=1 -e ERGO_RING_RAM_GB=33 -e ERGO_LMPFW_PIN=8"
( while true; do m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ $m -lt 62 ] && { echo "ABORT MemAvailable $m GB $(date -u +%T)" >> $O; docker stop ergo-nq >/dev/null 2>&1; kill $$; exit 1; }; sleep 3; done ) & GP=$!
stats() { echo "== stats ($1)" >> $O
  docker exec ergo-nq bash -c 'k=$(ls -t /dev/shm/ergo_lmpfw_stats_*_r0.json | head -1 | sed "s/_r0.json//"); for r in 0 1 2 3; do cat ${k}_r$r.json; echo; done' 2>/dev/null | python3 -c "
import sys, json
for i, l in enumerate(x for x in sys.stdin if x.strip()):
    d = json.loads(l); s = d['st']; g = d.get('ring', {})
    print('r%d wait %.1f read_s %.1f tier_hit %s tier_miss %s' % (i, s.get('wait', 0), g.get('read_s', 0), g.get('tier_hit'), g.get('tier_miss')))" >> $O; }
lg() { n0=$1; docker logs ergo-nq 2>&1 | tail -n +$((n0+1)) | grep -E "prof MoE ms per call|LMPFW rank [0-9] prof:|done:" | sed 's/^.*\(Ergo LMPFW\)/\1/' | cut -c1-400 >> $O; }
run() { n0=$(docker logs ergo-nq 2>&1 | wc -l)
  r=$(cd $S/../nq/sm120/serve/ergo/gates && ERGO_URL=http://localhost:8011 timeout 900 $PY bench.py long --lens $2 --skip $3 2>&1 | grep kind)
  echo "$1: $r" >> $O; sleep 3; lg $n0; sleep 20; }
cd $S && LMPFW=1 MNBT=8192 SPEC_K=2 RES=3 XENV="$X" ./reboot.sh $C wmoe >> $O 2>&1
$S/waitboot.sh wmoe | grep -E "min avail|LOWMEM|grown" >> $O
docker logs ergo-nq 2>&1 | grep -E "LMPFW rank [0-9]: on, window|pinned to cores" | sed 's/^.*\(Ergo LMPFW\|ergo\)/\1/' | cut -c1-200 >> $O
sleep 40
run a_8k1 8192 500000; run a_8k2 8192 900000; stats a
docker exec ergo-nq touch /dev/shm/ergo_lmpfw_prof
run b_64k_off 65536 1300000; stats b
docker exec ergo-nq touch /dev/shm/ergo_lmpfw_wmoe; sleep 2
n0=$(docker logs ergo-nq 2>&1 | wc -l)
run c_64k_wmoe 65536 1800000; stats c
if grep -q "^c_64k_wmoe: {" $O && ! docker logs ergo-nq 2>&1 | tail -n +$((n0+1)) | grep -q Traceback; then
  docker exec ergo-nq rm -f /dev/shm/ergo_lmpfw_wmoe /dev/shm/ergo_lmpfw_prof; sleep 5
  (cd $GE && ERGO_URL=http://localhost:8011 timeout 900 $PY plp_eq.py dump $S/gates/wplp_off1.json --len 65536 --skip 3000000 2>&1 | tail -1) >> $O
  (cd $GE && ERGO_URL=http://localhost:8011 timeout 900 $PY plp_eq.py dump $S/gates/wplp_off2.json --len 65536 --skip 3000000 2>&1 | tail -1) >> $O
  docker exec ergo-nq touch /dev/shm/ergo_lmpfw_wmoe; sleep 5
  (cd $GE && ERGO_URL=http://localhost:8011 timeout 900 $PY plp_eq.py dump $S/gates/wplp_on.json --len 65536 --skip 3000000 2>&1 | tail -1) >> $O
  echo "== cmp off1 off2" >> $O; (cd $GE && $PY plp_eq.py cmp $S/gates/wplp_off1.json $S/gates/wplp_off2.json 2>&1 | tail -4) >> $O
  echo "== cmp off1 on" >> $O; (cd $GE && $PY plp_eq.py cmp $S/gates/wplp_off1.json $S/gates/wplp_on.json 2>&1 | tail -4) >> $O
else
  echo "C FAILED" >> $O; docker logs ergo-nq 2>&1 | grep "LMPFW\|Traceback\|carve" > $S/gates/wmoe_c_grep.txt
fi
docker exec ergo-nq rm -f /dev/shm/ergo_lmpfw_wmoe /dev/shm/ergo_lmpfw_prof
kill $GP; echo "WMOE_DONE $(date -u +%T)" >> $O
