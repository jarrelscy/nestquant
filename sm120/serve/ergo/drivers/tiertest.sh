#!/bin/bash
# tier test on snapshot $1: RING_RAM 33. Phase U: first 8K (40 s after ready) + 3 repeat 8Ks, uniform tier.
# Phase S: reboot with the half skew, 40 s, 3 repeat 8Ks. Stats (newest key, all ranks) + tier prefill lines after each phase.
# Host RAM guard: abort (stop the server) if MemAvailable < 62 GB.
C=$1; S=/data/Jarrel/ergo-nq/serve; G=/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates; PY=/data/Jarrel/nqenv/bin/python
O=$S/gates/tiertest.txt; : > $O
X="-e ERGO_PF_IMPL=fused -e ERGO_RING_RAM_GB=33 -e TORCH_NCCL_HIGH_PRIORITY=1 -e ERGO_MK=1 -e ERGO_LMPFW_BORROW_MAX=0.9 -e ERGO_LMPFW_WINDOW=131072 -e ERGO_PF_EVT=1 -e ERGO_MK_RUNS=1 -e ERGO_MK_CFGDN=1,8,4"
guard() { while true; do m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "$m" > $S/gates/tiertest_mem.txt
  [ $m -lt 62 ] && { echo "ABORT MemAvailable $m GB $(date -u +%T)" >> $O; docker stop ergo-nq >/dev/null 2>&1; kill $$; exit 1; }; sleep 3; done; }
stats() { echo "== stats ($1)" >> $O
  docker exec ergo-nq bash -c 'k=$(ls -t /dev/shm/ergo_lmpfw_stats_*_r0.json | head -1 | sed "s/_r0.json//"); for r in 0 1 2 3; do echo "${k}_r$r: $(cat ${k}_r$r.json)"; done' >> $O 2>&1
  docker logs ergo-nq 2>&1 | grep "tier prefill rank" | sed 's/^.*\(ergo LMPF\)/\1/' >> $O
  echo "MemAvailable now $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GB" >> $O; }
run8k() { r=$(cd $G && ERGO_URL=http://localhost:8011 timeout 900 $PY bench.py long --lens 8192 --skip $2 2>&1 | grep kind); echo "$1: $r" >> $O; sleep 10; }
phase() { # name skew
  echo "== phase $1 (skew '${2:-none}') boot $(date -u +%T)" >> $O
  cd $S && LMPFW=1 MNBT=8192 SPEC_K=2 RES=3 XENV="$X ${2:+-e ERGO_RING_RAM_SKEW=$2}" ./reboot.sh $C tt$1 >> $O 2>&1
  $S/waitboot.sh tt$1 | grep -E "min avail|LOWMEM|grown" >> $O
  sleep 40
  [ $1 = U ] && run8k first8k 500000
  run8k rep1 900000; run8k rep2 1300000; run8k rep3 1700000
  stats $1
}
guard & GP=$!
phase U ""
phase S "nvme5:10,nvme1:7.4,nvme3:7.4,nvme4:6.9"
kill $GP; echo "TIERTEST_DONE $(date -u +%T)" >> $O
