#!/bin/bash
# DSpark / MNBT sweep: each arm = boot + slot growth + bench; results appended to $OUT
OUT=/data/Jarrel/ergo-nq/serve/gates/sweep.jsonl; G=/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates; PY=/data/Jarrel/nqenv/bin/python
arm() {  # name, env...
  name=$1; shift
  if [ -f /data/Jarrel/ergo-nq/serve/HOLD ]; then   # GPU 0 window between arms: wait for GO_ARM (or 6 min)
    rm -f /data/Jarrel/ergo-nq/serve/HOLD /data/Jarrel/ergo-nq/serve/GO_ARM; docker rm -f ergo-nq >/dev/null 2>&1
    echo "GPU0_FREE before $name $(date -u +%T)" >> /data/Jarrel/ergo-nq/serve/gates/ksweep.out
    T0=$(( $(date +%s) + 360 )); until [ -f /data/Jarrel/ergo-nq/serve/GO_ARM ] || [ $(date +%s) -ge $T0 ]; do sleep 3; done
    echo "resume $name $(date -u +%T)" >> /data/Jarrel/ergo-nq/serve/gates/ksweep.out
  fi
  rm -f /data/Jarrel/ergo-nq/serve/build/knobs/pf_prof
  env "$@" TAG=$name bash /data/Jarrel/ergo-nq/serve/boot.sh > /data/Jarrel/ergo-nq/serve/gates/boot_$name.log 2>&1
  slots=$(docker logs ergo-nq 2>&1 | grep "rank 1: slot pool grown" | grep -oE "> [0-9]+ hot" | grep -oE "[0-9]+")
  probes=$(grep -c '"ok": true' /data/Jarrel/ergo-nq/serve/gates/boot_$name.log)
  echo "{\"arm\":\"$name\",\"slots\":\"$slots\",\"probes_ok\":$probes}" >> $OUT
  if [ -n "$LONG" ]; then sleep 20; docker logs ergo-nq 2>&1 | grep "RAM tier prefill" > /data/Jarrel/ergo-nq/serve/gates/tierfill_$name.txt; sk=100000; for L in ${LONGLENS:-8192 8192 65536}; do [ -n "$PROF64" ] && [ $L = 65536 ] && docker exec ergo-nq touch /dev/shm/ergo_lmpfw_prof; (cd $G && ERGO_URL=http://localhost:8011 timeout 3000 $PY bench.py long --lens $L --skip $sk 2>&1 | grep kind | sed "s/^/{\"arm\":\"$name\",\"r\":/;s/$/}/" >> $OUT); docker exec ergo-nq rm -f /dev/shm/ergo_lmpfw_prof; sk=$((sk+L+300000)); sleep 30; done; docker logs ergo-nq 2>&1 | grep -E "LMPFW rank [0-9] prof|PF evt|evt" > /data/Jarrel/ergo-nq/serve/gates/pfevt_$name.txt; fi
  if [ -n "$ABC" ]; then /data/Jarrel/ergo-nq/serve/abc.sh $name; fi
  if true; then   # spec_bench for every arm (no-draft arms report accept_len null)
    (cd $G && ERGO_URL=http://localhost:8011 timeout 3000 $PY spec_bench.py --n 512 --temps 0,1 2>&1 | grep kind | sed "s/^/{\"arm\":\"$name\",\"r\":/;s/$/}/" >> $OUT)
  else
    (cd $G && ERGO_URL=http://localhost:8011 timeout 3000 $PY bench.py short --n 512 --reps 1 2>&1 | grep kind | sed "s/^/{\"arm\":\"$name\",\"r\":/;s/$/}/" >> $OUT)
  fi
  if [ -n "$GREEDY" ]; then (cd $G && ERGO_URL=http://localhost:8011 timeout 3000 $PY greedy_dump.py /data/Jarrel/ergo-nq/serve/gates/greedy_$name.json --n 512); fi
  if [ -n "$PROFMK" ]; then /data/Jarrel/ergo-nq/serve/profstep.sh > /data/Jarrel/ergo-nq/serve/gates/prof_$name.txt 2>&1; fi
  echo "{\"arm\":\"$name\",\"commit\":\"$(git -C ${NQ:-/data/Jarrel/ergo-nq/nq} rev-parse --short HEAD)$(git -C ${NQ:-/data/Jarrel/ergo-nq/nq} diff --quiet || echo -dirty)\"}" >> $OUT
  if [ -n "$LONG" ]; then docker logs ergo-nq 2>&1 | grep "LMPFW\|Traceback" > /data/Jarrel/ergo-nq/serve/gates/lmpfw_$name.txt; fi
  if [ -n "$PROFL" ]; then docker logs ergo-nq 2>&1 | grep "TP0" | grep -E "PF prof|LMPF:" | tail -3 > /data/Jarrel/ergo-nq/serve/gates/pfprof_$name.txt; fi
  [ -n "$KEEP" ] || docker stop ergo-nq >/dev/null
}
for a in "$@"; do eval "$a"; done
