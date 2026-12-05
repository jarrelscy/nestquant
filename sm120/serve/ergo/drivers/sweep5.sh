#!/bin/bash
# decode-push arms (sweep3.sh variant): boot + spec_bench --n ${NB:-1024} (unless NOBENCH) + hot share + optional greedy/profile.
# Results -> gates/dsweep.jsonl ; host RAM guard (< 62 GB MemAvailable -> stop ergo-nq).
OUT=/data/Jarrel/ergo-nq/serve/gates/dsweep.jsonl; G=/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates; PY=/data/Jarrel/nqenv/bin/python
S=/data/Jarrel/ergo-nq/serve
( while true; do m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ $m -lt 62 ] && { echo "ABORT MemAvailable $m GB $(date -u +%T)" >> $S/gates/dsweep.out; docker stop ergo-nq >/dev/null 2>&1; }; sleep 3; done ) & GP=$!
trap "kill $GP" EXIT
arm() {
  name=$1; shift
  [ -f $S/STOP_DSWEEP ] && { echo "STOP before $name" >> $S/gates/dsweep.out; exit 0; }
  echo "arm $name start $(date -u +%T)" >> $S/gates/dsweep.out
  rm -f $S/build/knobs/pf_prof
  env "$@" TAG=$name CUFILE_JSON=${CJ:-/data/Jarrel/nq-gds/v119/cufile_p2pdma_ctr.json} bash $S/boot.sh > $S/gates/boot_$name.log 2>&1
  slots=$(docker logs ergo-nq 2>&1 | grep "rank 1: slot pool grown" | tail -1 | grep -oE "> [0-9]+ hot" | grep -oE "[0-9]+")
  probes=$(grep -c '"ok": true' $S/gates/boot_$name.log)
  echo "{\"arm\":\"$name\",\"slots\":\"$slots\",\"probes_ok\":$probes,\"t\":\"$(date -u +%T)\"}" >> $OUT
  if [ -z "$NOBENCH" ]; then
    (cd $G && ERGO_URL=http://localhost:8011 timeout 3000 $PY spec_bench.py --n ${NB:-1024} --temps 0,1 2>&1 | grep kind | sed "s/^/{\"arm\":\"$name\",\"r\":/;s/$/}/" >> $OUT)
    slots=$(docker logs ergo-nq 2>&1 | grep "rank 1: slot pool grown" | tail -1 | grep -oE "> [0-9]+ hot" | grep -oE "[0-9]+")
    hs=$(docker logs ergo-nq 2>&1 | grep "hot % of activated" | grep TP0 | tail -1 | grep -oE "resident.*")
    echo "{\"arm\":\"$name\",\"slots_end\":\"$slots\",\"hot\":\"$hs\"}" >> $OUT
  fi
  if [ -n "$GREEDY" ]; then (cd $G && ERGO_URL=http://localhost:8011 timeout 3000 $PY greedy_dump.py $S/gates/greedy_$name.json --n 512 > $S/gates/greedy_$name.log 2>&1); fi
  if [ -z "$NOBENCH" ]; then ERGO_URL=http://localhost:8011 timeout 1800 $PY $S/codebench.py --tag $name --out $S/gates/codebench.jsonl 2>&1 | grep code_mean | sed "s/^/{\"arm\":\"$name\",\"cb\":/;s/$/}/" >> $OUT; fi
  if [ -n "$CB2" ]; then ERGO_URL=http://localhost:8011 timeout 1800 $PY $S/codebench.py --tag ${name}_b --prose 1 --out $S/gates/codebench.jsonl 2>&1 | grep code_mean | sed "s/^/{\"arm\":\"$name\",\"cb2\":/;s/$/}/" >> $OUT; fi
  if [ -n "$FTOK" ]; then ERGO_URL=http://localhost:8011 timeout 900 $PY $S/ftok_rep.py --out $S/gates/ftok_$name.json > $S/gates/ftok_$name.txt 2>&1; fi
  if [ -n "$GREEDY2" ]; then (cd $G && ERGO_URL=http://localhost:8011 timeout 3000 $PY greedy_dump.py $S/gates/greedy_${name}_b.json --n 512 > /dev/null 2>&1); fi
  if [ -n "$PROFMK" ]; then $S/profstep.sh > $S/gates/prof_$name.txt 2>&1; fi
  echo "{\"arm\":\"$name\",\"commit\":\"$(git -C ${NQ:-/data/Jarrel/ergo-nq/nq} rev-parse --short HEAD)\",\"env\":\"$(echo $XENV | grep -oE 'ERGO_MK_[A-Z]+=[^ ]+' | tr '\n' ' ') $(echo "$*" | grep -oE '(SPEC_K|DRAFT|GDS|HOT|RES|NHOT)=[^ ]+' | tr '\n' ' ')\"}" >> $OUT
  docker logs ergo-nq 2>&1 | grep -E "Traceback|BUG:|Error" | head -5 > $S/gates/err_$name.txt
  nto=$(docker logs ergo-nq 2>&1 | grep -c "MK P2P wait TIMEOUT")
  mx=$(docker logs ergo-nq 2>&1 | grep -oE "mk_timeouts [0-9]+" | awk '{if($2>m)m=$2}END{print m+0}')
  if [ "$nto" -gt 0 ] || [ "$mx" -gt 0 ]; then echo "{\"arm\":\"$name\",\"status\":\"FAILED\",\"why\":\"mk_timeouts $mx, timeout errors $nto\"}" >> $OUT
  else echo "{\"arm\":\"$name\",\"status\":\"ok\",\"mk_timeouts\":0}" >> $OUT; fi
  [ -n "$KEEP" ] || docker stop ergo-nq >/dev/null
  echo "arm $name done $(date -u +%T)" >> $S/gates/dsweep.out
}
for a in "$@"; do eval "$a"; done
echo "DSWEEP_DONE $(date -u +%T)" >> $S/gates/dsweep.out
