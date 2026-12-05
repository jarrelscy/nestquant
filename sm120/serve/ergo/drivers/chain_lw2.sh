#!/bin/bash
# LMPFW + MK boot gates: boot checks, 8K fill/hit + 64K TTFT (prof off), LMPFW grep, k=7 spec_bench, greedy compare,
# k=7 verify profile, ~1M needle. Outputs gates/lw_$T.txt
S=/data/Jarrel/ergo-nq/serve; G=/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates; PY=/data/Jarrel/nqenv/bin/python; T=$1; O=$S/gates/lw_$T.txt  # SKIPDEC=1: no spec_bench/greedy; needle only if 64K >= 800 tok/s
$S/waitboot.sh $T > $O 2>&1
echo "== boot checks" >> $O
docker logs ergo-nq 2>&1 | grep -E "Ergo LMPFW|ergo MK:" | sed 's/^.*\(Ergo LMPFW\|ergo MK:\)/\1/' | sort | uniq -c | cut -c1-220 >> $O
echo "PROBES_DONE" >> $O
$S/pfrun.sh 2>&1 | grep -v "^ergo LMPF\b" | cut -c1-330 >> $O
echo "== LMPFW/Traceback grep after 8K+64K" >> $O
docker logs ergo-nq 2>&1 | grep "LMPFW\|Traceback" | cut -c1-300 > $S/gates/lw_${T}_grep.txt
grep "TP0\|rank 0" $S/gates/lw_${T}_grep.txt | tail -8 | sed 's/^.*\(Ergo LMPFW\)/\1/' >> $O
echo "PREFILL_DONE" >> $O
[ -z "$SKIPDEC" ] && (cd $G && ERGO_URL=http://localhost:8011 timeout 3000 $PY spec_bench.py --n 1024 --temps 0,1 2>&1 | grep kind | tee -a $O | sed "s/^/{\"arm\":\"$T\",\"r\":/;s/$/}/" >> $S/gates/sweep.jsonl)
docker logs ergo-nq 2>&1 | grep TP0 | grep "hot % of" | tail -1 | cut -c60-260 >> $O
[ -z "$SKIPDEC" ] && (cd $G && ERGO_URL=http://localhost:8011 timeout 3000 $PY greedy_dump.py $S/gates/greedy_$T.json --n 512 > $S/gates/greedy_$T.log 2>&1)
echo "== greedy compare vs k7m" >> $O
[ -z "$SKIPDEC" ] && (cd $G && $PY greedy_dump.py --compare $S/gates/greedy_k7m.json $S/gates/greedy_$T.json 2>&1 | tail -8) >> $O
echo "DECODE_DONE" >> $O
[ -n "$PROFMK" ] && { $S/profstep.sh >> $O 2>&1; echo "PROF_DONE" >> $O; }
ok64=$(grep "clean64k" $O | python3 -c "import sys,json; l=sys.stdin.read(); print(int(json.loads(l[l.index('{'):])['prefill_tok_s']>=800) if '{' in l else 0)")
[ "$ok64" = 1 ] || { echo "NEEDLE SKIPPED: 64K prefill unhealthy" >> $O; echo "CHAIN_DONE $(date -u +%T)" >> $O; exit 0; }
sleep 20; echo "pre-needle MemAvailable $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GB" >> $O
(cd $G && ERGO_URL=http://localhost:8011 timeout 7200 $PY needle.py --len 1000000 --depth 0.5 > $S/gates/needle_$T.out 2>&1) &
NP=$!; mn=999
while kill -0 $NP 2>/dev/null; do      # host-RAM guard: abort the needle (client disconnect aborts the request) under 60 GB
  m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ $m -lt $mn ] && mn=$m
  if [ $m -lt 60 ]; then pkill -f "[n]eedle.py --len 1000000"; echo "NEEDLE ABORTED: MemAvailable $m GB" >> $O; break; fi
  sleep 5
done
wait $NP 2>/dev/null; echo "needle min MemAvailable $mn GB" >> $O; tail -2 $S/gates/needle_$T.out | cut -c1-500 >> $O
docker logs ergo-nq 2>&1 | grep "LMPFW\|Traceback" | grep "TP0\|rank 0\|Traceback" | tail -4 | cut -c1-300 >> $O
echo "CHAIN_DONE $(date -u +%T)" >> $O
