#!/bin/bash
# port agent's A/B/C 64K test (pff_throttle / pf_nbuf knobs, set only while idle), LMPFW prof on; fresh 64K text per run
# (same length, different corpus offset: the prefix cache would otherwise serve B/C)
S=/data/Jarrel/ergo-nq/serve; G=/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates; PY=/data/Jarrel/nqenv/bin/python
K=$S/build/knobs; O=$S/gates/abc_$1.txt; : > $O
st() { docker exec ergo-nq bash -c 'ls -t /dev/shm/ergo_lmpfw_stats_*_r0.json | head -1 | xargs cat' 2>/dev/null | python3 -c "
import sys, json
d = json.loads(sys.stdin.read()); s = d.get('st', d)
print({k: s.get(k) for k in ('prep_s', 'prep_meta_s', 'prep_n')})" 2>&1; }
docker exec ergo-nq touch /dev/shm/ergo_lmpfw_prof
sk=2400000
for v in A B C; do
  case $v in
    A) rm -f $K/pff_throttle $K/pf_nbuf;;
    B) echo 8 > $K/pff_throttle; rm -f $K/pf_nbuf;;
    C) echo 8 > $K/pff_throttle; echo 3 > $K/pf_nbuf;;
  esac
  sleep 5
  n0=$(docker logs ergo-nq 2>&1 | wc -l)
  echo "== $v (throttle $(cat $K/pff_throttle 2>/dev/null || echo 2), nbuf $(cat $K/pf_nbuf 2>/dev/null || echo 2)) stats before: $(st)" >> $O
  r=$(cd $G && ERGO_URL=http://localhost:8011 timeout 900 $PY bench.py long --lens 65536 --skip $sk 2>&1 | grep kind)
  echo "$v 64K: $r" >> $O
  echo "stats after: $(st)" >> $O
  docker logs ergo-nq 2>&1 | tail -n +$((n0+1)) | grep "LMPFW rank 0 prof:" | sed 's/^.*\(Ergo LMPFW\)/\1/' >> $O
  if [ -z "$r" ] || docker logs ergo-nq 2>&1 | tail -n +$((n0+1)) | grep -q Traceback; then
    echo "ABC STOP at $v" >> $O; docker logs ergo-nq 2>&1 | grep "LMPFW\|Traceback" > $S/gates/abc_$1_grep.txt; break
  fi
  sk=$((sk+400000)); sleep 30
done
# D: best of A/B/C (lowest 64K TTFT) + pipe
best=$(grep -E "^[ABC] 64K: \{" $O | python3 -c "
import sys, json
r = {l[0]: json.loads(l[l.index('{'):])['ttft'] for l in sys.stdin}
print(min(r, key=r.get) if r else '')")
if [ -n "$best" ] && ! grep -q "ABC STOP" $O; then
  case $best in
    A) rm -f $K/pff_throttle $K/pf_nbuf;;
    B) echo 8 > $K/pff_throttle; rm -f $K/pf_nbuf;;
    C) echo 8 > $K/pff_throttle; echo 3 > $K/pf_nbuf;;
  esac
  docker exec ergo-nq touch /dev/shm/ergo_lmpfw_pipe; sleep 5
  n0=$(docker logs ergo-nq 2>&1 | wc -l)
  echo "== D = $best + pipe; stats before: $(st)" >> $O
  r=$(cd $G && ERGO_URL=http://localhost:8011 timeout 300 $PY bench.py long --lens 65536 --skip $sk 2>&1 | grep kind)
  echo "D 64K: $r" >> $O; echo "stats after: $(st)" >> $O
  docker logs ergo-nq 2>&1 | tail -n +$((n0+1)) | grep "LMPFW rank 0 prof:" | sed 's/^.*\(Ergo LMPFW\)/\1/' >> $O
  cm=$(docker exec ergo-nq bash -c 'ls -t /dev/shm/ergo_lmpfw_stats_*_r0.json | head -1 | xargs cat' 2>/dev/null | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); s=d.get('st',d); print(s.get('carve_miss',0))" 2>/dev/null)
  echo "carve_miss $cm" >> $O
  if [ -z "$r" ] || [ "${cm:-0}" != 0 ] || docker logs ergo-nq 2>&1 | tail -n +$((n0+1)) | grep -q Traceback; then
    echo "D FAILED" >> $O; docker logs ergo-nq 2>&1 | grep "LMPFW\|Traceback\|carve" > $S/gates/abc_$1_D_grep.txt
    docker exec ergo-nq bash -c 'cat /dev/shm/ergo_lmpfw_stats_*' > $S/gates/abc_$1_D_stats.txt 2>&1
  else
    sleep 30; GE=$NQ/sm120/serve/ergo/gates; P=$S/gates
    docker exec ergo-nq rm -f /dev/shm/ergo_lmpfw_pipe
    (cd $GE && ERGO_URL=http://localhost:8011 timeout 900 $PY plp_eq.py dump $P/plp_off1.json --len 65536 --skip 3000000 2>&1 | tail -1) >> $O
    (cd $GE && ERGO_URL=http://localhost:8011 timeout 900 $PY plp_eq.py dump $P/plp_off2.json --len 65536 --skip 3000000 2>&1 | tail -1) >> $O
    docker exec ergo-nq touch /dev/shm/ergo_lmpfw_pipe
    (cd $GE && ERGO_URL=http://localhost:8011 timeout 900 $PY plp_eq.py dump $P/plp_on.json --len 65536 --skip 3000000 2>&1 | tail -1) >> $O
    echo "== cmp off1 off2" >> $O; (cd $GE && $PY plp_eq.py cmp $P/plp_off1.json $P/plp_off2.json 2>&1 | tail -6) >> $O
    echo "== cmp off1 on" >> $O; (cd $GE && $PY plp_eq.py cmp $P/plp_off1.json $P/plp_on.json 2>&1 | tail -6) >> $O
  fi
fi
docker exec ergo-nq rm -f /dev/shm/ergo_lmpfw_prof /dev/shm/ergo_lmpfw_pipe; rm -f $K/pff_throttle $K/pf_nbuf
echo "ABC_DONE $(date -u +%T)" >> $O
