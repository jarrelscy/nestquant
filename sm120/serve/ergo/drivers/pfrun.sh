#!/bin/bash
# prefill TTFT runs: profiled (knob pf_prof=1) 8K fill, 8K hit, 64K; then clean (knob off) 8K, 64K. Logs PF prof + LMPF lines after each.
G=/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates; PY=/data/Jarrel/nqenv/bin/python; K=/data/Jarrel/ergo-nq/serve/build/knobs
run() { # label prof len skip
  [ "$2" = 1 ] && echo 1 > $K/pf_prof || rm -f $K/pf_prof
  n0=$(docker logs ergo-nq 2>&1 | wc -l)
  r=$(cd $G && ERGO_URL=http://localhost:8011 timeout 1800 $PY bench.py long --lens $3 --skip $4 2>&1 | grep kind)
  sleep 2
  echo "== $1 prof=$2 L=$3 $r"
  docker logs ergo-nq 2>&1 | tail -n +$((n0+1)) | grep TP0 | grep -E "LMPF" | tail -2; docker logs ergo-nq 2>&1 | tail -n +$((n0+1)) | grep TP0 | grep "PF prof" | tail -1 | sed 's/^.*\(ergo PF prof\|LMPF\)/\1/' | cut -c1-600
}
echo "commit $(docker inspect -f "{{range .Mounts}}{{if eq .Destination \"/nq\"}}{{.Source}}{{end}}{{end}}" ergo-nq) $(date -u +%T)"
run fill8k 0 8192 1100000
run hit8k 0 8192 1300000
run clean64k 0 65536 1500000
[ -n "$PROF" ] && run prof8k 1 8192 2700000
rm -f $K/pf_prof
