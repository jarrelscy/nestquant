#!/bin/bash
# blk_div knob sweep on the running server: per value, a warm-in spec_bench (temp 0) then a measured one; hot% deltas from the log
G=/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates; PY=/data/Jarrel/nqenv/bin/python; K=/data/Jarrel/ergo-nq/serve/build/knobs
hot() { docker logs ergo-nq 2>&1 | grep TP0 | grep "hot % of activated" | tail -1 | sed -E 's/.*resident ([0-9.]+) predicted ([0-9.]+) \| ([0-9]+) blk ([0-9]+) swaps.*/\1 \2 \3 \4/'; }
for v in ${VALS:-1 4 8}; do
  echo $v > $K/blk_div
  (cd $G && ERGO_URL=http://localhost:8011 $PY spec_bench.py --n 512 --temps 0 >/dev/null 2>&1)
  h0=$(hot)
  r=$(cd $G && ERGO_URL=http://localhost:8011 $PY spec_bench.py --n 1024 --temps 0,1 2>&1 | grep kind | python3 -c "import sys,json; print(' | '.join('%s t%s %.1f AL %.2f' % (d['kind'], d['temp'], d['tok_s'], d['accept_len'] or 0) for d in map(json.loads, sys.stdin)))")
  h1=$(hot)
  python3 - "$v" "$h0" "$h1" "$r" <<'PY'
import sys
v, h0, h1, r = sys.argv[1:]
a = list(map(float, h0.split())); b = list(map(float, h1.split()))
nb = b[2] - a[2]
if nb > 0:
    res = (b[0] * b[2] - a[0] * a[2]) / nb; pred = (b[1] * b[2] - a[1] * a[2]) / nb; sw = (b[3] - a[3]) / nb
    print(f"blk_div {v}: {r} || resident {res:.1f} predicted {pred:.1f} | {nb:.0f} blk, {sw:.0f} swaps/blk")
else:
    print(f"blk_div {v}: {r} || no new hot% log line (h0={h0} h1={h1})")
PY
done
rm -f $K/blk_div
