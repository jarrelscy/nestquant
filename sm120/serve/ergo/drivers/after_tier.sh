#!/bin/bash
# replaces after_port.sh's tail: wait for the tier test, pick the tier setting, run the window-MoE prefill boot (wmoe.sh $1),
# then STOP (ksweep4 is launched by hand after reviewing wmoe results)
S=/data/Jarrel/ergo-nq/serve
until grep -q "TIERTEST_DONE\|ABORT" $S/gates/tiertest.txt 2>/dev/null; do sleep 5; done
grep -q ABORT $S/gates/tiertest.txt && { echo "TIERTEST ABORTED $(date -u +%T)" >> $S/gates/ksweep.out; exit 1; }
win=$(python3 - <<'PY'
import json, re
L = open('/data/Jarrel/ergo-nq/serve/gates/tiertest.txt').read().split('\n')
ph, r = None, {'U': [], 'S': []}
for l in L:
    m = re.match(r'== phase (\w)', l)
    if m: ph = m.group(1)
    if l.startswith('rep') and '{' in l and ph: r[ph].append(json.loads(l[l.index('{'):])['ttft'])
u = sum(r['U']) / max(len(r['U']), 1); s = sum(r['S']) / max(len(r['S']), 1)
print('S' if r['S'] and s < u else 'U')
PY
)
if [ "$win" = S ]; then echo "nvme5:10,nvme1:7.4,nvme3:7.4,nvme4:6.9" > $S/SKEW; else rm -f $S/SKEW; fi
echo "tier winner $win $(date -u +%T); wmoe boot on $1" >> $S/gates/ksweep.out
$S/wmoe.sh $1
docker rm -f ergo-nq >/dev/null 2>&1
echo "WMOE phase done $(date -u +%T); ksweep4 waits for manual launch" >> $S/gates/ksweep.out
