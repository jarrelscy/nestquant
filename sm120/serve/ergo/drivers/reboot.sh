#!/bin/bash
# reboot ergo-nq from a frozen worktree snapshot: reboot.sh <commit> <tag>; boot vars (MNBT SPEC_K RES XENV ...) from env
C=$1; T=$2
for p in $(pgrep -f "^bash /data/Jarrel/ergo-nq/serve/boot.sh|^/bin/bash /data/Jarrel/ergo-nq/serve/boot.sh|^bash boot.sh"); do kill $p; done
docker rm -f ergo-nq >/dev/null 2>&1
for i in 1 2 3 4 5 6 7 8; do docker ps -a --format '{{.Names}}' | grep -q '^ergo-nq$' || break; sleep 10; docker rm -f ergo-nq >/dev/null 2>&1; done
if [ -f /data/Jarrel/ergo-nq/serve/HOLD2 ]; then   # short GPU window for another agent (no server up): wait GO2 or 3 min
  rm -f /data/Jarrel/ergo-nq/serve/HOLD2 /data/Jarrel/ergo-nq/serve/GO2
  echo "GPUS_FREE2 before $T $(date -u +%T)" >> /data/Jarrel/ergo-nq/serve/gates/ksweep.out
  T0=$(( $(date +%s) + 180 )); until [ -f /data/Jarrel/ergo-nq/serve/GO2 ] || [ $(date +%s) -ge $T0 ]; do sleep 2; done
  echo "resume2 $T $(date -u +%T)" >> /data/Jarrel/ergo-nq/serve/gates/ksweep.out
fi
S=/data/Jarrel/ergo-nq/snap/$C
[ -d $S ] || git -C /data/Jarrel/ergo-nq/nq worktree add --detach $S $C >/dev/null
rm -f /data/Jarrel/ergo-nq/serve/build/knobs/pf_prof
cd /data/Jarrel/ergo-nq/serve && OV=/data/Jarrel/ergo-nq/serve/build/overlay_$C NQ=$S TAG=$T nohup bash /data/Jarrel/ergo-nq/serve/boot.sh > gates/boot_$T.log 2>&1 &
echo "booting $C as $T at $(date -u +%T)"
