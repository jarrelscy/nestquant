#!/bin/bash
# wait for boot_$1.log to show slot growth; track min MemAvailable (abort note under 58 GB)
L=/data/Jarrel/ergo-nq/serve/gates/boot_$1.log; mn=999; sleep 20
until grep -q "grown\|Traceback" $L 2>/dev/null || ! pgrep -f "^bash /data/Jarrel/ergo-nq/serve/boot.sh" >/dev/null; do
  sleep 5; m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ $m -lt $mn ] && mn=$m
  [ $m -lt 58 ] && { echo "LOWMEM $m"; break; }
done
echo "min avail $mn"; cut -c1-160 $L | tail -6
docker logs ergo-nq 2>&1 | grep -E "releas|grown|RAM tier:|predictor step failed" | grep TP0 | cut -c60-260 | tail -5; date -u
