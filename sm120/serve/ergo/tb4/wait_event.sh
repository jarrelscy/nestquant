#!/bin/bash
# Exit (and print why) on: a new relevant alerts.log line, watcher phase done/stopped, watcher gone, or after $2 seconds.
# MemAvailable alerts count only if below $MEM_FLOOR GB (default 62; 45 while the HF upload runs).
R=$1; MAX=${2:-10800}; FLOOR=${MEM_FLOOR:-62}
n0=$(cat $R/alerts.log 2>/dev/null | wc -l); t0=$(date +%s); WP=$(cat $R/watch.pid)
while true; do
  n=$(cat $R/alerts.log 2>/dev/null | wc -l)
  if [ "$n" -gt "$n0" ]; then
    rel=$(tail -n $((n-n0)) $R/alerts.log | awk -v f=$FLOOR '/MemAvailable/ { for(i=1;i<=NF;i++) if($i=="MemAvailable") v=$(i+1); if (v+0 >= f) next } { print }')
    n0=$n
    [ -n "$rel" ] && { echo "ALERT:"; echo "$rel"; exit 0; }
  fi
  grep -qE 'phase (done|stopped)' $R/watch.out && { echo "WATCHER_END: $(tail -1 $R/watch.out)"; exit 0; }
  kill -0 $WP 2>/dev/null || { echo "WATCHER_GONE: $(tail -2 $R/watch.out)"; exit 0; }
  [ $(( $(date +%s) - t0 )) -ge $MAX ] && { echo "PROGRESS_DUE"; exit 0; }
  sleep 20
done
