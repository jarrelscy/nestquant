#!/bin/bash
# T40 Ergo campaign watchdog: every 60 s, restart campaign.py run if its driver died (unless ROOT/STOP or OUT/COMPLETE).
# Single instance (flock ROOT/watchdog.lock). >5 restarts in an hour -> alert + 30 min back-off.
#   setsid nohup threads/40-ergo/watchdog.sh [extra campaign.py run args] > ROOT/watchdog.log 2>&1 &
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ERGO_ROOT:-/data/Jarrel/ergo-nq/campaign}
OUT=${ERGO_OUT:-/pool/jarrelscy/models/Ergo-NestQuant-1.5-4bit}
PY=${PY:-/data/Jarrel/nqenv/bin/python}
mkdir -p "$ROOT"
exec 9>"$ROOT/watchdog.lock"
flock -n 9 || { echo "watchdog already running"; exit 0; }
restarts=()
while true; do
  [ -f "$OUT/COMPLETE" ] && { echo "$(date -u +%FT%TZ) COMPLETE, watchdog exits"; exit 0; }
  pid=$(cat "$ROOT/driver.pid" 2>/dev/null)
  if [ ! -f "$ROOT/STOP" ] && { [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; }; then
    now=$(date +%s); keep=(); for t in "${restarts[@]}"; do [ $((now - t)) -lt 3600 ] && keep+=("$t"); done; restarts=("${keep[@]}")
    if [ ${#restarts[@]} -ge 5 ]; then
      echo "{\"t\":\"$(date -u +%FT%TZ)\",\"kind\":\"watchdog\",\"layer\":null,\"msg\":\"driver died 5x in 1h, backing off 30 min\"}" >> "$ROOT/ALERTS.jsonl"
      sleep 1800; restarts=(); continue
    fi
    echo "$(date -u +%FT%TZ) driver not running (pid '$pid'), starting"
    cd "$HERE" && setsid nohup "$PY" "$HERE/campaign.py" run --root "$ROOT" --out "$OUT" "$@" >> "$ROOT/driver.stdout" 2>&1 < /dev/null &
    restarts+=("$(date +%s)")
  fi
  sleep 60
done
