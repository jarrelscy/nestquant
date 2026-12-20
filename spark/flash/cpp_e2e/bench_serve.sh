#!/usr/bin/env bash
# Spark: serve the worktree through the OFFICIAL recipe (recipe.py stage/up, memory guard on) under the exclusive lock
# for SparkBench, logging the routing stats every 2 s, until ~/cpp/lead/hold.release; then recipe.py down (unless
# BENCH_KEEP=1, which leaves the server running and releases the lock).
#   bench_serve.sh <worktree on Spark> [KEY=VAL ...]   (KEY=VAL exported to the launcher, e.g. NQ_MOE_KERNEL=b)
set -uo pipefail
LOCK=$HOME/cpp/locks/spark.lock
if [[ -z ${BENCH_LOCKED:-} ]]; then export BENCH_LOCKED=1; exec flock -x "$LOCK" "$0" "$@"; fi
WT=$(cd "$1" && pwd); shift; for f in "$@"; do export "$f"; done
OUT=$HOME/cpp/lead/bench-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"; exec > >(tee -a "$OUT/serve.log") 2>&1
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
export NQ_FLASH_DATA=$HOME/nq-flash NQ_FLASH_CONTAINER=nq-spark-flash-dflash2 VLLM_API_KEY=$(cat ~/.nq_key)
export NQ_FLASH_IMAGE='docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364'
RT=$NQ_FLASH_DATA/dflash2-runtime; rm -f "$HOME/cpp/lead/hold.release" "$HOME/cpp/lead/bench-current"
log "bench serve worktree=$WT flags=$* rev=$(cat "$WT/GIT_REV" 2>/dev/null)"
# BENCH_TAKEOVER=1: if the only running container is the official server, stop it through the recipe first
if [[ ${BENCH_TAKEOVER:-0} == 1 && $(docker ps --format '{{.Names}}') == "$NQ_FLASH_CONTAINER" ]]; then
  log "taking over: recipe.py down of the running official server"; (cd "$WT" && python3 spark/flash/dflash2/recipe.py down)
  docker rm "$NQ_FLASH_CONTAINER" >/dev/null 2>&1; pkill -f "$RT/guard.py" 2>/dev/null; sleep 5
fi
[[ -z $(docker ps -q) ]] || { log "ABORT: containers running"; docker ps; exit 3; }
READY=0
for attempt in 1 2 3; do
  [[ -d $RT ]] && mv "$RT" "$RT.prev-$(date -u +%Y%m%dT%H%M%SZ)"
  docker rm "$NQ_FLASH_CONTAINER" >/dev/null 2>&1
  (cd "$WT" && python3 spark/flash/dflash2/recipe.py up) || { log "recipe up failed"; exit 5; }
  for i in $(seq 1 180); do
    docker logs "$NQ_FLASH_CONTAINER" 2>&1 | grep -q 'Application startup complete' && { READY=1; break; }
    docker ps --format '{{.Names}}' | grep -qx "$NQ_FLASH_CONTAINER" || { log "container exited during boot (attempt $attempt)"; break; }
    sleep 10
  done
  [[ $READY == 1 ]] && break
  docker logs "$NQ_FLASH_CONTAINER" > "$OUT/serving-attempt$attempt.log" 2>&1; pkill -f "$RT/guard.py" 2>/dev/null; sleep 20
done
[[ $READY == 1 ]] || { log "not ready"; exit 6; }
log "ready"; docker logs "$NQ_FLASH_CONTAINER" 2>&1 | grep -E 'nq_flash.: .ready|cpp_hook|smallm|nq_cpp' | cut -c1-300
touch "$OUT/READY"; ln -sfn "$OUT" "$HOME/cpp/lead/bench-current"
while docker ps --format '{{.Names}}' | grep -qx "$NQ_FLASH_CONTAINER" && [[ ! -f $HOME/cpp/lead/hold.release ]]; do
  [[ -f $RT/routing.json ]] && python3 -c 'import json,sys,time;print(json.dumps({"t":time.time(),"routing":json.load(open(sys.argv[1]))}))' "$RT/routing.json" >> "$OUT/routing-log.jsonl" 2>/dev/null
  sleep 2; done
docker ps --format '{{.Names}}' | grep -qx "$NQ_FLASH_CONTAINER" || log "WARNING: server stopped before release (guard?)"
cp -r "$RT/guard" "$OUT/" 2>/dev/null
if [[ ${BENCH_KEEP:-0} == 1 ]]; then log "release seen; leaving the server running (BENCH_KEEP=1)"; exit 0; fi
(cd "$WT" && python3 spark/flash/dflash2/recipe.py down); cp "$RT/serving.log" "$OUT/" 2>/dev/null; docker rm "$NQ_FLASH_CONTAINER" >/dev/null 2>&1
pkill -f "$RT/guard.py" 2>/dev/null; log "torn down"
