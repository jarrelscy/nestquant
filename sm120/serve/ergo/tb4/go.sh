#!/bin/bash
# Ergo-NQ tb4.0, harbor claude-code agent, c1. Launch = start the watcher; the watcher waits for :8011 (/v1/models +
# 1-token /v1/messages), then runs harbor (or `harbor jobs resume` if the job dir already exists).
#   go.sh smoke [--dry-run]   1 task (bun-sourcemap-leak), 1 h agent cap, metrics every 5 s (per-turn TTFT/hit)
#   go.sh full  [--dry-run]   63 tasks (tb4.0 66 minus the 3 GPU tasks in excluded.txt), 8 h agent timeout, metrics every 60 s
#   --dry-run: write config, resolve task list, `harbor run --print-config`; no server traffic, nothing launched.
# Env: DATE=YYYYMMDD to pin the job date (default: today in AEST).
set -u
D=/data/Jarrel/ergo-nq/tb4cc
B=/home/jarrelscy/homeassistant/benchmarks
H=/home/jarrelscy/.local/share/uv/tools/harbor/bin/harbor
HPY=/home/jarrelscy/.local/share/uv/tools/harbor/bin/python3
MODE=${1:?smoke|full}; DRY=0; [ "${2:-}" = "--dry-run" ] && DRY=1
DATE=${DATE:-$(TZ=Australia/Sydney date +%Y%m%d)}
case $MODE in
  smoke) JOB=ergo-nq-tb40-cc-smoke-$DATE; R=$D/smoke-$DATE; EXP=1; IV=5
         ARGS=(--task bun-sourcemap-leak --timeout 3600) ;;
  full)  JOB=ergo-nq-tb40-cc-8h-c1-$DATE; R=$D/full-$DATE; EXP=63; IV=60
         ARGS=(--exclude-file $D/excluded.txt --timeout 28800) ;;
  *) echo "mode must be smoke|full"; exit 1 ;;
esac
mkdir -p $R
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $R/go.log; }

python3 $D/make_config.py $R/config.json --job-name $JOB --jobs-dir $B "${ARGS[@]}" >/dev/null || { log "FAIL make_config"; exit 1; }
$HPY /data/Jarrel/nq-tb4/resolve_tasks.py $R/config.json > $R/resolved.txt || { log "FAIL task resolution"; exit 1; }
n=$(wc -l < $R/resolved.txt); bad=$(grep -cxFf $D/excluded.txt $R/resolved.txt)
log "$MODE job $JOB: resolved $n tasks (expected $EXP), excluded present: $bad, first: $(head -1 $R/resolved.txt)"
[ "$n" = "$EXP" ] && [ "$bad" = 0 ] || { log "FAIL: task list mismatch"; exit 1; }
[ -e $B/$JOB ] && log "note: $B/$JOB exists -> watcher will 'harbor jobs resume' it"
others=$(ps -eo pid=,args= | grep -E 'harbor (run|jobs resume|job start)|watch_tb4cc.py' | grep -v grep || true)
[ -n "$others" ] && log "other harbor/watcher processes: $others"

if [ $DRY = 1 ]; then
  env -i PATH=$PATH HOME=$HOME VLLM_API_KEY=dry-run $H run -c $R/config.json --print-config > $R/print-config.json 2>&1 \
    && log "dry-run: harbor --print-config OK -> $R/print-config.json" || log "dry-run: --print-config failed (see $R/print-config.json)"
  log "dry-run done; nothing launched, no server traffic"; exit 0
fi
[ -z "$others" ] || { log "FAIL: another harbor/watcher is running"; exit 1; }
[ -e $R/STOP ] && { log "FAIL: $R/STOP exists"; exit 1; }
nohup ~/.venv/bin/python $D/watch_tb4cc.py --config $R/config.json --dir $R --expected $EXP --interval $IV \
  > $R/watch.out 2>&1 &
echo $! > $R/watch.pid
log "watcher pid $! started (run dir $R, job $B/$JOB); harbor pid will be in $R/harbor.pid"
