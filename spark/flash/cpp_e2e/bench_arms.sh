#!/usr/bin/env bash
# gpu-host: SparkBench challenge arms in the given order, each through bench_serve.sh (official recipe, guard on,
# exclusive lock) + bench_cpp.sh. The LAST arm is left serving (BENCH_KEEP=1).
#   bench_arms.sh "<label> <seed_base> <spec_label> [KEY=VAL ...]" ...
# e.g. bench_arms.sh "on-s45 44 dflash2-k5-probabilistic" "off-s45 44 none NUM_SPEC=0" ...
SP=/tmp/claude-1000/-home-jarrelscy-homeassistant/ca20f55c-6e14-4440-b072-adef0dae71ed/scratchpad/sp.sh
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WT=$(cd "$HERE/../../.." && pwd)
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
n=$#; i=0
for arm in "$@"; do
  i=$((i+1)); read -r label seed spec flags <<<"$arm"; keep=0; [[ $i == $n && ${KEEP_LAST:-1} == 1 ]] && keep=1
  log "arm $label seed_base=$seed spec=$spec flags=$flags keep=$keep"
  $SP "cd ~/cpp/lead && (BENCH_TAKEOVER=1 BENCH_KEEP=$keep nohup ~/cpp/lead/e2e/bench_serve.sh ~/cpp/lead/wt/lead $flags > ~/cpp/lead/bench-$label.out 2>&1 &)"
  SEED_BASE=$seed SPEC_LABEL=$spec "$HERE/bench_cpp.sh" "cpp-$label" "cpp/lead arm $label: $flags" > "$WT/bench-$label-gpu-host.out" 2>&1
  log "arm $label bench done: $(tail -1 /data/Jarrel/nq-flash-sparkbench/dflash2/bench_challenge_cpp.log)"
  # wait until bench_serve has released the lock (teardown or keep)
  until $SP "grep -qE 'torn down|leaving the server running|not ready|ABORT' ~/cpp/lead/bench-$label.out"; do sleep 30; done
  log "arm $label serve: $($SP "grep -E '^\[' ~/cpp/lead/bench-$label.out | tail -1")"
done
log done
