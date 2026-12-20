#!/usr/bin/env bash
# One-command end-to-end check of a worktree build on the Spark (DFlash2 GLM-5.3-Flash NQ server).
#   ~/cpp/lead/e2e.sh <worktree dir on Spark> [KEY=VAL ...]
# Takes the EXCLUSIVE Spark lock for the whole boot -> tests -> teardown, then releases it.
# The KEY=VAL flags become container env (-e KEY=VAL). Harness knobs (shell env, not flags):
#   E2E_LABEL   run label (default: worktree basename + flags)
#   E2E_STEPS   comma list of tps,greedy,prof,smoke,kld (default all)
#   E2E_BUILD   served = use the served kernel build dir /data/build (only valid for unmodified sm120);
#               default: per-label JIT build dir ~/cpp/builds/<worktree basename>
#   NQ_TPS_LONG=1  add the 16.8K-token code case to tps
# Output: ~/cpp/lead/runs/<label>-<UTC>/summary.json (+ tps.jsonl, greedy.json, prof.json, smoke-*.json, kld-status.json,
# rt/output/confirmation-*/decode.f16 for KLD scoring on gpu-host, serving.log). Prints the run dir on the last line.
set -uo pipefail
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
LOCK=$HOME/cpp/locks/spark.lock
if [[ -z ${E2E_LOCKED:-} ]]; then
  mkdir -p "$(dirname "$LOCK")"; export E2E_LOCKED=1
  exec flock -x "$LOCK" "$0" "$@"
fi
WT=$(cd "${1:?usage: e2e.sh <worktree> [KEY=VAL ...]}" && pwd); shift
FLAGS=("$@")
for f in "${FLAGS[@]}"; do [[ $f =~ ^[A-Za-z_][A-Za-z0-9_]*=[^[:space:]]*$ ]] || { echo "bad flag '$f' (KEY=VAL, no spaces)"; exit 2; }; done
WTN=$(basename "$WT")
LABEL=${E2E_LABEL:-$WTN$(printf '_%s' "${FLAGS[@]}" | tr -c 'A-Za-z0-9_=.\n-' '-' | cut -c1-80)}
[[ ${#FLAGS[@]} -eq 0 ]] && LABEL=${E2E_LABEL:-$WTN}
STEPS=",${E2E_STEPS:-tps,greedy,stepcorr,prof,smoke,kld},"
RD=$HOME/cpp/lead/runs/$LABEL-$(date -u +%Y%m%dT%H%M%SZ); RUN=$RD/rt; mkdir -p "$RUN"
exec > >(tee -a "$RD/e2e.log") 2>&1
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
DATA=$HOME/nq-flash
IMAGE='docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364'
NAME=nq-cpp-e2e
export NQ_PORT=8001 VLLM_API_KEY=$(cat ~/.nq_key)
log "e2e label=$LABEL worktree=$WT flags=${FLAGS[*]:-none} steps=$STEPS"
# E2E_TAKEOVER=1: if the only running container is the official server, stop it through its recipe first
if [[ ${E2E_TAKEOVER:-0} == 1 && $(docker ps --format '{{.Names}}') == nq-spark-flash-dflash2 ]]; then
  log "taking over: recipe.py down of the official server"
  (cd "$WT" && NQ_FLASH_DATA=$HOME/nq-flash NQ_FLASH_CONTAINER=nq-spark-flash-dflash2 python3 spark/flash/dflash2/recipe.py down)
  docker rm nq-spark-flash-dflash2 >/dev/null 2>&1; pkill -f "$HOME/nq-flash/dflash2-runtime/guard.py" 2>/dev/null; sleep 5
fi
[[ -z $(docker ps -q) ]] || { log "ABORT: other containers are running"; docker ps; exit 3; }
docker rm "$NAME" >/dev/null 2>&1 || true

# ---- snapshot + stage (no hash pinning; record sha256 of everything staged) ----
mkdir -p "$RD/src/spark"
cp -a "$WT/sm120" "$RD/src/sm120"; cp -a "$WT/spark/flash" "$RD/src/spark/flash"; cp -a "$WT/streaming" "$RD/src/streaming"
find "$RD/src" -name __pycache__ -prune -exec rm -rf {} +
[[ -f $WT/GIT_REV ]] && cp "$WT/GIT_REV" "$RD/GIT_REV"
SRC=$RD/src/spark/flash/dflash2
python3 - "$SRC" "$RUN" "$HERE" <<'PY' || { log "stage failed"; exit 4; }
import hashlib,json,pathlib,shutil,sys
src,run,here=map(pathlib.Path,sys.argv[1:4])
m=json.loads((src/'tested-files.sha256.json').read_text());rec={}
for n,e in m.items():
    if n.startswith('vllm_overlay/'):continue
    s=(src/e['source']).resolve();t=run/n;t.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(s,t)
shutil.copytree(src/'vllm_overlay'/'files',run/'vllm_overlay'/'files',dirs_exist_ok=True)
for f in ('sitecustomize_e2e.py','nq_spark_kld.py','kld_client.py'):shutil.copyfile(here/f,run/(f if f!='sitecustomize_e2e.py' else 'sitecustomize.py'))
for p in sorted(run.rglob('*')):
    if p.is_file():rec[str(p.relative_to(run))]=hashlib.sha256(p.read_bytes()).hexdigest()
(run/'staged-receipt.json').write_text(json.dumps(rec,indent=1))
s=(run/'run_spark_dflash2.sh').read_text()
for a,b in [('RUN=$DATA/dflash2-runtime','RUN=${NQ_EXP_RUN:?}'),('-v "$DATA/cache:/root/.cache" "$IMAGE" \\','-v "$DATA/cache:/root/.cache" ${NQ_EXP_DOCKER:-} "$IMAGE" \\'),
            ("""--limit-mm-per-prompt '{"image":1,"video":0}'""","""--limit-mm-per-prompt '{"image":1,"video":0}' ${NQ_EXP_SERVE:-}""")]:
    assert s.count(a)==1,a;s=s.replace(a,b)
(run/'run_exp.sh').write_text(s);print('staged',len(rec),'files')
PY
mkdir -p "$RUN/tokens" "$RUN/output" "$RUN/prof" "$RUN/guard"; cp "$HOME/cpp/lead/kld/tokens/"*.tokens.npy "$RUN/tokens/"
# Server code from the snapshot: whole sm120 dir, and spark/flash modules not staged by the recipe.
DOCK="-v $RD/src/sm120:/nq/sm120:ro -v $RUN/nq_spark_kld.py:/diag/nq_spark_kld.py:ro"
for f in "$RD/src/spark/flash/"*.py "$RD/src/spark/flash/"*.cu; do [[ -f $f ]] || continue; b=$(basename "$f")
  [[ -e $RUN/$b ]] && continue   # staged by the recipe manifest and mounted by run_exp.sh itself
  case $b in nq_flash_runtime.py|jt_runtime.py|nq_flash_plugin.py|nq_flash_fp4_kv.py) ;; *) DOCK+=" -v $f:/nq/spark/flash/$b:ro";; esac; done
[[ ${E2E_MOUNT_STREAMING:-0} == 1 ]] && DOCK+=" -v $RD/src/streaming:/nq/streaming:ro"
if [[ ${E2E_BUILD:-} == served ]]; then BUILD=served; else
  BUILD=$HOME/cpp/builds/$WTN; mkdir -p "$BUILD"; DOCK+=" -v $BUILD:/cppbuild -e NQ_BUILD=/cppbuild"; fi
DOCK+=" -e NQ_KLD_DIR=/data/kld-sampled-ahead-sentinel/output -e NQ_KLD_FKNOB=/data/kld-sampled-ahead-sentinel/force -e NQ_KLD_RING=64"
for f in "${FLAGS[@]}"; do DOCK+=" -e $f"; done
# also export them to the launcher (run_exp.sh), which reads some of them itself (NUM_SPEC, NQ_UNIFIED, NQ_CONTAINER_MEM, ...)
for f in "${FLAGS[@]}"; do export "$f"; done
export NQ_EXP_DOCKER=$DOCK NQ_EXP_RUN=$RUN NQ_FLASH_DATA=$DATA NQ_FLASH_IMAGE=$IMAGE NQ_FLASH_CONTAINER=$NAME
export NQ_EXP_SERVE='--profiler-config {"profiler":"torch","torch_profiler_dir":"/data/kld-sampled-ahead-sentinel/prof","torch_profiler_with_stack":false,"torch_profiler_dump_cuda_time_total":false}'
printf '%s\n' "${FLAGS[@]}" > "$RD/flags.txt"; echo "$BUILD" > "$RD/build.txt"

# ---- guard + boot ----
GUARD=
teardown(){
  if docker ps -aq --filter "name=^/$NAME\$" | grep -q .; then
    docker stop -t 10 "$NAME" >/dev/null 2>&1; docker logs "$NAME" > "$RD/serving.log" 2>&1
    docker inspect --format '{{json .State}}' "$NAME" > "$RD/final-container-state.json" 2>/dev/null; docker rm "$NAME" >/dev/null 2>&1
  fi
  [[ -n $GUARD ]] && kill "$GUARD" 2>/dev/null; GUARD=
  [[ -n ${SAMPLER:-} ]] && pkill -P "$SAMPLER" 2>/dev/null; [[ -n ${SAMPLER:-} ]] && kill "$SAMPLER" 2>/dev/null; SAMPLER=
}
trap 'teardown' EXIT
trap 'log "interrupted"; exit 130' INT TERM
T0=$(date +%s); READY=0; ATTEMPTS=0
# The boot's expert-pool fill dips host memory close to the guard's 4 GiB line (README "Boot memory"); a boot the
# guard stops is retried (E2E_BOOT_TRIES, default 3), keeping each failed attempt's logs.
while (( ATTEMPTS < ${E2E_BOOT_TRIES:-3} )) && [[ $READY != 1 ]]; do
  ATTEMPTS=$((ATTEMPTS+1))
  if (( ATTEMPTS > 1 )); then
    docker logs "$NAME" > "$RD/serving-attempt$((ATTEMPTS-1)).log" 2>&1; docker rm -f "$NAME" >/dev/null 2>&1
    [[ -n $GUARD ]] && kill "$GUARD" 2>/dev/null; mv "$RUN/guard" "$RD/guard-attempt$((ATTEMPTS-1))"; mkdir -p "$RUN/guard"; sleep 20
  fi
  NQ_GUARD_LOG_DIR=$RUN/guard python3 "$RUN/guard.py" >> "$RUN/guard-supervisor.log" 2>&1 & GUARD=$!
  sleep 2
  bash "$RUN/run_exp.sh" up > "$RUN/launch.log" 2>&1 || { log "launch failed"; cat "$RUN/launch.log"; exit 5; }
  [[ -z ${SAMPLER:-} ]] && { python3 "$HERE/sampler.py" "$RD/sampler.jsonl" "$NAME" > /dev/null 2>&1 & SAMPLER=$!; }
  for i in $(seq 1 240); do
    docker logs "$NAME" 2>&1 | grep -q 'Application startup complete' && { READY=1; break; }
    docker ps --format '{{.Names}}' | grep -qx "$NAME" || { log "container exited during boot (attempt $ATTEMPTS$([[ -f $RUN/guard/host-memory-guard.json ]] && echo ', memory guard stop'))"; break; }
    sleep 10
  done
  [[ $READY == 1 || -f $RUN/guard/host-memory-guard.json ]] || break   # only guard stops are retried
done
echo "$ATTEMPTS" > "$RD/boot_attempts"
BOOT_S=$(( $(date +%s) - T0 )); echo "$BOOT_S" > "$RD/boot_seconds"
if [[ $READY != 1 ]]; then log "server not ready after ${BOOT_S}s"; docker logs --tail 60 "$NAME" 2>&1; python3 "$HERE/summarize.py" "$RD"; echo "$RD"; exit 6; fi
log "server ready after ${BOOT_S}s"
alive(){ docker ps --format '{{.Names}}' | grep -qx "$NAME"; }
# warm-up (first request JIT/caches)
curl -s -o /dev/null -H "Authorization: Bearer $VLLM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash-nq","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32}' http://127.0.0.1:$NQ_PORT/v1/chat/completions
if [[ $STEPS == *,tps,* ]] && alive; then log tps; NQ_TPS_OUT=$RD/tps.jsonl python3 "$HERE/tps.py" > "$RD/tps.out" 2>&1; log "tps exit $?"; fi
if [[ $STEPS == *,greedy,* ]] && alive; then log greedy; python3 "$HERE/greedy.py" "$RD/greedy.json" > "$RD/greedy.out" 2>&1; log "greedy exit $?"; fi
if [[ $STEPS == *,stepcorr,* ]] && alive; then log stepcorr; python3 "$HERE/stepcorr.py" "$RD/sampler.jsonl" "$RD/stepcorr.json" 4 > "$RD/stepcorr.out" 2>&1; log "stepcorr exit $?"; fi
if [[ $STEPS == *,smoke,* ]] && alive; then log smoke
  python3 "$HERE/smoke.py" --runtime-dir "$RUN" --container "$NAME" $([[ -n ${E2E_NEEDLE_TOKENS:-} ]] && echo --needle-tokens $E2E_NEEDLE_TOKENS || echo --skip needle) > "$RD/smoke.out" 2>&1; log "smoke exit $?"
  cp "$RUN"/smoke-*.json "$RD/" 2>/dev/null; fi
if [[ $STEPS == *,kld,* ]] && alive; then log kld
  timeout 5400 docker exec "$NAME" python /data/kld-sampled-ahead-sentinel/kld_client.py > "$RD/kld.out" 2>&1; log "kld exit $?"; fi
if [[ $STEPS == *,prof,* ]] && alive; then log prof; python3 "$HERE/prof.py" "$RUN" "$RD/prof.json" > "$RD/prof.out" 2>&1; log "prof exit $?"; fi
if [[ $STEPS == *,hold,* ]] && alive; then
  # Keep serving (e.g. for SparkBench from gpu-host through a tunnel) until ~/cpp/lead/hold.release exists or
  # E2E_HOLD_MAX seconds pass; log the routing stats every 2 s meanwhile.
  log "hold start (release: touch ~/cpp/lead/hold.release)"; rm -f "$HOME/cpp/lead/hold.release"; touch "$RD/HOLDING"; H0=$(date +%s)
  while alive && [[ ! -f $HOME/cpp/lead/hold.release ]] && (( $(date +%s) - H0 < ${E2E_HOLD_MAX:-21600} )); do
    [[ -f $RUN/routing.json ]] && python3 -c 'import json,sys,time;d=json.load(open(sys.argv[1]));print(json.dumps({"t":time.time(),"routing":d}))' "$RUN/routing.json" >> "$RD/routing-log.jsonl" 2>/dev/null
    sleep 2; done
  rm -f "$RD/HOLDING"; log "hold end"; fi
alive || log "WARNING: container not running at end of tests (guard stop or crash)"
cp "$RUN/guard/host-memory-guard.json" "$RD/" 2>/dev/null
teardown; log "torn down"
if ls "$RUN"/output/confirmation-*/decode.f32 >/dev/null 2>&1; then
  docker run --rm --cpus 4 --memory 4g -v "$RUN/output:/o" -v "$HERE/pack_kld.py:/pack_kld.py:ro" --entrypoint python "$IMAGE" /pack_kld.py /o $(id -u) $(id -g) > "$RD/pack.out" 2>&1
  for f in "$RUN"/output/confirmation-*/decode.f16; do zstd -q -T8 -3 --rm "$f"; done
  cp "$RUN/kld-status.json" "$RD/" 2>/dev/null
fi
python3 "$HERE/summarize.py" "$RD"
log done
echo "$RD"
