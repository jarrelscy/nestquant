#!/usr/bin/env bash
# gpu-host driver: sync a worktree to the Spark, run e2e.sh there (exclusive lock), fetch results, score KLD here.
#   e2e_run.sh <gpu-host worktree> [KEY=VAL ...]        (shell env E2E_LABEL/E2E_STEPS/E2E_BUILD/NQ_TPS_LONG pass through)
# Results: /data/Jarrel/nq-cpp/lead/e2e-results/<run name>/summary.json
set -uo pipefail
# Run from a private copy so edits to this file during a run cannot corrupt the running wrapper.
if [[ -z ${E2E_RUN_COPY:-} ]]; then
  t=$(mktemp "$(dirname "${BASH_SOURCE[0]}")/.e2e_run.XXXXXX.sh"); cp "${BASH_SOURCE[0]}" "$t"
  E2E_RUN_COPY=1 E2E_RUN_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) exec bash "$t" "$@"
fi
HERE=$E2E_RUN_HERE; trap 'rm -f "${BASH_SOURCE[0]}"' EXIT
WT=$(cd "${1:?worktree}" && pwd); shift; NAME=$(basename "$WT")
HOSTS=user@27949c5a15a04169.spark-33.ssh.enverge.dev
SSH=(ssh -o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/enverge-spark-watch/known_hosts -i $HOME/.ssh/id_ed25519 -o ServerAliveInterval=30)
SSHC="${SSH[*]}"
rsync_retry(){ local k; for k in 1 2 3 4 5; do rsync "$@" && return 0; sleep $((10*k)); done; echo "rsync failed: $*"; exit 1; }
REV="$(git -C "$WT" rev-parse HEAD) $(git -C "$WT" status --porcelain -- sm120 spark/flash streaming | wc -l | xargs printf 'dirty_files=%s')"
TMPD=$(mktemp -d); echo "$NAME $REV" > "$TMPD/GIT_REV"
"${SSH[@]}" $HOSTS "mkdir -p ~/cpp/lead/wt/$NAME ~/cpp/lead/e2e"
rsync_retry -a --delete --exclude __pycache__ --exclude results --exclude eval -e "$SSHC" "$WT/sm120" "$WT/streaming" "$TMPD/GIT_REV" $HOSTS:cpp/lead/wt/$NAME/
"${SSH[@]}" $HOSTS "mkdir -p ~/cpp/lead/wt/$NAME/spark"
rsync_retry -a --delete --exclude __pycache__ -e "$SSHC" "$WT/spark/flash" $HOSTS:cpp/lead/wt/$NAME/spark/
rsync_retry -a --delete --exclude __pycache__ --exclude ".e2e_run.*" -e "$SSHC" "$HERE/" $HOSTS:cpp/lead/e2e/
"${SSH[@]}" $HOSTS "chmod +x ~/cpp/lead/e2e/e2e.sh; ln -sf ~/cpp/lead/e2e/e2e.sh ~/cpp/lead/e2e.sh"
ENVS="E2E_BUILD=${E2E_BUILD:-} NQ_TPS_LONG=${NQ_TPS_LONG:-0}"
[[ -n ${E2E_LABEL:-} ]] && ENVS+=" E2E_LABEL=$E2E_LABEL"
[[ -n ${E2E_STEPS:-} ]] && ENVS+=" E2E_STEPS=$E2E_STEPS"
[[ -n ${E2E_HOLD_MAX:-} ]] && ENVS+=" E2E_HOLD_MAX=$E2E_HOLD_MAX"
[[ -n ${E2E_PROF_TOKENS:-} ]] && ENVS+=" E2E_PROF_TOKENS=$E2E_PROF_TOKENS"
[[ -n ${E2E_BOOT_TRIES:-} ]] && ENVS+=" E2E_BOOT_TRIES=$E2E_BOOT_TRIES"
[[ -n ${NQ_CONTAINER_MEM+x} ]] && ENVS+=" NQ_CONTAINER_MEM=$NQ_CONTAINER_MEM"
[[ -n ${E2E_TAKEOVER:-} ]] && ENVS+=" E2E_TAKEOVER=$E2E_TAKEOVER"
[[ -n ${E2E_NEEDLE_TOKENS:-} ]] && ENVS+=" E2E_NEEDLE_TOKENS=$E2E_NEEDLE_TOKENS"
[[ -n ${NUM_SPEC:-} ]] && ENVS+=" NUM_SPEC=$NUM_SPEC"   # launcher knob (cpp/dr-nq): 0 = drafter off
LOGF=cpp/lead/e2e-$(date -u +%Y%m%dT%H%M%SZ)-$NAME.out
"${SSH[@]}" $HOSTS "$ENVS setsid nohup ~/cpp/lead/e2e.sh ~/cpp/lead/wt/$NAME $* > ~/$LOGF 2>&1 < /dev/null & echo \$! > ~/$LOGF.pid"
echo "started; remote log ~/$LOGF"
while :; do sleep 60
  st=$("${SSH[@]}" $HOSTS "kill -0 \$(cat ~/$LOGF.pid) 2>/dev/null && echo RUNNING || echo DONE" 2>/dev/null) || continue
  [[ $st == DONE ]] && break
done
RD=$("${SSH[@]}" $HOSTS "tail -1 ~/$LOGF"); echo "remote run dir: $RD"
[[ $RD == /home/user/cpp/lead/runs/* ]] || { "${SSH[@]}" $HOSTS "tail -30 ~/$LOGF"; exit 1; }
L=/data/Jarrel/nq-cpp/lead/e2e-results/$(basename "$RD"); mkdir -p "$L"
rsync -a -e "$SSHC" --exclude src --exclude 'rt/output' --exclude 'rt/prof' --exclude 'rt/vllm_overlay' --exclude 'rt/tokens' $HOSTS:"$RD/" "$L/"
"$HERE/fetch_kld.sh" "$RD" "$L"
echo "$L"
