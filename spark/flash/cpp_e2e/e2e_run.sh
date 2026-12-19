#!/usr/bin/env bash
# gpu-host driver: sync a worktree to the Spark, run e2e.sh there (exclusive lock), fetch results, score KLD here.
#   e2e_run.sh <gpu-host worktree> [KEY=VAL ...]        (shell env E2E_LABEL/E2E_STEPS/E2E_BUILD/NQ_TPS_LONG pass through)
# Results: /data/Jarrel/nq-cpp/lead/e2e-results/<run name>/summary.json
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WT=$(cd "${1:?worktree}" && pwd); shift; NAME=$(basename "$WT")
HOSTS=user@27949c5a15a04169.spark-33.ssh.enverge.dev
SSH=(ssh -o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/enverge-spark-watch/known_hosts -i $HOME/.ssh/id_ed25519 -o ServerAliveInterval=30)
SSHC="${SSH[*]}"
REV="$(git -C "$WT" rev-parse HEAD) $(git -C "$WT" status --porcelain -- sm120 spark/flash streaming | wc -l | xargs printf 'dirty_files=%s')"
TMPD=$(mktemp -d); echo "$NAME $REV" > "$TMPD/GIT_REV"
"${SSH[@]}" $HOSTS "mkdir -p ~/cpp/lead/wt/$NAME ~/cpp/lead/e2e"
rsync -a --delete --exclude __pycache__ --exclude results --exclude eval -e "$SSHC" "$WT/sm120" "$WT/streaming" "$TMPD/GIT_REV" $HOSTS:cpp/lead/wt/$NAME/
"${SSH[@]}" $HOSTS "mkdir -p ~/cpp/lead/wt/$NAME/spark"
rsync -a --delete --exclude __pycache__ -e "$SSHC" "$WT/spark/flash" $HOSTS:cpp/lead/wt/$NAME/spark/
rsync -a --delete --exclude __pycache__ -e "$SSHC" "$HERE/" $HOSTS:cpp/lead/e2e/
"${SSH[@]}" $HOSTS "chmod +x ~/cpp/lead/e2e/e2e.sh; ln -sf ~/cpp/lead/e2e/e2e.sh ~/cpp/lead/e2e.sh"
ENVS="E2E_BUILD=${E2E_BUILD:-} NQ_TPS_LONG=${NQ_TPS_LONG:-0}"
[[ -n ${E2E_LABEL:-} ]] && ENVS+=" E2E_LABEL=$E2E_LABEL"
[[ -n ${E2E_STEPS:-} ]] && ENVS+=" E2E_STEPS=$E2E_STEPS"
[[ -n ${E2E_HOLD_MAX:-} ]] && ENVS+=" E2E_HOLD_MAX=$E2E_HOLD_MAX"
[[ -n ${E2E_PROF_TOKENS:-} ]] && ENVS+=" E2E_PROF_TOKENS=$E2E_PROF_TOKENS"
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
rsync -a -e "$SSHC" --include '*/' --include 'decode.json' --exclude '*' $HOSTS:"$RD/rt/output/" "$L/output/"
# parallel ranged fetch of the zstd fp16 logits (the tunnel is ~1.3 MB/s per stream)
for z in $("${SSH[@]}" $HOSTS "ls $RD/rt/output/confirmation-*/decode.f16.zst 2>/dev/null"); do
  w=$(basename "$(dirname "$z")"); sz=$("${SSH[@]}" $HOSTS "stat -c %s $z"); n=12; ch=$(( (sz + n - 1) / n )); pids=()
  for i in $(seq 0 $((n-1))); do "${SSH[@]}" $HOSTS "tail -c +$((i*ch+1)) $z | head -c $ch" > "$L/output/$w/part$i" & pids+=($!); done
  wait "${pids[@]}"; cat $(for i in $(seq 0 $((n-1))); do echo "$L/output/$w/part$i"; done) > "$L/output/$w/decode.f16.zst"; rm "$L/output/$w"/part*
  [[ $(stat -c %s "$L/output/$w/decode.f16.zst") == "$sz" ]] || echo "SIZE MISMATCH $w"
done
if ls "$L"/output/confirmation-*/decode.f16.zst >/dev/null 2>&1; then
  /home/jarrelscy/enverge-spark-watch/kld-spark/venv/bin/python "$HERE/kld_score.py" "$L" && rm -f "$L"/output/confirmation-*/decode.f16.zst \
    && "${SSH[@]}" $HOSTS "rm -f $RD/rt/output/confirmation-*/decode.f16.zst"
fi
echo "$L"
