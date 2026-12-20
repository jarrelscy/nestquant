#!/usr/bin/env bash
# Fetch a Spark run's zstd fp16 KLD logits (parallel ranged streams) and score them here.  usage: fetch_kld.sh <remote run dir> <local run dir>
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); RD=$1; L=$2; HOSTS=user@27949c5a15a04169.spark-33.ssh.enverge.dev
SSH=(ssh -o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/enverge-spark-watch/known_hosts -i $HOME/.ssh/id_ed25519 -o ServerAliveInterval=30)
SSHC="${SSH[*]}"; mkdir -p "$L/output"
rsync -a -e "$SSHC" --include '*/' --include 'decode.json' --exclude '*' $HOSTS:"$RD/rt/output/" "$L/output/"
for z in $("${SSH[@]}" $HOSTS "ls $RD/rt/output/confirmation-*/decode.f16.zst 2>/dev/null"); do
  w=$(basename "$(dirname "$z")"); sz=$("${SSH[@]}" $HOSTS "stat -c %s $z"); n=${FETCH_STREAMS:-6}; ch=$(( (sz + n - 1) / n )); pids=()
  [[ -f $L/output/$w/decode.f16.zst && $(stat -c %s "$L/output/$w/decode.f16.zst") == "$sz" ]] && continue
  part(){ local i=$1 want=$(( (i+1)*ch <= sz ? ch : sz - i*ch )) k
    for k in 1 2 3 4 5 6; do
      "${SSH[@]}" $HOSTS "tail -c +$((i*ch+1)) $z | head -c $ch" > "$L/output/$w/part$i" 2>/dev/null
      [[ $(stat -c %s "$L/output/$w/part$i") == "$want" ]] && return 0; sleep $((5*k)); done; return 1; }
  for i in $(seq 0 $((n-1))); do part $i & pids+=($!); sleep 2; done
  ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done; [[ $ok == 1 ]] || { echo "FETCH FAILED $w"; exit 1; }
  cat $(for i in $(seq 0 $((n-1))); do echo "$L/output/$w/part$i"; done) > "$L/output/$w/decode.f16.zst"; rm "$L/output/$w"/part*
  [[ $(stat -c %s "$L/output/$w/decode.f16.zst") == "$sz" ]] || { echo "SIZE MISMATCH $w"; exit 1; }
done
# keep the local logits for drafter on/off runs (per-position comparison between runs): KEEP_KLD_ZST=1 or a drnq-/dk- label
keep=${KEEP_KLD_ZST:-0}; case $(basename "$L") in drnq-*|dk*) keep=1;; esac
/home/jarrelscy/enverge-spark-watch/kld-spark/venv/bin/python "$HERE/kld_score.py" "$L" && { [[ $keep == 1 ]] || rm -f "$L"/output/confirmation-*/decode.f16.zst; } \
  && "${SSH[@]}" $HOSTS "rm -f $RD/rt/output/confirmation-*/decode.f16.zst"
