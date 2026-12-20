#!/usr/bin/env bash
# cpp/dr-nq: is the drafter-on target lower precision per token than the drafter-off target? (for lead; gpu-host driver)
# Runs the accepted teacher-forced KLD harness (4 BF16 confirmation windows, 8,188 positions) on this worktree's build
# with per-row 4-bit exposure logging (NQ_DR_ROWLOG, measurement only), in ABBA order:
#   on1  drafter on (K=5, launcher defaults)          off1 NUM_SPEC=0 (drafter off, KV pool kept at the K=5 size)
#   off2 NUM_SPEC=0                                    on2  drafter on
# plus one calibration arm that only raises 4-bit coverage, to measure KLD per point of hot-salience coverage:
#   wait1 drafter on + NQ_FLASH_WAIT_FOR_UPGRADES=1 (existing diagnostic: every desired upgrade lands before each pass)
# Each arm = one e2e_run.sh call = one exclusive-lock boot -> kld -> teardown on the Spark (~25-35 min each; the
# drafter-off windows decode at ~12 tok/s, ~11 min of KLD). Skip arms with ARMS="on1 off1" etc.
# Then: dr_rowlog_report.py prints, per run, committed-token hot salience coverage (overall, by row index in the verify
# pass, per-token p10/p50/p90), KLD by row index and by coverage quartile, and per-position paired dKL / dcoverage vs on1.
# Decision rule (CPP_NOTES.md section 5): exposure explains the drafter gap only if off-vs-on dcoverage is positive AND
# (dKL off-on) is negative beyond its block SE in both pairs AND its size matches slope(wait1) x dcoverage.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WT=$(cd "$HERE/../../.." && pwd)
RL=NQ_DR_ROWLOG=/data/kld-sampled-ahead-sentinel/dr_rowlog.bin
OUT=/data/Jarrel/nq-cpp/lead/e2e-results; declare -A DIR
for a in ${ARMS:-on1 off1 off2 on2 wait1}; do
  case $a in
    on*)   ENVSET=();;
    off*)  ENVSET=(NUM_SPEC=0);;
    wait*) ENVSET=();;
  esac
  FLAGS=("$RL"); [[ $a == wait* ]] && FLAGS+=(NQ_FLASH_WAIT_FOR_UPGRADES=1)
  log=$(env "${ENVSET[@]}" E2E_STEPS=kld E2E_LABEL=drnq-$a "$HERE/e2e_run.sh" "$WT" "${FLAGS[@]}" 2>&1 | tee /dev/stderr | tail -1)
  [[ -d $log ]] && DIR[$a]=$log || echo "arm $a failed: $log" >&2
done
runs=(); for a in on1 off1 off2 on2 wait1; do [[ -n ${DIR[$a]:-} ]] && runs+=("${DIR[$a]}"); done
/home/jarrelscy/enverge-spark-watch/kld-spark/venv/bin/python "$HERE/dr_rowlog_report.py" "${runs[@]}" | tee "$OUT/drnq-exposure-report-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
