#!/bin/bash
# T40 auto-start: full NQ decode -> tf_export -> native routing labels, once the encode campaign is finished.
#   setsid nohup threads/40-ergo/decode_chain.sh > /data/Jarrel/ergo-nq/logs/decode_chain.log 2>&1 < /dev/null &
#   threads/40-ergo/decode_chain.sh --check      # print the start condition now, start nothing (exit 0 = ready)
#
# Start condition (all must hold, polled every 5 min):
#   C1  OUT/COMPLETE exists, its "layers" == 1..63, and every OUT/layers/L{1..63}/ has manifest.json + tp0..3.safetensors
#       with the byte sizes the manifest records
#   C2  no campaign driver / watchdog process (threads/40-ergo/campaign.py run, watchdog.sh) and ROOT/driver.pid not alive
#   C3  no enc_layer.py / fin_layer.py process on the host, and no GPU compute app whose command line is one of them
#   C4  every GPU 0-3 has <= 4 GiB used (the root hai-ml cxr server holds ~1.8 GiB on GPU 1; anything bigger = someone
#       else's job: wait, never kill)
#   C5  host MemAvailable >= 190 GB at start (pinned RAM tier = MemAvailable - 104 GB, capped at 130 GB: >= 86 GB
#       pinned; >= ~90 GB stays available after the load, >= ~78 during it). Fallback: once C1-C4 have held for 30 min,
#       MemAvailable >= 185 GB is accepted (logged), so other jobs' RAM cannot park the GPUs forever.
# Steps (stop at the first failure; RAM guard: MemAvailable < 75 GB on 2 polls 15 s apart -> TERM the step, chain stops;
#   user hard floor 60 GB):
#   1  ergo_decode.py run, NQ, 4 GPUs, maxctx 6144, batch 24, RAM tier <= 105 GB prefetched one layer ahead, deadline
#      STOP_AT (default 18:45Z), ROUTER-EXACT L4: every routed expert whose L4 residual is
#      resident decodes at L4 (GPU tier: top train-share residuals that fit next to base planes + KV + 6 GiB headroom;
#      pinned RAM tier: the next ones, staged per layer per step on a copy stream), the rest at L2. Target 1.5M decoded
#      tokens; NQ top-64 log-probs saved per decoded token; per-step per-layer L4 share in RUN/l4frac.f32.
#      In-process preflight after >= 10 min / 3000 sampled tokens: >= 8 tok/s, mean logp >= -2.0, distinct 4-grams >= 0.5,
#      L4 share of routed >= 0.75 (exit 3 = preflight failed -> stop). Resumable: rerunning skips finished prompts.
#   2  tf_export.py -> TF corpus (8192-token windows)
#   3  cap_fwd.py --routing-only --gen-top, 4 ranks (one per GPU) -> native ids / p / rho per layer + native top-64
#      log-probs on the decoded positions
#   4  kl_report.py -> RUN/kl_report.json: KL(native || NQ) on decoded positions, overall / split / category / source
#   5  hot-set predictor on the traces (only if the KL report says the decode was sane: >= 100k scored positions,
#      KL <= 1.0 nat, NQ-top-64 miss mass <= 0.5, native NLL of the decoded tokens <= 3.0, unmatched <= 1%):
#      pred_blocks_tr.py (native labels, decoded positions only; train sources = train, every 10th train trace = early
#      stopping, holdout datasets = report) -> pred_train.py fit --target cnt (GPU 0) -> eval at 58/64/72/80/96
#      slots/layer with the serving swap budget (3 slots/layer for swaps in flight: H = slots - 3, <= 3 swaps per
#      refresh), net vs per-window oracle vs EMA vs static, hot % of activated -> PRED dir; summary to PROGRESS.md
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/data/Jarrel/nqenv/bin/python
OUT=/pool/jarrelscy/models/Ergo-NestQuant-1.5-4bit
ROOT=/data/Jarrel/ergo-nq/campaign
RUN=/data/Jarrel/ergo-nq/decode/runs/nq_full
TF=/data/Jarrel/ergo-nq/decode/tf/nq_full
TFCAP=/pool/jarrelscy/ergo-nq-tfcap
TARGET=${TARGET:-1500000}
STOP_AT=${STOP_AT:-$(date -u -d "2026-12-04 18:45" +%s)}   # decode ends here; labels + predictor after, done by ~22:00Z
PRED=/data/Jarrel/ergo-nq/pred/decode_v1
ts() { date -u +%FT%TZ; }
avail_gb() { awk '/MemAvailable/ {printf "%d", $2 / 1e6}' /proc/meminfo; }

OK14_SINCE=""
check() {
    local ok=0 r
    r=$($PY - "$OUT" <<'EOF'
import json, os, sys
out = sys.argv[1]
bad = []
if not os.path.exists(f"{out}/COMPLETE"):
    bad.append("no OUT/COMPLETE")
else:
    c = json.load(open(f"{out}/COMPLETE"))
    if sorted(c.get("layers", [])) != list(range(1, 64)):
        bad.append(f"COMPLETE layers {len(c.get('layers', []))}/63")
n = 0
for L in range(1, 64):
    d = f"{out}/layers/L{L}"
    try:
        m = json.load(open(f"{d}/manifest.json"))
        assert all(os.path.getsize(f"{d}/{f}") == v["bytes"] for f, v in m["files"].items()) and len(m["files"]) == 4
        n += 1
    except Exception:
        pass
if n < 63:
    bad.append(f"final layers {n}/63")
print("ok" if not bad else "; ".join(bad))
EOF
)
    echo "C1 layers: $r"; [ "$r" = ok ] || ok=1
    local camp
    camp=$(pgrep -f "^[^ ]*python[^ ]* [^ ]*40-ergo/campaign.py run|^/bin/bash [^ ]*watchdog.sh" | tr '\n' ' ')
    local dp; dp=$(cat "$ROOT/driver.pid" 2>/dev/null)
    if [ -n "$dp" ] && kill -0 "$dp" 2>/dev/null; then camp="$camp driver.pid=$dp"; fi
    echo "C2 campaign driver/watchdog: ${camp:-none}"; [ -z "$camp" ] || ok=1
    local wk gw p
    wk=$(pgrep -f "^[^ ]*python[^ ]* [^ ]*(enc_layer|fin_layer)\.py" | tr '\n' ' ')
    gw=""
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -qE "enc_layer.py|fin_layer.py" && gw="$gw $p"
    done
    echo "C3 enc/fin workers: host [${wk:-none}] gpu [${gw:-none}]"; [ -z "$wk$gw" ] || ok=1
    local used busy=""
    used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr -d ' ')
    for l in $used; do [ "${l#*,}" -gt 4096 ] && busy="$busy GPU${l%,*}=${l#*,}MiB"; done
    echo "C4 GPU memory used: $(echo $used | tr '\n' ' ') -> ${busy:+busy:}${busy:-ok}"; [ -z "$busy" ] || ok=1
    local av; av=$(avail_gb)
    local need=190
    if [ $ok -eq 0 ]; then
        [ -z "$OK14_SINCE" ] && OK14_SINCE=$(date +%s)
        [ $(( $(date +%s) - OK14_SINCE )) -ge 1800 ] && need=185
    else
        OK14_SINCE=""
    fi
    echo "C5 host MemAvailable ${av} GB (need >= $need$([ $need -eq 185 ] && echo ', fallback after C1-C4 held 30 min'))"
    [ "$av" -ge $need ] || ok=1
    return $ok
}

# run a step (one or more commands in background), RAM guard while any is alive; returns the worst exit code
guarded() {
    local pids=() low=0 rc=0 p
    while [ $# -gt 0 ]; do eval "$1" & pids+=($!); shift; done
    while :; do
        local alive=0
        for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ $alive -eq 0 ] && break
        if [ "$(avail_gb)" -lt 75 ]; then low=$((low + 1)); else low=0; fi
        if [ $low -ge 2 ]; then
            echo "$(ts) RAM GUARD: MemAvailable $(avail_gb) GB < 75 twice -> TERM ${pids[*]}"
            for p in "${pids[@]}"; do pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; done
            sleep 30
            for p in "${pids[@]}"; do pkill -KILL -P "$p" 2>/dev/null; kill -KILL "$p" 2>/dev/null; done
            return 99
        fi
        sleep 15
    done
    for p in "${pids[@]}"; do wait "$p"; local c=$?; [ $c -gt $rc ] && rc=$c; done
    return $rc
}

if [ "${1:-}" = "--check" ]; then
    echo "$(ts) start-condition check (nothing is started)"
    check; rc=$?; echo "READY=$([ $rc -eq 0 ] && echo yes || echo no)"; exit $rc
fi

exec 9>/data/Jarrel/ergo-nq/decode/decode_chain.lock
flock -n 9 || { echo "$(ts) another decode_chain is running"; exit 0; }
cd "$HERE"
echo "$(ts) decode_chain start (pid $$), waiting for the start condition"
n=0
until check > /tmp/decode_chain_check.$$ 2>&1; do
    [ $((n % 6)) -eq 0 ] && { echo "$(ts) not ready:"; sed 's/^/    /' /tmp/decode_chain_check.$$; }
    n=$((n + 1)); sleep 300
done
echo "$(ts) START CONDITION MET:"; sed 's/^/    /' /tmp/decode_chain_check.$$; rm -f /tmp/decode_chain_check.$$
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
mkdir -p "$RUN" "$TF" "$TFCAP"

GEN=$([ -f $RUN/meta.jsonl ] && $PY -c "import json;print(sum(json.loads(l)['n_gen'] for l in open('$RUN/meta.jsonl')))" || echo 0)
rc=0
if [ "$GEN" -ge "$TARGET" ]; then
    echo "$(ts) STEP 1 skipped: $GEN decoded tokens already >= target $TARGET"
else
echo "$(ts) STEP 1 decode -> $RUN (log $RUN/decode.log; $GEN decoded tokens before)"
guarded "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1,2,3 $PY ergo_decode.py run --mode nq --gpus 0,1,2,3 --layers 0-63 --batch 24 \
    --maxctx 6144 --max-new 5632 --target-gen $TARGET --group 8 --ram-tier-gb -1 --ram-reserve-gb 100 --ram-cap-gb 105 --headroom 6 \
    --stage-slots 40 --prefetch --stop-at $STOP_AT --preflight-s 600 --preflight-min-gen 3000 --preflight-min-tps 8 \
    --preflight-min-l4 0.78 --profile-steps 12 --report-s 300 --out $RUN >> $RUN/decode.log 2>&1"
rc=$?
grep -E "PREFLIGHT|tier plan|finished" "$RUN/decode.log" | tail -5
fi
if [ $rc -ne 0 ]; then
    [ $rc -eq 3 ] && echo "$(ts) STEP 1 PREFLIGHT FAILED (see $RUN/preflight.json, preflight_samples.txt): chain stops" \
                  || echo "$(ts) STEP 1 decode exit $rc: chain stops (rerun the chain to resume)"
    exit $rc
fi
echo "$(ts) STEP 1 done: $(wc -l < $RUN/meta.jsonl) sequences, $($PY -c "import json;print(sum(json.loads(l)['n_gen'] for l in open('$RUN/meta.jsonl')))") decoded tokens"

echo "$(ts) STEP 2 tf_export -> $TF"
guarded "$PY tf_export.py --runs $RUN --out $TF --seq 8192 >> $RUN/tf_export.log 2>&1" || { echo "$(ts) STEP 2 failed"; exit 1; }
cat "$TF/summary.json"

echo "$(ts) STEP 3 native routing labels (cap_fwd --routing-only, 4 ranks) -> $TFCAP"
guarded "CUDA_VISIBLE_DEVICES=0 $PY cap_fwd.py --rank 0 --nrank 4 --corpus $TF --out $TFCAP --seq 8192 --routing-only --gen-top --chunk 2 >> $TFCAP/r0.log 2>&1" \
        "CUDA_VISIBLE_DEVICES=1 $PY cap_fwd.py --rank 1 --nrank 4 --corpus $TF --out $TFCAP --seq 8192 --routing-only --gen-top --chunk 2 >> $TFCAP/r1.log 2>&1" \
        "CUDA_VISIBLE_DEVICES=2 $PY cap_fwd.py --rank 2 --nrank 4 --corpus $TF --out $TFCAP --seq 8192 --routing-only --gen-top --chunk 2 >> $TFCAP/r2.log 2>&1" \
        "CUDA_VISIBLE_DEVICES=3 $PY cap_fwd.py --rank 3 --nrank 4 --corpus $TF --out $TFCAP --seq 8192 --routing-only --gen-top --chunk 2 >> $TFCAP/r3.log 2>&1"
rc=$?
tail -n 2 $TFCAP/r*.log
[ $rc -eq 0 ] || { echo "$(ts) STEP 3 exit $rc (cap_fwd resumes from its checkpoints on rerun)"; exit $rc; }
echo "$(ts) STEP 4 KL(native || NQ) on decoded positions -> $RUN/kl_report.json"
$PY kl_report.py --tf $TF --cap $TFCAP --out $RUN/kl_report.json || { echo "$(ts) STEP 4 kl_report failed: no predictor training"; exit 1; }
SANE=$($PY - "$RUN/kl_report.json" <<'EOF2'
import json, sys
r = json.load(open(sys.argv[1])); a = r["all"]
bad = []
if a["n"] < 100000: bad.append(f"n {a['n']} < 100000")
if a["kl"] > 1.0: bad.append(f"KL {a['kl']:.3f} > 1.0")
if a["miss_mass"] > 0.5: bad.append(f"miss {a['miss_mass']:.3f} > 0.5")
if a["native_nll"] > 3.0: bad.append(f"native NLL {a['native_nll']:.3f} > 3.0")
if r.get("_unmatched_positions", 0) > 0.01 * a["n"]: bad.append(f"unmatched {r['_unmatched_positions']}")
print("ok" if not bad else "; ".join(bad))
EOF2
)
echo "$(ts) decode sanity from the KL report: $SANE"
[ "$SANE" = ok ] || { echo "$(ts) DECODE LOOKS BROKEN: predictor training skipped. DECODE_CHAIN_DONE (no predictor)"; exit 4; }

echo "$(ts) STEP 5 hot-set predictor -> $PRED"
mkdir -p $PRED
guarded "$PY pred_blocks_tr.py --tf $TF --cap $TFCAP --out $PRED/blk >> $PRED/blocks.log 2>&1" || { echo "$(ts) STEP 5 blocks failed"; exit 1; }
guarded "CUDA_VISIBLE_DEVICES=0 $PY pred_train.py fit --blk $PRED/blk --target cnt --out $PRED/net_cnt.pt >> $PRED/fit.log 2>&1" \
    || { echo "$(ts) STEP 5 fit failed"; exit 1; }
guarded "CUDA_VISIBLE_DEVICES=0 $PY pred_train.py eval --net $PRED/net_cnt.pt --blk $PRED/blk --target cnt --splits 2,1 \
    --slots 58,64,72,80,96 --json $PRED/eval_slots.json >> $PRED/eval.log 2>&1" || { echo "$(ts) STEP 5 eval failed"; exit 1; }
grep -E "^slots" $PRED/eval.log
$PY - "$PRED/eval_slots.json" "$RUN/kl_report.json" >> /data/Jarrel/ergo-nq/PROGRESS.md <<'EOF2'
import json, sys, time
e = json.load(open(sys.argv[1])); k = json.load(open(sys.argv[2]))
print(f"\n### Hot-set predictor decode_v1 (auto, decode_chain step 5, {time.strftime('%Y-%m-%d %H:%MZ', time.gmtime())})")
print("- Trained on native routing labels of the NQ decode traces, decoded positions only, train sources; target cnt.")
print(f"- Decode quality: KL(native || NQ) {k['all']['kl']:.4f} over {k['all']['n']} decoded positions "
      f"(miss mass {k['all']['miss_mass']:.4f}); per category: " +
      ", ".join(f"{c[4:]} {v['kl']:.4f}" for c, v in k.items() if c.startswith("cat/")))
print("- Hot % of activated (holdout datasets, split 2), H = slots - 3 floating, <= 3 swaps/refresh, 16-token refresh:")
print("| slots/layer | net | per-window oracle | EMA4 cnt | EMA16 cnt | static |")
print("|---|---|---|---|---|---|")
for ns, sm in sorted(e["by_slots"].items(), key=lambda t: int(t[0])):
    v = sm["2"]
    print(f"| {ns} | {100 * v['net']['cnt']:.1f}% | {100 * v['oracle_win']['cnt']:.1f}% | {100 * v['ema4_cnt']['cnt']:.1f}% "
          f"| {100 * v['ema16_cnt']['cnt']:.1f}% | {100 * v['static']['cnt']:.1f}% |")
print("- Files: pred/decode_v1/net_cnt.pt, eval_slots.json (splits 2 holdout, 1 early-stop train traces), blk/.")
EOF2
echo "$(ts) PREDICTOR_DONE: $PRED"
echo "$(ts) DECODE_CHAIN_DONE"
