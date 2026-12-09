#!/bin/bash
# Ergo NestQuant 1.5/4 on 4x RTX PRO 6000 (SM120, 96 GB), TP4, OpenAI API on ${PORT:-8001} (model names: ergo-nq, local).
# Official vllm/vllm-openai:amazon-fmr-ergo image + bind-mounted overlay of vllm/models/ergo/model.py (generated here by
# make_overlay.py from the image's own file) that replaces the routed experts with NestQuant kernels (ergo_nq.py +
# ergo_moe.cu, JIT-built into $BUILD on first start).
# env: ART    weights root (layers/L*/manifest.json + tp*.safetensors, model/, serving/) = an `hf download` of
#             jarrelscy/Ergo-NestQuant-1.5-4bit, or a tree whose tp*.safetensors are symlinks onto several NVMe drives
#      MOUNTS extra "-v src:dst" mounts so symlink targets resolve (default: /nvme1,3,4,5 + /pool/jarrelscy/models if present)
#      NHOT (level-4 slots per layer), MAXLEN, UTIL, KVMEM (bytes), MNBT (prefill chunk = layer-major window), SEQS (default 1:
#      concurrent requests share one hot set and mix their routing, which breaks NestQuant's decode quality),
#      LMPF (1/0), LMPF_MIN, LMPFW (1: windowed layer-major prefill), HOT (float|static), GPUS (all), PORT, NAME, IMG, BUILD, EXTRA_ARGS, EXTRA_ENV ("-e K=V ..."),
#      SPEC (speculative-config JSON; adds --draft-kv-pool) or SPEC_K (DSpark draft tokens; DRAFT, DRAFT_SAMPLE, REJECT,
#      DRAFT_POOL_FRAC), CG (compilation-config JSON)
#      KV_SSD (1: SSD-only KV-cache tier, ergo_kvssd.py; default 0 = off), KV_SSD_DIR (default /data/Jarrel/ergo-nq/kvssd),
#      KV_SSD_GB (size cap, default 256), KV_SSD_RESERVE_GB (free space left on that disk, 20), KV_SSD_THREADS (load
#      threads per rank, 8), KV_SSD_DIO (O_DIRECT, 1), KV_SSD_CRC (1), KV_SSD_NS (namespace salt; default the ART dir name:
#      change it when the weights change), KV_SSD_KEEP_ON_RESET (1: /reset_prefix_cache leaves the SSD files; default 0)
#      SSD layout: STRIPE (stripe dir pattern, {d} = drive id; stripe_nvme.py --out), STRIPE_W (drive:GiB/s list;
#      stripe_nvme.py --w, also sizes the per-drive read threads unless DQ_THREADS is set), RING_RAM_GB (pinned RAM tier
#      per rank for the prefill ring)
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NQ=${NQ:-$(cd "$HERE/../../.." && pwd)}
NAME=${NAME:-ergo-nq}
IMG=${IMG:-vllm/vllm-openai:amazon-fmr-ergo}
ART=${ART:-/pool/jarrelscy/models/Ergo-NQ-serve}
BUILD=${BUILD:-/data/Jarrel/ergo-nq/serve/build}
OV=${OV:-$BUILD/overlay}
PK=/usr/local/lib/python3.14/dist-packages/vllm/models/ergo
KEY="${VLLM_API_KEY:-}"
[ -z "$KEY" ] && [ -f /home/jarrelscy/homeassistant/.env ] && KEY="$(grep -oP '(?<=^VLLM_API_KEY=).*' /home/jarrelscy/homeassistant/.env | tr -d '"'"'"'"' | tail -1)"
# scripted (non-interactive) boots do not source ~/.bashrc, where the key is exported: read it there too, and refuse to
# start an open server (NO_AUTH=1 = explicitly allow no key)
[ -z "$KEY" ] && [ -f "$HOME/.bashrc" ] && KEY="$(grep -oP '(?<=^export VLLM_API_KEY=).*' "$HOME/.bashrc" | tr -d '"'"'"'"' | tail -1)"
if [ -z "$KEY" ] && [ "${NO_AUTH:-0}" != 1 ]; then
  echo "ERROR: no VLLM_API_KEY (env, /home/jarrelscy/homeassistant/.env, ~/.bashrc export); refusing to start an unauthenticated server (NO_AUTH=1 to override)" >&2
  exit 1
fi
mkdir -p "$BUILD" "$OV"
docker image inspect "$IMG" >/dev/null 2>&1 || docker pull "$IMG"
# overlay from the image's own model.py (so it always matches the image)
if [ ! -s "$OV/model.py" ] || [ "$HERE/make_overlay.py" -nt "$OV/model.py" ]; then
  docker run --rm --entrypoint cat "$IMG" $PK/model.py > "$OV/model.image.py"
  python3 "$HERE/make_overlay.py" "$OV/model.image.py" "$OV/model.py"
fi
# CUDA library headers the image's nvcc lacks (its pip nvidia/cu13 headers clash with nvcc 13.2): copy only the missing ones
if [ ! -s "$BUILD/inc/cusparse.h" ]; then
  docker run --rm --entrypoint bash -v "$BUILD":/ergobuild "$IMG" -c 'mkdir -p /ergobuild/inc; S=/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include
    for f in $(cd $S && find . -maxdepth 1 -name "*.h" -printf "%f\n"); do [ -e /usr/local/cuda/include/$f ] || cp $S/$f /ergobuild/inc/; done'
fi
# SSD layout: stripe copy of the 4-bit residuals (stripe_nvme.py). Defaults = the measured box (drives 5,1,3,4).
[ -z "${STRIPE:-}" ] && STRIPE='/nvme{d}/ergonq2'
STRIPE_W=${STRIPE_W:-5:13.1,1:6.8,3:6.8,4:6.4}
STRIPE_IDS=$(echo "$STRIPE_W" | tr ',' '\n' | cut -d: -f1)
# per-drive read threads: 8 for the fastest drive, the others in proportion to speed (min 2) = 5:8,1:4,3:4,4:4 by default
DQ_THREADS=${DQ_THREADS:-$(echo "$STRIPE_W" | awk -F'[:,]' '{m=0; for(i=2;i<=NF;i+=2) if($i>m) m=$i; s="";
  for(i=1;i<=NF;i+=2){t=int(8*$(i+1)/m+0.5); if(t<2) t=2; s=s (s==""?"":",") $i ":" t} print s}')}
if [ -z "${MOUNTS+x}" ]; then
  MOUNTS=""
  for d in /nvme1 /nvme3 /nvme4 /nvme5 /pool/jarrelscy/models; do [ -d $d ] && MOUNTS="$MOUNTS -v $d:$d:ro"; done
  for i in $STRIPE_IDS; do sd="${STRIPE//\{d\}/$i}"; top="/$(echo "$sd" | cut -d/ -f2)"
    case " $MOUNTS " in *" -v $top:$top:ro "*) ;; *) [ -d "$sd" ] && MOUNTS="$MOUNTS -v $sd:$sd:ro";; esac; done
fi
docker rm -f $NAME >/dev/null 2>&1 || true
KV=( --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window )
CGDEF='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'   # CG overrides
# Decode production defaults (DEC_PROD=1, default; DEC_PROD=0 = bare; decode agent 2026-12-05, PROGRESS "Decode push"):
# decode megakernel (fused router + P2P MoE finalize with fp32 wire, run table, K2 cfg, shared expert on a side stream),
# deterministic split-K in the NQ MoE kernels (NQ_DET: bit-reproducible with a static hot set, no measurable cost), hot-set
# predictor swap cap 12 (was 6) + block length 4x the plain spec default (live L4 share ~51% -> ~63%, no speed cost), DSpark
# FP8 draft with SPEC_K=3 unless SPEC_K is set (SPEC_K= empty = no draft). EXTRA_ENV entries come later and override.
if [ "${DEC_PROD:-1}" = 1 ]; then
  SPEC_K=${SPEC_K-3}
  DRAFT=${DRAFT:-/pool/jarrelscy/models/Ergo-dspark-fp8}
  [ -n "$SPEC_K" ] && BLKDIV=${BLKDIV:-$(awk -v k=$SPEC_K 'BEGIN{d=4*(k+1)/3; if(k<=3)d=4; printf "%.2f", d}')}
  DECD="-e ERGO_MK=1 -e ERGO_MK_RUNS=1 -e ERGO_MK_CFGDN=1,8,4 -e ERGO_MK_SHOVL=1 -e ERGO_NQ_DEFS=NQ_DET"
  DECD="$DECD -e ERGO_SWAP_CAP=${SWAP_CAP:-12}"
  # hot-set stack (2026-12-07 live gate, PROGRESS "Live gate" / "Flash-way forced-decode KL"): jT salience predictor from
  # sum p^2 block stats (falls back to serving/predictor/net_cnt.pt with a warning if the checkpoint is missing), no
  # demotion of a promoted expert before its first hit (4 refreshes grace), decode promotions from the pinned RAM tier
  # with O_DIRECT misses and 2 staging sets, no lazy tier fills before the boot-time tier prefill (prior fill rule)
  PD=${PRED_DIR:-/nqart/serving/predictor}
  DECD="$DECD -e ERGO_SALP=${SALP:-1} -e ERGO_SALP_CE=${SALP_CE:-$PD/delta_full.json} -e ERGO_NET=${NET:-$PD/jt_sal.pt}"
  # JT2 (default 1 since 2026-12-08; JT2=0 = the jT block refresh): refresh every JT2_TOK committed tokens with
  # refresh-aligned jT, hysteresis HM 2, token-bucket swap budget JT2_RATE swaps/layer/token; grace counted in (4x more
  # frequent) refreshes -> PROTECT 16 by default under JT2
  if [ "${JT2:-1}" = 1 ]; then
    DECD="$DECD -e ERGO_JT2=1 -e ERGO_HM=${HM:-2} -e ERGO_JT2_TOK=${JT2_TOK:-4} -e ERGO_JT2_RATE=${JT2_RATE:-0.25}"
    PROTECT=${PROTECT:-16}
  fi
  DECD="$DECD -e ERGO_PROTECT=${PROTECT:-4} -e ERGO_DEC_RAMTIER=${DEC_RAMTIER:-1} -e ERGO_DEC_DIO=${DEC_DIO:-1}"
  DECD="$DECD -e ERGO_DEC_SETS=${DEC_SETS:-2} -e ERGO_TIER_LAZY_HOLD=${TIER_LAZY_HOLD:-1}"
  # STREAM_FAST (default 1 since 2026-12-08; 0 = prior-filled tier, serial misses): RAM tier filled by JT2's decode promotion
  # ranking (serving/tier_decode_jt2.json, same RING_RAM_GB) + the next group's SSD misses read in one merged O_DIRECT batch on
  # a reader thread (DEC_PIPE). The streamer waits are bounded (ERGO_STREAM_FAILSAFE, default 1) and an LMPFW slot borrow
  # gives up after ERGO_LMPFW_DRAIN_MAX_S (default 20 s) -> plain prefill for that chunk.
  if [ "${STREAM_FAST:-1}" = 1 ]; then
    DECD="$DECD -e ERGO_TIER_FILL=decode -e ERGO_TIER_DECODE=${TIER_DECODE:-/nqart/serving/tier_decode_jt2.json} -e ERGO_DEC_PIPE=1"
  fi
  EXTRA_ENV="$DECD $EXTRA_ENV"
fi
# Memory/layout production defaults (SERVE_PROD=1, default): the values every 2026-12-05 measurement booted with
# (serve/boot.sh): 44 initial hot slots/layer (grown after KV allocation), util 0.965, KV 9.45e9 B/GPU (1M ctx at MNBT 8192,
# DSpark's draft pool is added below), BF16 embedding table, prefill expert group G 8. SERVE_PROD=0 = old script defaults.
if [ "${SERVE_PROD:-1}" = 1 ]; then
  NHOT=${NHOT:-44}; UTIL=${UTIL:-0.965}
  KVMEM=${KVMEM:-$([ ${MNBT:-8192} -gt 2048 ] && echo 9450000000 || echo 8900000000)}
  EXTRA_ENV="-e ERGO_EMBED_BF16=1 -e ERGO_PF_G=8 -e ERGO_GROW_RESERVE_GB=${RES:-3} $EXTRA_ENV"
fi
# DSpark (Amazon-FMR/Ergo-dspark): SPEC_K=<draft tokens> builds the recipe's speculative config for SM120: FA2 draft
# attention (FLASH_ATTN; FA2 has no FP8 KV on SM120, so the draft KV stays BF16: kv_cache_dtype auto), probabilistic
# drafts + block verification (DRAFT_SAMPLE / REJECT override), draft DRAFT (default the BF16 checkpoint; the FP8 one is
# /pool/jarrelscy/models/Ergo-dspark-fp8). With any SPEC: ERGO_SPEC=1 (verify-batch predictor counts + reduce-scatter
# finalize), decode CUDA graphs keyed by request count (the legacy token sizes [1,2,4,8] round to NO verify graph for
# k+1 > 8), and KVMEM raised by the draft's private pool (--draft-kv-pool is carved out of the KV budget before the
# shared pool, so without this the 1M shared pool shrinks): ~5120 B/token/GPU (5 layers x 2 KV heads/rank x 128 x K,V
# BF16) x (SEQS x (1 + DRAFT_POOL_FRAC) x 32.8K window + 2 x MNBT) + 10% + 64 MiB.
if [ -n "$SPEC_K" ] && [ -z "$SPEC" ]; then
  DRAFT=${DRAFT:-/pool/jarrelscy/models/Ergo-dspark}
  SPEC="{\"method\":\"dspark\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$SPEC_K,\"attention_backend\":\"FLASH_ATTN\",\"kv_cache_dtype\":\"auto\",\"draft_sample_method\":\"${DRAFT_SAMPLE:-probabilistic}\",\"rejection_sample_method\":\"${REJECT:-block}\"}"
  # predictor block = ~16 accepted tokens per stream: a verify step carries k+1 rows, ~2.8 of them accepted at k=7
  BLKDIV=${BLKDIV:-$(awk -v k=$SPEC_K 'BEGIN{d=(k+1)/3; if(d<1)d=1; printf "%.2f", d}')}
  EXTRA_ENV="-e ERGO_BLK_DIV=$BLKDIV $EXTRA_ENV"
fi
if [ -n "$SPEC" ]; then
  EXTRA_ENV="-e ERGO_SPEC=1 $EXTRA_ENV"
  RS=""; for n in 1 2 4 8 16; do [ $n -le ${SEQS:-1} ] && RS="$RS${RS:+,}$n"; done
  CGDEF="{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[$RS]}"
  FRAC=${DRAFT_POOL_FRAC:-0}
  POOLB=$(python3 -c "print(int(5120*(${SEQS:-1}*(1+$FRAC)*32800+2*${MNBT:-8192})*1.1+64*2**20))")
  [ -n "$KVMEM" ] && KVMEM=$(( KVMEM + POOLB ))
  EXTRA_ARGS="--draft-kv-pool-cache-fraction $FRAC $EXTRA_ARGS"
  echo "DSpark: $SPEC | draft pool ~$((POOLB / 2**20)) MiB/GPU (KVMEM ${KVMEM:-unset}) | CG $CGDEF"
fi
# KV_SSD=1 (default 0): SSD-only KV-cache tier (ergo_kvssd.py: vLLM's OffloadingConnector + an on-disk file index).
# Prompt KV chunks (one file per GPU block, KV group and TP rank) are written to KV_SSD_DIR as they are computed and
# loaded back asynchronously on a prefix hit the GPU cache does not have, also after a restart. No host-RAM KV tier (the
# RAM is the experts' tier). Size cap KV_SSD_GB with oldest-request / deepest-chunk-first eviction and a free-space reserve.
# DSpark's private draft pool stays on the GPU (not offloaded): with --draft-kv-pool the planner needs
# --max-num-inflight-kv-loads (the pool holds that many async loads at their cap), so KVMEM grows by one draft cap.
# Not on /pool or /nvme1-5 (the expert stripes stream from those).
KVSSD_ARGS=()
if [ "${KV_SSD:-0}" = 1 ]; then
  KV_SSD_DIR=${KV_SSD_DIR:-/data/Jarrel/ergo-nq/kvssd}
  case "$(readlink -f "$KV_SSD_DIR" 2>/dev/null || echo "$KV_SSD_DIR")/" in
    /pool/*|/nvme[0-9]*/*)
      [ "${KV_SSD_FORCE:-0}" = 1 ] || { echo "ERROR: KV_SSD_DIR $KV_SSD_DIR is on an expert-stream drive (KV_SSD_FORCE=1 to override)" >&2; exit 1; } ;;
  esac
  mkdir -p "$KV_SSD_DIR"
  NS=$(printf %s "${KV_SSD_NS:-$(basename "$(readlink -f "$ART")")}" | tr -c 'A-Za-z0-9._-' '_')
  KVX="{\"kv_connector\":\"ErgoSSDConnector\",\"kv_connector_module_path\":\"ergo_kvssd\",\"kv_role\":\"kv_both\","
  KVX="$KVX\"kv_load_failure_policy\":\"recompute\",\"kv_connector_extra_config\":{\"spec_name\":\"ErgoSSDSpec\","
  KVX="$KVX\"spec_module_path\":\"ergo_kvssd\",\"root\":\"/kvssd\",\"cap_gb\":${KV_SSD_GB:-256},\"reserve_gb\":${KV_SSD_RESERVE_GB:-20},"
  KVX="$KVX\"threads\":${KV_SSD_THREADS:-8},\"o_direct\":${KV_SSD_DIO:-1},\"crc\":${KV_SSD_CRC:-1},\"keep_on_reset\":${KV_SSD_KEEP_ON_RESET:-0},\"ns_salt\":\"$NS\"}}"
  KVSSD_ARGS=( --kv-transfer-config "$KVX" )
  if [ -n "$SPEC" ]; then
    KVSSD_ARGS+=( --max-num-inflight-kv-loads 1 )
    [ -n "$KVMEM" ] && KVMEM=$(python3 -c "print($KVMEM + int(5120*2*32800*1.1))")
  fi
  EXTRA_ENV="-e ERGO_KVSSD=1 -e PYTHONPATH=/nq/sm120/serve/ergo/site -v $KV_SSD_DIR:/kvssd $EXTRA_ENV"
  echo "KV_SSD: $KV_SSD_DIR (cap ${KV_SSD_GB:-256} GB, namespace salt $NS)"
fi
[ -n "$KVMEM" ] && KV+=( --kv-cache-memory "$KVMEM" )
# Prefill production defaults (PF_PROD=1, default; PF_PROD=0 = bare): windowed layer-major prefill, every prefill expert
# at 4-bit (>= 2048 new tokens; /dev/shm/ergo_lmpfw_min_new), O_DIRECT ring reads from the speed-proportional stripes
# (stripe_nvme.py -> /nvme{d}/ergonq2) with per-drive queues + read-ahead, 33 GB/rank pinned RAM tier, window-level MoE
# (KL-gated), fused expert GEMMs, more NCCL channels for the route-row reduce-scatter. Measured 2026-12-05 (GDS=0, 51 hot
# slots; NQ_DET): 8K 1,233-1,265 tok/s, 32K 2,131, 64K 2,221 (fused window finalize), 128K 2,020. EXTRA_ENV overrides.
if [ "${PF_PROD:-1}" = 1 ]; then
  LMPFW=${LMPFW:-1}
  PFD="-e ERGO_PF_IMPL=fused -e ERGO_RING_RAM_GB=${RING_RAM_GB:-16} -e TORCH_NCCL_HIGH_PRIORITY=1 -e ERGO_LMPFW_BORROW_MAX=1.0"
  PFD="$PFD -e ERGO_LMPFW_WINDOW=131072 -e ERGO_LMPF_ASYNC=1 -e ERGO_LMPFW_WMOE=1 -e ERGO_WFIN_FUSED=1 -e NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-8}"
  # every prefill chunk of >= 256 new tokens runs full 4-bit LMPFW (user, 2026-12-05; runtime knob /dev/shm/ergo_lmpfw_min_new)
  PFD="$PFD -e ERGO_LMPFW_MIN_NEW=${LMPFW_MIN:-256} -e ERGO_LMPFW_MIN_TOK=${LMPFW_MIN:-256}"
  # a window also next to decoding requests (they skip the window steps, <= 120 s per prefill; runtime knob
  # /dev/shm/ergo_lmpfw_hold) and SWA prefix-cache tails for every 64-aligned point of the prompt's last 256 tokens
  # (next-turn divergence just before the prompt end: Anthropic <total_tokens> line). ergo_lmpf_engine.py, CPU test
  # test_pcache_hold_cpu.py.
  PFD="$PFD -e ERGO_LMPFW_HOLD=${LMPFW_HOLD:-1} -e ERGO_LMPFW_HOLD_MAX_S=${LMPFW_HOLD_MAX_S:-120} -e ERGO_PC_LOOKBACK=${PC_LOOKBACK:-256}"
  s0="${STRIPE//\{d\}/$(echo "$STRIPE_IDS" | head -1)}"
  if ls "$s0/layers/L1/tp0.idx.json" >/dev/null 2>&1; then
    PFD="$PFD -e ERGO_STRIPE=$STRIPE -e ERGO_STRIPE_D0=$(echo "$STRIPE_IDS" | head -1) -e ERGO_LMPF_DQ=1 -e ERGO_LMPF_DQ_THREADS=$DQ_THREADS"
  else
    echo "note: no stripe copy ($STRIPE, stripe_nvme.py): ring reads from the per-layer shards, slower 8K prefill"
  fi
  EXTRA_ENV="$PFD $EXTRA_ENV"
fi
# windowed layer-major prefill (ergo_lmpf_engine.py via site/sitecustomize.py + ergo_lmpfw.py): LMPFW=1
[ "${LMPFW:-0}" = 1 ] && EXTRA_ENV="-e ERGO_LMPFW=1 -e PYTHONPATH=/nq/sm120/serve/ergo/site $EXTRA_ENV"
# GPUDirect Storage ring reads (lmpf_fast ERGO_GDS=1): the image has no libcufile, so bind-mount the extracted
# libcufile-13-4 deb (targets/x86_64-linux = include/ + lib/) at /opt/cufile and a P2PDMA cufile.json. Needs the host
# P2PDMA prerequisites (/data/Jarrel/nq-gds/gds_p2pdma_enable.sh + reboot). /run/udev: cuFile reads the block
# device attributes from udev (without it: "GPUDirect Storage not supported on current file").
if [ "${GDS:-0}" = 1 ]; then
  CUFILE=${CUFILE:-/data/Jarrel/nq-gds/v119/root/usr/local/cuda-13.4/targets/x86_64-linux}
  CUFILE_JSON=${CUFILE_JSON:-/data/Jarrel/nq-gds/v119/cufile_p2pdma_ctr.json}
  EXTRA_ENV="-e ERGO_GDS=1 -e CUFILE_USE_PCIP2PDMA=1 -e CUFILE_ENV_PATH_JSON=/opt/cufile.json -e CUFILE_LOGFILE_PATH=/ergobuild/cufile.log -v $CUFILE:/opt/cufile:ro -v $CUFILE_JSON:/opt/cufile.json:ro -v /run/udev:/run/udev:ro $EXTRA_ENV"
fi
# Anthropic /v1/messages prefix-cache fix (default on): moves the per-turn "<total_tokens>N tokens left</total_tokens>"
# line out of the system prompt so multi-turn prefixes match (VLLM_ANTHROPIC_MOVE_VOLATILE_SYSTEM=0 in EXTRA_ENV = off;
# ANTH=0 = image's stock file). It also renders Claude Code's tool_reference parts (ToolSearch results for deferred
# tools) as text with the tool's description and schema, which the Ergo renderer otherwise rejects with a 400
# (VLLM_ANTHROPIC_TOOL_REF_AS_TEXT=0 in EXTRA_ENV = old passthrough; test: test_toolref_cpu.py)
ANTH_OV=""
[ "${ANTH:-1}" = 1 ] && ANTH_OV="-v $HERE/overlays/anthropic/serving.py:/usr/local/lib/python3.14/dist-packages/vllm/entrypoints/anthropic/serving.py:ro"
# auth middleware that also accepts "x-api-key" (Anthropic clients) next to "Authorization: Bearer"
ANTH_OV="$ANTH_OV -v $HERE/overlays/auth/authenticate.py:/usr/local/lib/python3.14/dist-packages/vllm/entrypoints/serve/middleware/authenticate.py:ro"
docker run -d --name $NAME --gpus ${GPUS:-all} --ipc host --network host --shm-size 16g $DOCKER_OPTS \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e VLLM_API_KEY="$KEY" \
  -e NQ_HOME=/nq -e ERGO_NQ=/nqart -e ERGO_NQ_CODE=/nq/sm120/serve/ergo \
  -e ERGO_NHOT=${NHOT:-70} -e ERGO_HOT=${HOT:-float} \
  -e ERGO_BUILD=/ergobuild/moe -e NQ_BUILD=/ergobuild/nqb -e TORCH_CUDA_ARCH_LIST=12.0a -e CUDA_HOME=/usr/local/cuda \
  -e TRITON_CACHE_DIR=/ergobuild/triton -e CPATH=/ergobuild/inc \
  -e ERGO_LMPF=${LMPF:-1} -e ERGO_LMPF_MIN=${LMPF_MIN:-2048} -e NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-SYS} \
  $EXTRA_ENV \
  -v "$NQ":/nq:ro -v "$BUILD":/ergobuild -v "$ART":/nqart:ro $MOUNTS \
  -v "$OV/model.py":$PK/model.py:ro $ANTH_OV \
  $IMG /nqart/model --served-model-name ergo-nq local \
  --tensor-parallel-size 4 --port ${PORT:-8001} --host 0.0.0.0 \
  --max-model-len ${MAXLEN:-1048576} --gpu-memory-utilization ${UTIL:-0.97} \
  --max-num-seqs ${SEQS:-1} --max-num-batched-tokens ${MNBT:-8192} \
  --quantization online --quantization-config '{"linear":"fp8_per_block"}' \
  "${KV[@]}" \
  --compilation-config "${CG:-$CGDEF}" \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo ${CUSTOM_AR:---disable-custom-all-reduce} \
  $( [ "${PROMPT_DETAILS:-1}" = 1 ] && echo --enable-prompt-tokens-details ) \
  ${SPEC:+--speculative-config "$SPEC"} ${SPEC:+--draft-kv-pool} "${KVSSD_ARGS[@]}" \
  ${EXTRA_ARGS}
echo "started $NAME (logs: docker logs -f $NAME)"
