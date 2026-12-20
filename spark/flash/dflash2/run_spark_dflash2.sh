#!/usr/bin/env bash
# GLM-5.3-Flash NestQuant + Inco DFlash2 drafter on one DGX Spark (no MTP head).
# Derived from sampled_ahead_sentinel/run_spark_kld.sh. UNTESTED on Spark hardware.
# Single-node only. No other containers are stopped or recreated.
set -euo pipefail
ROOT=${NQ_SOURCE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
DATA=${NQ_FLASH_DATA:-$HOME/nq-flash}
IMAGE=${NQ_FLASH_IMAGE:?Set NQ_FLASH_IMAGE to the published immutable ARM64 digest}
NAME=${NQ_FLASH_CONTAINER:-nq-spark-flash-dflash2}
THINKING=${NQ_THINKING:-off}
thinking_args=()
# Drafter: downloaded from Inco AI's repository at a pinned revision, never vendored.
DFLASH2_REPO=incoai/GLM-5.3-Flash-DFlash2
DFLASH2_REVISION=${DFLASH2_REVISION:-bf582e4eacc1810f76656d1811693ff6c6737d2a}
DFLASH2_WEIGHTS_SHA256=b038e1d9d1e7833fa3880c2c0135ba9b673013f03da1b29fb831931584759dac
DFLASH2_CONFIG_SHA256=c4aeac0101196a6e26705b34c45230bcd0c7c68ee2d2d1efdb242087f3712573
PRESET=spark_64K_U_3161_flat50
ACTIVE_SLOTS=3161
mkdir -p "$DATA"
DATA=$(cd "$DATA" && pwd)
RUN=$DATA/dflash2-runtime
common=(--security-opt seccomp=unconfined --cap-add IPC_LOCK --ipc host -v "$DATA:/data")
case "$THINKING" in
 on) thinking_mount=(-v "$RUN/thinking_on.jinja:/diag/thinking_on.jinja:ro"); chat_template=/diag/thinking_on.jinja ;;
 off) thinking_mount=(); chat_template=/nq/spark/flash/thinking_off.jinja
  # The glm45 parser assumes thinking unless the request says otherwise, so without this the answer of a request
  # that sends no chat_template_kwargs (e.g. after a tool result) lands in reasoning_content (NQ_THINKING_OFF_KWARGS=0 to drop).
  if [[ ${NQ_THINKING_OFF_KWARGS:-1} == 1 ]]; then thinking_args=(--default-chat-template-kwargs '{"enable_thinking":false}'); fi ;;
 *) echo 'NQ_THINKING must be on or off.' >&2; exit 2 ;;
esac
case ${1:-help} in
 fetch)
  # Checkpoint without the MTP routed experts (7.25 GB, layer 45 only), then the drafter.
  docker run --rm "${common[@]}" -e HF_TOKEN --entrypoint python "$IMAGE" -c 'from huggingface_hub import snapshot_download; snapshot_download("jarrelscy/GLM-5.3-Flash-NestQuant-1.5-4bit", revision="4023870a6f2c6097e37fa5d2e54040db64b011e9", local_dir="/data/checkpoint", ignore_patterns=["experiments/**", "evaluations/**", "mtp_experts-*"])'
  docker run --rm "${common[@]}" -e HF_TOKEN -e REPO="$DFLASH2_REPO" -e REV="$DFLASH2_REVISION" --entrypoint python "$IMAGE" -c 'import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ["REPO"], revision=os.environ["REV"], local_dir="/data/dflash2", allow_patterns=["config.json", "model.safetensors", "README.md"])'
  if [[ $DFLASH2_REVISION == bf582e4eacc1810f76656d1811693ff6c6737d2a ]]; then
   echo "$DFLASH2_WEIGHTS_SHA256  $DATA/dflash2/model.safetensors" | sha256sum -c -
   echo "$DFLASH2_CONFIG_SHA256  $DATA/dflash2/config.json" | sha256sum -c -
  fi
  # The containers run as root, so /data/dflash2 is root-owned: write REVISION from a container and hand the
  # drafter directory back to the calling user (a host-side write here fails under normal non-root Docker use).
  docker run --rm "${common[@]}" -e REPO="$DFLASH2_REPO" -e REV="$DFLASH2_REVISION" -e OWNER="$(id -u):$(id -g)" --entrypoint bash "$IMAGE" -c 'printf "%s@%s\n" "$REPO" "$REV" > /data/dflash2/REVISION && chown -R "$OWNER" /data/dflash2'
  ;;
 prepare)
  # CPU-only, one layer at a time; do not run concurrently with serving on Spark.
  docker run --rm "${common[@]}" -e NQ_REPACK_DEVICE=cpu -e NQ_BUILD=/data/build -e NQ_DEFS=NQ_RK_CODES=0x405,NQ_RK_GU=0x5,NQ_RK_DN=0x401,NQ_BK_CODES=0x21,NQ_SWIGLU_LIMIT=10 --entrypoint bash "$IMAGE" -c '
    python spark/flash/nq_flash_layout.py /data/checkpoint
    python streaming/repack.py /data/checkpoint /data/repack-tp1 1 3-44
    python spark/flash/nq_flash_layout.py /data/checkpoint --repack /data/repack-tp1
    python spark/flash/convert_backbone.py /data/checkpoint /data/fp8-backbone'
  bash "${BASH_SOURCE[0]}" prepare-nomtp
  ;;
 prepare-nomtp)
  # Seconds: symlinks plus an index without layer 45. Reuses an existing MTP-recipe backbone.
  docker run --rm "${common[@]}" -v "$ROOT/spark/flash/dflash2/prepare_nomtp.py:/tmp/prepare_nomtp.py:ro" --entrypoint python "$IMAGE" -I /tmp/prepare_nomtp.py /data/fp8-backbone /data/fp8-backbone-nomtp
  ;;
 up)
  # Keeps the tested LXC host-memory source and thresholds.
  [[ -r /proc/spl/kstat/zfs/arcstats ]] || { echo 'Required host memory telemetry is unavailable.' >&2; exit 1; }
  python3 - <<'CHECK_MEMORY'
import pathlib
v={s[0]:int(s[2]) for line in pathlib.Path('/proc/spl/kstat/zfs/arcstats').read_text().splitlines()[2:] if len(s:=line.split())==3}
if v['memory_available_bytes']<5*1024**3:raise SystemExit('Insufficient host memory headroom to start')
CHECK_MEMORY
  [[ $(uname -m) == aarch64 ]] || { echo 'This launcher targets native aarch64 DGX Spark.' >&2; exit 1; }
  [[ -f $DATA/fp8-backbone-nomtp/model.safetensors.index.json && -f $DATA/repack-tp1/rank0.json ]] || { echo 'Run fetch and prepare first.' >&2; exit 1; }
  [[ -f $DATA/dflash2/model.safetensors && -f $DATA/dflash2/config.json ]] || { echo 'DFlash2 drafter missing; run fetch.' >&2; exit 1; }
  [[ -f $RUN/staged-receipt.json ]] || { echo 'Run recipe.py stage first.' >&2; exit 1; }
  # Faster decode (2026-12-19, README "Faster decode kernels"): on unless set to 0 (NQ_MOE_KERNEL= to turn off):
  # NQ_MOE_KERNEL=b, NQ_FP8_SMALLM, NQ_BF16_SMALLM, NQ_CPP_HOOK, NQ_FLASH_BATCHED_POLICY, NQ_FLASH_DEFER_COMMIT.
  # K drafts per step; verify = K+1 rows, which must stay on the 8-row MoE decode kernel.
  # NUM_SPEC=0 (diagnostic only): no drafter, plain decode; the KV pool keeps the K=5 size.
  ns=${NUM_SPEC:-5}; [[ $ns =~ ^[0-7]$ ]] || { echo 'NUM_SPEC must be 0..7.' >&2; exit 1; }
  maxlen=${NQ_MAXLEN:-65536}
  # Exact pool for this K and length (budget.py); extra K costs 4 pool blocks (~0.2 GiB) each.
  kv=${NQ_KV_BYTES:-$(python3 -I "$RUN/budget.py" kv-bytes "$(( ns > 0 ? ns : 5 ))" "$maxlen")}
  spec=$(printf '{"method":"dflash","model":"/data/dflash2","num_speculative_tokens":%d,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","attention_backend":"FLASH_ATTN","kv_cache_dtype":"auto","draft_tensor_parallel_size":1}' "$ns")
  specargs=(--speculative-config "$spec"); [[ $ns == 0 ]] && specargs=()
  vmounts=()
  while IFS= read -r rel; do vmounts+=(-v "$RUN/vllm_overlay/files/$rel:/opt/vllm/vllm/$rel:ro"); done < <(cd "$RUN/vllm_overlay/files" && find . -type f -name '*.py' | sed 's#^\./##' | sort)
  mkdir -p "$DATA/cache" "$DATA/dflash2-startup-cache/torchinductor_root"
  # Expert slot pool placement (2026-12-19): NQ_UNIFIED=0 (default) puts the 26 GB slot pool in CUDA device memory
  # and reads records through 8 pinned staging buffers. With NQ_UNIFIED=1 (previous default) the pool is host-mapped
  # shared memory that the host's memory compaction migrates while the GPU reads it, which made some decode steps
  # 2-3x slower. Device memory is not charged to the container's memory cgroup, so the cap below only has to hold the
  # process (anonymous memory peaks near 9 GB) plus page cache. The memory guard counts page cache as used and the
  # kernel does not reclaim it while free memory is above its watermarks, so only this cap bounds it: 12g leaves the
  # container ~3 GB of page cache (it held ~25 GB with 40g, ~6 GB with 16g). Use NQ_CONTAINER_MEM=40g with NQ_UNIFIED=1.
  # NQ_CONTAINER_MEM= disables the cap.
  unified=${NQ_UNIFIED:-0}; [[ $unified =~ ^[01]$ ]] || { echo 'NQ_UNIFIED must be 0 or 1.' >&2; exit 1; }
  if [[ $unified == 1 ]]; then cdef=40g; else cdef=12g; fi
  cmem=${NQ_CONTAINER_MEM-$cdef}; memargs=(); [[ -n $cmem ]] && memargs=(--memory "$cmem" --memory-swap "$cmem")
  docker run -d --name "$NAME" "${memargs[@]}" "${thinking_mount[@]}" "${vmounts[@]}" \
   -v "$RUN:/data/kld-sampled-ahead-sentinel" \
   -v "$RUN/startup_sentinel.py:/diag/startup_sentinel.py:ro" -v "$RUN/sparse_attn_indexer_kpool.py:/opt/vllm/vllm/model_executor/layers/sparse_attn_indexer_kpool.py:ro" -v "$RUN/packet_timing.py:/diag/packet_timing.py:ro" -v "$RUN/loader_memory_diagnostic.py:/diag/loader_memory_diagnostic.py:ro" -v "$RUN/prewarm_mla.py:/diag/prewarm_mla.py:ro" -v "$RUN/startup_thp.py:/diag/startup_thp.py:ro" -v "$RUN/sitecustomize.py:/diag/sitecustomize.py:ro" \
   -v "$RUN/gdn_attn_initcheck.py:/opt/vllm/vllm/v1/attention/backends/gdn_attn.py:ro" \
   -v "$RUN/bf16_smallm:/nq/spark/flash/bf16_smallm:ro" -e NQ_BF16_SMALLM="${NQ_BF16_SMALLM:-1}" \
   -v "$RUN/runtime.py:/nq/spark/flash/nq_flash_runtime.py:ro" -v "$RUN/jt_runtime.py:/nq/spark/flash/jt_runtime.py:ro" -v "$RUN/nq_flash_plugin.py:/nq/spark/flash/nq_flash_plugin.py:ro" -v "$RUN/nq_flash_fp4_kv.py:/nq/spark/flash/nq_flash_fp4_kv.py:ro" -v "$RUN/u_distribution_3161_flat50.json:/nq/spark/flash/u_distribution_3161_flat50.json:ro" \
   -v "$RUN/nq_fp8_smallm.py:/nq/spark/flash/nq_fp8_smallm.py:ro" -v "$RUN/fp8smallm.cu:/nq/spark/flash/fp8smallm.cu:ro" -e NQ_FP8_SMALLM="${NQ_FP8_SMALLM:-1}" \
   -v "$RUN/sm120/moe.py:/nq/sm120/moe.py:ro" -v "$RUN/sm120/nqmoe.cu:/nq/sm120/nqmoe.cu:ro" -v "$RUN/sm120/moeb:/nq/sm120/moeb:ro" -e NQ_MOE_KERNEL="${NQ_MOE_KERNEL-b}" \
   -e NQ_CPP_HOOK="${NQ_CPP_HOOK:-1}" -e NQ_FLASH_BATCHED_POLICY="${NQ_FLASH_BATCHED_POLICY:-1}" -e NQ_FLASH_DEFER_COMMIT="${NQ_FLASH_DEFER_COMMIT:-1}" \
   -v "$DATA/dflash2-startup-cache/torchinductor_root:/tmp/torchinductor_root" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_root "${common[@]}" --gpus all -p "127.0.0.1:${NQ_PORT:-8001}:8000" \
   -e PYTHONPATH=/diag:/nq/spark/flash -v /proc/spl/kstat/zfs/arcstats:/diag-host-arcstats:ro -e NQ_PUBLICATION_OBSERVER=/data/kld-sampled-ahead-sentinel/publication.jsonl -e VLLM_API_KEY -e TORCH_CUDA_ARCH_LIST=12.1a -e MAX_JOBS=2 -e OMP_NUM_THREADS=4 \
   -e NQ_FLASH_MODEL=/data/fp8-backbone-nomtp -e NQ_REPACK=/data/repack-tp1 -e NQ_BUILD=/data/build -e NQ_DFLASH2_DIR=/data/dflash2 \
   -e NQ_FLASH_PRESET="$PRESET" -e NQ_FLASH_EXPECTED_ACTIVE_SLOTS="$ACTIVE_SLOTS" -e NQ_UNIFIED="$unified" -e NQ_CPP_LOAD_NOMMAP="${NQ_CPP_LOAD_NOMMAP:-1}" -e NQ_CPP_POOL_PACE="${NQ_CPP_POOL_PACE:-1}" -e NQ_KPOOL_CHUNK_STRADDLE="${NQ_KPOOL_CHUNK_STRADDLE:-1}" -e NQ_FLASH_UPGRADE_WAIT_MS="${NQ_FLASH_UPGRADE_WAIT_MS:-0}" -e NQ_FLASH_UPGRADE_WAIT_FREE="${NQ_FLASH_UPGRADE_WAIT_FREE:-0}" -e NQ_FLASH_SPARE_SLOTS=8 \
   -e NQ_FLASH_PREFETCH=throughput -e NQ_FLASH_PREFETCH_MAX_PENDING=64 \
   -e NQ_FLASH_PREFETCH_MAX_DEMOTIONS=32 -e NQ_FLASH_PREFETCH_SECONDS=0.1 \
   -e NQ_FLASH_WAIT_FOR_UPGRADES=0 \
   -e NQ_FLASH_FIXED_FRACTION="${NQ_FLASH_FIXED_FRACTION:-0.3333}" \
   -e NQ_FLASH_JT_PARAMS='{"mix":0.75,"hm":4.0,"G":1,"half_life":64.0}' \
   -e NQ_FLASH_MLA_CACHE=fp4_g16 \
   -e NQ_FLASH_ROUTING_STATS=/data/kld-sampled-ahead-sentinel/routing.json -e NQ_FLASH_TPS="${NQ_FLASH_TPS:-0}" \
   -e NQ_DEFS=NQ_RK_CODES=0x405,NQ_RK_GU=0x5,NQ_RK_DN=0x401,NQ_BK_CODES=0x21,NQ_SWIGLU_LIMIT=10 \
   -v "$DATA/cache:/root/.cache" "$IMAGE" \
   serve /data/fp8-backbone-nomtp --served-model-name glm-5.3-flash-nq \
   --tensor-parallel-size 1 --max-num-seqs 1 --max-model-len "$maxlen" \
   --gpu-memory-utilization 0.50 --kv-cache-memory-bytes "$kv" \
   --max-num-batched-tokens 1024 --enforce-eager --no-enable-prefix-caching --kv-cache-dtype fp8 \
   "${specargs[@]}" \
   --chat-template "$chat_template" "${thinking_args[@]}" \
   --override-generation-config '{"temperature":0.7,"top_p":0.95}' \
   --trust-remote-code --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45 \
   --limit-mm-per-prompt '{"image":1,"video":0}'
  ;;
 logs) docker logs --tail 100 -f "$NAME" ;;
 *) echo 'Usage: spark/flash/dflash2/run_spark_dflash2.sh fetch|prepare|prepare-nomtp|up|logs (use recipe.py stage/up/smoke/down)'; exit 2 ;;
esac
