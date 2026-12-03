#!/bin/bash
# Ergo NestQuant 1.5/4 on 4x RTX PRO 6000 (SM120), TP4, OpenAI API on ${PORT:-8001} (model names: ergo-nq, local).
# Official vllm/vllm-openai:amazon-fmr-ergo image + bind-mounted overlay (make_overlay.py output) replacing the routed
# experts with NestQuant kernels (ergo_nq.py, ergo_moe.cu; JIT-built into $BUILD on first start).
# env: ART (serve tree: layers/L*/manifest.json + tp*.safetensors symlinks, serving/prior.json, model/ = non-expert
#      checkpoint without quantization_config), NHOT (level-4 slots per layer), MAXLEN, UTIL, KVMEM (bytes, optional),
#      GPUS (all), EXTRA_ARGS, EXTRA_ENV ("-e K=V ...").
set -e
NAME=${NAME:-ergo-nq}
IMG=${IMG:-vllm/vllm-openai:amazon-fmr-ergo}
NQ=${NQ:-/data/Jarrel/ergo-nq/nq}
ART=${ART:-/pool/jarrelscy/models/Ergo-NQ-serve}
OV=${OV:-/data/Jarrel/ergo-nq/serve/overlay}
BUILD=${BUILD:-/data/Jarrel/ergo-nq/serve/build}
PK=/usr/local/lib/python3.14/dist-packages/vllm/models/ergo
HA=/home/jarrelscy/homeassistant
KEY="$(grep -oP '(?<=^VLLM_API_KEY=).*' $HA/.env 2>/dev/null | tr -d '"'"'"'"' | tail -1)"
mkdir -p "$BUILD"
docker rm -f $NAME >/dev/null 2>&1 || true
KV=( --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window )
[ -n "$KVMEM" ] && KV+=( --kv-cache-memory "$KVMEM" )
docker run -d --name $NAME --gpus ${GPUS:-all} --ipc host --network host --shm-size 16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e VLLM_API_KEY="$KEY" \
  -e NQ_HOME=/nq -e ERGO_NQ=/nqart -e ERGO_NQ_CODE=/nq/sm120/serve/ergo \
  -e ERGO_NHOT=${NHOT:-70} -e ERGO_HOT=${HOT:-float} \
  -e ERGO_BUILD=/ergobuild/moe -e NQ_BUILD=/ergobuild/nqb -e TORCH_CUDA_ARCH_LIST=12.0a -e CUDA_HOME=/usr/local/cuda \
  -e TRITON_CACHE_DIR=/ergobuild/triton -e CPATH=/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include \
  -e ERGO_LMPF=${LMPF:-1} -e ERGO_LMPF_MIN=${LMPF_MIN:-2048} \
  $EXTRA_ENV \
  -v $NQ:/nq:ro -v $BUILD:/ergobuild -v $ART:/nqart:ro -v /pool/jarrelscy/models:/pool/jarrelscy/models:ro \
  -v /nvme1:/nvme1:ro -v /nvme3:/nvme3:ro -v /nvme4:/nvme4:ro -v /nvme5:/nvme5:ro \
  -v $OV/model.py:$PK/model.py:ro \
  $IMG /nqart/model --served-model-name ergo-nq local \
  --tensor-parallel-size 4 --port ${PORT:-8001} --host 0.0.0.0 \
  --max-model-len ${MAXLEN:-1048576} --gpu-memory-utilization ${UTIL:-0.97} \
  --max-num-seqs ${SEQS:-4} --max-num-batched-tokens ${MNBT:-8192} \
  --quantization online --quantization-config '{"linear":"fp8_per_block"}' \
  "${KV[@]}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo \
  ${EXTRA_ARGS}
echo "started $NAME"
