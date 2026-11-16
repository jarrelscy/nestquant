#!/bin/bash
# Inkling-2-Small NestQuant 1.75/4 on 2x RTX PRO 6000 (SM120), TP2, port ${PORT:-8001} (8001 is held by the cardillo tool-loop guard while glm5.3-flash-2x runs; use PORT=8011 then).
# Official vllm/vllm-openai:inkling-2-small image + bind-mounted overlay (make_overlay.py) + ink2_nq / ink2_attn.
# env: INK2_HOT=float|static (default float), INK2_NHOT (64), NQ_PRED=net|ema, GPUS (0,1), EXTRA_ARGS,
#      EXTRA_ENV ("-e K=V ..." passed to docker run)
set -e
NAME=${NAME:-ink2-nq}
IMG=vllm/vllm-openai:inkling-2-small
NQ=/data/Jarrel/nq-ink2
OV=/data/Jarrel/ink2nq/overlay
PK=/usr/local/lib/python3.12/dist-packages/vllm/models/inkling2
HA=/home/jarrelscy/homeassistant
KEY="$(grep -oP '(?<=^VLLM_API_KEY=).*' $HA/.env 2>/dev/null | tr -d '"'"'"'"' | tail -1)"
docker rm -f $NAME >/dev/null 2>&1 || true
M=()
for f in moe.py model.py vision.py processing.py dspark.py attention.py ops/attention.py ops/linear.py; do M+=( -v "$OV/$f:$PK/$f:ro" ); done
[ -n "$ANTHROPIC_OVERLAY" ] && M+=( -v "$ANTHROPIC_OVERLAY:/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/anthropic/serving.py:ro" )
docker run -d --name $NAME --gpus all --ipc host --network host --shm-size 16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES=${GPUS:-0,1} \
  -e VLLM_API_KEY="$KEY" \
  -e NQ_HOME=/nq -e INK2_MAX_IMG_SIDE=${INK2_MAX_IMG_SIDE:-2048} -e INK2_SM120=1 -e INK2_NQ=/nqart \
  -e INK2_HOT=${INK2_HOT:-float} -e INK2_NHOT=${INK2_NHOT:-64} -e NQ_PRED=${NQ_PRED:-net} \
  -e NQ_BUILD=/ink2build -e CUDA_HOME=/usr/local/cuda -e CPATH=/ink2build/inc -e TORCH_CUDA_ARCH_LIST=12.0a \
  -e NQ_DEFS="${NQ_DEFS:-NQ_RK_CODES=0x209,NQ_RK_GU=0x9,NQ_RK_DN=0x201,NQ_BK_CODES=0x3,NQ_SITU}" \
  -e TRITON_CACHE_DIR=/ink2build/triton \
  $EXTRA_ENV \
  -v $NQ:/nq -v /data/Jarrel/ink2nq/build:/ink2build -v /data/models/jarrelscy/Inkling-2-Small-NestQuant-1.75-4bit:/nqart:ro \
  -v /data/models/jarrelscy/Inkling-2-Small-nonexpert:/model:ro \
  "${M[@]}" \
  $IMG /model --served-model-name inkling-2-small local --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  --tensor-parallel-size 2 --port ${PORT:-8001} --host 0.0.0.0 \
  --max-model-len ${MAXLEN:-65536} --gpu-memory-utilization ${UTIL:-0.95} \
  --max-num-seqs ${SEQS:-4} --trust-remote-code \
  ${EXTRA_ARGS}
echo "started $NAME"
