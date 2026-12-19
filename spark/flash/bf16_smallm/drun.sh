#!/bin/bash
# bf16 agent microbench runner: SHARED Spark lock, removes its own container.
# usage: bash ~/cpp/bf16/drun.sh <python args...>   (cwd inside container = /w = ~/cpp/bf16)
IMG='docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364'
NAME=bf16-bench-$$
trap "docker rm -f $NAME >/dev/null 2>&1" EXIT
exec 9>~/cpp/locks/spark.lock
flock -s 9
mkdir -p ~/cpp/bf16/.cache
docker run --rm --name $NAME --gpus all --memory 16g --memory-swap 16g --ipc host \
  -v ~/cpp/bf16:/w -v ~/nq-flash:/data:ro -v ~/cpp/bf16/.cache:/root/.cache -w /w \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e PYTHONPATH=/w/spark/flash -e NQ_BF16_SMALLM_BUILD=/root/.cache/bf16_smallm \
  --entrypoint python "$IMG" "$@"
