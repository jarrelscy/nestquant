#!/bin/bash
# Lead unit tests in the image under the SHARED Spark lock (no server running).  usage: run_unit.sh <script> [args]
IMG='docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364'
NAME=lead-unit-$$; trap "docker rm -f $NAME >/dev/null 2>&1" EXIT
exec 9>~/cpp/locks/spark.lock; flock -s 9
docker run --rm --name $NAME --gpus all --memory 12g --memory-swap 12g --ipc host -v ~/cpp/lead/wt/lead:/w -v ~/nq-flash:/data:ro \
  -v ~/cpp/lead/unitcache:/root/.cache -w /w -e TORCH_CUDA_ARCH_LIST=12.1a --entrypoint python "$IMG" "$@"
