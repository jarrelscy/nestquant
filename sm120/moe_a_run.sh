#!/bin/bash
# moe-a microbenchmark runner on the Spark (SHARED lock; one container, removed on exit).
# usage: bash sm120/moe_a_run.sh <python args...>
IMG=docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364
W=$HOME/cpp/moe-a
exec flock -s $HOME/cpp/locks/spark.lock timeout 1500 docker run --rm --name moe-a-$$ --gpus all --ipc host \
  --cap-add SYS_ADMIN -m 16g -v $HOME/nq-flash:/data:ro -v $W:/w -w /w -e NQ_BUILD=/w/.build -e NQ_REPACK=/data/repack-tp1 \
  ${MOE_ENV} --entrypoint ${ENTRY:-python} $IMG "$@"
