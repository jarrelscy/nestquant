#!/bin/bash
# moe A/B on captures, SHARED lock, repo snapshot ~/cpp/lead/wt/lead mounted at /work (read-only), own build dir.
IMG='docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364'
NAME=lead-moeab-$$; trap "docker rm -f $NAME >/dev/null 2>&1" EXIT; mkdir -p ~/cpp/lead/unitbuild
exec 9>~/cpp/locks/spark.lock; flock -s 9
timeout 1200 docker run --rm --name $NAME --gpus all --ipc host --memory 16g -v $HOME/nq-flash:/data:ro -v $HOME/cpp/lead/wt/lead:/work:ro \
  -v $HOME/cpp/lead/unitbuild:/build -v $HOME/cpp/lead/wt/lead/spark/flash/cpp_e2e/tests:/t:ro -e NQ_BUILD=/build -e TORCH_CUDA_ARCH_LIST=12.1a -e MAX_JOBS=4 \
  -e PYTHONPATH=/work/sm120:/work/streaming -e NQ_DEFS=NQ_RK_CODES=0x405,NQ_RK_GU=0x5,NQ_RK_DN=0x401,NQ_BK_CODES=0x21,NQ_SWIGLU_LIMIT=10 \
  -w /work/sm120 --entrypoint python "$IMG" /t/moe_capture_ab.py "$@"
