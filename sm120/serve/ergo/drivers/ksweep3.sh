#!/bin/bash
# DSpark k sweep + MK variants + static-hot losslessness pairs on a frozen snapshot (LMPFW + MK env)
export SNAP=${SNAP3:-c406dec}   # HEAD: PF_EVT buckets, MK_RUNS, MK_CFGDN, boot RAM-tier fill
[ -d /data/Jarrel/ergo-nq/snap/$SNAP ] || git -C /data/Jarrel/ergo-nq/nq worktree add --detach /data/Jarrel/ergo-nq/snap/$SNAP $SNAP
export NQ=/data/Jarrel/ergo-nq/snap/$SNAP; export OV=/data/Jarrel/ergo-nq/serve/build/overlay_$SNAP
cd /data/Jarrel/ergo-nq/serve
SKEW=$(cat /data/Jarrel/ergo-nq/serve/SKEW 2>/dev/null)   # port agent's measured ERGO_RING_RAM_SKEW; none = uniform tier
B="-e ERGO_PF_IMPL=fused -e ERGO_RING_RAM_GB=25 ${SKEW:+-e ERGO_RING_RAM_SKEW=$SKEW} -e TORCH_NCCL_HIGH_PRIORITY=1"
X="$B -e ERGO_MK=1 -e ERGO_LMPFW_BORROW_MAX=0.9 -e ERGO_LMPFW_WINDOW=131072 -e ERGO_PF_EVT=1 -e ERGO_MK_RUNS=1 -e ERGO_MK_CFGDN=1,8,4"
PROFX='--profiler-config {"profiler":"torch","torch_profiler_dir":"/ergobuild/prof_mk_k0","torch_profiler_with_stack":false,"torch_profiler_use_gzip":false}'
C="LMPFW=1 MNBT=8192 RES=3"
ARMS=(
 "GREEDY=1 PROFMK=1 LONG=1 LONGLENS=\"8192 8192 65536\" PROF64=1 arm sbase $C XENV=\"$X\" XARGS='$PROFX'"
 "arm sk7r $C SPEC_K=7 XENV=\"$X\""
 "arm sk8r $C SPEC_K=8 XENV=\"$X\""
 "arm sk4r $C SPEC_K=4 XENV=\"$X\""
 "arm sk2r $C SPEC_K=2 XENV=\"$X\""
 "arm sfull2 $C SPEC_K=2 XENV=\"$X -e ERGO_MK_SHOVL=1 -e ERGO_MK_WIRE=bf16\""
 "arm sfull3 $C SPEC_K=3 XENV=\"$X -e ERGO_MK_SHOVL=1 -e ERGO_MK_WIRE=bf16\""
 "arm swire $C SPEC_K=7 XENV=\"$X -e ERGO_MK_WIRE=bf16\""
 "arm sshovl $C SPEC_K=7 XENV=\"$X -e ERGO_MK_SHOVL=1\""
 "arm sfp8 $C SPEC_K=7 DRAFT=/pool/jarrelscy/models/Ergo-dspark-fp8 XENV=\"$X\""
 "arm sfull2fp8 $C SPEC_K=2 DRAFT=/pool/jarrelscy/models/Ergo-dspark-fp8 XENV=\"$X -e ERGO_MK_SHOVL=1 -e ERGO_MK_WIRE=bf16\""
 "arm sfull8 $C SPEC_K=8 XENV=\"$X -e ERGO_MK_SHOVL=1 -e ERGO_MK_WIRE=bf16\""
 "GREEDY=1 arm st_k7_mk $C HOT=static SPEC_K=7 XENV=\"$X\""
 "GREEDY=1 arm st_k8_mk $C HOT=static SPEC_K=8 XENV=\"$X\""
 "GREEDY=1 arm st_k0_mk $C HOT=static XENV=\"$X\""
 "GREEDY=1 arm st_k7_nomk $C HOT=static SPEC_K=7 XENV=\"$B\""
 "GREEDY=1 arm st_k7_wire $C HOT=static SPEC_K=7 XENV=\"$X -e ERGO_MK_WIRE=bf16\""
 "GREEDY=1 arm st_k7_shovl $C HOT=static SPEC_K=7 XENV=\"$X -e ERGO_MK_SHOVL=1\""
)
bash sweep3.sh "${ARMS[@]:${FROM:-0}}"
