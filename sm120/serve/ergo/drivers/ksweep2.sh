#!/bin/bash
# DSpark k sweep + MK variants + static-hot losslessness pairs on a frozen snapshot (LMPFW + MK env)
export SNAP=dbed1fb   # port agent: pipelined exec + plp_eq (forced; k2_b0d passes b0d5ba0)
[ -d /data/Jarrel/ergo-nq/snap/$SNAP ] || git -C /data/Jarrel/ergo-nq/nq worktree add --detach /data/Jarrel/ergo-nq/snap/$SNAP $SNAP
export NQ=/data/Jarrel/ergo-nq/snap/$SNAP; export OV=/data/Jarrel/ergo-nq/serve/build/overlay_$SNAP
cd /data/Jarrel/ergo-nq/serve
SKEW=$(cat /data/Jarrel/ergo-nq/serve/SKEW 2>/dev/null)   # port agent's measured ERGO_RING_RAM_SKEW; none = uniform tier
B="-e ERGO_PF_IMPL=fused -e ERGO_RING_RAM_GB=25 ${SKEW:+-e ERGO_RING_RAM_SKEW=$SKEW} -e TORCH_NCCL_HIGH_PRIORITY=1"
X="$B -e ERGO_MK=1 -e ERGO_LMPFW_BORROW_MAX=0.9 -e ERGO_LMPFW_WINDOW=131072 -e ERGO_LMPFW_PIPE_RES=1"
PROFX='--profiler-config {"profiler":"torch","torch_profiler_dir":"/ergobuild/prof_mk_k0","torch_profiler_with_stack":false,"torch_profiler_use_gzip":false}'
C="LMPFW=1 MNBT=8192 RES=3"
ARMS=(
 "LONG=1 arm sk4 $C SPEC_K=4 XENV=\"$X\""
 "LONG=1 LONGLENS=\"8192 32768 65536 131072\" arm sk2 $C SPEC_K=2 XENV=\"$X\""
 "ABC=1 arm sk8 $C SPEC_K=8 XENV=\"$X\""
 "GREEDY=1 PROFMK=1 arm sbase $C XENV=\"$X\" XARGS='$PROFX'"
 "arm swire $C SPEC_K=7 XENV=\"$X -e ERGO_MK_WIRE=bf16\""
 "arm sshovl $C SPEC_K=7 XENV=\"$X -e ERGO_MK_SHOVL=1\""
 "arm sfp8 $C SPEC_K=7 DRAFT=/pool/jarrelscy/models/Ergo-dspark-fp8 XENV=\"$X\""
 "arm scombo $C SPEC_K=7 XENV=\"$X -e ERGO_MK_SHOVL=1 -e ERGO_MK_WIRE=bf16\""
 "arm sruns7 $C SPEC_K=7 XENV=\"$X -e ERGO_MK_RUNS=1\""
 "arm sruns8 $C SPEC_K=8 XENV=\"$X -e ERGO_MK_RUNS=1\""
 "arm sfull8 $C SPEC_K=8 XENV=\"$X -e ERGO_MK_RUNS=1 -e ERGO_MK_SHOVL=1 -e ERGO_MK_WIRE=bf16\""
 "GREEDY=1 arm st_k7_mk $C HOT=static SPEC_K=7 XENV=\"$X\""
 "GREEDY=1 arm st_k8_mk $C HOT=static SPEC_K=8 XENV=\"$X\""
 "GREEDY=1 arm st_k8_runs $C HOT=static SPEC_K=8 XENV=\"$X -e ERGO_MK_RUNS=1\""
 "GREEDY=1 arm st_k0_mk $C HOT=static XENV=\"$X\""
 "GREEDY=1 arm st_k7_nomk $C HOT=static SPEC_K=7 XENV=\"$B\""
 "GREEDY=1 arm st_k7_wire $C HOT=static SPEC_K=7 XENV=\"$X -e ERGO_MK_WIRE=bf16\""
 "GREEDY=1 arm st_k7_shovl $C HOT=static SPEC_K=7 XENV=\"$X -e ERGO_MK_SHOVL=1\""
)
bash sweep2.sh "${ARMS[@]:${FROM:-0}}"
