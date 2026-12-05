#!/bin/bash
# DSpark k sweep + MK variants + static-hot losslessness pairs on a frozen snapshot (LMPFW + MK env)
export SNAP=${SNAP:-6b797e6}
[ -d /data/Jarrel/ergo-nq/snap/$SNAP ] || git -C /data/Jarrel/ergo-nq/nq worktree add --detach /data/Jarrel/ergo-nq/snap/$SNAP $SNAP
export NQ=/data/Jarrel/ergo-nq/snap/$SNAP; export OV=/data/Jarrel/ergo-nq/serve/build/overlay_$SNAP
cd /data/Jarrel/ergo-nq/serve
B='-e ERGO_PF_IMPL=fused -e ERGO_RING_RAM_GB=25 -e ERGO_RING_RAM_SKEW=nvme5:13,nvme1:7.5,nvme3:7,nvme4:7 -e TORCH_NCCL_HIGH_PRIORITY=1'
X="$B -e ERGO_MK=1"
PROFX='--profiler-config {"profiler":"torch","torch_profiler_dir":"/ergobuild/prof_mk_k0","torch_profiler_with_stack":false,"torch_profiler_use_gzip":false}'
C="LMPFW=1 MNBT=8192 RES=3"
ARMS=(
 "LONG=1 arm sk4 $C SPEC_K=4 XENV=\"$X\""
 "arm sk2 $C SPEC_K=2 XENV=\"$X\""
 "arm sk8 $C SPEC_K=8 XENV=\"$X\""
 "GREEDY=1 PROFMK=1 arm sbase $C XENV=\"$X\" XARGS='$PROFX'"
 "arm swire $C SPEC_K=7 XENV=\"$X -e ERGO_MK_WIRE=bf16\""
 "arm sshovl $C SPEC_K=7 XENV=\"$X -e ERGO_MK_SHOVL=1\""
 "arm sfp8 $C SPEC_K=7 DRAFT=/pool/jarrelscy/models/Ergo-dspark-fp8 XENV=\"$X\""
 "arm scombo $C SPEC_K=7 XENV=\"$X -e ERGO_MK_SHOVL=1 -e ERGO_MK_WIRE=bf16\""
 "GREEDY=1 arm st_k7_mk $C HOT=static SPEC_K=7 XENV=\"$X\""
 "GREEDY=1 arm st_k0_mk $C HOT=static XENV=\"$X\""
 "GREEDY=1 arm st_k7_nomk $C HOT=static SPEC_K=7 XENV=\"$B\""
 "GREEDY=1 arm st_k7_wire $C HOT=static SPEC_K=7 XENV=\"$X -e ERGO_MK_WIRE=bf16\""
 "GREEDY=1 arm st_k7_shovl $C HOT=static SPEC_K=7 XENV=\"$X -e ERGO_MK_SHOVL=1\""
)
bash sweep.sh "${ARMS[@]:${FROM:-0}}"
