#!/bin/bash
# decode push arms on the prefill base (754cbd4 + GDS/STRIPE/ASYNC/RING 25). GROUP=gate|speed|k47 ; WIRE="-e ERGO_MK_WIRE=bf16" or empty
export SNAP=${SNAP5:-7356c89}
[ -d /data/Jarrel/ergo-nq/snap/$SNAP ] || git -C /data/Jarrel/ergo-nq/nq worktree add --detach /data/Jarrel/ergo-nq/snap/$SNAP $SNAP
export NQ=/data/Jarrel/ergo-nq/snap/$SNAP; export OV=/data/Jarrel/ergo-nq/serve/build/overlay_$SNAP
cd /data/Jarrel/ergo-nq/serve
B="-e ERGO_PF_IMPL=fused -e ERGO_RING_RAM_GB=25 -e TORCH_NCCL_HIGH_PRIORITY=1 -e ERGO_LMPFW_BORROW_MAX=0.9 -e ERGO_LMPFW_WINDOW=131072 -e ERGO_PF_EVT=1 -e ERGO_GDS_THREADS=16 -e ERGO_STRIPE=/nvme{d}/ergonq2 -e ERGO_LMPF_ASYNC=1"
M="$B -e ERGO_MK=1 -e ERGO_MK_RUNS=1 -e ERGO_MK_CFGDN=1,8,4"
F="$M -e ERGO_MK_SHOVL=1 $AGF $WIRE"
FP8=/pool/jarrelscy/models/Ergo-dspark-fp8
C="GDS=0 LMPFW=1 MNBT=8192 RES=3"
PX() { echo '--profiler-config {"profiler":"torch","torch_profiler_dir":"/ergobuild/prof_'"$1"'","torch_profiler_with_stack":false,"torch_profiler_use_gzip":false}'; }
case ${GROUP:?} in
gate) ARMS=(
 "NOBENCH=1 GREEDY=1 arm st_k7_nomk $C HOT=static SPEC_K=7 XENV=\"$B\""
 "NOBENCH=1 GREEDY=1 arm st_k7_mk $C HOT=static SPEC_K=7 XENV=\"$M\""
 "NOBENCH=1 GREEDY=1 arm st_k7_wire $C HOT=static SPEC_K=7 XENV=\"$M -e ERGO_MK_SHOVL=1 -e ERGO_MK_WIRE=bf16\""
);;
det) ARMS=(
 "NOBENCH=1 GREEDY=1 GREEDY2=1 arm st_k7_mkrep $C HOT=static SPEC_K=7 XENV=\"$M\""
 "NOBENCH=1 GREEDY=1 arm st_k7_noruns $C HOT=static SPEC_K=7 XENV=\"$B -e ERGO_MK=1\""
 "NOBENCH=1 GREEDY=1 GREEDY2=1 arm st_k0_nomk $C HOT=static XENV=\"$B\""
 "NOBENCH=1 GREEDY=1 arm st_k0_mk $C HOT=static XENV=\"$M\""
);;
speed) ARMS=(
 "NOBENCH=1 FTOK=1 GREEDY=1 arm det_k0_nomk $C HOT=static XENV=\"$B -e ERGO_NQ_DEFS=NQ_DET\""
 "NOBENCH=1 FTOK=1 GREEDY=1 arm det_k0_mk $C HOT=static XENV=\"$M -e ERGO_NQ_DEFS=NQ_DET\""
 "NOBENCH=1 FTOK=1 GREEDY=1 arm det_k7_mk $C HOT=static SPEC_K=7 XENV=\"$M -e ERGO_NQ_DEFS=NQ_DET\""
 "docker rm -f ergo-nq >/dev/null 2>&1; echo GO_WTEST2 \$(date -u +%T) >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out; touch /data/Jarrel/ergo-nq/serve/GO_WTEST2; sleep 60; until grep -q WTEST2_DONE /data/Jarrel/ergo-nq/serve/gates/wtest2.txt 2>/dev/null; do sleep 10; done; until ! docker ps -a --format '{{.Names}}' | grep -q '^ergo-nq\$'; do sleep 10; done; echo wtest2 done \$(date -u +%T) >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out"
 "echo waiting DETX \$(date -u +%T) >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out; until [ -f /data/Jarrel/ergo-nq/serve/DETX ]; do sleep 10; done; export DETX=\"\$(cat /data/Jarrel/ergo-nq/serve/DETX)\"; echo DETX=[\$DETX] >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out"
 "FTOK=1 PROFMK=1 arm d2_mk $C SPEC_K=2 XENV=\"$M \$DETX\" XARGS='$(PX d2_mk)'"
 "FTOK=1 PROFMK=1 arm d2_full $C SPEC_K=2 XENV=\"$F \$DETX\" XARGS='$(PX d2_full)'"
 "FTOK=1 PROFMK=1 arm d2_async $C SPEC_K=2 XENV=\"$F \$DETX -e ERGO_PRED_ASYNC=1\" XARGS='$(PX d2_async)'"
 "FTOK=1 PROFMK=1 arm d2_fp8 $C SPEC_K=2 DRAFT=$FP8 XENV=\"$F \$DETX\" XARGS='$(PX d2_fp8)'"
 "FTOK=1 PROFMK=1 arm d3_full $C SPEC_K=3 XENV=\"$F \$DETX\" XARGS='$(PX d3_full)'"
 "FTOK=1 PROFMK=1 arm d3_fp8 $C SPEC_K=3 DRAFT=$FP8 XENV=\"$F \$DETX\" XARGS='$(PX d3_fp8)'"
);;
speed2) ARMS=(
 "echo GO_WTEST2 \$(date -u +%T) >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out; until grep -q WTEST2_DONE /data/Jarrel/ergo-nq/serve/gates/wtest2.txt 2>/dev/null; do sleep 10; done; until ! docker ps -a --format '{{.Names}}' | grep -q '^ergo-nq\$'; do sleep 10; done; echo wtest2 done \$(date -u +%T) >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out"
 "echo waiting DETX \$(date -u +%T) >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out; until [ -f /data/Jarrel/ergo-nq/serve/DETX ]; do sleep 10; done; export DETX=\"\$(cat /data/Jarrel/ergo-nq/serve/DETX)\"; echo DETX=[\$DETX] >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out"
 "FTOK=1 PROFMK=1 arm d2_mk $C SPEC_K=2 XENV=\"$M \$DETX\" XARGS='$(PX d2_mk)'"
 "FTOK=1 PROFMK=1 arm d2_full $C SPEC_K=2 XENV=\"$F \$DETX\" XARGS='$(PX d2_full)'"
 "FTOK=1 arm d2_det $C SPEC_K=2 XENV=\"$F -e ERGO_NQ_DEFS=NQ_DET\""
 "KEEP=1 arm d2_ks $C SPEC_K=2 XENV=\"$F \$DETX\""
 "bash /data/Jarrel/ergo-nq/serve/knobsweep.sh d2_ks blk_div 1 2 3 4 >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out 2>&1; bash /data/Jarrel/ergo-nq/serve/knobsweep.sh d2_ks pred ema >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out 2>&1; bash /data/Jarrel/ergo-nq/serve/knobsweep.sh d2_ks swap_cap 1 2 6 >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out 2>&1; docker stop ergo-nq >/dev/null"
 "FTOK=1 PROFMK=1 arm d2_async $C SPEC_K=2 XENV=\"$F \$DETX -e ERGO_PRED_ASYNC=1\" XARGS='$(PX d2_async)'"
 "FTOK=1 PROFMK=1 arm d2_fp8 $C SPEC_K=2 DRAFT=$FP8 XENV=\"$F \$DETX\" XARGS='$(PX d2_fp8)'"
 "FTOK=1 PROFMK=1 arm d3_full $C SPEC_K=3 XENV=\"$F \$DETX\" XARGS='$(PX d3_full)'"
 "FTOK=1 PROFMK=1 arm d3_fp8 $C SPEC_K=3 DRAFT=$FP8 XENV=\"$F \$DETX\" XARGS='$(PX d3_fp8)'"
 "NOBENCH=1 FTOK=1 GREEDY=1 arm det2_k0_nomk $C HOT=static XENV=\"$B -e ERGO_NQ_DEFS=NQ_DET\" XARGS='--kernel-config {\"enable_flashinfer_autotune\":false}'"
 "NOBENCH=1 FTOK=1 GREEDY=1 arm det2_k0_mk $C HOT=static XENV=\"$M -e ERGO_NQ_DEFS=NQ_DET\" XARGS='--kernel-config {\"enable_flashinfer_autotune\":false}'"
);;
speed3) ARMS=(
 "echo waiting DETX \$(date -u +%T) >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out; until [ -f /data/Jarrel/ergo-nq/serve/DETX ]; do sleep 10; done; export DETX=\"\$(cat /data/Jarrel/ergo-nq/serve/DETX)\"; echo DETX=[\$DETX] >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out"
 "KEEP=1 arm d2_ks $C SPEC_K=2 XENV=\"$F \$DETX\""
 "bash /data/Jarrel/ergo-nq/serve/knobsweep.sh d2_ks blk_div 1 2 3 4 >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out 2>&1; bash /data/Jarrel/ergo-nq/serve/knobsweep.sh d2_ks pred ema >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out 2>&1; bash /data/Jarrel/ergo-nq/serve/knobsweep.sh d2_ks swap_cap 1 2 6 >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out 2>&1; docker stop ergo-nq >/dev/null"
 "FTOK=1 PROFMK=1 arm d2_async $C SPEC_K=2 XENV=\"$F \$DETX -e ERGO_PRED_ASYNC=1\" XARGS='$(PX d2_async)'"
 "FTOK=1 PROFMK=1 arm d2_fp8 $C SPEC_K=2 DRAFT=$FP8 XENV=\"$F \$DETX\" XARGS='$(PX d2_fp8)'"
 "FTOK=1 PROFMK=1 arm d3_full $C SPEC_K=3 XENV=\"$F \$DETX\" XARGS='$(PX d3_full)'"
 "FTOK=1 PROFMK=1 arm d3_fp8 $C SPEC_K=3 DRAFT=$FP8 XENV=\"$F \$DETX\" XARGS='$(PX d3_fp8)'"
 "NOBENCH=1 FTOK=1 GREEDY=1 arm det2_k0_nomk $C HOT=static XENV=\"$B -e ERGO_NQ_DEFS=NQ_DET\" XARGS='--kernel-config {\"enable_flashinfer_autotune\":false}'"
 "NOBENCH=1 FTOK=1 GREEDY=1 arm det2_k0_mk $C HOT=static XENV=\"$M -e ERGO_NQ_DEFS=NQ_DET\" XARGS='--kernel-config {\"enable_flashinfer_autotune\":false}'"
);;
fin) ARMS=(
 "rm -f /data/Jarrel/ergo-nq/serve/build/knobs/blk_div /data/Jarrel/ergo-nq/serve/build/knobs/swap_cap /data/Jarrel/ergo-nq/serve/build/knobs/pred; echo knobs cleared \$(date -u +%T) >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out"
 "FTOK=1 PROFMK=1 CB2=1 arm f3 GDS=0 MNBT=8192 RES=3 XENV=\"\" XARGS='$(PX f3)'"
 "FTOK=1 CB2=1 arm f2 GDS=0 MNBT=8192 RES=3 SPEC_K=2 XENV=\"\""
 "FTOK=1 PROFMK=1 CB2=1 arm f4 GDS=0 MNBT=8192 RES=3 SPEC_K=4 XENV=\"\" XARGS='$(PX f4)'"
 "NOBENCH=1 KEEP=1 arm gate_mk GDS=0 MNBT=8192 RES=3 SPEC_K= HOT=static XENV=\"-e ERGO_MK_TOGGLE=1\" XARGS='--enforce-eager'"
 "ERGO_URL=http://localhost:8011 timeout 1800 /data/Jarrel/nqenv/bin/python /data/Jarrel/ergo-nq/serve/mkgate.py /data/Jarrel/ergo-nq/serve/gates/mkgate.json 256 >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out 2>&1; docker stop ergo-nq >/dev/null; rm -f /data/Jarrel/ergo-nq/serve/build/knobs/mk"
);;
gate2) ARMS=(
 "NOBENCH=1 KEEP=1 arm gate_mk32 GDS=0 MNBT=8192 RES=3 SPEC_K= HOT=static XENV=\"-e ERGO_MK_TOGGLE=1 -e ERGO_MK_WIRE=fp32\" XARGS='--enforce-eager'"
 "ERGO_URL=http://localhost:8011 timeout 1800 /data/Jarrel/nqenv/bin/python /data/Jarrel/ergo-nq/serve/mkgate2.py /data/Jarrel/ergo-nq/serve/gates/mkgate32.json 256 >> /data/Jarrel/ergo-nq/serve/gates/dsweep.out 2>&1; docker stop ergo-nq >/dev/null; rm -f /data/Jarrel/ergo-nq/serve/build/knobs/mk"
 "FTOK=1 CB2=1 arm f3w32 GDS=0 MNBT=8192 RES=3 XENV=\"-e ERGO_MK_WIRE=fp32\""
 "FTOK=1 CB2=1 arm f3b16 GDS=0 MNBT=8192 RES=3 XENV=\"\""
);;
tfg) ARMS=(
 "NOBENCH=1 KEEP=1 arm tfA GDS=0 MNBT=8192 RES=3 SPEC_K= HOT=static XENV=\"-e ERGO_MK_TOGGLE=1\""
 "cd /data/Jarrel/ergo-nq/serve && for c in mk=1 mk=0; do ERGO_URL=http://localhost:8011 timeout 1800 /data/Jarrel/nqenv/bin/python tfgate.py gates/tf_A_\${c/=/}.json \$c --n 2048 >> gates/dsweep.out 2>&1; done; docker stop ergo-nq >/dev/null"
 "NOBENCH=1 KEEP=1 arm tfB GDS=0 MNBT=8192 RES=3 SPEC_K= HOT=static XENV=\"-e ERGO_MK_TOGGLE=1\""
 "cd /data/Jarrel/ergo-nq/serve && ERGO_URL=http://localhost:8011 timeout 1800 /data/Jarrel/nqenv/bin/python tfgate.py gates/tf_B_mk0.json mk=0 --n 2048 >> gates/dsweep.out 2>&1; docker stop ergo-nq >/dev/null"
);;
k47) ARMS=(
 "FTOK=1 PROFMK=1 arm d5_${DN:-full} $C SPEC_K=5 ${DRAFTSEL} XENV=\"$F\" XARGS='$(PX d5_${DN:-full})'"
 "FTOK=1 PROFMK=1 arm d4_${DN:-full} $C SPEC_K=4 ${DRAFTSEL} XENV=\"$F\" XARGS='$(PX d4_${DN:-full})'"
 "FTOK=1 PROFMK=1 arm d7_${DN:-full} $C SPEC_K=7 ${DRAFTSEL} XENV=\"$F\" XARGS='$(PX d7_${DN:-full})'"
);;
esac
bash sweep5.sh "${ARMS[@]:${FROM:-0}}"
