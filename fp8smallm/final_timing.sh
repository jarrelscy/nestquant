#!/bin/bash
# Final per-pass timing under the EXCLUSIVE Spark lock (one command, container removed on exit).
cd ~/cpp/fp8
for m in 6 1; do
 LOCKMODE=-x timeout 900 bash drun.sh -c "import os,sys;os.environ['NQ_FP8_SMALLM_BUILD']='/w/.build';sys.argv=['b','$m'];exec(open('fp8smallm/bench_pass.py').read())" 2>&1 | grep -v -i -E "warn|INFO"
done
