#!/bin/bash
# usage on Spark: bash fp8smallm/run_test.sh <test args>
cd ~/cpp/fp8 && timeout 1200 bash drun.sh -c "import os,sys;os.environ['NQ_FP8_SMALLM_BUILD']='/w/.build';sys.argv=['t']+sys.argv[1:];exec(open('fp8smallm/test_smallm.py').read())" "$@" 2>&1 | grep -v -i -E "warn|INFO"
