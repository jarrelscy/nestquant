#!/bin/bash
# No-load wiring test: full harbor+watcher path against mock_anthropic.py (port 18011), never :8011.
# usage: mockrun.sh NAME ACW INPUT_TOKENS BIG_TEXT_CHARS TOOL_TURNS [extra make_config args]
set -u
N=$1 ACW=$2 IN=$3 BIG=$4 TT=$5; shift 5
D=/data/Jarrel/ergo-nq/tb4cc; S=/tmp/claude-1000/-home-jarrelscy-homeassistant/ca20f55c-6e14-4440-b072-adef0dae71ed/scratchpad
kill $(cat $D/mock.pid) 2>/dev/null; sleep 0.5; rm -f $S/mock$N.jsonl
MOCK_TOOL_TURNS=$TT MOCK_BIG_TEXT_CHARS=$BIG MOCK_TOOL_FIRST=1 MOCK_INPUT_TOKENS=$IN MOCK_EXPECT_KEY=mock-test-key-123456 nohup python3 $D/mock_anthropic.py 18011 $S/mock$N.jsonl > $D/mock.out 2>&1 &
echo $! > $D/mock.pid; sleep 0.7
mkdir -p $S/mock$N; rm -f $S/mock$N/STOP
python3 $D/make_config.py $S/mock$N/config.json --job-name mock-cc-$N --jobs-dir $S/mockjobs --base-url http://172.17.0.1:18011 --timeout 900 --task bun-sourcemap-leak --compact-window $ACW "$@" >/dev/null
MOCK_KEY=mock-test-key-123456 timeout 900 ~/.venv/bin/python $D/watch_tb4cc.py --config $S/mock$N/config.json --dir $S/mock$N --probe http://127.0.0.1:18011 --interval 10 --expected 1 --key-literal-env MOCK_KEY > $S/mock$N/watch.out 2>&1
tail -1 $S/mock$N/watch.out
T=$(ls -d $S/mockjobs/mock-cc-$N/*__* | head -1)
grep -o '"subtype":"compact_boundary"\|"is_error":[a-z]*\|"num_turns":[0-9]*\|"result":"[^"]\{0,140\}' $T/agent/claude-code.txt | sort | uniq -c
python3 -c "
import json
from collections import Counter
c=Counter()
for l in open('$S/mock$N.jsonl'):
  r=json.loads(l)
  if r['method']=='POST': c[(r.get('n_msgs'),r.get('n_tools'),r.get('max_tokens'))]+=1
print('POSTs (n_msgs,n_tools,max_tokens):', sorted(c.items()))"
