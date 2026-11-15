#!/bin/bash
# mean prompt logprob of a fixed probe text on :${PORT:-8011} (coherence diagnostic)
BENCH_KEY=$(grep -oP '(?<=^VLLM_API_KEY=).*' /home/jarrelscy/homeassistant/.env | tr -d '"'"'"'"' | tail -1)
curl -s localhost:${PORT:-8011}/v1/completions -H "Authorization: Bearer $BENCH_KEY" -H 'Content-Type: application/json' -d '{"model":"inkling-2-small","prompt":"The quick brown fox jumps over the lazy dog. The capital of Germany is Berlin. The capital of Italy is Rome. Water is made of hydrogen and oxygen. The first president of the United States was George Washington.","max_tokens":12,"temperature":0,"prompt_logprobs":0}' | python3 -c "
import json,sys;d=json.load(sys.stdin);pl=[x for x in d['choices'][0]['prompt_logprobs'][1:] if x]
lp=[list(x.values())[0]['logprob'] for x in pl]
print('mean prompt logprob %.3f over %d tokens; continuation %r'%(sum(lp)/len(lp),len(lp),d['choices'][0]['text']))"
