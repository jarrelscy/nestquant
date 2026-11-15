#!/usr/bin/env python3
"""A/B decode + prefill bench for OpenAI-compatible endpoints (streaming).

usage: bench_ab.py URL MODEL LABEL   (API key from $BENCH_KEY, optional)
Decode tok/s = (completion_tokens - 1) / (last_chunk - first_chunk), per stream.
"""
import json, os, sys, time, random, threading, urllib.request

URL, MODEL, LABEL = sys.argv[1], sys.argv[2], sys.argv[3]
KEY = os.environ.get('BENCH_KEY')
PROMPTS = {
    'prose': 'Write a long, detailed essay on the history of the printing press and its effects on European society.',
    'code': 'Write a complete Python implementation of a red-black tree with insert, delete, search and in-order traversal, with docstrings and unit tests.',
}


def req(messages, max_tokens, temperature=0.7):
    body = dict(model=MODEL, messages=messages, max_tokens=max_tokens, temperature=temperature, top_p=0.95,
                stream=True, stream_options={'include_usage': True},
                chat_template_kwargs={'enable_thinking': False})
    h = {'Content-Type': 'application/json'}
    if KEY:
        h['Authorization'] = f'Bearer {KEY}'
    r = urllib.request.Request(URL + '/chat/completions', json.dumps(body).encode(), h)
    t0 = time.time(); first = last = None; usage = None
    with urllib.request.urlopen(r, timeout=3600) as f:
        for line in f:
            line = line.strip()
            if not line.startswith(b'data:') or line == b'data: [DONE]':
                continue
            d = json.loads(line[5:])
            if d.get('usage'):
                usage = d['usage']
            ch = d.get('choices') or []
            if ch and (ch[0].get('delta', {}).get('content') or ch[0].get('delta', {}).get('reasoning_content')):
                now = time.time()
                first = first or now
                last = now
    n = usage['completion_tokens']
    return dict(ttft=first - t0, decode_tps=(n - 1) / (last - first) if last > first else 0, n=n,
                prompt=usage['prompt_tokens'], total=last - t0)


def decode(kind, streams, max_tokens=1024):
    out = [None] * streams
    def run(i):
        out[i] = req([{'role': 'user', 'content': PROMPTS[kind]}], max_tokens)
    ts = [threading.Thread(target=run, args=(i,)) for i in range(streams)]
    t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]; wall = time.time() - t0
    per = sum(o['decode_tps'] for o in out) / streams
    return dict(test=f'decode-{kind}-c{streams}', per_stream=round(per, 1), aggregate=round(sum(o['n'] for o in out) / wall, 1),
                ttft=round(sum(o['ttft'] for o in out) / streams, 3), tokens=[o['n'] for o in out])


def prefill(k_tokens):
    random.seed(k_tokens)
    words = ' '.join(random.choice(['alpha', 'river', 'stone', 'gamma', 'orbit', 'cedar', 'pixel', 'lunar']) for _ in range(k_tokens * 1000))
    o = req([{'role': 'user', 'content': f'{random.random()} ' + words + '\nCount nothing; reply OK.'}], 8, 0)
    return dict(test=f'prefill-{k_tokens}K', prompt_tokens=o['prompt'], ttft=round(o['ttft'], 2), prefill_tps=round(o['prompt'] / o['ttft'], 1))


res = []
req([{'role': 'user', 'content': 'hi'}], 16)  # warmup
for kind in ('prose', 'code'):
    for c in (1, 2, 4):
        for rep in range(2 if c == 1 else 1):
            r = decode(kind, c); r['rep'] = rep; res.append(r); print(json.dumps(r), flush=True)
for k in (8, 32, 128):
    r = prefill(k); res.append(r); print(json.dumps(r), flush=True)
json.dump(res, open(os.environ.get('BENCH_OUT','/data/Jarrel/ink2nq/bench')+f'/bench_{LABEL}.json', 'w'), indent=1)
