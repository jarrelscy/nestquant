#!/usr/bin/env python3
"""Live keepalive check for the patched /v1/messages adapter: one streaming request with a tool whose call should carry
long arguments (the case that went silent during compaction). Records every SSE event with its arrival time and reports
the longest gap between events of any kind, the ping count, and whether the stream finished. Exit 0 = pass.
Key: VLLM_API_KEY from homeassistant/.env (never printed)."""
import json, re, sys, time, http.client
from pathlib import Path

KEY = re.findall(r'^\s*VLLM_API_KEY=["\']?([^"\'\s]+)', Path('/home/jarrelscy/homeassistant/.env').read_text(), re.M)[-1]
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8001
body = {
    "model": "local", "max_tokens": 6000, "stream": True, "temperature": 0,
    "tools": [{"name": "Write", "description": "Write a file to disk.",
               "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
                                "required": ["file_path", "content"]}}],
    "tool_choice": {"type": "tool", "name": "Write"},
    "messages": [{"role": "user", "content": "Use the Write tool to create /tmp/notes.md containing a detailed 2,500-word "
                  "technical guide to B-tree indexes, with headings, examples and code. Put the whole guide in the content field."}],
}
c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=1800)
t0 = time.time()
c.request('POST', '/v1/messages', json.dumps(body), {'content-type': 'application/json', 'x-api-key': KEY,
                                                    'anthropic-version': '2023-06-01'})
r = c.getresponse()
if r.status != 200:
    print('HTTP', r.status, r.read()[:300]); sys.exit(2)
events, last, maxgap, buf = [], t0, 0.0, b''
while True:
    ch = r.read1(4096) if hasattr(r, 'read1') else r.read(4096)
    if not ch: break
    buf += ch
    while b'\n\n' in buf:
        ev, buf = buf.split(b'\n\n', 1)
        m = re.search(rb'^event: (\S+)', ev, re.M)
        name = m.group(1).decode() if m else '?'
        now = time.time(); maxgap = max(maxgap, now - last); last = now
        events.append((round(now - t0, 1), name))
names = [e[1] for e in events]
pings = names.count('ping'); done = 'message_stop' in names
tool = any('tool_use' in n or n == 'content_block_start' for n in names)
print(f'events {len(events)}, pings {pings}, longest gap {maxgap:.1f} s, total {time.time()-t0:.0f} s, message_stop {done}')
print('first/last events:', events[:4], events[-3:])
sys.exit(0 if done and maxgap < 60 else 1)
