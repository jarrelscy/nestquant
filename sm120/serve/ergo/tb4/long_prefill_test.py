#!/usr/bin/env python3
"""Cold ~130K-token prompt (unique prefix, so no cache hit): exercises a full 65,536-token LMPFW window, the case that
OOMed on 2026-12-09 06:21Z. Pass = HTTP 200 with text. Key from homeassistant/.env (never printed)."""
import json, re, time, uuid, urllib.request
from pathlib import Path
KEY = re.findall(r'^\s*VLLM_API_KEY=["\']?([^"\'\s]+)', Path('/home/jarrelscy/homeassistant/.env').read_text(), re.M)[-1]
para = ("In distributed storage systems, write-ahead logs record every mutation before it is applied, so a crash can be "
        "recovered by replaying the log from the last checkpoint. ")
body = f"[{uuid.uuid4()}]\n" + "".join(f"Section {i}: {para}" for i in range(3400)) + "\nIn one word, what do these logs record?"
req = urllib.request.Request('http://127.0.0.1:8001/v1/messages', json.dumps({"model": "local", "max_tokens": 64,
      "messages": [{"role": "user", "content": body}]}).encode(),
      {'content-type': 'application/json', 'x-api-key': KEY, 'anthropic-version': '2023-06-01'})
t = time.time()
r = json.load(urllib.request.urlopen(req, timeout=1800))
print(f"long prefill: input_tokens {r['usage']['input_tokens']}, {time.time()-t:.0f} s, stop {r.get('stop_reason')}")
