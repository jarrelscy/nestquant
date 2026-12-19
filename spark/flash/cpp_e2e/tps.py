"""(cpp_e2e copy of dflash2/tps.py: the 16K long-context case runs only with NQ_TPS_LONG=1.)
Decode tok/s for the Spark DFlash2 server (stdlib only; run on the Spark host, reads VLLM_API_KEY).
Runs are appended to $NQ_TPS_OUT (default ./tps_runs.jsonl) as they finish; a rerun skips finished runs,
so it resumes after a memory-guard stop and restart.
c1, 512 tokens per run (ignore_eos), tok/s = (completion_tokens - 1) / (last token - first token).
Short context: prose / code / structured, 3 runs at the server's default sampling + 1 greedy run each.
Long context: code after ~16.8K tokens of filler, 2 runs at default sampling.
DFlash2 mean accepted length per verify step from /metrics deltas."""
import json, os, re, statistics, time, urllib.request
URL = "http://127.0.0.1:" + os.environ.get("NQ_PORT", "8001"); KEY = os.environ["VLLM_API_KEY"]; M = "glm-5.3-flash-nq"
H = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
P = {"prose": "Write a long, detailed essay about the history of lighthouses and the people who kept them.",
     "code": "Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, with docstrings and unit tests.",
     "structured": "Produce a JSON array of 40 fictional employees, each with id, name, department, salary, start_date and a list of skills."}
FILL = "The archive room held shelves of ledgers, each recording shipments, weather and the names of the crews. "

def metrics():
    t = urllib.request.urlopen(urllib.request.Request(URL + "/metrics", headers=H), timeout=30).read().decode()
    out = {}
    for l in t.splitlines():
        m = re.match(r'(vllm:spec_decode_num_(?:drafts|draft_tokens|accepted_tokens))(?:_total)?(\{[^}]*\})?\s+([0-9.eE+-]+)$', l)
        if m and "position" not in (m.group(2) or ""):
            out[m.group(1)] = out.get(m.group(1), 0) + float(m.group(3))
    return out

def run(prompt, temp=None):
    body = dict(model=M, messages=[dict(role="user", content=prompt)], max_tokens=512, stream=True,
                stream_options=dict(include_usage=True), ignore_eos=True)
    if temp is not None: body["temperature"] = temp
    a = metrics(); t0 = time.time(); first = last = None; usage = None
    rq = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(rq, timeout=1800) as r:
        for raw in r:
            l = raw.decode().strip()
            if not l.startswith("data: ") or l == "data: [DONE]": continue
            j = json.loads(l[6:])
            if j.get("usage"): usage = j["usage"]
            if j.get("choices") and (j["choices"][0].get("delta") or {}).get("content"):
                now = time.time(); first = first or now; last = now
    b = metrics(); n = usage["completion_tokens"]; d = {k: b.get(k, 0) - a.get(k, 0) for k in b}
    steps = d.get("vllm:spec_decode_num_drafts", 0); acc = d.get("vllm:spec_decode_num_accepted_tokens", 0)
    return dict(prompt_tokens=usage["prompt_tokens"], completion_tokens=n, ttft_s=round(first - t0, 2),
                tps=round((n - 1) / (last - first), 2), accepted_len=round(1 + acc / steps, 3) if steps else None)

OUT = os.environ.get("NQ_TPS_OUT", "tps_runs.jsonl")
done = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
plan = [(k, P[k], None, r) for k in P for r in range(3)] + [(k, P[k], 0.0, 3) for k in P]
if os.environ.get("NQ_TPS_LONG","0")=="1": plan += [("code_ctx16k", FILL * 800 + "\n\nIgnore the text above. " + P["code"], None, r) for r in range(2)]
have = {(d["case"], d["rep"]) for d in done}
for case, prompt, temp, rep in plan:
    if (case, rep) in have: continue
    x = run(prompt, temp); x.update(case=case, rep=rep, temperature=temp if temp is not None else "default")
    with open(OUT, "a") as f: f.write(json.dumps(x) + "\n")
    print(json.dumps(x), flush=True)
print("all runs done", flush=True)
