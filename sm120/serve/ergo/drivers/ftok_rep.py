"""Run-to-run repeatability of the serving path, one server: the same prompt N times sequentially, each with its own
cache_salt (no prefix-cache hit = same prefill path every time), max_tokens M at temp 0 with top-5 logprobs.
Reports per position the spread (max - min) of the top-1 logprob over the repeats and whether the tokens agree.
  ERGO_URL=http://localhost:8011 python ftok_rep.py [--n 6] [--m 8] [--out f.json]"""
import argparse, json, sys, uuid
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates")
from common import post

P = ["Write a Python function that parses ISO-8601 durations, with tests.",
     "Explain how a transformer's attention mechanism works, step by step.",
     "List ten practical tips for debugging a segmentation fault in C, with explanations."]
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=6); ap.add_argument("--m", type=int, default=8)
ap.add_argument("--out", default="")
a = ap.parse_args()
res = {}
for pi, p in enumerate(P):
    runs = []
    for r in range(a.n):
        out = post("/v1/chat/completions", {"model": "local", "messages": [{"role": "user", "content": p}], "max_tokens": a.m,
                                            "temperature": 0.0, "logprobs": True, "top_logprobs": 5, "ignore_eos": True,
                                            "cache_salt": uuid.uuid4().hex})
        runs.append([[t["token"], [(c["token"], c["logprob"]) for c in t["top_logprobs"]]] for t in out["choices"][0]["logprobs"]["content"]])
    res[pi] = runs
    line = []
    for j in range(a.m):
        toks = {x[j][0] for x in runs if len(x) > j}
        if len(toks) > 1:
            line.append(f"t{j}:DIVERGE{sorted(toks)}"); break
        lp = [x[j][1][0][1] for x in runs]
        line.append(f"t{j}:{max(lp) - min(lp):.4f}")
    print(f"prompt {pi}: top-1 logprob spread over {a.n} runs: " + " ".join(line), flush=True)
if a.out:
    json.dump(res, open(a.out, "w"))
