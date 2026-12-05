"""Code-focused decode bench (c1): 4 code prompts x temps, max_tokens N, decode tok/s + DSpark acceptance length.
  ERGO_URL=http://localhost:8011 python codebench.py [--n 1024] [--temps 0,1] [--tag x] [--out f.jsonl]"""
import argparse, json, sys, time
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates")
from common import stream_completion
from spec_bench import metrics
from bench import SHORT

CODE = [SHORT["code"],
        "Implement a red-black tree in C++ with insert, delete and in-order iteration. Include a small test driver.",
        "Write a TypeScript Express REST API for a todo app with input validation, error handling and Jest tests.",
        "Write a Rust command-line tool that recursively finds duplicate files by size and SHA-256 hash, with clap arguments."]
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1024); ap.add_argument("--temps", default="0,1")
ap.add_argument("--tag", default=""); ap.add_argument("--out", default=""); ap.add_argument("--prose", type=int, default=0)
a = ap.parse_args()
rows = []
for temp in map(float, a.temps.split(",")):
    tps, als = [], []
    for p in CODE + ([SHORT["prose"]] if a.prose else []):
        m0 = metrics()
        ttft, dt, n, _ = stream_completion({"model": "local", "messages": [{"role": "user", "content": p}], "max_tokens": a.n,
                                            "temperature": temp, "ignore_eos": True})
        m1 = metrics(); acc, nd = m1[0] - m0[0], m1[1] - m0[1]
        r = dict(tag=a.tag, kind="code" if p in CODE else "prose", temp=temp, tok_s=(n - 1) / dt, accept_len=(acc / nd + 1) if nd else None, tokens=n)
        rows.append(r)
        if p in CODE:
            tps.append(r["tok_s"]); als.append(r["accept_len"] or 1)
    print(json.dumps(dict(tag=a.tag, temp=temp, code_mean_tok_s=round(sum(tps) / len(tps), 1), code_min=round(min(tps), 1),
                          code_max=round(max(tps), 1), code_AL=round(sum(als) / len(als), 2))), flush=True)
if a.out:
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
