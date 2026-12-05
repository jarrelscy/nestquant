"""Greedy (temp 0) generations for the losslessness check: 5 prompts x N tokens, token text + top-2 logprobs per step.
  python greedy_dump.py OUT.json [--n 512]      then: python greedy_dump.py --compare A.json B.json"""
import argparse, json, sys
from common import post

P = ["Write a Python function that parses ISO-8601 durations, with tests.",
     "Explain how a transformer's attention mechanism works, step by step.",
     "Write a short story about a cat who learns to play chess.",
     "Solve: a train leaves at 3pm at 60 km/h, another at 4pm at 90 km/h from the same station. When does the second catch up?",
     "List ten practical tips for debugging a segmentation fault in C, with explanations."]


def dump(out, n):
    res = []
    for p in P:
        r = post("/v1/chat/completions", {"model": "local", "messages": [{"role": "user", "content": p}], "max_tokens": n,
                                          "temperature": 0.0, "logprobs": True, "top_logprobs": 2, "ignore_eos": True})
        lp = r["choices"][0]["logprobs"]["content"]
        res.append([[t["token"], [(c["token"], c["logprob"]) for c in t["top_logprobs"]]] for t in lp])
    json.dump(res, open(out, "w"))


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    for i, (x, y) in enumerate(zip(A, B)):
        d = next((j for j, (u, v) in enumerate(zip(x, y)) if u[0] != v[0]), None)
        if d is None:
            print(f"prompt {i}: identical over {min(len(x), len(y))} tokens"); continue
        tops = x[d][1]; margin = tops[0][1] - tops[1][1] if len(tops) > 1 else None
        print(f"prompt {i}: first divergence at token {d}: {x[d][0]!r} vs {y[d][0]!r}; top-2 margin there (A) {margin:.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=512)
        a = ap.parse_args(); dump(a.out, a.n)
