"""Decode / prefill speed, single stream (c1). Short: chat code + prose prompts (max_tokens N, timed from the first
token; tok/s = (completion_tokens - 1) / decode time). Long: a raw-text prompt of L tokens from the calibration corpus
(token ids, no chat template), TTFT -> prefill tok/s, then 256 decoded tokens (ignore_eos) -> decode tok/s at depth.

  python bench.py short [--n 1024 --reps 3]
  python bench.py long --lens 8192,65536,262144,1000000
"""
import argparse, json, sys, time
import numpy as np
from common import stream_completion

SHORT = {
    "code": "Write a complete, well-commented Python module implementing an LRU cache with TTL expiry, thread safety, "
            "and a decorator interface. Include unit tests.",
    "prose": "Write a long, vivid short story about a lighthouse keeper who discovers that the light has been "
             "signalling to something out at sea for a hundred years.",
}


def corpus_ids(n, skip=0):
    """n tokens of raw calibration text (github code + fineweb docs: pieces whose seg starts at pos 0), concatenated"""
    t = np.load("/data/Jarrel/ergo-nq/corpus/tokens.npy", mmap_mode="r")
    out = []
    for w in range(t.shape[0]):
        out.extend(int(x) for x in t[w] if x > 3)
        if len(out) >= n + skip:
            break
    return out[skip:skip + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["short", "long"])
    ap.add_argument("--n", type=int, default=1024); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--lens", default="8192,65536,262144,1000000"); ap.add_argument("--out", default="")
    ap.add_argument("--skip", type=int, default=0, help="start offset into the corpus (avoid the prefix cache across runs)")
    a = ap.parse_args(); res = []
    if a.mode == "short":
        for name, p in SHORT.items():
            for k in range(a.reps):
                ttft, dt, n, _ = stream_completion({"model": "local", "messages": [{"role": "user", "content": p}],
                                                    "max_tokens": a.n, "temperature": 0.7, "ignore_eos": True})
                r = dict(kind=name, rep=k, ttft=ttft, tokens=n, tok_s=(n - 1) / dt); res.append(r); print(json.dumps(r), flush=True)
    else:
        for L in map(int, a.lens.split(",")):
            ids = corpus_ids(L, a.skip)
            ttft, dt, n, _ = stream_completion({"model": "local", "prompt": ids, "max_tokens": 256, "temperature": 0.0,
                                                "ignore_eos": True})
            r = dict(kind="long", L=L, ttft=ttft, prefill_tok_s=L / ttft, tokens=n, decode_tok_s=(n - 1) / dt)
            res.append(r); print(json.dumps(r), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
