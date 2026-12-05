"""Warm-cache suffix TTFT: cache a --base-token prefix (raw corpus ids), then send base + suffix for each suffix length
(each with a fresh suffix so only the suffix is new) and print TTFT. Server log 'done:' lines show the LMPFW start/n.
  python suffix_ttft.py --base 40000 --suffixes 300,1000,2000 [--reps 2]"""
import argparse, json, time
from common import stream_completion
from bench import corpus_ids


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", type=int, default=40000)
    ap.add_argument("--suffixes", default="300,1000,2000"); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--skip", type=int, default=2700000)
    a = ap.parse_args()
    base = corpus_ids(a.base, a.skip)
    t, _, _, _ = stream_completion({"model": "local", "prompt": base, "max_tokens": 1, "temperature": 0.0})
    print(json.dumps(dict(kind="base", L=a.base, ttft=round(t, 2))), flush=True)
    off = a.skip + a.base + 10000
    for L in map(int, a.suffixes.split(",")):
        for r in range(a.reps):
            suf = corpus_ids(L, off); off += L + 100
            t, dt, n, _ = stream_completion({"model": "local", "prompt": base + suf, "max_tokens": 16, "temperature": 0.0})
            print(json.dumps(dict(kind="suffix", suffix=L, rep=r, ttft=round(t, 2), new_tok_s=round(L / t, 1))), flush=True)


if __name__ == "__main__":
    main()
