"""Prompt-logprob dump / compare (LMPFW pipe off vs on): equality of the windowed prefill paths.
  dump:    python plp_eq.py dump OUT.json --len 65536 --skip 3000000      (prompt_logprobs 1 of the prompt's tokens)
  compare: python plp_eq.py cmp A.json B.json
Prompt-logprob requests bypass the prefix cache, so the same prompt can be sent twice."""
import json, sys, argparse, time
import numpy as np
from common import post


def corpus_ids(n, skip=0):
    t = np.load("/data/Jarrel/ergo-nq/corpus/tokens.npy", mmap_mode="r")
    out = []
    for w in range(t.shape[0]):
        out.extend(int(x) for x in t[w] if x > 3)
        if len(out) >= n + skip:
            break
    return out[skip:skip + n]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("files", nargs="+")
    ap.add_argument("--len", type=int, default=65536); ap.add_argument("--skip", type=int, default=3000000)
    a = ap.parse_args()
    if a.mode == "dump":
        ids = corpus_ids(a.len, a.skip); t = time.time()
        r = post("/v1/completions", {"model": "local", "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1})
        dt = time.time() - t
        plp = r["choices"][0]["prompt_logprobs"]
        lp = [None if d is None else d.get(str(tok), {}).get("logprob") for d, tok in zip(plp, ids)]
        json.dump(dict(lp=lp, t=dt, n=len(ids)), open(a.files[0], "w"))
        print(f"dumped {len(ids)} prompt logprobs in {dt:.1f} s ({len(ids) / dt:,.0f} tok/s incl. logprob transfer)")
    else:
        A, B = (json.load(open(f))["lp"] for f in a.files)
        x = np.array([np.nan if v is None else v for v in A], float); y = np.array([np.nan if v is None else v for v in B], float)
        m = ~(np.isnan(x) | np.isnan(y)); d = np.abs(x[m] - y[m])
        print(f"{m.sum()} positions: identical {int((d == 0).sum())}, max |diff| {d.max():.3e}, mean |diff| {d.mean():.3e}, "
              f"first diff at {int(np.nonzero(d)[0][0]) if (d > 0).any() else None}")


if __name__ == "__main__":
    main()
