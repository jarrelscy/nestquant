"""T40 decode traces -> teacher-forcing corpus for native routing labels (cap_fwd.py --seq S --routing-only).

    python tf_export.py --runs /data/Jarrel/ergo-nq/decode/runs/nq1[,...] --out /data/Jarrel/ergo-nq/decode/tf/nq1 [--seq 8192]
    python cap_fwd.py --rank r --nrank 4 --corpus OUT --out /pool/jarrelscy/ergo-nq-tfcap --seq 8192 --routing-only --chunk 2

Every finished trace (prompt + model-decoded tokens) is one whole segment (positions from 0, exactly as decoded),
first-fit-decreasing packed into windows of S tokens. OUT/:
  tokens.npy, seg.npy (-1 pad), pos.npy [W, S] int32; split.npy [W] u8 = 0 (cap_fwd "fit": routing rows only)
  gen.npy [W, S] u8: 1 = token decoded by the model (label / loss rows), 0 = prompt or pad
  hold.npy [W, S] u8: 1 = token of a holdout-split prompt (predictor validation only)
  segs.jsonl: per segment: window, offset, run, qi, id, source, category, split, n_prompt, n_tok
"""
import argparse, json, os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=8192)
    a = ap.parse_args()
    S = a.seq
    items = []
    for run in a.runs.split(","):
        for line in open(f"{run}/meta.jsonl"):
            m = json.loads(line)
            z = np.load(f"{run}/seq/{m['qi']}.npz")
            toks = z["tokens"]
            # the last sampled token was never fed to the model (no routing of its own): keep it as a target-only
            # position anyway (its routing under teacher forcing is still a valid label)
            assert len(toks) <= S, (run, m["qi"], len(toks), S)
            items.append((len(toks), run, m, toks))
    items.sort(key=lambda t: -t[0])
    free = []                                                   # per window: tokens used
    place = []
    for n, run, m, toks in items:
        for w, u in enumerate(free):
            if u + n <= S:
                place.append((w, u)); free[w] += n; break
        else:
            place.append((len(free), 0)); free.append(n)
    W = len(free)
    T = np.zeros((W, S), np.int32); G = np.full((W, S), -1, np.int32); P = np.zeros((W, S), np.int32)
    gen = np.zeros((W, S), np.uint8); hold = np.zeros((W, S), np.uint8)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/segs.jsonl", "w") as f:
        for k, ((n, run, m, toks), (w, o)) in enumerate(zip(items, place)):
            T[w, o:o + n] = toks; G[w, o:o + n] = k; P[w, o:o + n] = np.arange(n)
            gen[w, o + m["n_prompt"]:o + n] = 1
            hold[w, o:o + n] = m["split"] == "holdout"
            f.write(json.dumps(dict(seg=k, window=w, offset=o, run=run, qi=m["qi"], id=m["id"], source=m["source"],
                                    category=m["category"], split=m["split"], n_prompt=m["n_prompt"], n_tok=n)) + "\n")
    for k, v in dict(tokens=T, seg=G, pos=P, gen=gen, hold=hold).items():
        np.save(f"{a.out}/{k}.npy", v)
    np.save(f"{a.out}/split.npy", np.zeros(W, np.uint8))
    s = dict(windows=W, seq=S, segments=len(items), tokens=int((G >= 0).sum()), gen_tokens=int(gen.sum()),
             holdout_tokens=int(hold.sum()), fill=float((G >= 0).mean()))
    json.dump(s, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
