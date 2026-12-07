"""jt2: coverage + swap rate by decode-position window (cold start vs steady state), G-aligned score dirs (jtscore --ntok N).
  python steady.py --arms "jtL_G4:4:2:12,jtL_G40:40:0.5:12" --minlen 1024 --wins 0,256,1024,2048 [--split 2] [--nhot 53]
arm = scoredir:G:hm:cap[:grace]"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim

ap = argparse.ArgumentParser(); ap.add_argument("--arms", required=True); ap.add_argument("--minlen", type=int, default=1024)
ap.add_argument("--wins", default="0,256,1024,2048"); ap.add_argument("--split", type=int, default=2); ap.add_argument("--nhot", type=int, default=53)
ap.add_argument("--procs", type=int, default=12)
a = ap.parse_args(); W = [int(x) for x in a.wins.split(",")]


def run(L):
    torch.set_num_threads(1)
    prior, _ = sim.prior_sal(L); out = {}
    for arm in a.arms.split(","):
        p = arm.split(":"); dd, G, hm, cap = p[0], int(p[1]), float(p[2]), int(p[3]); gr = int(p[4]) if len(p) > 4 else 0
        d = sim.blocks(L, G, a.split)
        S = torch.from_numpy(np.load(f"/data/Jarrel/ergo-nq/pred/jt2/{dd}/L{L}.npy")).float() + 1e-6 * torch.exp(prior)[None]
        st = torch.zeros(sim.NE, dtype=torch.bool); st[torch.topk(prior, a.nhot).indices] = True
        R, ups = sim.replay(S, d["chain"], d["pos"], st, a.nhot, hm, cap, None, 0.0, gr, d["cnt"])
        ln = torch.bincount(d["chain"], weights=d["cnt"].sum(1) / 8)
        keepc = ln[d["chain"]] >= a.minlen
        tok0 = d["pos"] * G
        res = []
        for w0, w1 in zip(W[:-1], W[1:]):
            m = keepc & (tok0 >= w0) & (tok0 < w1)
            nxt = torch.zeros_like(m); nxt[:-1] = m[1:] & (d["chain"][1:] == d["chain"][:-1])
            res.append([float((d["sala"][m] * R[m]).sum()), float(d["sala"][m].sum()), float(ups[nxt].sum()), float(d["cnt"][m].sum() / 8)])
        out[arm] = res
    return out


with Pool(a.procs) as P:
    per = P.map(run, range(1, 64))
for arm in a.arms.split(","):
    r = np.array([o[arm] for o in per])                    # [63, nwin, 4]
    cov = 100 * r[:, :, 0].sum(0) / r[:, :, 1].sum(0); sw = (r[:, :, 2] / np.maximum(r[:, :, 3], 1)).mean(0)
    print(f"{arm:22s} " + " | ".join(f"[{w0},{w1}) psal {c:5.2f} sw/L/tok {s:.4f}" for (w0, w1), c, s in zip(zip(W[:-1], W[1:]), cov, sw)), flush=True)
