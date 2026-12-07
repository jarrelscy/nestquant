"""jt2: per-token routing arrays of the decode traces (tfcap = native teacher-forced routing on decode/tf/nq_full), all rows
(prompt + decoded) of every segment, in segment order then position order.

OUT/tok.npz: seg [N] i32, k [N] i32 (decoded index; -1 - prompt index from the end for prompt rows... see below), gen [N] u8,
  tok [N] i32, chain [N] i32 (= salpred blk chain id of the segment), split [N] u8 (0/1/2 as salpred_blocks)
OUT/ids.npy [N, 63, 8] u8, OUT/p2.npy [N, 63, 8] f16 (p^2), OUT/ws.npy [N, 63, 8] f16 (p^2 / rho^2)
Decoded rows have k = 0, 1, ... (= salpred_blocks decoded index; block = k // 16); prompt rows k = -1 (not a label).
  python tokdata.py --cap /pool/jarrelscy/ergo-nq-tfcap --tf /data/Jarrel/ergo-nq/decode/tf/nq_full --out /data/Jarrel/ergo-nq/pred/jt2/tok
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cap", required=True); ap.add_argument("--tf", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
gen = np.load(f"{a.tf}/gen.npy", mmap_mode="r"); seg = np.load(f"{a.tf}/seg.npy", mmap_mode="r")
toks = np.load(f"{a.tf}/tokens.npy", mmap_mode="r"); pos = np.load(f"{a.tf}/pos.npy", mmap_mode="r")
segs = {s["seg"]: s for s in map(json.loads, open(f"{a.tf}/segs.jsonl"))}
ranks = []; r = 0
while os.path.exists(f"{a.cap}/rows.r{r}.json"):
    ranks.append(json.load(open(f"{a.cap}/rows.r{r}.json"))); r += 1
plan = []
for r, rk in enumerate(ranks):
    w = np.asarray(rk["windows"])
    g = np.asarray(gen[w]).reshape(-1).astype(bool); sg = np.asarray(seg[w]).reshape(-1)
    tk = np.asarray(toks[w]).reshape(-1); ps = np.asarray(pos[w]).reshape(-1)
    rows = np.nonzero(sg >= 0)[0]
    plan.append((rows, sg[rows], g[rows], tk[rows], ps[rows]))
sg = np.concatenate([p[1] for p in plan]); g = np.concatenate([p[2] for p in plan])
tk = np.concatenate([p[3] for p in plan]); ps = np.concatenate([p[4] for p in plan])
o = np.lexsort((ps, sg))                                       # segment, then position
sg, g, tk, ps = sg[o], g[o], tk[o], ps[o]
N = len(sg)
# chain id = order among segments that have decoded rows (salpred_blocks: cid over sorted decoded rows)
dsegs = np.unique(sg[g]); cmap = {int(s): i for i, s in enumerate(dsegs)}
chain = np.asarray([cmap.get(int(s), -1) for s in sg], np.int32)
k = np.full(N, -1, np.int32)
start = np.ones(N, bool); start[1:] = sg[1:] != sg[:-1]
for s in dsegs:
    ix = np.nonzero((sg == s) & g)[0]; k[ix] = np.arange(len(ix))
split = np.asarray([2 if segs[int(s)]["split"] == "holdout" else (1 if int(s) % 10 == 3 else 0) for s in sg], np.uint8)
np.savez(f"{a.out}/tok.npz", seg=sg.astype(np.int32), k=k, gen=g.astype(np.uint8), tok=tk.astype(np.int32), chain=chain, split=split, pos=ps)
ids = np.lib.format.open_memmap(f"{a.out}/ids.npy", "w+", np.uint8, (N, 63, 8))
p2 = np.lib.format.open_memmap(f"{a.out}/p2.npy", "w+", np.float16, (N, 63, 8))
ws = np.lib.format.open_memmap(f"{a.out}/ws.npy", "w+", np.float16, (N, 63, 8))
for li, L in enumerate(range(1, 64)):
    I, Q, W = [], [], []
    for r, rk in enumerate(ranks):
        T = rk["T"]; rows = plan[r][0]
        I.append(np.fromfile(f"{a.cap}/L{L}/r{r}.ids.u8", np.uint8).reshape(T, 8)[rows])
        p = np.fromfile(f"{a.cap}/L{L}/r{r}.p.f32", np.float32).reshape(T, 8)[rows].astype(np.float64)
        rho = np.fromfile(f"{a.cap}/L{L}/r{r}.rho.f32", np.float32)[rows].astype(np.float64)
        Q.append(p ** 2); W.append(p ** 2 / np.maximum(rho, 1e-12)[:, None] ** 2)
    ids[:, li] = np.concatenate(I)[o]; p2[:, li] = np.concatenate(Q)[o].astype(np.float16)
    ws[:, li] = np.concatenate(W)[o].astype(np.float16)
    print("L", L, flush=True)
ids.flush(); p2.flush(); ws.flush()
print("rows", N, "decoded", int(g.sum()), "chains", len(dsegs))
