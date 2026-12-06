"""T40 per-layer hot-slot allocation for Ergo at a fixed total (GLM-5.3-Flash early-heavy allocation, pooled salience objective).

Protocol = pred/decode_v1/eval_slots.json (pred_train.py eval --slots): 16-token refresh, hm 0.5, <= reserve swaps per
refresh, chain starts from the static set. Per layer and scorer, the replay is run for every floating size H on a grid,
on the TRAIN split (split 0, every --tr-sub'th chain: the allocation is fitted here) and on the HOLDOUT split (2:
reported). Allocations (total floating budget = (slots - reserve) * 63, reserve per layer unchanged):
  uniform       H = slots - reserve everywhere (current)
  early         L1-21 : L22-63 = --ratio (Flash's 100:72 = 1.39x), same total
  greedy_sal    greedy on the train curves, maximising pooled benefit salience (sum over layers of hot sp * c_abs /
                sum of all sp * c_abs; c_abs = absolute mean(gout^2) * delta from pred_delta_full.py --abs)
  greedy_cnt    same, maximising pooled count share (= mean over layers of hot % of activated: equal routes per layer)
Scorers: net_cnt (decode_v1, live), net_sal (provisional salience-target net, features with its own delta.json table).

    python pred_alloc.py --json OUT.json [--slots 53,58]
"""
import argparse, json, os, time
from multiprocessing import Pool

import numpy as np
import torch

import pred_train as P
from pred_fixed import replay

NETS = {"net_cnt": ("/data/Jarrel/ergo-nq/pred/decode_v1/net_cnt.pt", None, "cnt"),
        "net_sal": ("/data/Jarrel/ergo-nq/pred/net_sal.pt", "/data/Jarrel/ergo-nq/pred/delta.json", "sal")}


def net_scores(path, X, L):
    ck = torch.load(path, map_location="cpu")
    net = P.Net(ck["args"]["d"], ck["args"]["nl"]).eval(); net.load_state_dict(ck["state"])
    with torch.no_grad():
        return torch.cat([net(X[i:i + 512], torch.full((min(512, X.shape[0] - i),), L, dtype=torch.long)).float().exp()
                          for i in range(0, X.shape[0], 512)])


def run_layer(args):
    L, a = args
    torch.set_num_threads(1)
    P.BLK = a.blk
    cab = torch.tensor(json.load(open(a.abs))[str(L)], dtype=torch.float32)
    z = np.load(f"{a.blk}/L{L}.npz")
    sp = torch.from_numpy(z["sp"]).float()
    sal_abs = sp * cab[None]
    split = torch.from_numpy(z["split"]).long(); chain = torch.from_numpy(z["chain"]).long()
    sel = {"tr": torch.nonzero((split == 0) & (chain % a.tr_sub == 0))[:, 0], "ho": torch.nonzero(split == 2)[:, 0]}
    out = dict(grid=a.grid)
    for name, (path, table, target) in NETS.items():
        if name not in a.scorers:
            continue
        tab = json.load(open(table)) if table else None
        d = P.load_layer(L, "cpu", tab, target)
        for sk, idx in sel.items():
            sub = {k: d[k][idx] for k in ("cnt", "sal", "chain", "pos", "win")}; sub["prior"] = d["prior"]
            X, _, _ = P.features(sub)
            S = net_scores(path, X, L)
            c, s = sub["cnt"], sal_abs[idx]
            hc, hs, sw = [], [], []
            excl = torch.zeros(P.NE, dtype=torch.bool)
            for H in a.grid:
                R, swp = replay(S, sub["chain"], sub["pos"], d["prior"], H, a.hm, a.reserve, excl)
                hc.append(float((c * R).sum())); hs.append(float((s * R).sum())); sw.append(swp)
            out[f"{name}/{sk}"] = dict(hot_cnt=hc, hot_sal=hs, tot_cnt=float(c.sum()), tot_sal=float(s.sum()), swaps=sw)
            del X, S
    return L, out


def greedy(curves, budget, grid, key):
    """curves {L: {"hot_cnt": [...], "tot_cnt": ..}}: pooled objective; start at grid[0], +step to the best marginal."""
    Ls = sorted(curves); step = grid[1] - grid[0]
    tot = sum(curves[L][f"tot_{key}"] for L in Ls)
    w = {L: (1.0 / curves[L]["tot_cnt"] / len(Ls) if key == "cnt" else 1.0 / tot) for L in Ls}   # cnt: mean of per-layer shares
    k = {L: 0 for L in Ls}; left = budget - grid[0] * len(Ls)
    while left >= step:
        best, bL = -1e30, None
        for L in Ls:
            if k[L] + 1 < len(grid):
                g = (curves[L][f"hot_{key}"][k[L] + 1] - curves[L][f"hot_{key}"][k[L]]) * w[L]
                if g > best:
                    best, bL = g, L
        if bL is None:
            break
        k[bL] += 1; left -= step
    return {L: grid[k[L]] for L in Ls}


def evaluate(curves, alloc, grid):
    gi = {h: i for i, h in enumerate(grid)}
    Ls = sorted(curves)
    hs = sum(curves[L]["hot_sal"][gi[alloc[L]]] for L in Ls) / sum(curves[L]["tot_sal"] for L in Ls)
    pc = [curves[L]["hot_cnt"][gi[alloc[L]]] / curves[L]["tot_cnt"] for L in Ls]
    ls = [curves[L]["hot_sal"][gi[alloc[L]]] / curves[L]["tot_sal"] for L in Ls]
    return dict(pooled_sal=hs, pooled_cnt=float(np.mean(pc)), mean_layer_sal=float(np.mean(ls)),
                swaps=float(np.mean([curves[L]["swaps"][gi[alloc[L]]] for L in Ls])),
                per_layer_cnt={L: pc[i] for i, L in enumerate(Ls)}, per_layer_sal={L: ls[i] for i, L in enumerate(Ls)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blk", default="/data/Jarrel/ergo-nq/pred/decode_v1/blk")
    ap.add_argument("--abs", default="/data/Jarrel/ergo-nq/pred/delta_abs.json")
    ap.add_argument("--slots", default="53,58")
    ap.add_argument("--reserve", type=int, default=3)
    ap.add_argument("--hm", type=float, default=0.5)
    ap.add_argument("--hmin", type=int, default=20); ap.add_argument("--hmax", type=int, default=120); ap.add_argument("--hstep", type=int, default=2)
    ap.add_argument("--ratio", type=float, default=100 / 72)
    ap.add_argument("--early", type=int, default=21, help="early group = L1..L<early>")
    ap.add_argument("--tr-sub", type=int, default=2)
    ap.add_argument("--scorers", default="net_cnt,net_sal")
    ap.add_argument("--layers", default="1-63")
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--json", required=True)
    ap.add_argument("--curves", default="", help="reuse curves from an earlier --json instead of recomputing")
    a = ap.parse_args()
    a.grid = list(range(a.hmin, a.hmax + 1, a.hstep)); a.scorers = a.scorers.split(",")
    lo, hi = map(int, a.layers.split("-"))
    t0 = time.time()
    if a.curves:
        cur = {int(L): v for L, v in json.load(open(a.curves))["curves"].items()}
    else:
        with Pool(a.procs) as pool:
            cur = dict(pool.map(run_layer, [(L, a) for L in range(lo, hi + 1)], chunksize=1))
    print(f"curves {time.time() - t0:.0f}s", flush=True)
    Ls = sorted(cur); res = {}
    for ns in map(int, a.slots.split(",")):
        Hu = ns - a.reserve; budget = Hu * len(Ls)
        ne = a.early - Ls[0] + 1; nl = len(Ls) - ne
        hl = budget / (ne * a.ratio + nl); he = hl * a.ratio
        he2 = int(round(he / a.hstep) * a.hstep); hl2 = int((budget - ne * he2) // nl // a.hstep * a.hstep)
        early = {L: (he2 if L <= a.early else hl2) for L in Ls}
        left = budget - sum(early.values())
        for L in sorted(Ls, reverse=True):                  # hand the rounding remainder to the late group
            if left >= a.hstep:
                early[L] += a.hstep; left -= a.hstep
        for sc in a.scorers:
            tr = {L: cur[L][f"{sc}/tr"] for L in Ls}; ho = {L: cur[L][f"{sc}/ho"] for L in Ls}
            allocs = {"uniform": {L: Hu for L in Ls}, "early": early,
                      "greedy_sal": greedy(tr, budget, a.grid, "sal"), "greedy_cnt": greedy(tr, budget, a.grid, "cnt")}
            for an, al in allocs.items():
                assert sum(al.values()) <= budget, (an, sum(al.values()), budget)
                r = evaluate(ho, al, a.grid); r["alloc"] = al; r["train"] = {k: v for k, v in evaluate(tr, al, a.grid).items() if not k.startswith("per_")}
                res.setdefault(str(ns), {})[f"{sc}/{an}"] = r
                print(f"slots {ns} {sc:8s} {an:11s} holdout pooled sal {100 * r['pooled_sal']:.2f}%  cnt {100 * r['pooled_cnt']:.2f}%  "
                      f"mean-layer sal {100 * r['mean_layer_sal']:.2f}%  sw {r['swaps']:.2f} | train sal {100 * r['train']['pooled_sal']:.2f}% "
                      f"cnt {100 * r['train']['pooled_cnt']:.2f}% | H L1-8 {[al[L] for L in Ls[:8]]} min {min(al.values())} max {max(al.values())}", flush=True)
    json.dump(dict(setup={k: v for k, v in vars(a).items()}, curves={str(L): v for L, v in cur.items()}, results=res),
              open(a.json, "w"))
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
