"""T40 fixed salience pool A/B for the Ergo hot set (port of the GLM-5.3-Flash "salience fixed pool", spark/flash/FIXED_EXPERIMENT.md).

Same protocol as pred/decode_v1/eval_slots.json (pred_train.py eval --slots): blocks from pred_blocks_tr.py, holdout split
2, H = slots - reserve hot slots, <= reserve swaps per refresh, 16-token refresh, hysteresis hm 0.5, chain starts from the
static set, mean over the 63 layers of the per-layer coverage.

Policy = fixed pool of F experts per layer (never evicted) + H - F floating experts chosen by a scorer that ranks only the
non-fixed experts (fixed IDs are excluded before ranking; the floating start set = top (H - F) train routing share excluding
fixed IDs). F = 0 is the current policy (reproduces eval_slots.json).
  fixed pool kind: sal = top-F by summed benefit salience (sp * c_e, c_e from --table) over TRAIN split blocks (split 0,
                   decoded positions); cnt = top-F by summed routed count over the same blocks (control).
  scorer: net (the decode_v1 count-target net), ema4_cnt, ema4_sal (EMA half-life 4 blocks of benefit salience).
Metrics: cnt = hot % of activated expert slots; sal = benefit-weighted (sp * c_e) hot share; salp = p^2/rho^2 share (no c_e).

    python pred_fixed.py --net /data/Jarrel/ergo-nq/pred/decode_v1/net_cnt.pt --blk /data/Jarrel/ergo-nq/pred/decode_v1/blk \
        --table /data/Jarrel/ergo-nq/pred/delta_full.json --slots 53,58 --json OUT.json [--write-fixed DIR]
"""
import argparse, json, os, time
from multiprocessing import Pool

import numpy as np
import torch

import pred_train as P

FS = (0, 5, 8, 11, 16, 26)


def replay(S, chain, pos, prior, H, hm, cap, excl):
    """pred_train.replay_sets with the experts in `excl` [256] bool removed from the floating pool. excl all-False ->
    identical to replay_sets (SWAP_CAP = cap)."""
    nb = S.shape[0]
    S = torch.where(excl[None], torch.full_like(S, -1.0), S)          # scores are exp(.) > 0: -1 never ranks in
    pr = torch.where(excl, torch.full_like(prior, -1e30), prior)
    static = torch.zeros(P.NE, dtype=torch.bool); static[torch.topk(pr, H).indices] = True
    R = torch.zeros(nb, P.NE, dtype=torch.bool); R[pos == 0] = static
    swaps = nref = 0
    for p in range(int(pos.max())):
        ix = torch.nonzero(pos == p)[:, 0]
        nxt = ix + 1
        ok = nxt < nb; ix, nxt = ix[ok], nxt[ok]
        ok = chain[nxt] == chain[ix]; ix, nxt = ix[ok], nxt[ok]
        if not len(ix):
            continue
        sc = S[ix] * torch.where(R[ix], 1.0 + hm, 1.0)
        Ri = R[ix]
        ci, cidx = torch.topk(torch.where(Ri, torch.full_like(sc, -1e30), sc), cap, dim=1)
        wo, widx = torch.topk(torch.where(Ri, -sc, torch.full_like(sc, -1e30)), cap, dim=1)
        ok_ = ci > -wo
        newR = Ri.clone()
        rr = torch.arange(len(ix))[:, None].expand_as(cidx)
        newR[rr[ok_], cidx[ok_]] = True; newR[rr[ok_], widx[ok_]] = False
        swaps += int((newR & ~Ri).sum()); nref += len(ix)
        R[nxt] = newR
    return R, swaps / max(nref, 1)


def ema(x, chain, pos, h):
    a = 0.5 ** (1.0 / h)
    e = torch.zeros_like(x)
    for p in range(int(pos.max()) + 1):
        ix = torch.nonzero(pos == p)[:, 0]
        e[ix] = a * (e[ix - 1] if p else 0.0) + (1 - a) * x[ix]
    return e


def run_layer(args):
    L, a = args
    torch.set_num_threads(1)
    P.BLK = a.blk
    table = json.load(open(a.table))
    d = P.load_layer(L, "cpu", None, "cnt")                          # net features exactly as eval_slots (target cnt)
    z = np.load(f"{a.blk}/L{L}.npz")
    sp = torch.from_numpy(z["sp"]).float()
    ce = torch.tensor(table[str(L)], dtype=torch.float32)
    salw = sp * ce[None]
    tr = d["split"] == 0
    rank = {"sal": torch.argsort(salw[tr].sum(0), descending=True), "cnt": torch.argsort(d["cnt"][tr].sum(0), descending=True),
            "salp": torch.argsort(sp[tr].sum(0), descending=True)}
    idx = torch.nonzero(d["split"] == a.split)[:, 0]
    sub = {k: d[k][idx] for k in ("cnt", "sal", "chain", "pos", "win")}
    sub["prior"] = d["prior"]
    X, _, _ = P.features(sub)
    S = {}
    if a.net:
        ck = torch.load(a.net, map_location="cpu")
        net = P.Net(ck["args"]["d"], ck["args"]["nl"]).eval(); net.load_state_dict(ck["state"])
        with torch.no_grad():
            S["net"] = torch.cat([net(X[i:i + 512], torch.full((min(512, X.shape[0] - i),), L, dtype=torch.long)).float().exp()
                                  for i in range(0, X.shape[0], 512)])
    pe = 1e-4 * torch.exp(d["prior"])[None]
    S["ema4_cnt"] = torch.expm1(X[..., 1].float()) / 8 + pe
    sw = salw[idx] / (salw[tr].sum(1).mean() / P.NE)
    S["ema4_sal"] = ema(sw, sub["chain"], sub["pos"], 4) + pe
    c, s, s0 = sub["cnt"], salw[idx], sp[idx]
    covf = lambda R: (float((c * R).sum() / c.sum()), float((s * R).sum() / s.sum()), float((s0 * R).sum() / s0.sum()))
    out = {}
    for ns in a.slots:
        H = ns - a.reserve
        r = {}
        st = torch.zeros(len(idx), P.NE, dtype=torch.bool); st[:, torch.topk(d["prior"], H).indices] = True
        r["static"] = dict(zip(("cnt", "sal", "salp"), covf(st)), swaps=0.0)
        r["oracle_win"] = dict(zip(("cnt", "sal", "salp"), covf(P.oracle_window(sub, torch.arange(len(idx)), H))), swaps=None)
        for kind in ("sal", "cnt"):
            for F in a.F:
                if F == 0 and kind == "cnt":
                    continue
                excl = torch.zeros(P.NE, dtype=torch.bool); excl[rank[kind][:F]] = True
                for name, sc in S.items():
                    R, swp = replay(sc, sub["chain"], sub["pos"], d["prior"], H - F, a.hm, a.reserve, excl)
                    R = R | excl[None]
                    key = f"{name}" + (f"+fix{kind}{F}" if F else "")
                    r[key] = dict(zip(("cnt", "sal", "salp"), covf(R)), swaps=swp)
        out[ns] = r
    fixed = {kind: rank[kind][:max(a.F)].tolist() for kind in rank}
    return L, out, fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="/data/Jarrel/ergo-nq/pred/decode_v1/net_cnt.pt")
    ap.add_argument("--blk", default="/data/Jarrel/ergo-nq/pred/decode_v1/blk")
    ap.add_argument("--table", default="/data/Jarrel/ergo-nq/pred/delta_full.json")
    ap.add_argument("--slots", default="53,58")
    ap.add_argument("--F", default=",".join(map(str, FS)))
    ap.add_argument("--reserve", type=int, default=3)
    ap.add_argument("--hm", type=float, default=0.5)
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--layers", default="1-63")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--json", required=True)
    ap.add_argument("--write-fixed", default="", help="dir: write per-layer fixed-ID rankings (top max(F)) per kind")
    a = ap.parse_args()
    a.slots = [int(x) for x in a.slots.split(",")]; a.F = [int(x) for x in a.F.split(",")]
    lo, hi = map(int, a.layers.split("-"))
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(run_layer, [(L, a) for L in range(lo, hi + 1)], chunksize=1)
    per = {L: o for L, o, _ in res}
    summ = {}
    for ns in a.slots:
        names = list(per[lo][ns].keys())
        summ[ns] = {n: {m: float(np.mean([per[L][ns][n][m] for L in per])) for m in ("cnt", "sal", "salp")} for n in names}
        for n in names:
            sw = per[lo][ns][n]["swaps"]
            summ[ns][n]["swaps"] = None if sw is None else float(np.mean([per[L][ns][n]["swaps"] for L in per]))
        for n, v in summ[ns].items():
            print(f"slots {ns} {n:22s} cnt {100 * v['cnt']:.2f}%  sal {100 * v['sal']:.2f}%  salp {100 * v['salp']:.2f}%"
                  + ("" if v["swaps"] is None else f"  sw {v['swaps']:.2f}"), flush=True)
    json.dump(dict(setup=dict(vars(a), refresh_tokens=16, metric="cnt = hot % of activated expert slots; sal = sp * c_e "
                              "(table) hot share; salp = sp (p^2/rho^2) hot share; mean over layers"),
                   summary={str(k): v for k, v in summ.items()},
                   per_layer={str(ns): {str(L): per[L][ns] for L in per} for ns in a.slots}), open(a.json, "w"), indent=1)
    if a.write_fixed:
        os.makedirs(a.write_fixed, exist_ok=True)
        for kind in ("sal", "cnt", "salp"):
            json.dump({str(L): f[kind] for L, _, f in res}, open(f"{a.write_fixed}/rank_{kind}.json", "w"))
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
