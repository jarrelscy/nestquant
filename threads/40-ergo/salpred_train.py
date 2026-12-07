"""salpred (2026-12-07): servable salience-target hot-set predictor for Ergo.

Same Net / 13 features as pred_train.py (so serving's NetPredictor runs it unchanged), but the salience channel is what
serving can produce per 16-token block: sal_in = sum p^2 * c_e / mL (salpred_blocks.py p2; c_e = --table, per-layer mean
mL saved in the checkpoint) instead of sp * c_e = sum p^2 / rho^2 * c_e (needs per-token rho, not available live).
Target (default sal4): y = sum_{j=1..4} 0.7^(j-1) sal_true[b+j], sal_true = sp * c_e / mL_true (the KL-relevant benefit,
predkl 2026-12-07: decode KL ~ -1.9e-3 per point of pooled salience coverage, R2 0.996).

  python salpred_train.py fit  --out NET.pt [--feat p2|sp|cnt] [--target sal4|sal1|cnt4]
  python salpred_train.py eval --nets name=NET.pt,... --json OUT.json    (holdout split 2, eval_slots protocol)
Eval: per layer replay (H = slots - 3, <= cap swaps, hm 0.5, static start) -> cnt, layer-mean sal, pooled sal (delta_abs)
on whole holdout chains and on the first 48 blocks (the predkl decode-KL positions); est. KL = 0.0471 + 1.93e-3 (100 - psal48).
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import torch

import pred_train as P

BLK = "/data/Jarrel/ergo-nq/pred/salpred/blk"
TAB = "/data/Jarrel/ergo-nq/pred/delta_full.json"
TAB_ABS = "/data/Jarrel/ergo-nq/pred/delta_abs.json"
NETS0 = {"net_cnt": ("/data/Jarrel/ergo-nq/pred/decode_v1/net_cnt.pt", "cnt"),
         "net_sal": ("/data/Jarrel/ergo-nq/pred/net_sal.pt", "sal_v0")}


def load(L, dev, feat, table):
    """-> dict for P.features (cnt, sal = the INPUT salience channel, chain, pos, win, split, prior) + true sal + mL."""
    z = np.load(f"{BLK}/L{L}.npz")
    ce = torch.tensor(table[str(L)], dtype=torch.float32, device=dev)
    cnt = torch.from_numpy(z["cnt"]).to(dev).float()
    split = torch.from_numpy(z["split"]).to(dev).long(); tr = split == 0
    st = torch.from_numpy(z["sp"]).to(dev).float() * ce[None]
    mLt = st[tr].sum(1).mean() / P.NE
    if feat == "p2":
        si = torch.from_numpy(z["p2"]).to(dev).float() * ce[None]
    elif feat == "sp":
        si = st.clone()
    else:
        si = cnt.clone()
    mL = si[tr].sum(1).mean() / P.NE
    nr = cnt[tr].sum(0)
    return dict(cnt=cnt, sal=si / mL, chain=torch.from_numpy(z["chain"]).to(dev).long(),
                pos=torch.from_numpy(z["pos"].astype(np.int64)).to(dev), win=torch.from_numpy(z["win"]).to(dev).long(),
                split=split, prior=torch.log(nr / nr.sum() * P.NE + 1e-3), mL=float(mL), sal_true=st / mLt)


def ahead(x, chain, J, dec):
    acc = torch.zeros_like(x); n = torch.zeros(x.shape[0], 1, device=x.device)
    for j in range(1, J + 1):
        ok = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device); ok[:-j] = chain[j:] == chain[:-j]
        acc[:-j] += torch.where(ok[:-j, None], x[j:], torch.zeros_like(x[j:])) * dec ** (j - 1)
        n[:-j] += ok[:-j, None].float()
    return acc, n[:, 0] > 0


def target(d, kind):
    if kind == "sal4":
        return ahead(d["sal_true"], d["chain"], 4, 0.7)
    if kind == "cnt4":
        return ahead(d["cnt"], d["chain"], 4, 0.7)
    y, ok = ahead(d["sal_true"], d["chain"], 1, 1.0)          # sal1: pred_train's y + 0.5 mean(next 4)
    y4, _ = ahead(d["sal_true"], d["chain"], 4, 1.0)
    return y + 0.5 * y4 / 4, ok


def fit(a):
    dev = "cuda"; torch.manual_seed(0)
    table = json.load(open(a.table))
    data, mLs, t0 = [], {}, time.time()
    LL = list(range(1, 64))
    for L in LL:
        d = load(L, dev, a.feat, table); mLs[str(L)] = d["mL"]
        X, _, _ = P.features(d)
        y, ok = target(d, a.target)
        idx = torch.nonzero((d["split"] == 0) & ok)[:, 0][::a.sub]
        vidx = torch.nonzero((d["split"] == 1) & ok)[:, 0][::4 * a.sub]
        data.append((X[idx].contiguous(), y[idx].half().contiguous(), X[vidx].contiguous(), y[vidx].half().contiguous()))
        del X, y, d; torch.cuda.empty_cache()
    print(f"data {time.time() - t0:.0f}s", flush=True)
    net = P.Net(a.d, a.nl).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    loss_fn = lambda s, t: (torch.exp(s) - t.float() * s).mean()

    def val():
        net.eval(); tot = n = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for j, x in enumerate(data):
                for i in range(0, x[2].shape[0], 4096):
                    s = net(x[2][i:i + 4096], torch.full((min(4096, x[2].shape[0] - i),), LL[j], device=dev, dtype=torch.long)).float()
                    tot += float(loss_fn(s, x[3][i:i + 4096]) * s.shape[0]); n += s.shape[0]
        net.train(); return tot / n
    ntr = [x[0].shape[0] for x in data]; best = 1e9
    for step in range(a.steps):
        Ls = torch.randint(0, len(LL), (a.bs,))
        X = torch.empty(a.bs, P.NE, P.K, dtype=torch.float16, device=dev); T = torch.empty(a.bs, P.NE, dtype=torch.float16, device=dev)
        for j in Ls.unique().tolist():
            m = torch.nonzero(Ls == j)[:, 0]
            r = torch.randint(0, ntr[j], (len(m),), device=dev)
            X[m.to(dev)] = data[j][0][r]; T[m.to(dev)] = data[j][1][r]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = net(X, torch.as_tensor(LL)[Ls].to(dev)).float()
        loss = loss_fn(s, T)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 1000 == 0 or step == a.steps - 1:
            v = val()
            print(f"step {step} train {float(loss):.5f} val {v:.5f} ({time.time() - t0:.0f}s)", flush=True)
            if v < best:
                best = v
                torch.save(dict(state=net.state_dict(), args=dict(vars(a), target_kind=a.target), K=P.K, HL=P.HL, step=step,
                                val=v, mL=mLs, feat=a.feat, table=a.table, ce={str(L): table[str(L)] for L in LL}), a.out)


# ---------------- eval ----------------
def run_layer(args):
    L, a = args
    torch.set_num_threads(1)
    table = json.load(open(a.table)); cabs = torch.tensor(json.load(open(TAB_ABS))[str(L)])
    z = np.load(f"{BLK}/L{L}.npz")
    out = {}
    for name, path in a.nets.items():
        ck = torch.load(path, map_location="cpu")
        feat = ck.get("feat", None)
        if feat is None:                                        # decode_v1 nets: pred_train features
            P.BLK = "/data/Jarrel/ergo-nq/pred/decode_v1/blk"
            tab = json.load(open(ck["args"]["table"])) if ck["args"].get("table") else None
            d = P.load_layer(L, "cpu", tab, ck["args"]["target"])
        else:
            d = load(L, "cpu", feat, json.load(open(ck["table"])))
        idx = torch.nonzero(d["split"] == 2)[:, 0]
        sub = {k: d[k][idx] for k in ("cnt", "sal", "chain", "pos", "win")}; sub["prior"] = d["prior"]
        X, _, _ = P.features(sub)
        net = P.Net(ck["args"]["d"], ck["args"]["nl"]).eval(); net.load_state_dict(ck["state"])
        with torch.no_grad():
            S = torch.cat([net(X[i:i + 512], torch.full((min(512, X.shape[0] - i),), L, dtype=torch.long)).float().exp()
                           for i in range(0, X.shape[0], 512)])
        cnt = torch.from_numpy(z["cnt"]).float()[idx]; sp = torch.from_numpy(z["sp"]).float()[idx]
        sf = sp * torch.tensor(table[str(L)])[None]; sa = sp * cabs[None]
        r = {}
        for ns, cap in a.cfg:
            P.SWAP_CAP = cap
            R, sw = P.replay_sets(S, sub["chain"], sub["pos"], d["prior"], ns - 3, a.hm)
            o = {}
            for tag, m in (("all", torch.ones(len(idx), dtype=torch.bool)), ("first", sub["pos"] < 48)):
                o[tag] = dict(cnt=float((cnt[m] * R[m]).sum() / cnt[m].sum()), sal=float((sf[m] * R[m]).sum() / sf[m].sum()),
                              hot_abs=float((sa[m] * R[m]).sum()), tot_abs=float(sa[m].sum()))
            o["swaps"] = sw
            r[f"{ns}/{cap}"] = o
        out[name] = r
    return L, out


def evaluate(a):
    a.nets = dict(NETS0, **dict(kv.split("=") for kv in a.extra.split(",") if kv))
    a.nets = {k: (v[0] if isinstance(v, tuple) else v) for k, v in a.nets.items()}
    a.cfg = [tuple(map(int, c.split("/"))) for c in a.cfg.split(",")]
    with Pool(a.procs) as pool:
        res = pool.map(run_layer, [(L, a) for L in range(1, 64)], chunksize=1)
    summ = {}
    for name in a.nets:
        for ns, cap in a.cfg:
            k = f"{ns}/{cap}"; s = {}
            for tag in ("all", "first"):
                s[tag] = dict(cnt=float(np.mean([o[name][k][tag]["cnt"] for _, o in res])),
                              sal=float(np.mean([o[name][k][tag]["sal"] for _, o in res])),
                              psal=float(sum(o[name][k][tag]["hot_abs"] for _, o in res) / sum(o[name][k][tag]["tot_abs"] for _, o in res)))
            s["swaps"] = float(np.mean([o[name][k]["swaps"] for _, o in res]))
            s["estKL48"] = 0.0471 + 1.93e-3 * (100 - 100 * s["first"]["psal"])
            summ[f"{name} {k}"] = s
            print(f"{name:14s} slots/cap {k:6s} whole: cnt {100 * s['all']['cnt']:.2f} sal {100 * s['all']['sal']:.2f} psal "
                  f"{100 * s['all']['psal']:.2f} | first48: cnt {100 * s['first']['cnt']:.2f} psal {100 * s['first']['psal']:.2f} "
                  f"| sw {s['swaps']:.2f} | estKL {s['estKL48']:.4f}", flush=True)
    json.dump(dict(summary=summ, per_layer={str(L): o for L, o in res}), open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--out", default=""); ap.add_argument("--feat", default="p2", choices=["p2", "sp", "cnt"])
    ap.add_argument("--target", default="sal4", choices=["sal4", "sal1", "cnt4"])
    ap.add_argument("--table", default=TAB)
    ap.add_argument("--d", type=int, default=96); ap.add_argument("--nl", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--sub", type=int, default=4)
    ap.add_argument("--extra", default=""); ap.add_argument("--cfg", default="53/3")
    ap.add_argument("--hm", type=float, default=0.5); ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    fit(a) if a.cmd == "fit" else evaluate(a)


if __name__ == "__main__":
    main()
