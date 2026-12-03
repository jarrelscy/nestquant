"""T40 Ergo floating hot-set predictor (port of the Inkling-2 serving predictor, threads/36 / ink2 serving/predictor/train).

Serving target: 4 GPUs, H = 58 L4 slots per layer, refresh every 16-token block (set chosen at the end of block b
serves block b+1, chain = request, starts from the static set), hysteresis hm (resident scores x (1 + hm)).

Per (layer, block, expert) features at the end of the block (causal within a chain):
  hit EMAs (cnt/16) and salience EMAs (sal/m_L) at half-lives 1, 4, 16, 64 blocks; this block's cnt and sal;
  log1p(blocks since last hit); log1p(block position); static prior log(256 * routed share, train split).
  sal = sp * c_e (c_e = per-expert static weight, default 1; with a delta table = mean(gout_e^2) * delta_e).
Score net: Linear + layer embedding -> 2-layer transformer over the 256 experts of the layer -> log-score; Poisson
loss vs y = sal[b+1] + 0.5 mean(sal[b+1..b+4]).  (--target cnt trains on counts instead.)

Reported (always, same held-out setup): COUNT coverage = hot % of activated expert slots in the served block, plus
salience coverage, for: the net, EMA heuristics, static top-H (train-split routing share), and the per-window oracle
(top-H by count inside each 2048-token window, i.e. knows the window's routing in advance).

  python pred_train.py base  [--H 58 --layers 1-63 --splits 1,2]        baselines only (CPU ok)
  python pred_train.py fit   --out /data/Jarrel/ergo-nq/pred/net.pt [--target sal|cnt]
  python pred_train.py eval  --net /data/Jarrel/ergo-nq/pred/net.pt
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn

BLK = "/data/Jarrel/ergo-nq/pred/blk"
L0, NL, NE = 1, 63, 256
HL = (1, 4, 16, 64)
K = 2 * len(HL) + 5


def weights_e(L, dev, table=None):
    if table is None or str(L) not in table:
        return torch.ones(NE, device=dev)
    return torch.tensor(table[str(L)], device=dev, dtype=torch.float32)


def load_layer(L, dev, table=None, target="sal"):
    z = np.load(f"{BLK}/L{L}.npz")
    cnt = torch.from_numpy(z["cnt"]).to(dev).float()
    sal = torch.from_numpy(z["sp"]).to(dev).float() * weights_e(L, dev, table)[None]
    if target == "cnt":
        sal = cnt.clone()
    split = torch.from_numpy(z["split"]).to(dev).long()
    tr = split == 0
    mL = sal[tr].sum(1).mean() / NE
    nr = cnt[tr].sum(0)
    prior = torch.log(nr / nr.sum() * NE + 1e-3)
    return dict(cnt=cnt, sal=sal / mL, chain=torch.from_numpy(z["chain"]).to(dev).long(),
                pos=torch.from_numpy(z["pos"].astype(np.int64)).to(dev), win=torch.from_numpy(z["win"]).to(dev).long(),
                split=split, prior=prior, mL=float(mL))


def features(d):
    cnt, sal, pos = d["cnt"] / 16.0, d["sal"], d["pos"]
    nb = cnt.shape[0]; dev = cnt.device
    em = [torch.zeros_like(cnt) for _ in range(2 * len(HL))]
    since = torch.zeros_like(cnt)
    a = [0.5 ** (1.0 / h) for h in HL]
    for p in range(int(pos.max()) + 1):
        ix = torch.nonzero(pos == p)[:, 0]
        for i in range(len(HL)):
            pc = em[i][ix - 1] if p else 0.0
            ps = em[len(HL) + i][ix - 1] if p else 0.0
            em[i][ix] = a[i] * pc + (1 - a[i]) * cnt[ix]
            em[len(HL) + i][ix] = a[i] * ps + (1 - a[i]) * sal[ix]
        prev = since[ix - 1] if p else torch.full_like(cnt[ix], 64.0)
        since[ix] = torch.where(cnt[ix] > 0, torch.zeros_like(prev), (prev + 1).clamp(max=128))
    X = torch.stack([torch.log1p(e * 8) for e in em] + [cnt, torch.log1p(sal), torch.log1p(since),
                     torch.log1p(pos.float())[:, None].expand(nb, NE), d["prior"][None].expand(nb, NE)], -1)
    same = torch.zeros(nb, dtype=torch.bool, device=dev); same[:-1] = d["chain"][1:] == d["chain"][:-1]
    y = torch.full_like(sal, float("nan"))
    y[:-1][same[:-1]] = sal[1:][same[:-1]]
    acc = torch.zeros_like(sal); n = torch.zeros(nb, 1, device=dev)
    for k in range(1, 5):
        ok = torch.zeros(nb, dtype=torch.bool, device=dev)
        ok[:-k] = d["chain"][k:] == d["chain"][:-k]
        acc[:-k] += torch.where(ok[:-k, None], sal[k:], torch.zeros_like(sal[k:])); n[:-k] += ok[:-k, None].float()
    return X.half(), y, acc / n.clamp(min=1)


class Net(nn.Module):
    def __init__(self, d=96, nl=2, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(K, d), nn.GELU(), nn.Linear(d, d))
        self.lemb = nn.Embedding(64, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, nl)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, X, L):
        h = self.inp(X.float()) + self.lemb(L)[:, None]
        return self.out(self.tf(h))[..., 0]


SWAP_CAP = 0      # > 0: at most this many swaps per layer per refresh (serving: 3 slots per layer kept for swaps in flight)


def replay_sets(S, chain, pos, prior, H, hm):
    """resident set serving each block [nb, 256] (sync: set picked at end of block b serves b+1). With SWAP_CAP, a
    refresh swaps in at most SWAP_CAP experts: the best non-residents replace the worst residents (scores with the
    hysteresis bonus) pairwise while they score higher."""
    nb = S.shape[0]; dev = S.device
    static = torch.zeros(NE, dtype=torch.bool, device=dev); static[torch.topk(prior, H).indices] = True
    R = torch.zeros(nb, NE, dtype=torch.bool, device=dev); R[pos == 0] = static
    swaps = 0; nref = 0
    for p in range(int(pos.max())):
        ix = torch.nonzero(pos == p)[:, 0]
        nxt = ix + 1
        ok = nxt < nb
        ix, nxt = ix[ok], nxt[ok]
        ok = chain[nxt] == chain[ix]
        ix, nxt = ix[ok], nxt[ok]
        if not len(ix):
            continue
        sc = S[ix] * torch.where(R[ix], 1.0 + hm, 1.0)
        if SWAP_CAP:
            Ri = R[ix]
            ci, cidx = torch.topk(torch.where(Ri, torch.full_like(sc, -1e30), sc), SWAP_CAP, dim=1)   # best outside
            wo, widx = torch.topk(torch.where(Ri, -sc, torch.full_like(sc, -1e30)), SWAP_CAP, dim=1)  # worst inside
            ok_ = ci > -wo
            newR = Ri.clone()
            rr = torch.arange(len(ix), device=dev)[:, None].expand_as(cidx)
            newR[rr[ok_], cidx[ok_]] = True; newR[rr[ok_], widx[ok_]] = False
        else:
            newR = torch.zeros_like(R[ix]); newR.scatter_(1, torch.topk(sc, H, dim=1).indices, True)
        swaps += int((newR & ~R[ix]).sum()); nref += len(ix)
        R[nxt] = newR
    return R, swaps / max(nref, 1)


def cov(R, d, idx):
    c, s = d["cnt"][idx], d["sal"][idx]
    return float((c * R).sum() / c.sum()), float((s * R).sum() / s.sum())


def oracle_window(d, idx, H):
    """top-H by count inside each 2048-token window (window known in advance)."""
    win = d["win"][idx]; c = d["cnt"][idx]
    u, inv = torch.unique(win, return_inverse=True)
    tot = torch.zeros(len(u), NE, device=c.device).index_add_(0, inv, c)
    top = torch.zeros_like(tot, dtype=torch.bool); top.scatter_(1, torch.topk(tot, H, dim=1).indices, True)
    return top[inv]


def score_layer(net, X, L, dev, bs=2048):
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, X.shape[0], bs):
            x = X[i:i + bs].to(dev)
            out.append(net(x, torch.full((x.shape[0],), L, device=dev, dtype=torch.long)).float().exp())
    return torch.cat(out)


def evaluate(net, layers, dev, H, hm, splits, table=None, target="sal"):
    res = {}
    for L in layers:
        d = load_layer(L, dev, table, target)
        X, _, _ = features(d)
        nE = X.shape[-1]
        heur = {"ema4_sal": torch.expm1(X[..., len(HL) + 1].float()) / 8 + 1e-4 * torch.exp(d["prior"])[None],
                "ema4_cnt": torch.expm1(X[..., 1].float()) / 8 + 1e-4 * torch.exp(d["prior"])[None],
                "ema16_cnt": torch.expm1(X[..., 2].float()) / 8 + 1e-4 * torch.exp(d["prior"])[None]}
        S = dict(heur)
        if net is not None:
            S["net"] = score_layer(net, X, L, dev)
        for sp in splits:
            idx = torch.nonzero(d["split"] == sp)[:, 0]
            sub = {k: d[k][idx] for k in ("chain", "pos")}
            r = {}
            static = torch.zeros(len(idx), NE, dtype=torch.bool, device=dev)
            static[:, torch.topk(d["prior"], H).indices] = True
            r["static"] = dict(zip(("cnt", "sal"), cov(static, d, idx)), swaps=0.0)
            r["oracle_win"] = dict(zip(("cnt", "sal"), cov(oracle_window(d, idx, H), d, idx)), swaps=None)
            for name, sc in S.items():
                R, sw = replay_sets(sc[idx], sub["chain"], sub["pos"], d["prior"], H, hm)
                r[name] = dict(zip(("cnt", "sal"), cov(R, d, idx)), swaps=sw)
            res.setdefault(sp, {})[L] = r
        del X, d, S; torch.cuda.empty_cache() if dev == "cuda" else None
    return res


def summary(res):
    out = {}
    for sp, rl in res.items():
        names = list(next(iter(rl.values())).keys())
        out[sp] = {n: dict(cnt=float(np.mean([r[n]["cnt"] for r in rl.values()])), sal=float(np.mean([r[n]["sal"] for r in rl.values()])),
                           swaps=(float(np.mean([r[n]["swaps"] for r in rl.values()])) if rl[next(iter(rl))][n]["swaps"] is not None else None))
                   for n in names}
    return out


def fit(a, table):
    dev = "cuda"
    torch.manual_seed(0)
    data = []; t0 = time.time()
    lo, hi = map(int, a.layers.split("-")); LL = list(range(lo, hi + 1))
    for L in LL:
        d = load_layer(L, dev, table, a.target)
        X, y, y4 = features(d)
        keep = (d["split"] == 0) & ~torch.isnan(y[:, 0])
        idx = torch.nonzero(keep)[:, 0][::a.sub]
        vk = (d["split"] == 1) & ~torch.isnan(y[:, 0])
        vidx = torch.nonzero(vk)[:, 0][::4 * a.sub]
        data.append((X[idx].contiguous(), (y[idx] + 0.5 * y4[idx]).half().contiguous(),
                     X[vidx].contiguous(), (y[vidx] + 0.5 * y4[vidx]).half().contiguous()))
        del X, y, y4, d; torch.cuda.empty_cache()
        if L % 8 == 0:
            print(f"L{L} train {len(idx)} val {len(vidx)} ({time.time() - t0:.0f}s)", flush=True)
    net = Net(a.d, a.nl).to(dev)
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
    ntr = [x[0].shape[0] for x in data]
    best = 1e9
    for step in range(a.steps):
        Ls = torch.randint(0, len(LL), (a.bs,))
        X = torch.empty(a.bs, NE, K, dtype=torch.float16, device=dev); T = torch.empty(a.bs, NE, dtype=torch.float16, device=dev)
        for j in Ls.unique().tolist():
            m = torch.nonzero(Ls == j)[:, 0]
            r = torch.randint(0, ntr[j], (len(m),), device=dev)
            X[m.to(dev)] = data[j][0][r]; T[m.to(dev)] = data[j][1][r]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = net(X, torch.as_tensor(LL)[Ls].to(dev)).float()
        loss = loss_fn(s, T)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0 or step == a.steps - 1:
            v = val()
            print(f"step {step} train {float(loss):.5f} val {v:.5f} ({time.time() - t0:.0f}s)", flush=True)
            if v < best:
                best = v
                torch.save(dict(state=net.state_dict(), args=vars(a), K=K, HL=HL, step=step, val=v), a.out)


def main():
    global BLK, SWAP_CAP
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["base", "fit", "eval"])
    ap.add_argument("--out", default="/data/Jarrel/ergo-nq/pred/net.pt")
    ap.add_argument("--net", default="")
    ap.add_argument("--table", default="", help="delta table json {L: [256 per-expert weights]}")
    ap.add_argument("--target", default="sal", choices=["sal", "cnt"])
    ap.add_argument("--d", type=int, default=96); ap.add_argument("--nl", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--sub", type=int, default=4)
    ap.add_argument("--H", type=int, default=58); ap.add_argument("--hm", type=float, default=0.5)
    ap.add_argument("--layers", default="1-63"); ap.add_argument("--splits", default="1,2")
    ap.add_argument("--dev", default="cuda"); ap.add_argument("--json", default="")
    ap.add_argument("--blk", default=BLK, help="block dir (pred_blocks.py / pred_blocks_tr.py format)")
    ap.add_argument("--slots", default="", help="eval at these slot counts/layer: H = slots - reserve, swap cap = reserve")
    ap.add_argument("--reserve", type=int, default=3)
    a = ap.parse_args()
    BLK = a.blk
    table = json.load(open(a.table)) if a.table else None
    if a.cmd == "fit":
        return fit(a, table)
    net = None
    if a.cmd == "eval":
        ck = torch.load(a.net, map_location=a.dev)
        net = Net(ck["args"]["d"], ck["args"]["nl"]).to(a.dev).eval(); net.load_state_dict(ck["state"])
    lo, hi = map(int, a.layers.split("-"))
    if a.slots:                      # serving setup: per slot count, H = slots - reserve floating, <= reserve swaps/refresh
        allr = {}
        for ns in map(int, a.slots.split(",")):
            SWAP_CAP = a.reserve
            res = evaluate(net, range(lo, hi + 1), a.dev, ns - a.reserve, a.hm, [int(s) for s in a.splits.split(",")], table, a.target)
            sm = summary(res); allr[ns] = sm
            for sp, v in sm.items():
                print(f"slots {ns} (H {ns - a.reserve} + {a.reserve} swap) split {sp}: " + "  ".join(
                    f"{n} {100 * x['cnt']:.1f}%" + (f" sw {x['swaps']:.2f}" if x['swaps'] is not None else "") for n, x in v.items()), flush=True)
        if a.json:
            json.dump(dict(setup=dict(reserve=a.reserve, hm=a.hm, refresh_tokens=16, metric="cnt = hot % of activated expert "
                                      "slots (routes) served from the resident set", blk=a.blk, net=a.net), by_slots=allr),
                      open(a.json, "w"), indent=1)
        return
    res = evaluate(net, range(lo, hi + 1), a.dev, a.H, a.hm, [int(s) for s in a.splits.split(",")], table, a.target)
    sm = summary(res)
    for sp, v in sm.items():
        print(f"split {sp} H{a.H} hm{a.hm} ({hi - lo + 1} layers): " + "  ".join(
            f"{n} cnt {x['cnt']:.4f} sal {x['sal']:.4f}" + (f" sw {x['swaps']:.2f}" if x['swaps'] is not None else "") for n, x in v.items()), flush=True)
    if a.json:
        json.dump(dict(summary=sm, per_layer={str(k): {str(L): v for L, v in rl.items()} for k, rl in res.items()}),
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
