"""jt2: per-token jT (GLM-5.3-Flash jt_runtime design) ported to Ergo (63 MoE layers x 256 experts, top-8), CPU training.

Input at row t: token id of row t (sampled-ahead: known before row t runs), routing of row t-1 (8 expert ids per layer,
weighted by p^2 share over the 8; EmbeddingBag over 63*256), and a prompt/decode flag. Causal transformer, sliding window
`win`, RoPE. Heads: h16 = salience share of rows t..t+15 per layer (softmax over 256), h64 = rows t..t+63.
Salience target = p^2 / rho^2 * c_e (delta_full), the same TRUE salience as jT (jt_ergo.py).
Train on split 0 segments (prompt + decoded rows), early stop on split 1; eval scores on split 2 decoded rows.
  python tokjt.py fit --out ck.pt [--d 256 --nl 4 --steps 3000 --frac 1.0]
  python tokjt.py score --ck ck.pt --G 16 --out /data/Jarrel/ergo-nq/pred/jt2/tok_X_G16   (sweep src=fileG:tok_X_G16)
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim

NL, NE, V = 63, 256, 262144


def rope(x, pos, base=10000.0):
    d = x.shape[-1]; f = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
    a = pos[..., None].float() * f; c, s = a.cos()[:, None], a.sin()[:, None]
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2).type_as(x)


class Block(nn.Module):
    def __init__(s, d, nh, drop):
        super().__init__(); s.nh = nh; s.drop = drop
        s.l1, s.l2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.f1, s.f2 = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(s, x, pos, mask):
        B, T, D = x.shape
        q, k, v = s.qkv(s.l1(x)).view(B, T, 3, s.nh, D // s.nh).permute(2, 0, 3, 1, 4)
        q, k = rope(q, pos), rope(k, pos)
        x = x + F.dropout(s.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, T, D)), s.drop, s.training)
        return x + F.dropout(s.f2(F.gelu(s.f1(s.l2(x)))), s.drop, s.training)


class TokJT(nn.Module):
    def __init__(s, d=256, nl=4, nh=4, dt=64, win=256, drop=0.1, use_tok=1):
        super().__init__(); s.win = win; s.use_tok = use_tok
        s.cfg = dict(d=d, nl=nl, nh=nh, dt=dt, win=win, drop=drop, use_tok=use_tok)
        s.tok = nn.Embedding(V, dt); s.tp = nn.Linear(dt, d)
        s.re = nn.EmbeddingBag(NL * NE, d, mode="sum"); s.rn = nn.LayerNorm(d)
        s.gen = nn.Embedding(2, d)
        s.blocks = nn.ModuleList([Block(d, nh, drop) for _ in range(nl)])
        s.ln = nn.LayerNorm(d); s.h16 = nn.Linear(d, NL * NE); s.h64 = nn.Linear(d, NL * NE)
        nn.init.normal_(s.re.weight, std=0.02); nn.init.normal_(s.tok.weight, std=0.02)

    def body(s, tok, pids, pq, gen, doc):
        B, T = tok.shape
        r = s.re(pids.reshape(B * T, -1), per_sample_weights=pq.reshape(B * T, -1)).view(B, T, -1)
        x = s.rn(r) + s.gen(gen)
        if s.use_tok:
            x = x + s.tp(s.tok(tok))
        i = torch.arange(T)
        m = (doc[:, :, None] == doc[:, None, :]) & (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] < s.win)
        pos = i[None].expand(B, T)
        for b in s.blocks:
            x = b(x, pos, m[:, None])
        return s.ln(x)


class Data:
    def __init__(s, extra=""):
        """decode traces (sim.TOK) + optional extra tokdata_cal.py dirs (comma list; their split 0 rows are training rows)"""
        z = sim.meta(); s.z = z
        cf = np.asarray([sim._Z["cf"][str(L)] for L in range(1, 64)], np.float32)
        ids = np.load(f"{sim.TOK}/ids.npy")
        p2 = np.load(f"{sim.TOK}/p2.npy").astype(np.float32)
        q = (p2 / np.maximum(p2.sum(-1, keepdims=True), 1e-30)).astype(np.float16); del p2
        w = (np.load(f"{sim.TOK}/ws.npy").astype(np.float32) * cf[np.arange(63)[None, :, None], ids.astype(np.int64)]).astype(np.float16)
        I, Q, Wt = [ids], [q], [w]
        tok, seg, gen, split = [z["tok"]], [z["seg"]], [z["gen"]], [z["split"]]
        for dd in [x for x in extra.split(",") if x]:
            e = np.load(f"{dd}/tok.npz")
            I.append(np.load(f"{dd}/ids.npy", mmap_mode="r")); Q.append(np.load(f"{dd}/q.npy", mmap_mode="r")); Wt.append(np.load(f"{dd}/w.npy", mmap_mode="r"))
            tok.append(e["tok"]); seg.append(e["seg"]); gen.append(e["gen"]); sp = e["split"].copy(); sp[sp == 1] = 3; split.append(sp)
        s.ids = torch.from_numpy(np.concatenate(I)); s.q = torch.from_numpy(np.concatenate(Q)); s.w = torch.from_numpy(np.concatenate(Wt))
        del I, Q, Wt
        s.tok = torch.from_numpy(np.concatenate(tok).astype(np.int64)); segc = np.concatenate(seg)
        s.seg = torch.from_numpy(segc.astype(np.int64)); s.gen = torch.from_numpy(np.concatenate(gen).astype(np.int64))
        s.split = np.concatenate(split); s.ndec = len(z["tok"])
        s.N = len(s.tok)
        n = s.N; st = np.ones(n, bool); st[1:] = segc[1:] != segc[:-1]
        sid = np.cumsum(st) - 1; starts = np.nonzero(st)[0]; ends = np.append(starts[1:], n)
        s.segend = torch.from_numpy(ends[sid]); s.segstart = torch.from_numpy(starts[sid])
        s.off = (torch.arange(NL) * NE)[:, None]

    def window(s, a, T, H=64):
        """rows [a, a+T): model inputs + targets y16, y64 [T, NL, NE] (rows within the same segment only)"""
        r = torch.arange(a, a + T)
        prev = (r - 1).clamp(min=0)
        first = r == s.segstart[r]
        pids = (s.ids[prev].long() + s.off).reshape(T, -1)
        pq = s.q[prev].float().reshape(T, -1) * (~first).float()[:, None]
        e = min(s.N, a + T + H)
        X = torch.zeros(e - a + 1, NL * NE)
        fl = (s.ids[a:e].long() + s.off).reshape(e - a, -1)
        X[1:].scatter_add_(1, fl, s.w[a:e].float().reshape(e - a, -1))
        cs = X.cumsum(0)                                                      # cs[j] = sum rows a..a+j-1
        ys = []
        for h in (16, H):
            end = torch.minimum(r + h, s.segend[r]).clamp(max=e) - a
            ys.append((cs[end] - cs[r - a]).view(T, NL, NE))
        return dict(tok=s.tok[r], pids=pids, pq=pq, gen=s.gen[r], doc=s.seg[r]), ys[0], ys[1]


def batch(D, starts, T):
    xs, y16, y64 = [], [], []
    for a in starts:
        x, a16, a64 = D.window(int(a), T); xs.append(x); y16.append(a16); y64.append(a64)
    x = {k: torch.stack([u[k] for u in xs]) for k in xs[0]}
    return x, torch.stack(y16), torch.stack(y64)


def loss_fn(net, h, y16, y64, sel):
    """soft CE of per-layer shares on selected positions sel [B,T] bool"""
    hs = h[sel]; tot = 0
    for head, y in ((net.h16, y16), (net.h64, y64)):
        yt = y[sel]; den = yt.sum(-1, keepdim=True); ok = (den[..., 0] > 0).float()
        p = yt / den.clamp_min(1e-30)
        lp = head(hs).view(-1, NL, NE).float().log_softmax(-1)
        tot = tot + (-(p * lp).sum(-1) * ok).sum() / ok.sum().clamp_min(1)
    return tot


def fit(a):
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    D = Data(a.extra)
    tr_rows = np.nonzero(D.split == 0)[0]; va_rows = np.nonzero(D.split == 1)[0]
    if a.frac < 1:                                                          # learning curve: keep a fraction of train SEGMENTS
        sg_ = D.seg.numpy(); segs = np.unique(sg_[tr_rows]); rng = np.random.default_rng(0); keep = rng.permutation(segs)[:max(1, int(len(segs) * a.frac))]
        tr_rows = tr_rows[np.isin(sg_[tr_rows], keep)]
    if a.decode_only:
        tr_rows = tr_rows[D.gen.numpy()[tr_rows] == 1]
    if a.wdec > 0 and a.extra:                                             # sample decode-trace rows with probability wdec
        dec_rows = tr_rows[tr_rows < D.ndec]; ext_rows = tr_rows[tr_rows >= D.ndec]
    tr_rows = tr_rows[tr_rows + a.T <= D.N]; va_rows = va_rows[va_rows + a.T <= D.N]
    print("train rows", len(tr_rows), "val rows", len(va_rows), flush=True)
    net = TokJT(d=a.d, nl=a.nl, nh=a.nh, dt=a.dt, win=a.win, drop=a.drop, use_tok=a.use_tok)
    print("params", sum(p.numel() for p in net.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(i, a.steps) / a.steps)))
    rng = np.random.default_rng(a.seed); vr = np.random.default_rng(1)
    vst = vr.choice(va_rows, 24, replace=False)
    vb = [batch(D, vst[i:i + 4], a.T) for i in range(0, 24, 4)]
    best, t0 = 1e9, time.time()
    for it in range(a.steps + 1):
        if it % a.eval_every == 0:
            net.eval(); L = 0
            with torch.no_grad():
                for x, y16, y64 in vb:
                    sel = (x["gen"] == 1); sel[:, :64] = False
                    L += loss_fn(net, net.body(**x), y16, y64, sel).item()
            v = L / len(vb); net.train()
            print(f"it {it} val {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if v < best:
                best = v; torch.save(dict(state=net.state_dict(), cfg=net.cfg, args=vars(a), it=it, val=v), a.out)
        if it == a.steps:
            break
        if a.wdec > 0 and a.extra:
            nd = rng.binomial(a.bs, a.wdec); st = np.concatenate([rng.choice(dec_rows, nd), rng.choice(ext_rows, a.bs - nd)])
        else:
            st = rng.choice(tr_rows, a.bs)
        x, y16, y64 = batch(D, st, a.T)
        sel = torch.rand(x["gen"].shape) < a.pfrac
        loss = loss_fn(net, net.body(**x), y16, y64, sel)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    print("done best", best, flush=True)


@torch.no_grad()
def score(a):
    torch.set_num_threads(a.threads)
    ck = torch.load(a.ck, map_location="cpu", weights_only=False)
    net = TokJT(**ck["cfg"]).eval(); net.load_state_dict(ck["state"])
    D = Data(); z = D.z
    rows_all = np.nonzero((z["split"] == a.split) & (z["gen"] == 1))[0]
    out16, out64 = {}, {}
    t0 = time.time()
    for c in np.unique(z["chain"][rows_all]):
        dr = rows_all[z["chain"][rows_all] == c]; n = min(len(dr), a.ntok)
        s0 = int(D.segstart[dr[0]]); e = int(dr[n - 1]) + 1
        lo = max(s0, int(dr[0]) - a.ctx)                                     # prompt context fed before decode
        h = []
        CH = 512
        # sliding-window attention: process in chunks with win-row overlap
        for c0 in range(lo, e, CH):
            a0 = max(lo, c0 - net.win); c1 = min(e, c0 + CH)
            x, _, _ = D.window(a0, c1 - a0, H=1)
            hh = net.body(**{k: v[None] for k, v in x.items()})[0]
            h.append(hh[c0 - a0:])
        h = torch.cat(h)                                                      # rows lo..e-1
        k = z["k"][dr[:n]]
        for G in a.G:
            pts = [j for j in range(n) if k[j] % G == 0 and k[j] > 0]        # refresh before decoded row k (sampled-ahead row)
            if a.lag:
                rr = torch.tensor([int(dr[j]) - 1 - lo for j in pts])
            else:
                rr = torch.tensor([int(dr[j]) - lo for j in pts])
            if not len(pts):
                continue
            hs = h[rr]
            s16 = net.h16(hs).view(-1, NL, NE).float().softmax(-1); s64 = net.h64(hs).view(-1, NL, NE).float().softmax(-1)
            for i, j in enumerate(pts):
                out16[(G, int(c), int(k[j]) // G - 1)] = s16[i].numpy(); out64[(G, int(c), int(k[j]) // G - 1)] = s64[i].numpy()
    print(f"scored {time.time() - t0:.0f}s", flush=True)
    for G in a.G:
        for tag, o in (("h16", out16), ("h64", out64), ("hmix", None)):
            od = f"{a.out}_{tag}_G{G}"; os.makedirs(od, exist_ok=True)
            for L in range(1, 64):
                if L == 1:
                    d = sim.blocks(1, G, a.split); keys = list(zip(d["chain"].tolist(), d["pos"].tolist()))
                Sx = np.zeros((len(keys), NE), np.float32)
                for i, kk in enumerate(keys):
                    if o is None:
                        u, v = out16.get((G,) + kk), out64.get((G,) + kk)
                        if u is not None:
                            Sx[i] = 0.5 * u[L - 1] + 0.5 * v[L - 1]
                    else:
                        u = o.get((G,) + kk)
                        if u is not None:
                            Sx[i] = u[L - 1]
                np.save(f"{od}/L{L}.npy", Sx)
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "score"]); ap.add_argument("--out", default=""); ap.add_argument("--ck", default="")
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--nl", type=int, default=4); ap.add_argument("--nh", type=int, default=4)
    ap.add_argument("--dt", type=int, default=64); ap.add_argument("--win", type=int, default=256); ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--use_tok", type=int, default=1); ap.add_argument("--decode_only", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--pfrac", type=float, default=0.25); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=20); ap.add_argument("--extra", default=""); ap.add_argument("--wdec", type=float, default=0.0)
    ap.add_argument("--G", type=lambda s: [int(x) for x in s.split(",")], default=[16]); ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--ntok", type=int, default=768); ap.add_argument("--ctx", type=int, default=1024); ap.add_argument("--lag", type=int, default=0)
    a = ap.parse_args()
    {"fit": fit, "score": score}[a.cmd](a)
