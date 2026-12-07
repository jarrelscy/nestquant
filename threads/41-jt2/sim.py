"""jt2 policy simulator on per-token traces (tokdata.py), any refresh interval G.

Blocks = G-token groups of decoded rows from decoded index 0 (chain = holdout split-2 segment). Scorer at the end of block b
sets the resident set serving block b+1; block 0 is served by the static set (top-H train routing share), as build_plans.
Coverage on the first NTOK (768) decoded tokens of each holdout chain: cnt (hits), sal (layer-mean ws*c_full share),
psal (pooled over layers, ws*c_abs) - the predkl metrics; swaps = promotions per layer per token (whole-chain and first-768).
Policy knobs: H = slots - reserve floating, cap per refresh (0 = top-H every refresh, i.e. admission by hysteresis only),
hm hysteresis, nfix pinned experts (top by train salience, never evicted), tau = additive swap margin (in units of the layer's
mean score), grace = promotion protection refreshes.
"""
import json, os
import numpy as np
import torch

TOK = os.environ.get("JT2_TOK", "/data/Jarrel/ergo-nq/pred/jt2/tok")
TAB_FULL = "/data/Jarrel/ergo-nq/pred/delta_full.json"
TAB_ABS = "/data/Jarrel/ergo-nq/pred/delta_abs.json"
NE = 256
_Z = {}


def meta():
    if "z" not in _Z:
        z = np.load(f"{TOK}/tok.npz"); _Z["z"] = {k: z[k] for k in z.files}
        _Z["cf"] = json.load(open(TAB_FULL)); _Z["ca"] = json.load(open(TAB_ABS))
    return _Z["z"]


def layer_tok(L, rows):
    """per-token ids [n,8] i64, ws [n,8] f32 (p^2/rho^2), p2 [n,8] f32 for layer L on rows"""
    ids = np.load(f"{TOK}/ids.npy", mmap_mode="r"); ws = np.load(f"{TOK}/ws.npy", mmap_mode="r"); p2 = np.load(f"{TOK}/p2.npy", mmap_mode="r")
    li = L - 1
    return (np.asarray(ids[rows, li]).astype(np.int64), np.asarray(ws[rows, li]).astype(np.float32),
            np.asarray(p2[rows, li]).astype(np.float32))


def prior_sal(L):
    """train (split 0, decoded) log routing share (build_plans prior) and train salience share (fixed-pool ranking)"""
    z = meta(); rows = np.nonzero((z["split"] == 0) & (z["gen"] == 1))[0]
    ids, ws, _ = layer_tok(L, rows)
    nr = np.bincount(ids.reshape(-1), minlength=NE).astype(np.float64)
    cf = np.asarray(_Z["cf"][str(L)])
    sl = np.bincount(ids.reshape(-1), weights=(ws * 1.0).reshape(-1), minlength=NE) * cf
    return torch.tensor(np.log(nr / nr.sum() * NE + 1e-3), dtype=torch.float32), torch.tensor(sl / sl.sum(), dtype=torch.float32)


def blocks(L, G, split=2):
    """G-token blocks of the decoded rows of `split` chains: dict cnt, salf, sala, p2f (servable sum p^2 * c_full), chain, pos,
    rows (first token row of each block), tokrows (all rows)"""
    z = meta(); rows = np.nonzero((z["split"] == split) & (z["gen"] == 1))[0]
    ids, ws, p2 = layer_tok(L, rows)
    ch = z["chain"][rows].astype(np.int64); k = z["k"][rows].astype(np.int64)
    key = ch * 1000000 + k // G
    u, first, inv = np.unique(key, return_index=True, return_inverse=True)
    nb = len(u); fl = np.repeat(inv, 8) * NE + ids.reshape(-1)
    cf = np.asarray(_Z["cf"][str(L)], np.float32); ca = np.asarray(_Z["ca"][str(L)], np.float32)
    cnt = np.bincount(fl, minlength=nb * NE).reshape(nb, NE).astype(np.float32)
    sp = np.bincount(fl, weights=ws.reshape(-1), minlength=nb * NE).reshape(nb, NE)
    q = np.bincount(fl, weights=p2.reshape(-1), minlength=nb * NE).reshape(nb, NE)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
    return dict(cnt=t(cnt), salf=t(sp * cf), sala=t(sp * ca), p2f=t(q * cf), chain=torch.from_numpy(u // 1000000),
                pos=torch.from_numpy(u % 1000000), rows=rows[first], G=G, sp=t(sp))


def replay(S, chain, pos, static, H, hm, cap, fixed=None, tau=0.0, grace=0, cnt=None):
    """build_plans.replay generalised. S [nb, NE] scores at the end of each block; static [NE] bool initial set (H experts incl.
    fixed); fixed [NE] bool pinned (never evicted, not counted in cap). Returns R [nb, NE] (set serving each block),
    per-block promotions [nb]."""
    nb = S.shape[0]
    R = torch.zeros(nb, NE, dtype=torch.bool); R[pos == 0] = static
    ups = torch.zeros(nb)
    prom = torch.zeros(nb, NE, dtype=torch.bool); used = torch.zeros_like(prom); age = torch.zeros(nb, NE, dtype=torch.int16)
    fx = fixed if fixed is not None else torch.zeros(NE, dtype=torch.bool)
    for p in range(int(pos.max())):
        ix = torch.nonzero(pos == p)[:, 0]; nxt = ix + 1
        ok = nxt < nb; ix, nxt = ix[ok], nxt[ok]
        ok = chain[nxt] == chain[ix]; ix, nxt = ix[ok], nxt[ok]
        if not len(ix):
            continue
        Ri = R[ix]
        sc = S[ix] * torch.where(Ri, 1.0 + hm, 1.0)
        mu = S[ix].mean(1, keepdim=True)
        ui = used[ix] | ((cnt[ix] > 0) & Ri) if cnt is not None else used[ix]
        ai = age[ix] + 1
        prot = (Ri & prom[ix] & ~ui & (ai <= grace)) if grace else torch.zeros_like(Ri)
        cand = Ri & ~fx[None] & ~prot
        if cap:
            ci, cidx = torch.topk(torch.where(Ri, torch.full_like(sc, -1e30), sc), cap, dim=1)
            wo, widx = torch.topk(torch.where(cand, -sc, torch.full_like(sc, -1e30)), cap, dim=1)
            ok_ = (ci > -wo + tau * mu) & (wo > -1e29)
            newR = Ri.clone(); rr = torch.arange(len(ix))[:, None].expand_as(cidx)
            newR[rr[ok_], cidx[ok_]] = True; newR[rr[ok_], widx[ok_]] = False
        else:                                    # admission by hysteresis: top-H (fixed always in)
            s2 = torch.where(fx[None] | prot, torch.full_like(sc, 1e30), sc)
            newR = torch.zeros_like(Ri); newR.scatter_(1, torch.topk(s2, H, dim=1).indices, True)
        up = newR & ~Ri
        ups[ix] = up.sum(1).float()
        R[nxt] = newR
        prom[nxt] = (prom[ix] & newR & ~up) | up; used[nxt] = ui & newR & ~up; age[nxt] = torch.where(up, torch.zeros_like(ai), ai)
    return R, ups


def metrics(d, R, ups, ntok=768):
    G = d["G"]; keep = d["pos"] < ntok // G
    out = {}
    for tag, m in (("first", keep), ("all", torch.ones_like(keep))):
        c, f, a, r = d["cnt"][m], d["salf"][m], d["sala"][m], R[m]
        out[tag] = dict(hc=float((c * r).sum()), tc=float(c.sum()), hf=float((f * r).sum()), tf=float(f.sum()),
                        ha=float((a * r).sum()), ta=float(a.sum()))
    # swaps per token: promotions at refreshes whose served block is inside the window / tokens in window
    ntk_all = float(d["cnt"].sum() / 8); ntk_first = float(d["cnt"][keep].sum() / 8)
    nxt_keep = torch.zeros_like(keep); nxt_keep[:-1] = keep[1:] & (d["chain"][1:] == d["chain"][:-1])
    out["sw_all"] = float(ups.sum()); out["ntok_all"] = ntk_all
    out["sw_first"] = float(ups[nxt_keep].sum()); out["ntok_first"] = ntk_first
    out["nref_all"] = int((ups >= 0).sum())
    return out


def summarize(per):
    """per = list of per-layer metrics -> cnt, lsal (layer-mean), psal, swaps/layer/token (first, all)"""
    s = {}
    for tag in ("first", "all"):
        s[tag] = dict(cnt=100 * sum(p[tag]["hc"] for p in per) / sum(p[tag]["tc"] for p in per),
                      lsal=100 * float(np.mean([p[tag]["hf"] / p[tag]["tf"] for p in per])),
                      psal=100 * sum(p[tag]["ha"] for p in per) / sum(p[tag]["ta"] for p in per))
    s["swt_first"] = float(np.mean([p["sw_first"] / p["ntok_first"] for p in per]))
    s["swt_all"] = float(np.mean([p["sw_all"] / p["ntok_all"] for p in per]))
    return s
