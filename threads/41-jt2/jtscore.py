"""jt2: score a jT checkpoint (36-tfpred TFPred, jt_ergo.py port) on CPU at refresh points every G tokens of the holdout chains,
history blocks ALIGNED TO THE REFRESH POINT (fine = 16-token blocks ending at the refresh, coarse = 8-block chunks before).
Only refreshes inside the first --ntok decoded tokens are scored (others 0): valid for the sweep's first-768 metrics.
Out: <out>/L{L}.npy [nb_G, 256] in sim.blocks(L, G) order (score at the END of each G-block), rows_G.json.
  python jtscore.py --ck /data/Jarrel/ergo-nq/pred/jt/jt_sal.pt --G 8 --out /data/Jarrel/ergo-nq/pred/jt2/jt_G8
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, "/data/Jarrel/ergo-nq/nq-jt2/threads/36-tfpred")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
import sim

M.NL = 63
STREAMS = "/data/Jarrel/ergo-nq/pred/jt/streams.npz"


def chain_hist(rows, ce, sc):
    """per-token servable salience [n, 63, 256] = p2 * c_e / sc_in for the given token rows"""
    ids = np.load(f"{sim.TOK}/ids.npy", mmap_mode="r"); p2 = np.load(f"{sim.TOK}/p2.npy", mmap_mode="r")
    I = np.asarray(ids[rows]).astype(np.int64); Q = np.asarray(p2[rows]).astype(np.float32)
    n = len(rows); x = np.zeros((n, 63 * 256), np.float32)
    flat = I + (np.arange(63) * 256)[None, :, None]
    w = Q * (ce / sc[:, None])[np.arange(63)[:, None], I]          # per route weight
    np.add.at(x, (np.repeat(np.arange(n), 63 * 8), flat.reshape(-1)), w.reshape(-1))
    return x.reshape(n, 63, 256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ck", required=True); ap.add_argument("--G", type=int, default=16); ap.add_argument("--out", required=True)
    ap.add_argument("--ntok", type=int, default=768); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--blk", type=int, default=16, help="history block length in tokens (the model's block)")
    ap.add_argument("--split", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(a.ck, map_location="cpu", weights_only=False)
    net = M.TFPred(**{k: v for k, v in ck["cfg"].items() if k in ("d", "nh", "nblk", "W", "content", "P")}).eval()
    net.load_state_dict(ck["state"])
    tab = json.load(open(ck["table"])); ce = np.asarray([tab[str(L)] for L in range(1, 64)], np.float32)
    sc = np.asarray(ck["sc_in"], np.float32)
    wl = np.diff(ck["win"]).astype(np.float32)
    Zs = np.load(STREAMS); pf_all, npr = Zs["pf"], Zs["npr"]
    z = sim.meta()
    rows_all = np.nonzero((z["split"] == a.split) & (z["gen"] == 1))[0]
    chains = np.unique(z["chain"][rows_all])
    G, B = a.G, a.blk; F, C, CK = 32, 32, 8
    out = {}   # (chain, gpos) -> [63,256]
    t0 = time.time(); nev = 0
    for c in chains:
        rows = rows_all[z["chain"][rows_all] == c]
        n = min(len(rows), a.ntok)
        x = chain_hist(rows[:n], ce, sc)
        cs = np.concatenate([np.zeros((1, 63, 256), np.float32), np.cumsum(x, 0)])   # cs[t] = sum of tokens < t
        ends = list(range(G, n + 1, G))
        if n < a.ntok and len(rows) > n:
            pass
        pts = [e for e in ends if e < a.ntok]                    # refresh at token e serves [e, e+G)
        for i0 in range(0, len(pts), a.bs):
            es = pts[i0:i0 + a.bs]; nb_ = len(es)
            fine = np.zeros((nb_, F, 63, 256), np.float32); coarse = np.zeros((nb_, C, 63, 256), np.float32)
            rp = np.zeros(nb_, np.float32)
            for j, e in enumerate(es):
                for f in range(F):
                    hi = e - (F - 1 - f) * B; lo = hi - B
                    if hi <= 0:
                        continue
                    fine[j, f] = cs[hi] - cs[max(lo, 0)]
                fe = e - F * B                                    # coarse chunks end here
                for k in range(C):
                    hi = fe - (C - 1 - k) * CK * B; lo = hi - CK * B
                    if hi <= 0:
                        continue
                    coarse[j, k] = cs[hi] - cs[max(lo, 0)]
                rp[j] = e / B - 1
            with torch.no_grad():
                lr = net(torch.from_numpy(fine), torch.from_numpy(coarse), torch.from_numpy(pf_all[c][None]).float().expand(nb_, -1, -1),
                         torch.zeros(nb_, F), torch.from_numpy(rp)).float()
            S = (lr[..., 0].exp() * wl[0] + lr[..., 1].exp() * wl[1]).numpy()
            for j, e in enumerate(es):
                out[(int(c), e // G - 1)] = S[j]
            nev += nb_
        print(f"chain {c} n {n} refreshes {len(pts)} total {nev} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    for L in range(1, 64):
        d = sim.blocks(L, G, a.split) if L == 1 else d
        if L == 1:
            keys = list(zip(d["chain"].tolist(), d["pos"].tolist()))
        Sx = np.zeros((len(keys), 256), np.float32)
        for i, kk in enumerate(keys):
            v = out.get(kk)
            if v is not None:
                Sx[i] = v[L - 1]
        np.save(f"{a.out}/L{L}.npy", Sx)
    json.dump(dict(G=G, ck=a.ck, ntok=a.ntok, n=len(keys)), open(f"{a.out}/rows_G.json", "w"))
    print("done", nev, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
