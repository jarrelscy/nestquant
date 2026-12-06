"""T41 base2: CPU diagnostic of the Ergo encoder metric H (production "full" recipe, ergo_stats.ErgoStats.HG) per expert.

Answers, without a GPU: would the Flash outlier-channel plane (ocol: <= 4 input channels with H_cc / tr H >= 1%) fire on
Ergo, and how much of H the low-rank plane (top eigen directions >= tau of tr H, <= 4) takes at tau 0.05 (campaign) vs
0.02, before and after the ocol channels are removed.

    /data/Jarrel/nqenv/bin/python hdiag.py --layers 3,9,33,50,60 --which median,busiest --rows 16384 \
        --out /data/Jarrel/ergo-nq/base2/hdiag.json

Rows are subsampled (ERGO_MAX_ROUTED / N_CTX lowered to --rows) so one expert costs ~1-3 min on 16 CPU threads and
< 6 GB host RAM.  The weighting (p^2 nu, ctx 25%, unif 0.75 mix, nu clip) is the campaign's, only noisier.
Host RAM guard: refuses to start (and stops between experts) below --min-avail GB MemAvailable.
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "40-ergo"))
import numpy as np
import torch

_mm = torch.mm


def _mm_cpu(a, b, *, out_dtype=None, out=None):
    """torch.mm(..., out_dtype=) has no CPU kernel: fp32 GEMM, then cast (fp32 accumulate like the CUDA path)."""
    if out_dtype is not None and a.device.type == "cpu":
        r = _mm(a.float(), b.float()).to(out_dtype)
        if out is not None:
            out.copy_(r); return out
        return r
    return _mm(a, b, out_dtype=out_dtype, out=out) if out_dtype is not None else _mm(a, b, out=out)


def gout_of(src, L):
    """== enc_layer.gout_of (inlined: enc_layer imports nqe -> exllamav3 CUDA ext, not wanted on a CPU-only run)."""
    s = src.norm_scale(L)
    pf = src.get(f"layers.{L}.post_ffn_norm.weight").float()
    g = torch.sigmoid(src.get(f"layers.{L}.post_ffn_residual.scale").float())
    return (s * (pf * g)[None]).abs()


def ocol_detect(H, tau=0.01, nmax=4):
    """== nq_encode.ocol_detect (T12 f128e41)."""
    d = H.diagonal().double()
    v, i = torch.sort(d / d.sum(), descending=True)
    return i[:nmax][v[:nmax] >= tau].sort().values


def ocol_H(H, idx):
    """== nq_encode.ocol_H."""
    if idx.numel() == 0:
        return H
    H = H.clone()
    keep = torch.ones(H.shape[0], dtype=torch.bool); keep[idx] = False
    m = H.diagonal()[keep].mean()
    H[idx, :] = 0; H[:, idx] = 0; H[idx, idx] = m
    return H


def mem_avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def shares(H, k=8):
    d = H.diagonal().double()
    tr = float(d.sum())
    v, i = torch.sort(d / tr, descending=True)
    w = torch.linalg.eigvalsh(H.double()).flip(0)
    es = w / w.clamp_min(0).sum()
    sq = torch.sort(d.clamp_min(0).sqrt(), descending=True).values
    skew = float(sq[:H.shape[0] // 50].sum() / sq.sum())          # nq_encode.prep's aos test (aos iff skew < 0.15)
    return dict(diag_top=[round(float(x), 5) for x in v[:k]], diag_idx=[int(x) for x in i[:k]],
                eig_top=[round(float(x), 5) for x in es[:k]], skew=round(skew, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,9,33,50,60")
    ap.add_argument("--which", default="median,busiest", help="median,busiest,least or explicit expert ids (e.g. 5,17)")
    ap.add_argument("--rows", type=int, default=16384, help="routed rows cap and ctx rows (campaign: 393216 / 131072)")
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--min-avail", type=float, default=50.0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.environ["ERGO_MAX_ROUTED"] = str(a.rows)
    torch.mm = _mm_cpu
    import ergo_stats as ST
    ST.N_CTX = a.rows
    ST.MAX_ROUTED = a.rows
    import ergo_src as S
    if mem_avail_gb() < a.min_avail:
        sys.exit(f"MemAvailable {mem_avail_gb():.1f} GB < {a.min_avail}")
    src = S.Source(); st = ST.ErgoStats(a.cap, device="cpu", threads=8)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for L in map(int, a.layers.split(",")):
        ld = sum(np.array(json.load(open(f"{a.cap}/L{L}/r{r}.done.json"))["load"]) for r in range(len(st.ranks)))
        o = np.argsort(ld)
        pick = {"median": int(o[128]), "busiest": int(o[-1]), "least": int(o[0])}
        Es = [pick[w] if w in pick else int(w) for w in a.which.split(",")]
        G = gout_of(src, L)
        for E in Es:
            key = f"L{L}E{E}"
            if key in res:
                continue
            if mem_avail_gb() < a.min_avail:
                print(f"stop: MemAvailable {mem_avail_gb():.1f} GB", flush=True); break
            t0 = time.time()
            Wu, Wd = src.expert(L, E, device="cpu")
            HG = st.HG(L, E, Wu, Wd, G[E], recipe="full")
            out = dict(load=int(ld[E]), n_routed=HG["meta"]["n_routed"], rows_used=HG["meta"]["n_routed_used"])
            for pn, H in zip(("up", "down"), HG["H"]):
                s = shares(H)
                oc = ocol_detect(H)                                      # Flash rule: tau 0.01, nmax 4
                s["ocol_1pct"] = [int(x) for x in oc]
                s["ocol_0.5pct"] = [int(x) for x in ocol_detect(H, tau=0.005, nmax=8)]
                Hq = ocol_H(H, oc)
                wq = torch.linalg.eigvalsh(Hq.double()).flip(0); eq = wq / wq.clamp_min(0).sum()
                s["eig_top_after_ocol"] = [round(float(x), 5) for x in eq[:8]]
                for tau in (0.05, 0.02, 0.01):
                    s[f"lr_rank_tau{tau}"] = int((torch.tensor(s["eig_top"][:4]) >= tau).sum())
                    s[f"lr_rank_tau{tau}_after_ocol"] = int((eq[:4] >= tau).sum())
                out[pn] = s
            out["t"] = round(time.time() - t0, 1)
            res[key] = out
            json.dump(res, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
            print(key, json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("diag_top", "eig_top", "ocol_1pct", "skew")})
                                   for k, v in out.items()}), flush=True)
            del HG, Wu, Wd


if __name__ == "__main__":
    main()
