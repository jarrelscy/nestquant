"""T41 base2: per-projection held-out error of the EXISTING encodes (CPU or GPU, no re-encode).

For each expert, held-out val rows routed to it (capture val windows), native routing, three arms per level (2, 4):
  up   = W_up at level, W_down native;   down = W_down at level, W_up native;   both = the expert as encoded.
Metrics (same definitions as pilot_eval.py):
  rel_out  = sqrt(sum p^2 |d out_e|^2 / sum p^2 |out_e|^2),  out_e = s_e y / rms(y)       (router-weighted, normed output)
  rel_down = same with per-channel weight (gout / rho)^2  = the layer-visible metric the "full" recipe targets
  wrel     = plain relative weight error of that projection (|Q - W| / |W|)
Also an additivity check: rel_down(both)^2 vs rel_down(up)^2 + rel_down(down)^2.

    CUDA_VISIBLE_DEVICES="" python proj_eval.py --layers 3,9,33,50,60 --n 8 --out /data/Jarrel/ergo-nq/base2/proj_eval.json
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "40-ergo"))
import numpy as np
import torch


def mem_avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,9,33,50,60")
    ap.add_argument("--n", type=int, default=8, help="experts per layer, spread over load quantiles")
    ap.add_argument("--max-rows", type=int, default=8192)
    ap.add_argument("--work", default="/pool/jarrelscy/ergo-nq-work")
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--min-avail", type=float, default=50.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(a.threads)
    import nqe
    import ergo_src as S
    import ergo_stats as ST
    src = S.Source(); st = ST.ErgoStats(a.cap, device="cpu", threads=8)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for L in map(int, a.layers.split(",")):
        ld = sum(np.array(json.load(open(f"{a.cap}/L{L}/r{r}.done.json"))["load"]) for r in (0, 1))
        o = np.argsort(ld)
        Es = sorted({int(o[int(round(q))]) for q in np.linspace(8, 247, a.n)})
        s_ = src.norm_scale(L)
        pf = src.get(f"layers.{L}.post_ffn_norm.weight").float()
        gate = torch.sigmoid(src.get(f"layers.{L}.post_ffn_residual.scale").float())
        st._open(L)
        for E in Es:
            key = f"L{L}E{E}"
            if key in res:
                continue
            if mem_avail_gb() < a.min_avail:
                print("stop: low MemAvailable", flush=True); break
            t0 = time.time()
            xs, ps, rs = [], [], []
            for r in range(len(st.ranks)):
                vr = st.val_rows[r]; hit = st.ids[r][vr] == E; sel = hit.any(1); rows = vr[sel]
                xs.append(st.rows_x(L, r, rows)); ps.append(torch.from_numpy((st.p[r][rows] * hit[sel]).sum(1)))
                rs.append(torch.from_numpy(st.rho[r][rows]))
            x = torch.cat(xs).float(); p = torch.cat(ps); rho = torch.cat(rs)
            if x.shape[0] > a.max_rows:
                g = torch.Generator().manual_seed(L * 1000 + E)
                k = torch.randperm(x.shape[0], generator=g)[:a.max_rows]
                x, p, rho = x[k], p[k], rho[k]
            x, p, rho = x.to(dev), p.to(dev), rho.to(dev)
            gout = (s_[E] * pf * gate).abs().to(dev)
            p2 = p.square()[:, None]; w2 = (gout[None] / rho[:, None]).square()
            Wn = [w.to(dev) for w in src.expert(L, E, device=dev)]

            def out(Wu, Wd):
                y = torch.relu(x @ Wu.T).square() @ Wd.T
                return s_[E].to(dev) * y / y.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
            oN = out(*Wn)
            dN = float((p2 * oN.square()).sum()); dW = float((p2 * w2 * oN.square()).sum())
            art = torch.load(f"{a.work}/L{L}/experts/E{E}.pt", weights_only=False, map_location="cpu")
            rec = dict(load=int(ld[E]), n_val=int(x.shape[0]))
            for lv in (2, 4):
                Wq = [w.to(dev) for w in nqe.decode_expert(art, lv, device=dev)]
                for arm, (Wu, Wd) in (("up", (Wq[0], Wn[1])), ("down", (Wn[0], Wq[1])), ("both", (Wq[0], Wq[1]))):
                    d = out(Wu, Wd) - oN
                    rec[f"L{lv}.{arm}.rel_out"] = float((p2 * d.square()).sum() / dN) ** 0.5
                    rec[f"L{lv}.{arm}.rel_down"] = float((p2 * w2 * d.square()).sum() / dW) ** 0.5
                for i, pn in enumerate(("up", "down")):
                    rec[f"L{lv}.{pn}.wrel"] = float((Wq[i] - Wn[i]).norm() / Wn[i].norm())
                del Wq
            rec["t"] = round(time.time() - t0, 1)
            res[key] = rec
            json.dump(res, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
            print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    # summary
    print("\nlayer  n | L2 rel_down up / down / both (wrel up/down) | L4 rel_down up / down / both (wrel up/down)")
    for L in map(int, a.layers.split(",")):
        R = [v for k, v in res.items() if k.startswith(f"L{L}E")]
        if not R:
            continue
        m = lambda k: float(np.sqrt(np.mean([r[k] ** 2 for r in R])))      # rms over experts
        print(f"L{L:<4d} {len(R):2d} | " + " | ".join(
            f"{m(f'L{lv}.up.rel_down'):.4f} / {m(f'L{lv}.down.rel_down'):.4f} / {m(f'L{lv}.both.rel_down'):.4f} "
            f"({m(f'L{lv}.up.wrel'):.3f}/{m(f'L{lv}.down.wrel'):.3f})" for lv in (2, 4)))


if __name__ == "__main__":
    main()
