"""T40 PV-tune driver: tune experts [a, b) of layer L; WORK/L{L}/experts/E{E}.pt -> OUT/L{L}/experts/E{E}.pt (+ .json).

    python pv_layer.py --layer 33 --work /pool/jarrelscy/ergo-nq-work --out /pool/jarrelscy/ergo-nq-pv [--experts 0:256]

Rows (capture, ergo_stats): FIT windows only.  Routed rows of E split by window: held = (rank, window) % 10 == 0
(early stopping), the rest train (uniform subsample to --max-train).  Context rows (the per-layer 131K sample, mostly
not routed to E) = the forced set, split by index % 10.  The val windows are never read here (layer_eval / pilot_eval
score them).  After tuning: layout_check vs the input artifact, decode through nq_decode at L2 / L4 and compare with
the fp32 tuning model (rel <= 2e-3, fp16 rounding)."""
import argparse, json, os, time
import numpy as np
import torch
import nqe
import ergo_src as S
import ergo_stats as ST
import ergo_pv as PV
from enc_layer import gout_of


def expert_rows(st, L, E, hold_mod=10):
    """-> per split: list over ranks of rank-local row ids (fit rows routed to E) and p."""
    st._open(L)
    out = {"train": [], "held": []}
    for r in range(len(st.ranks)):
        fr = st.fit_rows[r]
        hit = st.ids[r][fr] == E
        sel = hit.any(1)
        rows = fr[sel]; p = (st.p[r][rows] * hit[sel]).sum(1)
        win = rows // ST.SEQ + 100000 * r
        h = (win % hold_mod) == 0
        out["train"].append((r, rows[~h], p[~h])); out["held"].append((r, rows[h], p[h]))
    return out


def load_split(st, L, parts, cap, seed):
    n = sum(len(x[1]) for x in parts)
    keep = None
    if n > cap:
        keep = np.sort(np.random.default_rng(seed).choice(n, size=cap, replace=False))
    xs, ps, rs = [], [], []
    off = 0
    for r, rows, p in parts:
        if keep is not None:
            k = keep[(keep >= off) & (keep < off + len(rows))] - off; off += len(rows)
            rows, p = rows[k], p[k]
        if len(rows) == 0:
            continue
        xs.append(st.rows_x(L, r, rows)); ps.append(torch.from_numpy(p)); rs.append(torch.from_numpy(st.rho[r][rows]))
    return torch.cat(xs), torch.cat(ps).cuda(), torch.cat(rs).cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--experts", default="0:256")
    ap.add_argument("--work", default="/pool/jarrelscy/ergo-nq-work")
    ap.add_argument("--out", default="/pool/jarrelscy/ergo-nq-pv")
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--max-train", type=int, default=131072)
    ap.add_argument("--max-held", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--a", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--mem-frac", type=float, default=0.4)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    L = a.layer
    src = S.Source(); st = ST.ErgoStats(a.cap)
    G = gout_of(src, L).cuda(); sc = src.norm_scale(L).cuda()
    xc, rc, _ = st.ctx(L)
    fi = torch.arange(len(xc), device=xc.device)
    fh = (fi % 10) == 0
    od = f"{a.out}/L{L}/experts"; os.makedirs(od, exist_ok=True)
    e0, e1 = map(int, a.experts.split(":"))
    for E in range(e0, e1):
        path = f"{od}/E{E}.pt"
        if os.path.exists(path):
            continue
        t0 = time.time()
        art = torch.load(f"{a.work}/L{L}/experts/E{E}.pt", weights_only=False, map_location="cpu")
        sp = expert_rows(st, L, E)
        n_tr, n_h = sum(len(x[1]) for x in sp["train"]), sum(len(x[1]) for x in sp["held"])
        rec = dict(layer=L, expert=E, n_routed_train=n_tr, n_routed_held=n_h)
        if n_h < 32 or n_tr < 256:                     # too little data: keep the encode as is
            new, info = art, dict(skipped=True)
        else:
            xt, pt, rt = load_split(st, L, sp["train"], a.max_train, 7919 * L + E)
            xh, ph, rh = load_split(st, L, sp["held"], a.max_held, 104729 * L + E)
            d = dict(xt=xt, pt=pt, rt=rt, xh=xh, ph=ph, rh=rh, ft=xc[~fh], frt=rc[~fh], fh=xc[fh], frh=rc[fh])
            teacher = src.expert(L, E)
            M, info = PV.tune(art, teacher, d, sc[E], G[E], a=a.a, steps=a.steps, lr=a.lr, gamma=a.gamma,
                              log=lambda m: print(f"[L{L} E{E}]{m}", flush=True))
            new = M.write(art)
            PV.layout_check(art, new)
            with torch.no_grad():                      # decode through nq_decode == tuning model (fp16 rounding)
                chk = {}
                for lv in (2, 4):
                    Wd = nqe.decode_expert(new, lv)
                    Wm = M.weights(lv)
                    chk[lv] = max(float((x - y).norm() / y.norm()) for x, y in zip(Wd, Wm))
                assert max(chk.values()) < 2e-3, chk
            info["decode_vs_model"] = chk
            del M, d, xt, xh
        new["meta"]["pv"] = dict(info={k: v for k, v in info.items() if k != "hist"}, a=a.a, gamma=a.gamma,
                                 steps=a.steps, lr=a.lr, objective="layer-visible (gout/rho, p^2)")
        torch.save(new, path + ".tmp"); os.replace(path + ".tmp", path)
        rec.update(info); rec["s"] = round(time.time() - t0, 1)
        json.dump(rec, open(f"{od}/E{E}.json", "w"))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
