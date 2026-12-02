"""T40 pilot metrics for encoded experts (WORK/L{L}/experts/E{E}.pt) against the native MXFP4 weights.

    python pilot_eval.py --work W --layer L --experts 3,17,200 [--cap ROOT] [--tag name] > W/eval_L{L}.json

Per expert and level (2, 4):
  weights:   per projection rel = |Q - W| / |W| and cosine (the ink2 lesson: cos vs native must be ~0.99+ at L4),
             computed from planes decoded through the TP4 shard split + reassembly (fin_layer.split/assemble).
  bits:      per projection bpw at L2 / L4 (nq_decode.bits_per_level)
  held-out:  val rows routed to E (both ranks' val windows): out_e = s_e * y / rms(y)
             rel_out  = sqrt(sum p^2 |d out_e|^2 / sum p^2 |out_e|^2)                      (router-weighted rel-L2)
             rel_down = same with |gout * . / rho|^2 (the downstream metric the "full" recipe targets)
             rel_y    = router-weighted rel-L2 of the pre-norm expert output y
"""
import argparse, json, sys
import numpy as np
import torch
import nqe
D = nqe.D
import ergo_src as S
import ergo_stats as ST
import fin_layer as FL
from enc_layer import gout_of


@torch.no_grad()
def val_rows(st, L, E):
    st._open(L)
    xs, ps, rs = [], [], []
    for r in range(len(st.ranks)):
        vr = st.val_rows[r]
        hit = st.ids[r][vr] == E
        sel = hit.any(1)
        rows = vr[sel]
        xs.append(st.rows_x(L, r, rows))
        ps.append(torch.from_numpy((st.p[r][rows] * hit[sel]).sum(1)))
        rs.append(torch.from_numpy(st.rho[r][rows]))
    return torch.cat(xs), torch.cat(ps).cuda(), torch.cat(rs).cuda()


@torch.no_grad()
def out_e(Wu, Wd, x, s):
    a = torch.relu(x @ Wu.T.to(torch.bfloat16)).square()
    y = (a @ Wd.T.to(torch.bfloat16)).float()
    return y, s * y / y.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--experts", required=True); ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    L = a.layer
    src = S.Source(); st = ST.ErgoStats(a.cap)
    G = gout_of(src, L).cuda(); sc = src.norm_scale(L).cuda()
    res = []
    for E in [int(e) for e in a.experts.split(",")]:
        art = torch.load(f"{a.work}/L{L}/experts/E{E}.pt", weights_only=False, map_location="cpu")
        re = FL.assemble_from_parts(FL.split_expert(art), art)          # through the TP4 shard split
        Wn = src.expert(L, E)
        x, p, rho = val_rows(st, L, E)
        yN, oN = out_e(*Wn, x, sc[E])
        r = dict(tag=a.tag, layer=L, expert=E, cfg=art["meta"].get("cfg"), recipe=art["meta"].get("recipe"),
                 n_val=int(x.shape[0]), n_routed_fit=art["meta"]["hg_meta"]["n_routed"],
                 t_stats=art["meta"].get("t_stats"), t_encode=art["meta"].get("t_encode"), lr_rank=art["meta"]["lr_rank"])
        p2 = p.square()[:, None]
        w2 = (G[E][None] / rho[:, None]).square()
        for lv in (2, 4):
            Wq = nqe.decode_expert(re, lv)
            same = all(torch.equal(u, v) for u, v in zip(Wq, nqe.decode_expert(art, lv)))
            for pn, q, w in zip(nqe.PROJ, Wq, Wn):
                r[f"L{lv}.{pn}.rel"] = float((q - w).norm() / w.norm())
                r[f"L{lv}.{pn}.cos"] = float((q * w).sum() / q.norm() / w.norm())
                r[f"L{lv}.{pn}.bits"] = art[pn]["meta"].get("bits_L", None) or D.bits_per_level(art[pn])[lv]
            r[f"L{lv}.shard_roundtrip_equal"] = same
            if x.shape[0]:
                yQ, oQ = out_e(*Wq, x, sc[E])
                r[f"L{lv}.rel_out"] = float(((p2 * (oQ - oN).square()).sum() / (p2 * oN.square()).sum()).sqrt())
                r[f"L{lv}.rel_down"] = float(((p2 * w2 * (oQ - oN).square()).sum() / (p2 * w2 * oN.square()).sum()).sqrt())
                r[f"L{lv}.rel_y"] = float(((p2 * (yQ - yN).square()).sum() / (p2 * yN.square()).sum()).sqrt())
        r["L2.bits"] = float(np.mean([r[f"L2.{pn}.bits"] for pn in nqe.PROJ]))
        r["L4.bits"] = float(np.mean([r[f"L4.{pn}.bits"] for pn in nqe.PROJ]))
        res.append(r)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)


if __name__ == "__main__":
    main()
