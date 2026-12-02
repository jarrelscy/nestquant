"""T40 single-layer end-to-end check: layer L's FFN block on the held-out val rows with every routed expert native vs
all decoded at L2 vs all at L4 (WORK/L{L}/experts/E*.pt), routing fixed to the native capture (same x -> same routing).

    python layer_eval.py --layer L --work W [--cap ROOT] [--levels 2,4]

Metrics (val rows of both ranks, pad rows excluded):
  rel_z      |z_q - z_n| / |z_n|            z = routed + shared MLP output (bf16, before post_ffn_norm)
  rel_routed |r_q - r_n| / |r_n|            routed sum only
  rel_branch |o_q - o_n| / |o_n - g_res h|  error of the FFN branch b * post_ffn_norm(z) (residual part cancels)
  rel_layer  |o_q - o_n| / |o_n|            full layer output (residual stream after the FFN residual gate)
  cos_layer  mean per-token cosine of o_q vs o_n
"""
import argparse, json, time
import numpy as np
import torch
import nqe
import ergo_src as S
import ergo_model as M
import ergo_stats as ST


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap"); ap.add_argument("--levels", default="2,4")
    ap.add_argument("--max-rows", type=int, default=65536)
    a = ap.parse_args()
    L = a.layer
    src = S.Source(); st = ST.ErgoStats(a.cap); st._open(L)
    lay = M.Layer(src, L, "cuda")
    xs, hs, ids, ps = [], [], [], []
    for r, rk in enumerate(st.ranks):
        vr = st.val_rows[r][: a.max_rows // len(st.ranks)]
        xs.append(st.rows_x(L, r, vr))
        nf = rk["n_fit_windows"] * ST.SEQ
        hv = np.memmap(f"{a.cap}/L{L}/r{r}.hval.bf16", dtype=np.int16, mode="r").reshape(-1, ST.HID)
        hs.append(torch.from_numpy(np.ascontiguousarray(hv[vr - nf])).cuda().view(torch.bfloat16).float())
        ids.append(torch.from_numpy(st.ids[r][vr].astype(np.int64)).cuda()); ps.append(torch.from_numpy(st.p[r][vr]).cuda())
    x, h, ids, p = torch.cat(xs), torch.cat(hs), torch.cat(ids), torch.cat(ps)

    def block(override):
        lay.override = override
        z, _, _ = M.moe(lay, x, ids, p)
        lay.override = None
        o = M.residual_gate(M.rms_norm(z.float(), lay.post_ffn_norm), h, lay.ffn_gate)
        return z.float(), o
    t0 = time.time()
    zn, on = block(None)
    b = torch.sigmoid(lay.ffn_gate); rg = torch.sqrt(1.0 + b) * torch.exp(-0.5 * torch.nn.functional.softplus(lay.ffn_gate))
    branch_n = on - rg * h
    res = dict(layer=L, n_rows=int(x.shape[0]))
    for lv in [int(v) for v in a.levels.split(",")]:
        cache = {}

        def ov(e, lv=lv):
            art = torch.load(f"{a.work}/L{L}/experts/E{e}.pt", weights_only=False, map_location="cpu")
            Wu, Wd = nqe.decode_expert(art, lv)
            return Wu.to(torch.bfloat16), Wd.to(torch.bfloat16)
        zq, oq = block(ov)
        rel = lambda q, n: float((q - n).norm() / n.norm())
        res[f"L{lv}"] = dict(rel_z=rel(zq, zn), rel_branch=float((oq - on).norm() / branch_n.norm()),
                             rel_layer=rel(oq, on),
                             cos_layer=float(torch.nn.functional.cosine_similarity(oq, on, dim=-1).mean()),
                             cos_z=float(torch.nn.functional.cosine_similarity(zq, zn, dim=-1).mean()))
        print(json.dumps(dict(level=lv, **res[f"L{lv}"])), flush=True)
    res["s"] = round(time.time() - t0)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
