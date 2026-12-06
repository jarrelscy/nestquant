"""predkl unit test (one layer, GPU): the two-pass mixed-tier routed sum of tf_pred.py.
 (a) all hot  -> bit-identical to the single pass with L4 tables (= B);
 (b) all cold -> bit-identical to the single pass with L2 tables;
 (c) random per-(row, slot) mask -> equals sum_k p_k * y_k(level of slot k) built from one-hot-weight passes (fp32 tol).
    python unit_mix.py --layer 5
"""
import argparse, sys
import numpy as np
import torch
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/threads/40-ergo")
import ergo_decode as D
import ergo_model as M
import ergo_src as S

ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=5); ap.add_argument("--rows", type=int, default=96)
a = ap.parse_args()
L, dev, bf16 = a.layer, torch.device("cuda:0"), torch.bfloat16
torch.manual_seed(0)
src = S.Source()
lay = M.Layer(src, L, dev, experts=False)
E = D.Experts(src, [L], [dev], "nq", plan=({L: np.zeros(256, np.int64)}, {L: {x: "gpu" for x in range(256)}}, [0]))
nql = E.prov[(L, 0)].nql
alt4 = (nql.base_tbl.clone(), nql.tier4.copy(), nql.lv0.copy())
bt, t4, lv0 = nql.base_tbl.clone(), nql.tier4.copy(), nql.lv0.copy()
for x in range(256):
    bt[x] = nql.ex[x].entry(None); t4[x] = False; lv0[x] = 2
alt2 = (bt, t4, lv0)
x = M.rms_norm(torch.randn(a.rows, M.HID, device=dev), lay.ffn_norm).to(bf16)
ids, p = M.route(lay, x)


def fw(alt, x_, ids_, p_):
    nql.base_tbl, nql.tier4, nql.lv0 = alt
    return E.forward(L, x_, ids_, p_, dev)


def mixed(m):
    r = fw(alt4, x, ids, torch.where(m, p, torch.zeros_like(p)))
    cold = torch.nonzero(~m.all(1))[:, 0]
    if len(cold):
        r.index_add_(0, cold, fw(alt2, x[cold], ids[cold], torch.where(m[cold], torch.zeros_like(p[cold]), p[cold])))
    return r


r4, r2 = fw(alt4, x, ids, p), fw(alt2, x, ids, p)
ma = mixed(torch.ones_like(p, dtype=torch.bool)); mb = mixed(torch.zeros_like(p, dtype=torch.bool))
r4b = fw(alt4, x, ids, p)
rd = lambda u, v: float((u - v).norm() / v.norm())
print("run-to-run L4 single pass: equal", torch.equal(r4b, r4), "rel", rd(r4b, r4))
print("(a) all hot vs L4 single pass: rel", rd(ma, r4), "| (b) all cold vs L2 single pass: rel", rd(mb, r2),
      "| L4 vs L2 rel diff", float((r4 - r2).norm() / r4.norm()))
m = torch.rand(p.shape, device=dev) < 0.7
mc = mixed(m)
ref = torch.zeros_like(r4)
for k in range(M.TOPK):
    oh = torch.zeros_like(p); oh[:, k] = 1.0
    y4, y2 = fw(alt4, x, ids, oh), fw(alt2, x, ids, oh)
    ref += p[:, k:k + 1] * torch.where(m[:, k:k + 1], y4, y2)
print("(c) random mask: rel err vs per-slot reference", float((mc - ref).norm() / ref.norm()),
      "| max abs", float((mc - ref).abs().max()), "| hot frac", float(m.float().mean()))
