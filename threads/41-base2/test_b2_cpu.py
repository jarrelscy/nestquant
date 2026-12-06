"""T41 base2 CPU tests (no GPU: run with CUDA_VISIBLE_DEVICES="").

    CUDA_VISIBLE_DEVICES="" /data/Jarrel/nqenv/bin/python test_b2_cpu.py [--capture]   # --capture: + real-row stats test

1. plane "lr" == nq_encode.lr_detect (campaign plane) on random spiked PSD H.
2. one-hot rows of the low-rank plane == the T12 ocol plane: lr_apply(V = e_c) gives bit-identical decoded levels and
   corrections to ocol_apply; lr_H(H, e_c) == ocol_H(H, c) except the dropped channels' regulariser diagonal
   (lr_H: mean over all n of the deflated diag; ocol_H: mean over the kept n-k), ratio (n-k)/n.
3. plane "ocol" picks planted massive channels + a planted dense direction, merges by trace share, r <= rmax.
4. every arm resolves; stage-B arms keep the servable format (base_K 1.5, rmax <= 4, cfg b15).
5. (--capture) FisherStats with no Fisher rows == campaign ErgoStats.HG (H bit-equal, G allclose) on real capture rows
   of L33 E180 (subsampled, CPU GEMM shim); with synthetic Fisher rows it runs and changes H.
"""
import os, sys, json, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import b2lib as B
import nqe
NE = nqe.NE
D = nqe.D


def spiked_H(n=512, chans=(), dirs=(), seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(4 * n, n, generator=g, dtype=torch.float64)
    for c, s in chans:
        X[:, c] *= s
    for s in dirs:
        v = torch.randn(n, generator=g, dtype=torch.float64); v /= v.norm()
        X += s * torch.randn(4 * n, 1, generator=g, dtype=torch.float64) * v[None]
    return (X.T @ X / X.shape[0]).float()


def t1_lr_equals_campaign():
    for seed, tau in ((0, 0.05), (1, 0.02), (2, 0.05)):
        H = spiked_H(chans=((3, 6.0),), dirs=(8.0, 4.0, 2.5), seed=seed)
        V0 = NE.lr_detect(H, tau=tau, rmax=4)
        V1, info = B.plane_V(H, dict(B.BASE, lr_tau=tau))
        assert V0.shape == V1.shape and torch.equal(V0, V1), (seed, tau, V0.shape, V1.shape)
    print("t1 ok: plane 'lr' == nq_encode.lr_detect")


def t2_onehot_equals_ocol():
    n_out, n = 96, 512
    g = torch.Generator().manual_seed(5)
    W = torch.randn(n_out, n, generator=g)
    dn0 = {2: W + 0.4 * torch.randn(n_out, n, generator=g), 4: W + 0.05 * torch.randn(n_out, n, generator=g)}
    idx = torch.tensor([7, 100, 311])
    V = torch.zeros(3, n, dtype=torch.half); V[torch.arange(3), idx] = 1
    pa, pb = {"base": {}, "p4": {}}, {"base": {}, "p4": {}}
    da = {k: v.clone() for k, v in dn0.items()}; db = {k: v.clone() for k, v in dn0.items()}
    NE.ocol_apply(pa, da, W, idx)
    NE.lr_apply(pb, db, W, V)
    for L in (2, 4):
        assert torch.equal(da[L], db[L]), L
    assert torch.equal(pa["base"]["ocol"]["c2"], pb["base"]["lr"]["U2"]) and torch.equal(pa["p4"]["ocol"]["d4"], pb["p4"]["lr"]["U4"])
    H = spiked_H(chans=((7, 5.0), (100, 3.0)), seed=3)
    Ha, Hb = NE.ocol_H(H, idx), NE.lr_H(H, V.float())
    keep = torch.ones(n, dtype=torch.bool); keep[idx] = False
    assert torch.allclose(Ha[keep][:, keep], Hb[keep][:, keep], rtol=1e-5, atol=1e-6)
    assert float(Ha[idx][:, keep].abs().max()) == 0 and float(Hb[idx][:, keep].abs().max()) < 1e-6
    r = float(Hb[idx[0], idx[0]] / Ha[idx[0], idx[0]])
    assert abs(r - (n - 3) / n) < 1e-4, r
    print(f"t2 ok: one-hot lr plane == ocol plane (decoded levels + fp16 corrections bit-equal; dropped-diag ratio {r:.5f})")


def t3_ocol_plane():
    n = 512
    H = spiked_H(chans=((11, 12.0), (200, 7.0), (401, 3.2)), dirs=(14.0,), seed=4)
    d = H.diagonal() / H.diagonal().sum()
    cfg = dict(B.BASE, plane="ocol", lr_tau=0.02)
    V, info = B.plane_V(H, cfg)
    assert V.shape[0] <= 4 and V.shape[0] == len(info["shares"])
    oh = [int(v.nonzero().flatten()[0]) for v in V if int((v != 0).sum()) == 1]
    assert set(oh) == set(info["channels"]) and 11 in oh and 200 in oh, (oh, info)
    assert any(int((v != 0).sum()) > 1 for v in V), "planted dense direction missing"
    assert info["shares"] == sorted(info["shares"], reverse=True)
    print(f"t3 ok: ocol plane {info} (diag shares of planted channels "
          f"{[round(float(d[c]), 4) for c in (11, 200, 401)]})")


def t4_arms():
    B.install_patterns(D)
    for a in B.ARMS:
      for L in (3, 33):
        c = B.layer_cfg(B.arm_cfg(a), L)
        assert c["rmax"] <= 4 and c["cfg"] == "b15" and c["base_K"] == 1.5, (a, c)
        if c["base_K_up"]:                                   # asymmetric: same L2 average (equal-size projections)
            assert c["base_K_up"] + c["base_K_dn"] == 3.0, c
            for K in (c["base_K_up"], c["base_K_dn"], c["res_up"], c["res_dn"]):
                assert float(K) in D.PATTERNS, K
    # ProjBaseHook sets NE.BASE_K per projection inside prep and restores it
    seen = []
    prep0 = NE.prep
    NE.prep = lambda W, *a, **k: seen.append((tuple(W.shape), NE.BASE_K))
    with B.ProjBaseHook(NE, B.arm_cfg("AU")):
        NE.prep(torch.zeros(4096, 8192)); NE.prep(torch.zeros(8192, 4096))
    assert seen == [((4096, 8192), 1.25), ((8192, 4096), 1.75)] and NE.BASE_K == 1.5, (seen, NE.BASE_K)
    seen.clear()
    with B.ProjBaseHook(NE, B.layer_cfg(B.arm_cfg("AS"), 3)):
        NE.prep(torch.zeros(4096, 8192)); NE.prep(torch.zeros(8192, 4096))
    assert seen == [((4096, 8192), 1.0), ((8192, 4096), 2.0)], seen
    NE.prep = prep0
    # ASP: ocol plane on down only, campaign lr plane on up
    lr0 = NE.lr_detect
    with B.PlaneHook(NE, B.arm_cfg("ASP")) as ph:
        NE.lr_detect(spiked_H(n=8192 // 16, seed=1).repeat(16, 16)[:8192, :8192] + torch.eye(8192), tau=0.05, rmax=4)
        NE.lr_detect(spiked_H(n=4096 // 8, chans=((3, 9.0),), seed=2).repeat(8, 8) + torch.eye(4096), tau=0.05, rmax=4)
    assert [d["kind"] for d in ph.log] == ["lr", "ocol"] and [d["proj"] for d in ph.log] == ["up", "down"], ph.log
    assert NE.lr_detect is lr0
    print(f"t4 ok: arms {sorted(B.ARMS)}")


def t5_capture(L=33, E=180, rows=4096):
    torch.mm_orig = torch.mm
    _mm = torch.mm

    def mm(a, b, *, out_dtype=None, out=None):
        if out_dtype is not None and a.device.type == "cpu":
            r = _mm(a.float(), b.float()).to(out_dtype)
            if out is not None:
                out.copy_(r); return out
            return r
        return _mm(a, b, out_dtype=out_dtype, out=out) if out_dtype is not None else _mm(a, b, out=out)
    torch.mm = mm
    import numpy as np
    import ergo_stats as ST
    import ergo_src as S
    from enc_layer import gout_of
    ST.N_CTX = rows; ST.MAX_ROUTED = rows
    cap = "/pool/jarrelscy/ergo-nq-cap"
    src = S.Source()
    Wu, Wd = src.expert(L, E, device="cpu")
    G = gout_of(src, L)[E]
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as root:
        st0 = ST.ErgoStats(cap, device="cpu", threads=8)
        os.makedirs(f"{root}/L{L}")
        json.dump(dict(windows={}), open(f"{root}/meta.json", "w"))
        for r, rk in enumerate(st0.ranks):
            np.memmap(f"{root}/L{L}/r{r}.fw.f32", dtype=np.float32, mode="w+", shape=(rk["T"], 8)).flush()
        np.zeros((256, 8192)).tofile(f"{root}/L{L}/gdiag.f64")
        ref = st0.HG(L, E, Wu, Wd, G)
        stF = B.make_fisher_stats(ST, root)(cap, device="cpu", threads=8)
        got = stF.HG(L, E, Wu, Wd, G)
        assert not got["meta"]["fisher_used"]
        for i in (0, 1):
            assert torch.equal(ref["H"][i], got["H"][i]), i
            assert torch.allclose(ref["G"][i], got["G"][i], rtol=2e-5, atol=0), (i, float((ref["G"][i] - got["G"][i]).abs().max()))
        # synthetic Fisher rows: |g|^2 = p^2 * (1 + noise) on every routed slot of E, flat output diag
        for r, rk in enumerate(st0.ranks):
            fw = np.memmap(f"{root}/L{L}/r{r}.fw.f32", dtype=np.float32, mode="r+", shape=(rk["T"], 8))
            hit = st0.ids[r] == E
            fw[:] = np.where(hit, st0.p[r] ** 2 * (1 + 0.5 * np.random.default_rng(r).random(st0.p[r].shape)), 0).astype(np.float32)
            fw.flush()
        np.ones((256, 8192)).tofile(f"{root}/L{L}/gdiag.f64")
        stF2 = B.make_fisher_stats(ST, root)(cap, device="cpu", threads=8)
        got2 = stF2.HG(L, E, Wu, Wd, G)
        assert got2["meta"]["fisher_used"] and got2["meta"]["n_fisher"] > 0
        dH = float((got2["H"][1] - ref["H"][1]).norm() / ref["H"][1].norm())
        print(f"t5 ok: FisherStats(no rows) == ErgoStats.HG on L{L} E{E} ({ref['meta']['n_routed_used']} routed rows); "
              f"synthetic Fisher rows: {got2['meta']['n_fisher']} rows, rel dH_down {dH:.3f}, G_down flat: "
              f"{float(got2['G'][1].diagonal().std()):.2e}")
    torch.mm = _mm


if __name__ == "__main__":
    t1_lr_equals_campaign(); t2_onehot_equals_ocol(); t3_ocol_plane(); t4_arms()
    if "--capture" in sys.argv:
        t5_capture()
    print("ALL CPU TESTS OK")
