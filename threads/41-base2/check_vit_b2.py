"""Bit-exactness of the compressed-history Viterbi (csrc/ergo_fracvit.cu) vs thread 35's nq15_fracvit (exllamav3 kernel):
every (KA, MASK) pattern of the Ergo configs, Gaussian + heavy-tailed + structured tiles; compares states (idx) and
values; then times both."""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "40-ergo"))
import nqe
PV, D = nqe.PV, nqe.D
import nq15
old = nqe._ext_old()
new = nqe._ext_c()
torch.manual_seed(0)
pats = sorted({1.25, 1.75, 2.25, 2.3125, 2.5625, 2.8125})   # T41: asymmetric-base patterns (1.25 not in the T40 check)
ok = True
for K in pats:
    KA, MASK = D.PATTERNS[float(K)]
    sm = PV.step_mask(MASK)
    e = 65536 >> KA
    for name, tiles in (("gauss", torch.randn(512, 256, device="cuda")),
                        ("t3", torch.distributions.StudentT(3.0).sample((512, 256)).cuda().clamp(-8, 8)),
                        ("ramp", torch.linspace(-3, 3, 256, device="cuda").repeat(64, 1) + 0.1 * torch.randn(64, 256, device="cuda"))):
        res = []
        for ext, hist in ((old, torch.zeros((64, 256, e), dtype=torch.short, device="cuda")),
                          (new, torch.zeros((64, 256, e), dtype=torch.short, device="cuda"))):
            q = torch.zeros_like(tiles); idx = torch.zeros_like(tiles, dtype=torch.short)
            ext.quantize_tiles_frac(tiles.contiguous(), q, idx, torch.zeros((64, 2, e), dtype=torch.half, device="cuda"), hist, KA, sm)
            res.append((q, idx))
        same = torch.equal(res[0][1], res[1][1]) and torch.equal(res[0][0], res[1][0])
        ok &= same
        print(f"K {K} ({KA},{MASK:#06x}) {name}: idx/values identical {same}", flush=True)
for name, ext in (("old", old), ("new", new)):
    KA, MASK = D.PATTERNS[1.5]; e = 65536 >> KA
    tiles = torch.randn(64 * 64, 256, device="cuda")
    hist = torch.zeros((64, 256, e), dtype=torch.short, device="cuda"); tc = torch.zeros((64, 2, e), dtype=torch.half, device="cuda")
    q = torch.zeros_like(tiles); idx = torch.zeros_like(tiles, dtype=torch.short)
    ext.quantize_tiles_frac(tiles, q, idx, tc, hist, KA, PV.step_mask(MASK)); torch.cuda.synchronize()
    t = time.time(); ext.quantize_tiles_frac(tiles, q, idx, tc, hist, KA, PV.step_mask(MASK)); torch.cuda.synchronize()
    print(f"{name}: {(time.time() - t) / tiles.shape[0] * 1e6:.1f} us/tile (K 1.5)", flush=True)
print("ALL IDENTICAL" if ok else "MISMATCH")
