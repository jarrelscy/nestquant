"""mk_resnorm (ERGO_MK_RN) vs vllm.models.ergo.ops residual_norm (Triton) and residual_norm_native; timing at decode T.
Run inside the vLLM image, 1 GPU."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mk_decode as MK
import vllm.models.ergo.ops as ops
dev = "cuda"; H = 8192; eps = 1e-5; torch.manual_seed(0)


def tm(fn, n=400):
    for _ in range(5): fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20): fn()
    torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
    for _ in range(n // 20): g.replay()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) * 1000 / n


for T in (1, 2, 8, 9, 16):
    for sh in (False, True):
        br = (torch.randn(T, H, device=dev) * 3).to(torch.bfloat16)
        shared = torch.randn(T, H, device=dev) * 5 if sh else None
        ss = torch.rand(H, device=dev) + 0.5 if sh else None
        pw, bc, rc, nw = [torch.rand(H, device=dev) + 0.5 for _ in range(4)]
        res = torch.randn(T, H, device=dev) * 2
        r0, n0 = ops.residual_norm(br, res, pw, bc, rc, nw, eps, shared=shared, shared_scale=ss)
        r1 = torch.empty_like(res); n1 = torch.empty_like(br)
        MK.ext().resnorm(br, shared, ss, pw, bc, rc, res, nw, eps, r1, n1)
        rn, nn = ops.residual_norm_native(br, res, pw, bc, rc, nw, eps, shared=shared, shared_scale=ss)
        dr = ((r1 - r0).abs().max() / r0.abs().max()).item(); dn = (n1.float() != n0.float()).float().mean().item()
        dn_nat = (n0.float() != nn.float()).float().mean().item()
        t0 = tm(lambda: ops.residual_norm(br, res, pw, bc, rc, nw, eps, shared=shared, shared_scale=ss))
        t1 = tm(lambda: MK.ext().resnorm(br, shared, ss, pw, bc, rc, res, nw, eps, r1, n1))
        print(f"T={T:2d} shared={int(sh)}: triton {t0:5.1f} us | mk {t1:5.1f} us | residual rel {dr:.1e}, next bf16 differs "
              f"{dn * 100:.3f}% (triton vs native {dn_nat * 100:.3f}%)", flush=True)
