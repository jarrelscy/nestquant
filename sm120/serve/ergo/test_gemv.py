"""mk_gemv vs DeepGEMM (vLLM fp8_gemm_nt, the serving path) on the Ergo decode dense-linear shapes, inside the vLLM image:
real vLLM activation quant (packed UE8M0 1x128) + DeepGEMM weight post-processing; max rel error and CUDA-graph timings
(DeepGEMM incl. its split-K reduce launch). python test_gemv.py [--Ms 1,3,4,8]"""
import argparse, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mk_gemv
from vllm.utils.deep_gemm import fp8_gemm_nt, is_deep_gemm_e8m0_used
from vllm.model_executor.layers.quantization.utils.fp8_utils import (per_token_group_quant_fp8_packed_for_deepgemm,
                                                                      deepgemm_post_process_fp8_weight_block)

ap = argparse.ArgumentParser(); ap.add_argument("--Ms", default="1,3,4,8"); ap.add_argument("--iters", type=int, default=200)
a = ap.parse_args()
dev = torch.device("cuda"); torch.manual_seed(0)
e8 = is_deep_gemm_e8m0_used(); print("deep_gemm e8m0:", e8)
SH = [(2560, 8192, "qkv"), (8192, 2048, "wo"), (2048, 8192, "shared up"), (8192, 2048, "shared down")]


def tgraph(fn, iters):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters // 10):
        g.replay()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (iters // 10 * 10)


for N, K, name in SH:
    w = (torch.randn(N, K, device=dev) * 0.02)
    # block-quantise like the checkpoint (128 x 128, fp32 scale), then vLLM's DeepGEMM post-processing (in-place ue8m0 requant)
    wv = w.view(N // 128, 128, K // 128, 128); amax = wv.abs().amax(dim=(1, 3)).clamp(1e-4)
    ws = (amax / 448.0).float(); wq = (wv / ws[:, None, :, None]).to(torch.float8_e4m3fn).view(N, K).contiguous()
    wq2, ws2 = deepgemm_post_process_fp8_weight_block(wq, ws, (128, 128), e8)
    for M in [int(x) for x in a.Ms.split(",")]:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        xq, xs = per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)
        ref = torch.empty(M, N, device=dev, dtype=torch.bfloat16); out = torch.empty_like(ref)
        fp8_gemm_nt((xq, xs), (wq2, ws2), ref, is_deep_gemm_e8m0_used=e8)
        ok = mk_gemv.supported(xq, xs, wq2, ws2, out)
        mk_gemv.gemm(xq, xs, wq2, ws2, out); torch.cuda.synchronize()
        rel = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        rep = all(torch.equal(out, mk_gemv.gemm(xq, xs, wq2, ws2, torch.empty_like(out))) for _ in range(5))
        t_dg = tgraph(lambda: fp8_gemm_nt((xq, xs), (wq2, ws2), ref, is_deep_gemm_e8m0_used=e8), a.iters)
        t_gv = tgraph(lambda: mk_gemv.gemm(xq, xs, wq2, ws2, out), a.iters)
        print(f"{name:12s} N={N} K={K} M={M}: deepgemm {t_dg:6.1f} us | gemv {t_gv:6.1f} us (S={mk_gemv.splits(K)}) | "
              f"max rel {rel:.2e} | repeat-equal {rep} | supported {ok} | ws {tuple(ws2.shape)} {ws2.dtype} {tuple(ws2.stride())} "
              f"xs {tuple(xs.shape)} {xs.dtype} {tuple(xs.stride())}", flush=True)
