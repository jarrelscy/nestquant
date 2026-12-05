"""ERGO_MK_GEMV=1 (default off): decode-sized (M <= 16) block-FP8 dense linears through mk_gemv.cu instead of DeepGEMM's
sm120 fp8 GEMM + separate split-K reduce launch. Hooked by replacing the module global `fp8_gemm_nt` that vLLM's
registered custom op `vllm::fp8_gemm_nt_op` calls (vllm.model_executor.kernels.linear.scaled_mm.deep_gemm), so the
compiled graph is untouched; M > 16 (prefill) and unexpected layouts fall through to DeepGEMM.
ERGO_MK_GEMV_S = k-slices for K >= 4096 (default 4); K < 4096 runs unsplit."""
import os
import torch

_M = {}
_WS = {}


def ext():
    if "m" not in _M:
        from torch.utils.cpp_extension import load
        d = os.path.dirname(os.path.abspath(__file__))
        b = os.environ.get("ERGO_BUILD", "/data/Jarrel/ergo-nq/ext/moe") + "_gemv"
        os.makedirs(b, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0a")
        _M["m"] = load("ergo_mk_gemv", [os.path.join(d, "mk_gemv.cu")], build_directory=b, verbose=False,
                       extra_cuda_cflags=["-O3", "-lineinfo"])
    return _M["m"]


def _ws(dev, n):
    w = _WS.get(dev)
    if w is None or w[0].numel() < n:
        part = torch.empty(max(n, 16 * 16384 * 8), dtype=torch.float32, device=dev)
        cnt = torch.zeros(4096, dtype=torch.int32, device=dev)
        w = (part, cnt); _WS[dev] = w
    return w


def splits(K):
    s = int(os.environ.get("ERGO_MK_GEMV_S", "4")) if K >= 4096 else 1
    while s > 1 and (K % (128 * s) or (K // s) % 512):
        s //= 2
    return max(s, 1)


def bs_rowdiv(Bs, N):
    return 1 if Bs.shape[0] == N else 128


def supported(a, a_s, b, b_s, out):
    M, K = a.shape
    N = b.shape[0]
    return (1 <= M <= 16 and a.dtype == torch.float8_e4m3fn and b.dtype == torch.float8_e4m3fn
            and out.dtype == torch.bfloat16 and K % 512 == 0 and a.stride(1) == 1 and b.stride(1) == 1
            and out.stride(1) == 1 and a_s.dim() == 2 and b_s.dim() == 2
            and a_s.dtype in (torch.int32, torch.float32) and b_s.dtype in (torch.int32, torch.float32)
            and b_s.shape[0] in (N, (N + 127) // 128))


def gemm(a, a_s, b, b_s, out):
    M, K = a.shape; N = b.shape[0]; S = splits(K)
    part, cnt = _ws(a.device, S * M * N)
    ext().gemv(a, a_s, b, b_s, out, part, cnt, S, bs_rowdiv(b_s, N))
    return out


def install():
    """patch vLLM's DeepGEMM fp8 linear entry (worker side, before graph capture)"""
    import vllm.model_executor.kernels.linear.scaled_mm.deep_gemm as dg
    if getattr(dg, "_ergo_gemv", False):
        return
    orig = dg.fp8_gemm_nt

    def fp8_gemm_nt(A, B, out, **kw):
        (a, a_s), (b, b_s) = A, B
        if supported(a, a_s, b, b_s, out):
            gemm(a, a_s, b, b_s, out)
            return out
        return orig(A, B, out, **kw)
    dg.fp8_gemm_nt = fp8_gemm_nt; dg._ergo_gemv = True
