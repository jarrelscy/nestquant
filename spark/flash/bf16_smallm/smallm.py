"""Small-M BF16 GEMM kernels for decode (GB10). Build + dispatch helpers.

nk(x, w):  x [M,K] bf16, w [N,K] bf16 (nn.Linear layout)  -> x @ w.T
kn_out(x, w, out): batched x [B,M,K] @ w [B,K,N] (w n-contiguous) written into out [B,M,N]

Tile choices per shape live in TUNE (filled from bench_smallm.py on the Spark); shapes not in
the table use a heuristic.
"""
import os, glob, torch

_D = os.path.dirname(os.path.abspath(__file__))
_mod = None


def ext():
    global _mod
    if _mod is None:
        from torch.utils.cpp_extension import load
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '12.1a')
        inc = glob.glob(os.path.join(os.path.dirname(torch.__file__), '..', 'nvidia', '*', 'include'))
        flags = [f for p in inc for f in ('-isystem', p)]
        b = os.environ.get('NQ_BF16_SMALLM_BUILD') or os.path.join(os.environ.get('NQ_BUILD', os.path.expanduser('~/.cache')), 'bf16_smallm')
        os.makedirs(b, exist_ok=True)
        _mod = load('nq_bf16_smallm', [os.path.join(_D, 'smallm.cu')], extra_cflags=flags,
                    extra_cuda_cflags=flags + ['-O3', '-lineinfo'], build_directory=b, verbose=False)
    return _mod


SMS = 48
# (N, K) -> (R, S) for nk; tuned on GB10 (bench_smallm.py). M-independent (M <= 8).
TUNE_NK = {
    (4096, 16384): (1, 12),   # MLA o_proj
    (16384, 1536): (1, 1),    # MLA q_b
    (2048, 4096): (1, 1),     # MLA fused q_a|kv_a
    (4096, 1536): (1, 1),     # indexer wq_b
    (160, 4096): (2, 8),      # indexer wk|weights_proj
    (128, 4096): (2, 4),      # indexer kpool gate
    (32, 4096): (1, 16),      # indexer weights_proj (fp32 out)
    (288, 4096): (1, 4),      # MoE router gate
    (320, 4096): (1, 8),      # KDA b|f_a|g_a
    (4096, 20480): (1, 8),    # drafter fc
    (6144, 4096): (1, 1),     # drafter qkv
    (4096, 4096): (1, 4),     # drafter o_proj
    (24576, 4096): (1, 4),    # drafter gate_up
    (4096, 12288): (1, 4),    # drafter down
    (1024, 4096): (1, 1),     # drafter conv kernel_projection
    (10240, 4096): (1, 1),    # drafter fused context-KV projection (5 layers x k|v)
}
# (B, K, N, dtype) -> (CT, S) for kn
TUNE_KN = {
    (64, 256, 512, torch.bfloat16): (16, 2),  # MLA W_UK_T (q_nope absorb)
    (64, 512, 256, torch.bfloat16): (16, 4),  # MLA W_UV (v up-projection)
}


def nk_cfg(N, K):
    c = TUNE_NK.get((N, K))
    if c:
        return c
    # heuristic: R=2 rows/warp, 16 rows/block; split K until there are >= 4 blocks per SM
    R = 1
    blocks = (N + 7) // 8
    S = 1
    while blocks * S < 4 * SMS and K // (S * 2) >= 512:
        S *= 2
    return R, S


def kn_cfg(B, K, N, wdtype):
    c = TUNE_KN.get((B, K, N, wdtype))
    if c:
        return c
    V = 4 if wdtype == torch.float32 else 8
    CT = 64
    while CT > 8 and CT * V > N:
        CT //= 2
    blocks = B * ((N + CT * V - 1) // (CT * V))
    G = 256 // CT
    S = 1
    while blocks * S < 4 * SMS and K // (S * 2) >= 2 * G:
        S *= 2
    return CT, S


def nk(x, w, out_fp32=False, cfg=None):
    R, S = cfg or nk_cfg(w.shape[0], w.shape[1])
    return ext().nk(x, w, R, S, out_fp32)


def kn_out(x, w, out, cfg=None):
    CT, S = cfg or kn_cfg(w.shape[0], w.shape[1], w.shape[2], w.dtype)
    ext().kn_out(x, w, out, CT, S)
    return out
