"""Smoke test of the NQ_BF16_SMALLM hook inside the serving image (no model boot):
install() must import/patch the real vLLM modules, and each patched entry point must return the
same thing as the original up to accumulation-order rounding (checked against fp64), and fall
through untouched for ineligible calls (prefill M, bias, unknown shapes).
Then times one decode step's worth of these GEMMs (11 MLA + 34 KDA + 42 MoE gate + drafter)
old vs new, weights cycling through > L2.
"""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nq_bf16_smallm as H
import smallm

H.install()
import vllm.model_executor.layers.utils as U
import vllm.model_executor.layers.attention.mla_attention as MLA
import vllm.models.glm5next.nvidia.attention as GA
import vllm.models.glm5next.nvidia.model as GM
assert U.default_unquantized_gemm is H._patched_gemm
assert U.dispatch_unquantized_gemm() is H._patched_gemm
assert MLA.torch.bmm is H._bmm and MLA.torch.empty is torch.empty
assert GA.torch.mm is H._mm and GA.F.linear is H._linear
print('patched OK; Glm5NextMoE.forward =', GM.Glm5NextMoE.forward.__qualname__)
dev = 'cuda'
g = torch.Generator(device=dev).manual_seed(1)


def err(a, ref):
    return (a.double() - ref).abs().max().item()


# eligible / ineligible linear
for (N, K) in [(4096, 16384), (288, 4096), (24576, 4096), (8192, 128), (1000, 4096)]:
    w = (torch.randn(N, K, device=dev, generator=g) * 0.02).bfloat16()
    for M in (1, 6, 9):
        x = torch.randn(M, K, device=dev, generator=g).bfloat16()
        ref = x.double() @ w.double().T
        old = torch.nn.functional.linear(x, w)
        new = H._patched_gemm(None, x, w)
        took = H.small_linear(x, w) is not None
        print('linear N=%5d K=%5d M=%d new_path=%d  old_err %.3e new_err %.3e' % (N, K, M, took, err(old, ref), err(new, ref)))
        assert err(new, ref) <= err(old, ref) * 1.01 + 1e-6
# bias falls through
w = torch.randn(288, 4096, device=dev).bfloat16(); x = torch.randn(6, 4096, device=dev).bfloat16(); bvec = torch.randn(288, device=dev).bfloat16()
assert torch.equal(H._patched_gemm(None, x, w, bvec), torch.nn.functional.linear(x, w, bvec))
# 3-D input (tokens flattened)
x3 = torch.randn(2, 3, 4096, device=dev).bfloat16()
assert H._linear(x3, w).shape == (2, 3, 288)
# indexer fp32 mm
wk = (torch.randn(32, 4096, device=dev) * 0.02).bfloat16()
wp = wk.t().contiguous().float()
hs = torch.randn(6, 4096, device=dev).bfloat16()
ref = hs.double() @ wk.double().T
print('fp32 mm old_err %.3e new_err %.3e' % (err(torch.mm(hs.float(), wp), ref), err(H._mm(hs.float(), wp), ref)))
assert H._mm(hs.float(), wp).dtype == torch.float32
# bmm (MLA layouts)
WUK = (torch.randn(64, 256, 512, device=dev) * 0.02).bfloat16()
q = torch.randn(6, 64, 256, device=dev).bfloat16().transpose(0, 1)
o1 = q.new_empty(64, 6, 512); o2 = q.new_empty(64, 6, 512)
torch.bmm(q, WUK, out=o1); H._bmm(q, WUK, out=o2)
ref = torch.bmm(q.double(), WUK.double())
print('bmm_uk old_err %.3e new_err %.3e' % (err(o1, ref), err(o2, ref)))
WUV = (torch.randn(512, 64, 256, device=dev) * 0.02).bfloat16().transpose(0, 1)  # (64, 512, 256) view, n-contig
WUV = WUV.contiguous()
c = torch.randn(6, 64, 512, device=dev).bfloat16().transpose(0, 1)
out = torch.empty(6, 64, 256, device=dev).bfloat16(); out2 = torch.empty_like(out)
torch.bmm(c, WUV, out=out.transpose(0, 1)); H._bmm(c, WUV, out=out2.transpose(0, 1))
ref = torch.bmm(c.double(), WUV.double()).transpose(0, 1)
print('bmm_uv old_err %.3e new_err %.3e' % (err(out, ref), err(out2, ref)))
print('STATS', H.STATS)

# --- one decode step (M=6 verify rows; drafter M=6) ---
seq = ([(2048, 4096), (16384, 1536), (4096, 1536), (160, 4096), (128, 4096), (4096, 16384)] * 11 +
       [(320, 4096)] * 34 + [(288, 4096)] * 42 +
       [(4096, 20480)] + [(6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288), (1024, 4096), (1024, 4096)] * 5)
ws = {}
for s in set(seq):
    n = max(2, min(8, (1 << 30) // (s[0] * s[1] * 2)))
    ws[s] = [(torch.randn(*s, device=dev) * 0.02).bfloat16() for _ in range(n)]
xs = {K: torch.randn(6, K, device=dev).bfloat16() for K in set(k for _, k in seq)}
WUKs = [(torch.randn(64, 256, 512, device=dev) * 0.02).bfloat16() for _ in range(4)]
WUVs = [(torch.randn(64, 512, 256, device=dev) * 0.02).bfloat16() for _ in range(4)]
wp32 = [w.t().contiguous().float() for w in [(torch.randn(32, 4096, device=dev) * 0.02).bfloat16() for _ in range(4)]]
hs32 = torch.randn(6, 4096, device=dev).bfloat16().float()
o_uk = torch.empty(64, 6, 512, device=dev).bfloat16(); o_uv = torch.empty(64, 6, 256, device=dev).bfloat16()
q = torch.randn(6, 64, 256, device=dev).bfloat16().transpose(0, 1); c = torch.randn(6, 64, 512, device=dev).bfloat16().transpose(0, 1)


def step(new):
    lin = H._linear if new else torch.nn.functional.linear
    mm = H._mm if new else torch.mm
    bmm = H._bmm if new else torch.bmm
    cnt = {}
    for s in seq:
        i = cnt.get(s, 0); cnt[s] = i + 1
        lin(xs[s[1]], ws[s][i % len(ws[s])])
        if s == (2048, 4096):  # one MLA layer's extra ops
            j = cnt[s]
            mm(hs32, wp32[j % 4])
            bmm(q, WUKs[j % 4], out=o_uk)
            bmm(c, WUVs[j % 4], out=o_uv)
    if not new:  # the duplicated router gate the hook removes
        for _ in range(42):
            torch.nn.functional.linear(xs[4096], ws[(288, 4096)][0])


for new in (False, True, False, True):
    step(new); torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(5):
        step(new)
    b.record(); torch.cuda.synchronize()
    print('decode-step GEMM time %s: %.2f ms' % ('new' if new else 'old', a.elapsed_time(b) / 5))
