"""mk_route vs vLLM's fused_topk_bias (sigmoid, renormalize, routed scaling) -- run inside the vLLM image, 1 GPU.
Checks ids + weights bitwise per renorm_mode, on random logits incl. near-ties, and the bf16->fp16 cast."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mk_decode as MK
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias
dev = "cuda"; torch.manual_seed(0)
for rsf in (1.0, 2.5):
    for mode in (0, 1, 2):
        nid = nw = tot = 0
        for it in range(200):
            T = [1, 2, 8, 9, 16][it % 5]
            lg = torch.randn(T, 256, device=dev) * (0.5 + it % 7)
            if it % 3 == 0: lg = (lg * 8).round() / 8          # exact ties
            b = torch.randn(256, device=dev) * 0.1
            if it % 4 == 0: b = (b * 16).round() / 16
            x = torch.randn(T, 8192, device=dev).to(torch.bfloat16)
            w0, i0 = fused_topk_bias(hidden_states=lg, gating_output=lg, scoring_func="sigmoid", e_score_correction_bias=b,
                                     topk=8, renormalize=True, routed_scaling_factor=rsf)
            i1, w1, xh = MK.route(lg, b, rsf, x, renorm_mode=mode)
            # vLLM may order the 8 picks differently: compare as sets with weights attached
            o0 = torch.sort(i0.long(), 1); o1 = torch.sort(i1, 1)
            nid += (~(o0.values == o1.values).all(1)).sum().item()
            nw += (~(w0.gather(1, o0.indices) == w1.gather(1, o1.indices)).all(1)).sum().item()
            tot += T
            assert torch.equal(xh, x.half())
        print(f"rsf {rsf} mode {mode}: rows {tot}, id-set mismatches {nid}, weight mismatches {nw}; ordered ids equal "
              f"{torch.equal(i0.long(), i1)}", flush=True)

# fused router GEMV: logits vs cuBLAS bf16 mm (fp32 out), routing agreement, timing vs the current path
def tm(fn, n=200):
    for _ in range(5): fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10): fn()
    torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
    for _ in range(n // 10): g.replay()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) * 1000 / n

Wg = (torch.randn(256, 8192, device=dev) * 0.02).to(torch.bfloat16)
b = torch.randn(256, device=dev) * 0.05
cnt = torch.zeros(256, device=dev)
for T in (1, 2, 4, 8, 9, 16):
    x = torch.randn(T, 8192, device=dev).to(torch.bfloat16)
    lg = torch.mm(x, Wg.t(), out_dtype=torch.float32)
    i1, w1, xh1, lg1 = MK.router(x, Wg, b, 2.5, version=1)
    i0, w0, _ = MK.route(lg, b, 2.5, x)
    rel = ((lg1 - lg).abs().max() / lg.abs().max()).item()
    def cur():
        l = torch.mm(x, Wg.t(), out_dtype=torch.float32)
        w_, i_ = fused_topk_bias(hidden_states=l, gating_output=l, scoring_func="sigmoid", e_score_correction_bias=b,
                                 topk=8, renormalize=True, routed_scaling_factor=2.5)
        i_ = i_.long()
        bad = ((i_ < 0) | (i_ >= 256)).any(1) | ((i_[:, :, None] == i_[:, None, :]).sum((1, 2)) > 8)
        i_ = torch.where(bad[:, None], torch.arange(8, device=dev)[None], i_)
        cnt.index_add_(0, i_.reshape(-1), (~bad).float()[:, None].expand(T, 8).reshape(-1))
        return x.half()
    t_cur = tm(cur); t_route = tm(lambda: (torch.mm(x, Wg.t(), out_dtype=torch.float32), MK.route(lg, b, 2.5, x, cnt=cnt)))
    t_router = tm(lambda: MK.router(x, Wg, b, 2.5, cnt=cnt, version=1)); t_router2 = tm(lambda: MK.router(x, Wg, b, 2.5, cnt=cnt))
    i2, w2, _, lg2 = MK.router(x, Wg, b, 2.5); rel2 = ((lg2 - lg).abs().max() / lg.abs().max()).item()
    print(f"T={T:2d}: logits rel diff {rel:.2e}, ids equal {torch.equal(i1, i0)}, w equal {torch.equal(w1, w0)} | "
          f"current path {t_cur:5.1f} us, mm+mk_route {t_route:5.1f} us, mk_router {t_router:5.1f} us, mk_router2 {t_router2:5.1f} us "
          f"(logits rel {rel2:.1e}, ids equal {torch.equal(i2, i0)})", flush=True)
