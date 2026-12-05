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
