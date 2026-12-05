"""CPU unit tests for the speculative-decoding (DSpark) support in ergo_nq.py (ERGO_SPEC=1).

  ERGO_SPEC=1 python test_spec.py          # any python with torch + numpy; no GPU, no vLLM

1. finalize_rs_shard over the 4 TP column shards (row sums of squares "all-reduced" across the shards) == the image's
   torch reference vllm/models/ergo/ops.py::expert_rmsnorm_weighted_sum_native (copied below) on the full rows.
2. _count_weights: rows the junk-id clamp replaced get weight 0 (padding rows: forward_context, GPU-time check).
3. CNT_MAX: verify batches up to SEQS x (k+1) = 36 tokens record predictor counts; without ERGO_SPEC it stays 2*BMAX.
GPU-time checks (not here): the reduce-scatter / all-gather inside FULL decode CUDA graphs, is_padding masking.
"""
import os, sys
os.environ.setdefault("ERGO_SPEC", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import ergo_nq as EN


def native(rows, ids, w, scales, eps):
    """vllm/models/ergo/ops.py expert_rmsnorm_weighted_sum_native, every route local (permuted idx = arange)"""
    T = ids.shape[0]
    routes = rows.view(T, EN.TOPK, -1).float()
    rstd = torch.rsqrt(routes.square().mean(-1, keepdim=True) + eps)
    normed = (routes * rstd * scales[ids.long()]).to(torch.bfloat16)
    return (normed.float() * w.float()[..., None]).sum(1).to(torch.bfloat16)


def test_rs_finalize():
    g = torch.Generator().manual_seed(0); eps = 1e-6
    worst = 0.0
    for T in (2, 5, 9, 18, 36):
        rows = torch.randn(T * EN.TOPK, EN.H, generator=g) * torch.rand(T * EN.TOPK, 1, generator=g) * 4
        ids = torch.stack([torch.randperm(EN.NE, generator=g)[:EN.TOPK] for _ in range(T)])
        w = torch.rand(T, EN.TOPK, generator=g)
        scales = torch.rand(EN.NE, EN.H, generator=g) + 0.5
        ref = native(rows, ids, w, scales, eps)
        tp = EN.TP; Hc = EN.H // tp
        shards = [rows[:, r * Hc:(r + 1) * Hc] for r in range(tp)]
        ss = sum(s.square().sum(-1) for s in shards)                   # the all-reduce of the per-shard sums
        out = torch.cat([EN.finalize_rs_shard(shards[r], ss, w, ids, scales[:, r * Hc:(r + 1) * Hc], eps)
                         for r in range(tp)], -1)
        assert out.shape == ref.shape and out.dtype == torch.bfloat16
        d = (out.float() - ref.float()).abs() / ref.float().abs().clamp_min(1e-3)
        worst = max(worst, float(d.max()))
        exact = float((out == ref).float().mean())
        assert exact > 0.95, (T, exact)                               # same bf16 rounding except rstd last-bit ties
    assert worst < 2 ** -6, worst                                     # at most a bf16 ulp or so
    print(f"rs finalize == native reference: worst rel {worst:.2e}")


def test_count_weights():
    bad = torch.tensor([False, True, False])
    w = EN._count_weights(bad, 3)
    assert w.shape == (3 * EN.TOPK,)
    assert w.view(3, EN.TOPK)[1].sum() == 0 and w.view(3, EN.TOPK)[[0, 2]].min() == 1
    print("count weights: clamped rows excluded")


def test_cnt_max():
    assert EN._SPEC and EN.CNT_MAX >= 4 * 9, EN.CNT_MAX                # 4 requests x (8 drafts + 1)
    assert EN._SPEC_RS and EN.SPEC_RS_MIN == 2
    print(f"CNT_MAX {EN.CNT_MAX}, RS finalize from T >= {EN.SPEC_RS_MIN}")


if __name__ == "__main__":
    assert os.environ["ERGO_SPEC"] == "1"
    test_rs_finalize(); test_count_weights(); test_cnt_max()
    print("test_spec: PASS")
