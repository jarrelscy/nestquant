"""KDA (GLM5-Next linear attention) state under speculative verify, real kernels.

Question: after a verify pass of K+1 rows of which only the first j+1 are
accepted, is the KDA conv + recurrent state (and every accepted row's output)
exactly what running only those j+1 tokens would give?

This drives the pinned image's own Triton kernels (``causal_conv1d_fn``,
``causal_conv1d_update``, ``chunk_kda_with_fused_gate``, ``fused_recurrent_kda``)
with the exact call signatures of ``Glm5NextLinearAttention._forward``
(vllm/models/glm5next/nvidia/kda.py at 487ecf187 + spark/flash/glm5next.patch),
on a reduced random-weight layer (2 heads x 64, conv width 4, SD conv layout,
bf16 conv state, fp32 recurrent state as on the Spark).

Reference: chunked prefill of the prompt, then plain one-token decode of the
true continuation. Spec run: same prefill, then verify steps of 1 + n_draft rows
with a random number of accepted drafts; rejected rows carry random garbage
tokens. The spec state indices are a [1, K+1] block-table row and
num_accepted_tokens is the previous step's num_sampled (as
MambaHybridModelState.postprocess_state stores it).

Checks (bit-exact expected: same per-token arithmetic, fp32 recurrent state):
  1. every accepted row's output == reference output at that position;
  2. the state the next step reads (recurrent slot num_accepted-1, conv window
     at offset num_accepted-1) == reference state.
Also runs the one path that reads the wrong slot: a plain (non-spec) decode
right after a spec step with >1 accepted tokens (GDN builder routes a decode
with 0 drafts to the non-spec path, which reads block_table[:, 0]).

Run (GPU, ~100 MB):
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=<pinned vllm src>:<einops etc> python test_kda_spec_state.py
"""
import os
import random
import sys

import torch

from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.third_party.flash_linear_attention.ops.kda import (
    chunk_kda_with_fused_gate,
    fused_recurrent_kda,
)
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

dev = torch.device("cuda")
H, D, W, K = 2, 64, 4, 5
P = H * D
DIM = 3 * P
LB = -5.0


class Layer:
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.conv_w = (torch.randn(DIM, W, generator=g) * 0.5).float().to(dev)
        self.a_log = (torch.randn(1, 1, H, 1, generator=g) * 0.3).float().to(dev)
        self.dt_bias = (torch.randn(P, generator=g) * 0.3).float().to(dev)


def make_tokens(n, seed):
    g = torch.Generator().manual_seed(seed)
    qkv = torch.randn(n, DIM, generator=g).bfloat16().to(dev)
    g1 = torch.randn(n, H, D, generator=g).bfloat16().to(dev)
    beta = torch.randn(n, H, generator=g).bfloat16().to(dev)
    return qkv, g1, beta


class State:
    def __init__(self, nblocks=16):
        # SD layout (state_len, dim) per block, as allocated by
        # kda_state_shape(num_spec=K); transposed to (dim, state_len) for kernels.
        self.conv_sd = torch.zeros(nblocks, W - 1 + K, DIM, dtype=torch.bfloat16, device=dev)
        self.rec = torch.zeros(nblocks, H, D, D, dtype=torch.float32, device=dev)

    @property
    def conv(self):
        return self.conv_sd.transpose(-1, -2)


def rearr(x):
    return x.reshape(1, -1, H, D)


def prefill(L, S, qkv, g1, beta, block):
    """Non-spec prefill branch of _forward (one request, no initial state)."""
    n = qkv.shape[0]
    qsl = torch.tensor([0, n], dtype=torch.int32, device=dev)
    qsl_cpu = qsl.cpu()
    nums_dict, batch_ptr, tok_off = compute_causal_conv1d_metadata(qsl_cpu, device=dev)

    class M:  # the attributes causal_conv1d_fn reads from attn metadata
        pass

    m = M()
    m.nums_dict, m.batch_ptr, m.token_chunk_offset_ptr = nums_dict, batch_ptr, tok_off
    idx = torch.tensor([block], dtype=torch.int32, device=dev)
    his = torch.tensor([False], device=dev)
    x = causal_conv1d_fn(
        qkv.clone().transpose(0, 1), L.conv_w, None, activation="silu",
        conv_states=S.conv, has_initial_state=his, cache_indices=idx,
        query_start_loc=qsl, metadata=m,
    ).transpose(0, 1)
    q, k, v = x.split(P, dim=-1)
    init = torch.zeros(1, H, D, D, dtype=torch.float32, device=dev)
    o, last = chunk_kda_with_fused_gate(
        q=rearr(q), k=rearr(k), v=rearr(v), raw_g=g1.unsqueeze(0),
        beta=beta.float().sigmoid().unsqueeze(0), A_log=L.a_log, g_bias=L.dt_bias,
        initial_state=init, output_final_state=True, use_qk_l2norm_in_kernel=True,
        cu_seqlens=qsl, safe_gate=True, lower_bound=LB,
    )
    S.rec[block] = last[0].to(S.rec.dtype)
    return o[0]


def decode(L, S, qkv, g1, beta, block):
    """Non-spec plain-decode branch of _forward (one request, one token)."""
    idx = torch.tensor([block], dtype=torch.int32, device=dev)
    x = causal_conv1d_update(qkv.clone(), S.conv, L.conv_w, None, activation="silu",
                             conv_state_indices=idx)
    q, k, v = x.split(P, dim=-1)
    o, _ = fused_recurrent_kda(
        q=rearr(q), k=rearr(k), v=rearr(v), g=g1.unsqueeze(0), beta=beta.unsqueeze(0),
        initial_state=S.rec, use_qk_l2norm_in_kernel=True,
        cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=dev),
        ssm_state_indices=idx, sigmoid_beta=True, a_log=L.a_log, g_bias=L.dt_bias,
        compute_gate=True, lower_bound=LB,
    )
    return o[0]


def verify(L, S, qkv, g1, beta, blocks, num_accepted):
    """Spec (draft-verify) branch of _forward (one request, n rows)."""
    n = qkv.shape[0]
    sidx = torch.tensor([blocks], dtype=torch.int32, device=dev)  # [1, K+1]
    acc = torch.tensor([num_accepted], dtype=torch.int32, device=dev)
    qsl = torch.tensor([0, n], dtype=torch.int32, device=dev)
    x = causal_conv1d_update(
        qkv.clone(), S.conv, L.conv_w, None, activation="silu",
        conv_state_indices=sidx[:, 0][:1], num_accepted_tokens=acc,
        query_start_loc=qsl, max_query_len=sidx.size(-1),
    )
    q, k, v = x.split(P, dim=-1)
    o, _ = fused_recurrent_kda(
        q=rearr(q), k=rearr(k), v=rearr(v), g=g1.unsqueeze(0), beta=beta.unsqueeze(0),
        initial_state=S.rec, use_qk_l2norm_in_kernel=True, cu_seqlens=qsl,
        ssm_state_indices=sidx, num_accepted_tokens=acc, sigmoid_beta=True,
        a_log=L.a_log, g_bias=L.dt_bias, compute_gate=True, lower_bound=LB,
    )
    return o[0]


def run_case(seed, prompt_len, n_steps, full_k_prob=0.8, tail_nonspec=False):
    rng = random.Random(seed)
    L = Layer(seed)
    total = prompt_len + n_steps * (K + 1) + 2
    tq, tg, tb = make_tokens(total, seed + 1)
    gq, gg, gb = make_tokens(n_steps * (K + 1), seed + 2)  # garbage drafts

    # Reference: prefill + plain decode of every true token.
    R = State()
    ref_out = torch.empty(total, H, D, dtype=torch.bfloat16, device=dev)
    ref_out[:prompt_len] = prefill(L, R, tq[:prompt_len], tg[:prompt_len], tb[:prompt_len], 1)
    ref_rec, ref_conv = {}, {}
    ref_rec[prompt_len] = R.rec[1].clone()
    ref_conv[prompt_len] = R.conv[1, :, : W - 1].clone()
    for t in range(prompt_len, total):
        ref_out[t] = decode(L, R, tq[t : t + 1], tg[t : t + 1], tb[t : t + 1], 1)[0]
        ref_rec[t + 1] = R.rec[1].clone()
        ref_conv[t + 1] = R.conv[1, :, : W - 1].clone()

    # Spec run.
    S = State()
    blocks = [2, 3, 4, 5, 6, 7]  # block_table[:, :K+1] in "none" mode
    prefill(L, S, tq[:prompt_len], tg[:prompt_len], tb[:prompt_len], blocks[0])
    c, num_acc = prompt_len, 1  # num_accepted_tokens = max(num_sampled, 1)
    bad = []
    gi = 0
    accepted_hist = []
    for step in range(n_steps):
        n_draft = K if rng.random() < full_k_prob else rng.randint(1, K)
        a = rng.randint(0, n_draft)  # accepted drafts
        rows = [c] + [c + i for i in range(1, a + 1)]  # true tokens
        q = [tq[c : c + 1 + a]]
        g = [tg[c : c + 1 + a]]
        b = [tb[c : c + 1 + a]]
        ng = n_draft - a
        q.append(gq[gi : gi + ng]); g.append(gg[gi : gi + ng]); b.append(gb[gi : gi + ng])
        gi += ng
        out = verify(L, S, torch.cat(q), torch.cat(g), torch.cat(b), blocks, num_acc)
        for r, pos in enumerate(rows):
            if not torch.equal(out[r], ref_out[pos]):
                bad.append(("out", step, r, (out[r].float() - ref_out[pos].float()).abs().max().item()))
        num_acc = a + 1
        c += a + 1
        accepted_hist.append((n_draft, a))
        # State the next step will read.
        rs = S.rec[blocks[num_acc - 1]]
        cs = S.conv[blocks[0], :, num_acc - 1 : num_acc - 1 + W - 1]
        if not torch.equal(rs, ref_rec[c]):
            bad.append(("rec", step, num_acc, (rs - ref_rec[c]).abs().max().item()))
        if not torch.equal(cs, ref_conv[c]):
            bad.append(("conv", step, num_acc, (cs.float() - ref_conv[c].float()).abs().max().item()))
    tail = None
    if tail_nonspec:
        # A plain decode (no drafts) right after the spec steps, as the GDN
        # builder would run it: non-spec path, state index block_table[:, 0].
        o = decode(L, S, tq[c : c + 1], tg[c : c + 1], tb[c : c + 1], blocks[0])[0]
        tail = (num_acc, (o.float() - ref_out[c].float()).abs().max().item(),
                torch.equal(o, ref_out[c]))
    return bad, accepted_hist, tail


def main():
    torch.manual_seed(0)
    failures = 0
    for seed, plen in [(1, 9), (2, 37), (3, 64), (4, 130), (5, 5)]:
        bad, hist, _ = run_case(seed, plen, n_steps=40)
        acc = sum(a for _, a in hist) / sum(n for n, _ in hist)
        print(f"seed {seed} prompt {plen}: 40 verify steps, draft acceptance {acc:.2f}, "
              f"partial-K steps {sum(n < K for n, _ in hist)}, mismatches {len(bad)}")
        for x in bad[:5]:
            print("   ", x)
        failures += len(bad)
    print("spec verify vs accepted-only:", "BIT-EXACT" if failures == 0 else f"{failures} MISMATCHES")

    # Latent hazard: non-spec decode after a spec step.
    rows = []
    for seed in range(10, 20):
        _, _, tail = run_case(seed, 17, n_steps=3, tail_nonspec=True)
        rows.append(tail)
    for num_acc, err, eq in rows:
        print(f"  non-spec decode after spec step with num_accepted={num_acc}: "
              f"max|out-ref|={err:.3e} exact={eq}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
