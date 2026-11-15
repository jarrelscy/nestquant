"""SM120 replacement for Inkling-2's tml_fa4 paged relative attention (SM100-only), adapted from the Inkling v1 SM120
Triton kernels (inkling-sm120 ops/triton_prefill_attention.py, triton_decode_attention.py).

Contract (= Inkling2FA4RelAttentionKernel): q [NT, H, D] bf16, paged K/V [NB, BLOCK, HKV, D] (strided views), the
sheared relative logits of attention_prologue [NT + 128, H, RE + 256] -> out [NT, H, D] fp32 (normalized), lse [H, NT]
fp32 natural log. Score = q.k * scale + rel[dist] for 0 <= dist < RE (dist = qpos - j), causal, local layers also
dist <= window_left. Sheared column of key j for in-request token i: j - (n_max - 10) * 128 with
n_max = ceil((past + min((i // 128 + 1) * 128, qlen)) / 128) (ops/attention._unshear_rel_logits); NaN padding = 0.

Rows of a program are (token, q head) pairs of one KV head (GQA packing), so decode (qlen 1) fills GQA rows per KV
head. KV is split over NSPLIT programs per row block; partials are merged by a small combine kernel."""
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, qs_ptr, sk_ptr, rel_ptr, out_ptr, lse_ptr, pm_ptr, pl_ptr, pa_ptr,
                 scale, NT, LS, stride_bt, stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh,
                 stride_rt, stride_rh,
                 H: tl.constexpr, HKV: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
                 BLOCK_M: tl.constexpr, BLOCK_KV: tl.constexpr, RE: tl.constexpr, RW: tl.constexpr,
                 WINDOW_LEFT: tl.constexpr, MAX_MB: tl.constexpr, NSPLIT: tl.constexpr):
    pid = tl.program_id(0)
    hk = tl.program_id(1)
    sp = tl.program_id(2)
    b = pid // MAX_MB
    mb = pid % MAX_MB
    qstart = tl.load(qs_ptr + b)
    qlen = tl.load(qs_ptr + b + 1) - qstart
    if mb * BLOCK_M >= qlen * GQA:
        return
    sk = tl.load(sk_ptr + b)
    past = sk - qlen
    rs = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    r_ok = rs < qlen * GQA
    ti = tl.where(r_ok, rs // GQA, qlen - 1)                 # in-request token
    h = hk * GQA + rs % GQA
    qtok = qstart + ti
    qpos = past + ti
    tile_end = tl.minimum((ti // 128 + 1) * 128, qlen)
    roff = ((past + tile_end + 127) // 128 - 10) * 128      # sheared column of key j = j - roff
    d = tl.arange(0, D)
    qrow = (qtok.to(tl.int64) * H + h) * D
    qt = tl.load(q_ptr + qrow[:, None] + d[None, :], mask=r_ok[:, None], other=0.0)

    t_lo = past + mb * BLOCK_M // GQA
    t_hi = past + tl.minimum((mb * BLOCK_M + BLOCK_M - 1) // GQA, qlen - 1)
    lo = 0
    if WINDOW_LEFT >= 0:
        lo = tl.maximum(t_lo - WINDOW_LEFT, 0) // BLOCK * BLOCK
    hi = t_hi + 1
    n = tl.cdiv(hi - lo, BLOCK_KV)
    per = tl.cdiv(n, NSPLIT)
    s_lo = lo + sp * per * BLOCK_KV
    s_hi = tl.minimum(hi, s_lo + per * BLOCK_KV)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    rbase = qtok.to(tl.int64) * stride_rt + h.to(tl.int64) * stride_rh
    for kk in tl.range(s_lo, s_hi, BLOCK_KV):
        js = kk + tl.arange(0, BLOCK_KV)
        jm = js < s_hi
        bid = tl.load(bt_ptr + b * stride_bt + js // BLOCK, mask=jm, other=0)
        koff = bid.to(tl.int64) * stride_kb + (js % BLOCK).to(tl.int64) * stride_kt + hk * stride_kh
        voff = bid.to(tl.int64) * stride_vb + (js % BLOCK).to(tl.int64) * stride_vt + hk * stride_vh
        kt = tl.load(k_ptr + koff[:, None] + d[None, :], mask=jm[:, None], other=0.0).to(tl.bfloat16)
        s = tl.dot(qt, tl.trans(kt)) * scale
        dist = qpos[:, None] - js[None, :]
        allow = jm[None, :] & (dist >= 0) & r_ok[:, None]
        if WINDOW_LEFT >= 0:
            allow = allow & (dist <= WINDOW_LEFT)
        col = js[None, :] - roff[:, None]
        bm = allow & (dist < RE) & (col >= 0) & (col < RW)
        bias = tl.load(rel_ptr + rbase[:, None] + col, mask=bm, other=0.0).to(tl.float32)
        bias = tl.where(bias == bias, bias, 0.0)
        s = tl.where(allow, s + bias, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_safe))
        p = tl.where(allow, tl.exp(s - m_safe[:, None]), 0.0)
        vt = tl.load(v_ptr + voff[:, None] + d[None, :], mask=jm[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vt)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    if NSPLIT == 1:
        o = acc / tl.maximum(l_i, 1e-38)[:, None]
        tl.store(out_ptr + qrow[:, None] + d[None, :], o, mask=r_ok[:, None])
        tl.store(lse_ptr + h.to(tl.int64) * LS + qtok, m_i + tl.log(l_i), mask=r_ok)
    else:
        prow = (sp * NT + qtok.to(tl.int64)) * H + h
        tl.store(pm_ptr + prow, m_i, mask=r_ok)
        tl.store(pl_ptr + prow, l_i, mask=r_ok)
        tl.store(pa_ptr + prow[:, None] * D + d[None, :], acc, mask=r_ok[:, None])


@triton.jit
def _combine_kernel(pm_ptr, pl_ptr, pa_ptr, out_ptr, lse_ptr, NT, LS, H: tl.constexpr, D: tl.constexpr,
                    NSPLIT: tl.constexpr):
    r = tl.program_id(0)                                     # (token, head) row
    t = r // H
    h = r % H
    d = tl.arange(0, D)
    m = tl.full((), float("-inf"), tl.float32)
    for s in tl.static_range(NSPLIT):
        m = tl.maximum(m, tl.load(pm_ptr + s * NT * H + r))
    l = tl.zeros((), tl.float32)
    acc = tl.zeros((D,), tl.float32)
    for s in tl.static_range(NSPLIT):
        ms = tl.load(pm_ptr + s * NT * H + r)
        w = tl.where(ms == float("-inf"), 0.0, tl.exp(ms - m))
        l += w * tl.load(pl_ptr + s * NT * H + r)
        acc += w * tl.load(pa_ptr + (s * NT * H + r) * D + d)
    tl.store(out_ptr + r * D + d, acc / tl.maximum(l, 1e-38))
    tl.store(lse_ptr + h * LS + t, m + tl.log(l))


_WS = {}


_CHECK = [int(__import__('os').environ.get('INK2_ATTN_CHECK', '0'))]


def _ws(dev, n):
    t = _WS.get(dev)
    if t is None or t.numel() < n:
        t = _WS[dev] = torch.empty(max(n, 1 << 20), dtype=torch.float32, device=dev)
    return t


class Ink2RelAttention:
    """Drop-in for ops.attention._INKLING2_FA4_REL_ATTENTION_KERNEL."""

    def register_warmup(self):
        pass

    def __call__(self, q, key_cache, value_cache, *, block_table, cache_seqlens, cu_seqlens_q, max_seqlen_q,
                 softmax_scale, window_size, sheared_bias, num_splits=1, use_scheduler=False, out, lse):
        NT, H, D = q.shape
        NB, BLOCK, HKV, _ = key_cache.shape
        B = cache_seqlens.shape[0]
        GQA = H // HKV
        RW = sheared_bias.shape[-1]
        RE = RW - 256
        assert q.is_contiguous() and out.is_contiguous() and key_cache.stride(-1) == 1 and sheared_bias.stride(-1) == 1
        rows = max_seqlen_q * GQA
        BM = 16 if rows <= 16 else 64
        max_mb = triton.cdiv(rows, BM)
        wl = window_size[0] if window_size[0] is not None and window_size[0] >= 0 else -1
        # split KV only for few row blocks (decode / verify on full layers)
        ns = 1
        if max_mb == 1 and wl < 0:
            ns = max(1, min(32, 188 // max(1, B * HKV)))
        if ns > 1:
            w = _ws(q.device, ns * NT * H * (D + 2))
            pm = w[:ns * NT * H]
            pl = w[ns * NT * H:2 * ns * NT * H]
            pa = w[2 * ns * NT * H:ns * NT * H * (D + 2)]
        else:
            pm = pl = pa = out
        grid = (B * max_mb, HKV, ns)
        _attn_kernel[grid](q, key_cache, value_cache, block_table, cu_seqlens_q, cache_seqlens, sheared_bias, out, lse,
                           pm, pl, pa, softmax_scale, NT, lse.stride(0), block_table.stride(0),
                           key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
                           value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
                           sheared_bias.stride(0), sheared_bias.stride(1),
                           H=H, HKV=HKV, GQA=GQA, D=D, BLOCK=BLOCK, BLOCK_M=BM, BLOCK_KV=64, RE=RE, RW=RW,
                           WINDOW_LEFT=wl, MAX_MB=max_mb, NSPLIT=ns, num_warps=4, num_stages=2)
        if ns > 1:
            _combine_kernel[(NT * H,)](pm, pl, pa, out, lse, NT, lse.stride(0), H=H, D=D, NSPLIT=ns, num_warps=1)
        if _CHECK[0] > 0:                                # INK2_ATTN_CHECK=n: compare the first n calls with reference()
            _CHECK[0] -= 1
            ro, rl = reference(q, key_cache, value_cache, block_table, cache_seqlens, cu_seqlens_q, softmax_scale,
                               window_size, sheared_bias)
            e = ((out.float() - ro).norm() / ro.norm().clamp_min(1e-9)).item()
            el = (lse.float() - rl).abs().max().item()
            import logging
            logging.getLogger('vllm').warning('ink2 attn check NT %d B %d wl %d ns %d: |ref| %.3g out rel %.2e lse max abs %.2e',
                                              NT, B, wl, ns, ro.norm().item(), e, el)
        return out


def reference(q, key_cache, value_cache, block_table, cache_seqlens, cu_seqlens_q, softmax_scale, window_size,
              sheared_bias):
    """torch reference (slow) via ops.attention._unshear_rel_logits semantics"""
    NT, H, D = q.shape
    _, BLOCK, HKV, _ = key_cache.shape
    GQA = H // HKV
    RE = sheared_bias.shape[-1] - 256
    out = torch.zeros(NT, H, D, dtype=torch.float32, device=q.device)
    lse = torch.zeros(H, NT, dtype=torch.float32, device=q.device)
    for b in range(cache_seqlens.shape[0]):
        a, e = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
        ql, sk = e - a, int(cache_seqlens[b])
        past = sk - ql
        js = torch.arange(sk, device=q.device)
        blk = block_table[b, js // BLOCK].long()
        K = key_cache[blk, js % BLOCK].float()                  # [sk, HKV, D]
        V = value_cache[blk, js % BLOCK].float()
        for i in range(ql):
            pos = past + i
            tile_end = min((i // 128 + 1) * 128, ql)
            off = ((past + tile_end + 127) // 128 - 10) * 128
            qi = q[a + i].float()                               # [H, D]
            s = torch.einsum('hd,jhd->hj', qi, K.repeat_interleave(GQA, 1)) * softmax_scale
            dist = pos - js
            col = js - off
            ok = (dist >= 0) & (dist < RE) & (col >= 0) & (col < RE + 256)
            bias = torch.zeros(H, sk, device=q.device)
            bias[:, ok] = torch.nan_to_num(sheared_bias[a + i][:, col[ok]].float(), nan=0.0)
            allow = dist >= 0
            if window_size[0] is not None and window_size[0] >= 0:
                allow &= dist <= window_size[0]
            s = torch.where(allow[None], s + bias, float('-inf'))
            lse[:, a + i] = torch.logsumexp(s, 1)
            out[a + i] = torch.einsum('hj,jhd->hd', torch.softmax(s, 1), V.repeat_interleave(GQA, 1))
    return out, lse
