"""Fused prefill MoE kernels for the Ergo NQ routed experts (ERGO_PF_IMPL=fused; default off until gated).

Same math as ergo_nq.prefill_rows (per routed expert e, rows = its route rows, this rank's I = 1024 columns):
  u  = Had(Had(x * su_u) Qu^T) * sv_u + (x Vu^T) Uu          Uu = U2u + [lv4] U4u
  a  = relu(u)^2
  y  = Had(Had(a * su_d) Qd^T) * sv_o + (a Vd^T) Ud          Ud = U2d + [lv4] U4d
with Q* the pf_decode'd fp16 weights (rotated domain) and Had = blockwise WHT128. Instead of ~20 elementwise fp32
passes over [rows, H] per group, three Triton kernels per expert group:
  _prep_up : xs = fp16(Had(x[tok] * su_u) / s1) with an exact power-of-two row scale s1 (bounded from max|x| max|su|)
  _up      : grouped GEMM xs @ Qu^T; epilogue *s1 -> Had -> *sv_u -> + z Uu -> relu^2 -> (a Vd^T partials) ->
             Had(a * su_d) (fp32) + per-128-block row amax
  _down    : grouped GEMM fp16(hr / s2) @ Qd^T; epilogue *s2 -> Had -> *sv_o -> + zd Ud -> bf16 route rows
Hadamards in the epilogues are tensor-core dots of the fp16-rounded block (exact power-of-two row scale, max in
[2^14, 2^15)) against the +-1 matrix: the same 10-bit mantissa rounding as the TF32 Hadamards of the gmm path.
"""
import os
import torch, triton, triton.language as tl

RSQ = 0.08838834764831845           # 1 / sqrt(128)


@triton.jit
def _p2(m):
    """exact power of two <= m (m > 0 normal fp32)"""
    b = tl.cast(tl.maximum(m, 1e-30), tl.int32, bitcast=True) & 0x7F800000
    return tl.cast(b, tl.float32, bitcast=True)


@triton.jit
def _had(v, HP):
    """rows of v fp32 [BM, 128] -> Had128 (normalised) fp32; HP = +-1 fp16 [128, 128]"""
    s = _p2(tl.max(tl.abs(v), 1)) * 6.103515625e-05          # 2^-14: |v| / s in [2^14, 2^15)
    q = (v / s[:, None]).to(tl.float16)
    return tl.dot(q, HP) * (s * 0.08838834764831845)[:, None]


@triton.jit
def _prep_up(X, TOK, EG, SC, AMX, SUMAX, HP, XS, S1, n, sxt, scw, H: tl.constexpr, BM: tl.constexpr,
             SMALL: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM); msk = rm < n
    tok = tl.load(TOK + rm, mask=msk, other=0).to(tl.int64)
    e = tl.load(EG + rm, mask=msk, other=0).to(tl.int64)
    bnd = tl.load(AMX + tok, mask=msk, other=1.0) * tl.load(SUMAX + e, mask=msk, other=1.0) * 11.3137085
    if SMALL:
        s1 = _p2(bnd) * 16.0                                   # |Had(x su)| / s1 < 1/8 (fp16 GEMM output cannot overflow)
    else:
        s1 = _p2(bnd) * 0.0009765625                           # |Had(x su)| / s1 < 2^11
    tl.store(S1 + rm, s1, mask=msk)
    c = tl.arange(0, 128)
    hp = tl.load(HP + c[:, None] * 128 + c[None, :])
    rml = rm.to(tl.int64)
    for kb in range(0, H, 128):
        xv = tl.load(X + tok[:, None] * sxt + kb + c[None, :], mask=msk[:, None], other=0.).to(tl.float32)
        su = tl.load(SC + e[:, None] * scw + kb + c[None, :], mask=msk[:, None], other=0.).to(tl.float32)
        v = _had(xv * su, hp)
        tl.store(XS + rml[:, None] * H + kb + c[None, :], (v / s1[:, None]).to(tl.float16), mask=msk[:, None])


@triton.jit
def _up(XS, W, TJ, TM0, TM1, GE, S1, SC, ZA, LRP, L4, HP, HR, AMB, ZDP, TOK,
        scw, lrw, zaw, H: tl.constexpr, I: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
        SA=None, SW=None, F8: tl.constexpr = False):
    NB: tl.constexpr = I // 128
    pid = tl.program_id(0)
    pm = pid // NB; pn = pid % NB
    j = tl.load(TJ + pm).to(tl.int64); m0 = tl.load(TM0 + pm); m1 = tl.load(TM1 + pm)
    rm = m0 + tl.arange(0, BM); msk = rm < m1; rml = rm.to(tl.int64)
    rn = pn * 128 + tl.arange(0, 128); rk = tl.arange(0, BK)
    a_p = XS + rml[:, None] * H + rk[None, :]
    w_p = W + j * (I * H) + rn[None, :].to(tl.int64) * H + rk[:, None]
    acc = tl.zeros((BM, 128), dtype=tl.float32)
    for k in range(0, H, BK):
        a = tl.load(a_p, mask=msk[:, None], other=0.); b = tl.load(w_p)
        acc = tl.dot(a, b, acc)
        a_p += BK; w_p += BK
    if F8:                                         # fp8 operands: per-row activation scale x per-output-row weight scale
        acc = acc * tl.load(SA + rm, mask=msk, other=0.0)[:, None] * tl.load(SW + j * I + rn)[None, :]
    c = tl.arange(0, 128)
    hp = tl.load(HP + c[:, None] * 128 + c[None, :])
    acc = acc * tl.load(S1 + rm, mask=msk, other=1.0)[:, None]
    e = tl.load(GE + j).to(tl.int64)
    acc = _had(acc, hp) * tl.load(SC + e * scw + H + rn).to(tl.float32)[None, :]
    tok = tl.load(TOK + rm, mask=msk, other=0).to(tl.int64)
    l4 = tl.load(L4 + e)
    lb = LRP + e * 4 * lrw
    for kk in tl.static_range(4):
        z = tl.load(ZA + tok * zaw + e * 4 + kk, mask=msk, other=0.)
        uu = tl.load(lb + kk * lrw + H + rn).to(tl.float32) + l4 * tl.load(lb + kk * lrw + H + I + rn).to(tl.float32)
        acc += z[:, None] * uu[None, :]
    acc = tl.maximum(acc, 0.)
    acc = acc * acc
    for kk in tl.static_range(4):
        vd = tl.load(lb + kk * lrw + H + 2 * I + rn).to(tl.float32)
        tl.store(ZDP + rml * (NB * 4) + pn * 4 + kk, tl.sum(acc * vd[None, :], 1), mask=msk)
    hr = _had(acc * tl.load(SC + e * scw + H + I + rn).to(tl.float32)[None, :], hp)
    tl.store(HR + rml[:, None] * I + rn[None, :], hr, mask=msk[:, None])
    tl.store(AMB + rml * NB + pn, tl.max(tl.abs(hr), 1), mask=msk)


@triton.jit
def _down(A, W, TJ, TM0, TM1, GE, S2, SC, ZD, LRP, L4, HP, OUT, so,
          scw, lrw, H: tl.constexpr, I: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
          SA=None, SW=None, F8: tl.constexpr = False):
    NB: tl.constexpr = H // 128
    pid = tl.program_id(0)
    pm = pid // NB; pn = pid % NB
    j = tl.load(TJ + pm).to(tl.int64); m0 = tl.load(TM0 + pm); m1 = tl.load(TM1 + pm)
    rm = m0 + tl.arange(0, BM); msk = rm < m1; rml = rm.to(tl.int64)
    rn = pn * 128 + tl.arange(0, 128); rk = tl.arange(0, BK)
    a_p = A + rml[:, None] * I + rk[None, :]
    w_p = W + j * (H * I) + rn[None, :].to(tl.int64) * I + rk[:, None]
    acc = tl.zeros((BM, 128), dtype=tl.float32)
    for k in range(0, I, BK):
        a = tl.load(a_p, mask=msk[:, None], other=0.); b = tl.load(w_p)
        acc = tl.dot(a, b, acc)
        a_p += BK; w_p += BK
    if F8:
        acc = acc * tl.load(SA + rm, mask=msk, other=0.0)[:, None] * tl.load(SW + j * H + rn)[None, :]
    c = tl.arange(0, 128)
    hp = tl.load(HP + c[:, None] * 128 + c[None, :])
    acc = acc * tl.load(S2 + rm, mask=msk, other=1.0)[:, None]
    e = tl.load(GE + j).to(tl.int64)
    acc = _had(acc, hp) * tl.load(SC + e * scw + H + 2 * I + rn).to(tl.float32)[None, :]
    l4 = tl.load(L4 + e)
    lb = LRP + e * 4 * lrw
    for kk in tl.static_range(4):
        z = tl.load(ZD + rml * 4 + kk, mask=msk, other=0.)
        ud = tl.load(lb + kk * lrw + H + 3 * I + rn).to(tl.float32) + l4 * tl.load(lb + kk * lrw + 2 * H + 3 * I + rn).to(tl.float32)
        acc += z[:, None] * ud[None, :]
    tl.store(OUT + rml[:, None] * so + rn[None, :], acc.to(OUT.dtype.element_ty), mask=msk[:, None])


@triton.jit
def _up_epi(U, TJ, TM0, TM1, GE, S1, SC, ZA, LRP, L4, HP, HR, AMB, ZDP, TOK,
            scw, lrw, zaw, H: tl.constexpr, I: tl.constexpr, BM: tl.constexpr):
    """the _up epilogue on a precomputed fp16 GEMM output U [n, I] (ERGO_PFF_GEMM=cublas)"""
    NB: tl.constexpr = I // 128
    pid = tl.program_id(0)
    pm = pid // NB; pn = pid % NB
    j = tl.load(TJ + pm).to(tl.int64); m0 = tl.load(TM0 + pm); m1 = tl.load(TM1 + pm)
    rm = m0 + tl.arange(0, BM); msk = rm < m1; rml = rm.to(tl.int64)
    rn = pn * 128 + tl.arange(0, 128)
    acc = tl.load(U + rml[:, None] * I + rn[None, :], mask=msk[:, None], other=0.).to(tl.float32)
    c = tl.arange(0, 128)
    hp = tl.load(HP + c[:, None] * 128 + c[None, :])
    acc = acc * tl.load(S1 + rm, mask=msk, other=1.0)[:, None]
    e = tl.load(GE + j).to(tl.int64)
    acc = _had(acc, hp) * tl.load(SC + e * scw + H + rn).to(tl.float32)[None, :]
    tok = tl.load(TOK + rm, mask=msk, other=0).to(tl.int64)
    l4 = tl.load(L4 + e)
    lb = LRP + e * 4 * lrw
    for kk in tl.static_range(4):
        z = tl.load(ZA + tok * zaw + e * 4 + kk, mask=msk, other=0.)
        uu = tl.load(lb + kk * lrw + H + rn).to(tl.float32) + l4 * tl.load(lb + kk * lrw + H + I + rn).to(tl.float32)
        acc += z[:, None] * uu[None, :]
    acc = tl.maximum(acc, 0.)
    acc = acc * acc
    for kk in tl.static_range(4):
        vd = tl.load(lb + kk * lrw + H + 2 * I + rn).to(tl.float32)
        tl.store(ZDP + rml * (NB * 4) + pn * 4 + kk, tl.sum(acc * vd[None, :], 1), mask=msk)
    hr = _had(acc * tl.load(SC + e * scw + H + I + rn).to(tl.float32)[None, :], hp)
    tl.store(HR + rml[:, None] * I + rn[None, :], hr, mask=msk[:, None])
    tl.store(AMB + rml * NB + pn, tl.max(tl.abs(hr), 1), mask=msk)


@triton.jit
def _down_epi(Y, TJ, TM0, TM1, GE, S2, SC, ZD, LRP, L4, HP, OUT, so,
              scw, lrw, H: tl.constexpr, I: tl.constexpr, BM: tl.constexpr):
    """the _down epilogue on a precomputed fp16 GEMM output Y [n, H] (ERGO_PFF_GEMM=cublas)"""
    NB: tl.constexpr = H // 128
    pid = tl.program_id(0)
    pm = pid // NB; pn = pid % NB
    j = tl.load(TJ + pm).to(tl.int64); m0 = tl.load(TM0 + pm); m1 = tl.load(TM1 + pm)
    rm = m0 + tl.arange(0, BM); msk = rm < m1; rml = rm.to(tl.int64)
    rn = pn * 128 + tl.arange(0, 128)
    acc = tl.load(Y + rml[:, None] * H + rn[None, :], mask=msk[:, None], other=0.).to(tl.float32)
    c = tl.arange(0, 128)
    hp = tl.load(HP + c[:, None] * 128 + c[None, :])
    acc = acc * tl.load(S2 + rm, mask=msk, other=1.0)[:, None]
    e = tl.load(GE + j).to(tl.int64)
    acc = _had(acc, hp) * tl.load(SC + e * scw + H + 2 * I + rn).to(tl.float32)[None, :]
    l4 = tl.load(L4 + e)
    lb = LRP + e * 4 * lrw
    for kk in tl.static_range(4):
        z = tl.load(ZD + rml * 4 + kk, mask=msk, other=0.)
        ud = tl.load(lb + kk * lrw + H + 3 * I + rn).to(tl.float32) + l4 * tl.load(lb + kk * lrw + 2 * H + 3 * I + rn).to(tl.float32)
        acc += z[:, None] * ud[None, :]
    tl.store(OUT + rml[:, None] * so + rn[None, :], acc.to(OUT.dtype.element_ty), mask=msk[:, None])


@triton.jit
def _mid(HR, AMB, ZDP, A16, S2, ZD, n, I: tl.constexpr, BM: tl.constexpr):
    """s2 = 16 p2(row amax) (= the reference's exact scale), A16 = fp16(hr / s2), zd = sum of the 8 block partials"""
    NB: tl.constexpr = I // 128
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM); msk = rm < n; rml = rm.to(tl.int64)
    b = tl.arange(0, NB)
    am = tl.max(tl.load(AMB + rml[:, None] * NB + b[None, :], mask=msk[:, None], other=0.), 1)
    s2 = _p2(am) * 16.0
    tl.store(S2 + rm, s2, mask=msk)
    k4 = tl.arange(0, 4)
    zp = tl.load(ZDP + rml[:, None, None] * (NB * 4) + b[None, :, None] * 4 + k4[None, None, :], mask=msk[:, None, None], other=0.)
    tl.store(ZD + rml[:, None] * 4 + k4[None, :], tl.sum(zp, 1), mask=msk[:, None])
    c = tl.arange(0, 128)
    for kb in range(0, I, 128):
        v = tl.load(HR + rml[:, None] * I + kb + c[None, :], mask=msk[:, None], other=0.)
        tl.store(A16 + rml[:, None] * I + kb + c[None, :], (v / s2[:, None]).to(tl.float16), mask=msk[:, None])


@triton.jit
def _lrpad(LR, LR4, O2, O4, RU, RD, P, H: tl.constexpr, I: tl.constexpr):
    """ly.lr / ly.lr4 (ragged, GPU-resident) -> P [NE, 4, 3H+3I] fp16 = Vu | U2u | U4u | Vd | U2d | U4d, zero beyond
    each expert's rank (= Layer.lrpad, without the per-layer 56 MB host upload)"""
    e = tl.program_id(0).to(tl.int64); k = tl.program_id(1).to(tl.int64); sg = tl.program_id(2)
    o2 = tl.load(O2 + e); o4 = tl.load(O4 + e); ru = tl.load(RU + e); rd = tl.load(RD + e)
    w = tl.where((sg == 0) | (sg >= 4), H, I)
    d = tl.where(sg == 0, 0, tl.where(sg == 1, H, tl.where(sg == 2, H + I, tl.where(sg == 3, H + 2 * I,
        tl.where(sg == 4, H + 3 * I, 2 * H + 3 * I)))))
    so = tl.where(sg == 0, o2 + k * H, tl.where(sg == 1, o2 + ru * H + k * I, tl.where(sg == 2, o4 + k * I,
         tl.where(sg == 3, o2 + ru * (H + I) + k * I, tl.where(sg == 4, o2 + ru * (H + I) + rd * I + k * H,
         o4 + ru * I + k * H)))))
    r = tl.where(sg < 3, ru, rd)
    use4 = (sg == 2) | (sg == 5)
    dst = P + (e * 4 + k) * (3 * H + 3 * I) + d
    c = tl.arange(0, 1024)
    for j in range(0, H, 1024):
        mw = j + c < w
        ml = mw & (k < r)
        v = tl.load(LR + so + j + c, mask=ml & (use4 == 0), other=0.) + tl.load(LR4 + so + j + c, mask=ml & use4, other=0.)
        tl.store(dst + j + c, v, mask=mw)


def lrpad_dev(ly, out, H, I):
    """device padded low-rank factors from the layer's resident ragged buffers (out [NE, 4, 3H+3I] fp16)"""
    dev = out.device
    m = getattr(ly, "_pff_meta", None)
    if m is None or m[0].device != dev:
        m = ly._pff_meta = tuple(t.to(dev) for t in (ly.lr_off, ly.lr4_off, ly.ru, ly.rd))
    _lrpad[(out.shape[0], 4, 6)](ly.lr, ly.lr4, m[0], m[1], m[2], m[3], out, H=H, I=I, num_warps=4)
    return out


_HP = {}


def hpm1(dev):
    k = str(dev)
    if k not in _HP:
        Hm = torch.ones(1, 1)
        while Hm.shape[0] < 128:
            Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
        _HP[k] = Hm.half().contiguous().to(dev)
    return _HP[k]


class Cfg:
    import os as _os
    PREP_BM = 32
    UP_BM, UP_BK, UP_W, UP_S = (int(v) for v in _os.environ.get("ERGO_PFF_UP", "64,64,4,3").split(","))
    DN_BM, DN_BK, DN_W, DN_S = (int(v) for v in _os.environ.get("ERGO_PFF_DN", "64,64,4,3").split(","))


def tile_lists(cnt, groups, BM):
    """per group: (int32 [3, ntiles] host: local expert j, row0, row1 within the group's rows)"""
    out = []
    for grp in groups:
        tj, t0, t1 = [], [], []; u = 0
        for j, e in enumerate(grp):
            v = u + cnt[e]
            for m in range(u, v, BM):
                tj.append(j); t0.append(m); t1.append(min(v, m + BM))
            u = v
        out.append((tj, t0, t1))
    return out


def seg_tiles(sgroups, BM):
    """tile_lists over segment groups: per group (local segment j, row0, row1) within the group's rows"""
    out = []
    for grp in sgroups:
        tj, t0, t1 = [], [], []; u = 0
        for j, (_, _, m) in enumerate(grp):
            v = u + m
            for r in range(u, v, BM):
                tj.append(j); t0.append(r); t1.append(min(v, r + BM))
            u = v
        out.append((tj, t0, t1))
    return out


@triton.jit
def _q8_rows(X, Y, S, n, K: tl.constexpr, BK: tl.constexpr):
    """fp16 rows [n, K] -> e4m3 rows + fp32 row scale (amax / 448); one program per row"""
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BK)
    m = tl.zeros((BK,), dtype=tl.float32)
    for k in range(0, K, BK):
        m = tl.maximum(m, tl.abs(tl.load(X + r * K + k + c).to(tl.float32)))
    sc = tl.maximum(tl.max(m, 0), 1e-30) / 448.0
    for k in range(0, K, BK):
        v = tl.load(X + r * K + k + c).to(tl.float32) / sc
        tl.store(Y + r * K + k + c, v.to(tl.float8e4nv))
    tl.store(S + r, sc)


def q8_rows(x2d, out=None, sc=None):
    n, K = x2d.shape
    out = torch.empty(n, K, dtype=torch.float8_e4m3fn, device=x2d.device) if out is None else out
    sc = torch.empty(n, dtype=torch.float32, device=x2d.device) if sc is None else sc
    if n:
        _q8_rows[(n,)](x2d, out, sc, n, K=K, BK=1024 if K >= 1024 else K, num_warps=4)
    return out, sc


@triton.jit
def _wfin(NR, W, SH, RS, SC, OUT, Hc: tl.constexpr, TOPK: tl.constexpr, BN: tl.constexpr):
    """window-MoE finalize of one token row block: bf16( bf16(sum_k nr_k w_k) + bf16(sh * rstd * sc) )"""
    r = tl.program_id(0).to(tl.int64); c = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        acc = acc + tl.load(NR + (r * TOPK + k) * Hc + c).to(tl.float32) * tl.load(W + r * TOPK + k)
    out = acc.to(tl.bfloat16).to(tl.float32)
    sn = (tl.load(SH + r * Hc + c).to(tl.float32) * tl.load(RS + r)) * tl.load(SC + c)
    tl.store(OUT + r * Hc + c, (out + sn.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16))


def wfin(nr3, w, sh, rstd, sc, out):
    """nr3 [n, TOPK, Hc] bf16, w [n, TOPK] f32, sh [n, Hc] bf16, rstd [n] f32, sc [Hc] f32 -> out [n, Hc] bf16"""
    n, K, Hc = nr3.shape
    BN = 1024 if Hc % 1024 == 0 else Hc
    _wfin[(n, Hc // BN)](nr3, w, sh, rstd, sc, out, Hc=Hc, TOPK=K, BN=BN, num_warps=4)
    return out


_GEMM = ["triton"]                               # expert GEMM backend of the current call (ERGO_PFF_GEMM / knob pff_gemm)


def run_group(x, sxt, tok, eg, ge, n, Wa, Wd, tiles_up, nt_up, tiles_dn, nt_dn, sc_all, amx, sumax, z_all, lrp, l4f,
              out, ws, H, I, prof=None):
    """one expert group: n route rows (expert-sorted; tok/eg int32 [n]); writes bf16 rows into out[:n] (row stride
    out.stride(0)). ws: dict of scratch tensors sized for the largest group."""
    dev = x.device; HP = hpm1(dev); C = Cfg
    scw, lrw = sc_all.stride(0), lrp.stride(1)
    xs, s1, hr, amb, zdp, a16, s2, zd = (ws[k] for k in ("xs", "s1", "hr", "amb", "zdp", "a16", "s2", "zd"))
    evs = []

    def mark():
        if prof is not None:
            e = torch.cuda.Event(enable_timing=True); e.record(); evs.append(e)
    mark()
    cub = _GEMM[0] == "cublas"
    _prep_up[(triton.cdiv(n, C.PREP_BM),)](x, tok, eg, sc_all, amx, sumax, HP, xs, s1, n, sxt, scw, H=H, BM=C.PREP_BM,
                                          SMALL=cub, num_warps=4)
    if cub:
        # per-expert cuBLAS fp16 GEMMs (fp32 accumulate, fp16 out: inputs scaled into [-1/8, 1/8)), epilogues as tile kernels
        segs = ws["segs"]; u16 = ws["u16"]; y16 = ws["y16"]
        mark()
        for j, a_, b_ in segs:
            if b_ > a_:
                torch.mm(xs[a_:b_], Wa[j].t(), out=u16[a_:b_])
        _up_epi[(nt_up * (I // 128),)](u16, tiles_up[0], tiles_up[1], tiles_up[2], ge, s1, sc_all, z_all, lrp, l4f, HP,
                                        hr, amb, zdp, tok, scw, lrw, z_all.stride(0), H=H, I=I, BM=C.UP_BM, num_warps=4)
        mark()
        _mid[(triton.cdiv(n, 32),)](hr, amb, zdp, a16, s2, zd, n, I=I, BM=32, num_warps=4)
        mark()
        for j, a_, b_ in segs:
            if b_ > a_:
                torch.mm(a16[a_:b_], Wd[j].t(), out=y16[a_:b_])
        _down_epi[(nt_dn * (H // 128),)](y16, tiles_dn[0], tiles_dn[1], tiles_dn[2], ge, s2, sc_all, zd, lrp, l4f, HP,
                                          out, out.stride(0), scw, lrw, H=H, I=I, BM=C.DN_BM, num_warps=4)
        mark()
        if prof is not None:
            for k, a_, b_ in (("k_prep", 0, 1), ("k_up", 1, 2), ("k_mid", 2, 3), ("k_down", 3, 4)):
                prof.setdefault(k, []).append((evs[a_], evs[b_]))
        return
    mark()
    if _GEMM[0] == "fp8":                          # experimental: e4m3 operands, per-row scales (KL gate needed)
        G_ = Wa.shape[0]
        if "wa8" not in ws or ws["wa8"].shape[0] != G_ * I:
            ws["wa8"] = torch.empty(G_ * I, H, dtype=torch.float8_e4m3fn, device=dev); ws["swa"] = torch.empty(G_ * I, device=dev)
            ws["wd8"] = torch.empty(G_ * H, I, dtype=torch.float8_e4m3fn, device=dev); ws["swd"] = torch.empty(G_ * H, device=dev)
            ws["x8"] = torch.empty(xs.shape[0], H, dtype=torch.float8_e4m3fn, device=dev); ws["sx"] = torch.empty(xs.shape[0], device=dev)
            ws["a8"] = torch.empty(a16.shape[0], I, dtype=torch.float8_e4m3fn, device=dev); ws["sa"] = torch.empty(a16.shape[0], device=dev)
        q8_rows(Wa.view(-1, H), ws["wa8"], ws["swa"]); q8_rows(Wd.view(-1, I), ws["wd8"], ws["swd"])
        q8_rows(xs[:n], ws["x8"][:n], ws["sx"][:n])
        _up[(nt_up * (I // 128),)](ws["x8"], ws["wa8"], tiles_up[0], tiles_up[1], tiles_up[2], ge, s1, sc_all, z_all, lrp, l4f,
                                    HP, hr, amb, zdp, tok, scw, lrw, z_all.stride(0), H=H, I=I, BM=C.UP_BM, BK=max(C.UP_BK, 64),
                                    GM=1, SA=ws["sx"], SW=ws["swa"], F8=True, num_warps=C.UP_W, num_stages=C.UP_S)
        mark()
        _mid[(triton.cdiv(n, 32),)](hr, amb, zdp, a16, s2, zd, n, I=I, BM=32, num_warps=4)
        q8_rows(a16[:n], ws["a8"][:n], ws["sa"][:n])
        mark()
        _down[(nt_dn * (H // 128),)](ws["a8"], ws["wd8"], tiles_dn[0], tiles_dn[1], tiles_dn[2], ge, s2, sc_all, zd, lrp, l4f, HP,
                                      out, out.stride(0), scw, lrw, H=H, I=I, BM=C.DN_BM, BK=max(C.DN_BK, 64),
                                      SA=ws["sa"], SW=ws["swd"], F8=True, num_warps=C.DN_W, num_stages=C.DN_S)
        mark()
    else:
        _up[(nt_up * (I // 128),)](xs, Wa, tiles_up[0], tiles_up[1], tiles_up[2], ge, s1, sc_all, z_all, lrp, l4f, HP,
                                    hr, amb, zdp, tok, scw, lrw, z_all.stride(0), H=H, I=I, BM=C.UP_BM, BK=C.UP_BK, GM=1,
                                    num_warps=C.UP_W, num_stages=C.UP_S)
        mark()
        _mid[(triton.cdiv(n, 32),)](hr, amb, zdp, a16, s2, zd, n, I=I, BM=32, num_warps=4)
        mark()
        _down[(nt_dn * (H // 128),)](a16, Wd, tiles_dn[0], tiles_dn[1], tiles_dn[2], ge, s2, sc_all, zd, lrp, l4f, HP,
                                      out, out.stride(0), scw, lrw, H=H, I=I, BM=C.DN_BM, BK=C.DN_BK,
                                      num_warps=C.DN_W, num_stages=C.DN_S)
        mark()
    if prof is not None:
        for k, a_, b_ in (("k_prep", 0, 1), ("k_up", 1, 2), ("k_mid", 2, 3), ("k_down", 3, 4)):
            prof.setdefault(k, []).append((evs[a_], evs[b_]))


def workspace(R, H, I, dev, alloc=None):
    f32 = torch.float32
    A = alloc or (lambda shape, dt: torch.empty(shape, dtype=dt, device=dev))
    return dict(xs=A((R, H), torch.float16), s1=A((R,), f32), hr=A((R, I), f32), amb=A((R, I // 128), f32),
                zdp=A((R, I // 128 * 4), f32), a16=A((R, I), torch.float16), s2=A((R,), f32), zd=A((R, 4), f32))


def ws_row_bytes(H, I):
    """workspace + ybuf bytes per group row (window carve sizing)"""
    return H * 2 + 4 + I * 4 + I // 128 * 4 + I // 128 * 16 + I * 2 + 4 + 16 + H * 2


def segment_groups(cnt, G, rmax):
    """expert-sorted rows -> groups of (expert, row offset within the expert, rows) segments: <= G segments and <=
    rmax rows per group (an expert with more than rmax rows is split into several segments). Window-scale MoE calls
    (all K sub-chunks' routes at once) keep the scratch at rmax rows instead of the largest expert group."""
    groups, cur, n = [], [], 0
    for e, c in enumerate(cnt):
        o = 0
        while o < c:
            m = min(c - o, rmax)
            if cur and (len(cur) >= G or n + m > rmax):
                groups.append(cur); cur, n = [], 0
            cur.append((e, o, m)); n += m; o += m
    if cur:
        groups.append(cur)
    return groups


def prefill_rows_fused(EN, ly, table_host_lv, x, ids, Wa, Wd, sink, table=None, lrp=None, prof=None, rmax=None):
    """Drop-in for ergo_nq.prefill_rows_gmm (EN = the ergo_nq module): sink(route_idx, bf16 rows [n, H]) per group.
    lrp: device copy of ly.lrpad [NE, 4, 3H+3I] fp16. prof: optional dict name -> list of (start, end) cuda events."""
    import numpy as np
    NE, TOPK, H, I = EN.NE, EN.TOPK, EN.H, EN.I
    import os
    _GEMM[0] = EN._knob("pff_gemm", os.environ.get("ERGO_PFF_GEMM", "triton"))   # runtime knob (idle only)
    for nm, ev in (("UP", "ERGO_PFF_UP"), ("DN", "ERGO_PFF_DN")):                 # tile knobs pff_up / pff_dn "BM,BK,W,S"
        v = EN._knob("pff_" + nm.lower(), os.environ.get(ev, "64,64,4,3"))
        bm, bk, w_, st_ = (int(t) for t in v.split(","))
        setattr(Cfg, nm + "_BM", bm); setattr(Cfg, nm + "_BK", bk); setattr(Cfg, nm + "_W", w_); setattr(Cfg, nm + "_S", st_)
    T = x.shape[0]; dev = x.device; G = Wa.shape[0]
    table = ly.table if table is None else table
    x = x.contiguous()
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    cnt = torch.bincount(flat, minlength=NE).cpu().tolist()
    start = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    if rmax:                                     # window scale: segment groups, scratch bounded by rmax rows
        sgroups = segment_groups(cnt, G, rmax)
    else:                                        # (identical to the per-expert groups below)
        exl = [e for e in range(NE) if cnt[e]]
        sgroups = [[(e, 0, cnt[e]) for e in exl[i:i + G]] for i in range(0, len(exl), G)]
    groups = [[e for e, _, _ in g] for g in sgroups]
    lv_t = torch.as_tensor(np.asarray(table_host_lv, np.int64), device=dev)
    is4 = (lv_t == 4)
    sc_all = torch.where(is4[:, None], ly.sc[4], ly.sc[2]).contiguous()          # [NE, 2H+2I] fp16
    l4f = is4.float()
    sumax = sc_all[:, :H].abs().amax(1).float()
    amx = torch.cat([x[r0:r0 + 8192].abs().amax(1) for r0 in range(0, T, 8192)]).float()   # no [T, H] abs transient
                                                                                              # (1 GiB at a 64K window)
    tf0 = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = True
    VuT = lrp[:, :, :H].reshape(NE * 4, H).float().t()
    z_all = EN._palloc((T, NE * 4), torch.float32, dev)                           # [T, NE*4] = x Vu^T (TF32)
    for r0 in range(0, T, 2048):                                                  # no [T, H] fp32 copy of x
        torch.mm(x[r0:r0 + 2048].float(), VuT, out=z_all[r0:r0 + 2048])
    torch.backends.cuda.matmul.allow_tf32 = tf0
    tok_all = (order // TOPK).to(torch.int32)
    eg_all = flat[order].to(torch.int32)
    gex = torch.tensor([e for g in groups for e in g], dtype=torch.int32, device=dev)
    goff = np.cumsum([0] + [len(g) for g in groups])
    C = Cfg
    tu, td = seg_tiles(sgroups, C.UP_BM), seg_tiles(sgroups, C.DN_BM)
    # all tile lists in one upload: [3, total] + offsets
    ou, od = np.cumsum([0] + [len(t[0]) for t in tu]), np.cumsum([0] + [len(t[0]) for t in td])
    cat = lambda ts: [sum((t[i] for t in ts), []) for i in range(3)]
    tl_all = torch.tensor([a + b for a, b in zip(cat(tu), cat(td))], dtype=torch.int32).pin_memory().to(dev, non_blocking=True)
    nu_tot = int(ou[-1])
    gr0 = [int(start[g[0][0]] + g[0][1]) for g in sgroups]                       # group row ranges (sorted order)
    gr1 = [int(start[g[-1][0]] + g[-1][1] + g[-1][2]) for g in sgroups]
    R = max(b - a for a, b in zip(gr0, gr1))
    pa = lambda shape, dt: EN._palloc(shape, dt, dev)
    ws = workspace(R, H, I, dev, alloc=pa)
    ybuf = pa((R, H), torch.bfloat16)

    def ev():
        e = torch.cuda.Event(enable_timing=True); e.record(); return e
    # ERGO_PFF_OVL=1: pf_decode of group g+1 on a side stream into a second weight buffer while group g's GEMMs run
    import os
    ovl = os.environ.get("ERGO_PFF_OVL", "0") == "1" and len(groups) > 1
    if ovl:
        k = (dev, Wa.shape)
        if _OV.get("k") != k:
            _OV.clear(); _OV.update(k=k, Wa=torch.empty_like(Wa), Wd=torch.empty_like(Wd), st=torch.cuda.Stream(dev))
        WB = [(Wa, Wd), (_OV["Wa"], _OV["Wd"])]; st = _OV["st"]
        cur = torch.cuda.current_stream(dev)
        done = [torch.cuda.Event(), torch.cuda.Event()]; free = [torch.cuda.Event(), torch.cuda.Event()]

        def dec(gi):
            b = gi % 2; grp = groups[gi]
            st.wait_event(free[b]) if gi >= 2 else st.wait_stream(cur)
            with torch.cuda.stream(st):
                EN.ext().pf_decode(table, gex[goff[gi]:goff[gi + 1]], WB[b][0], WB[b][1], H, I, 1)
                done[b].record(st)
        dec(0)
    # ERGO_PFF_THROTTLE=n: the host stays at most n groups ahead of the GPU (event sync releases the GIL). Otherwise it
    # runs far ahead, fills the CUDA launch queue and then blocks inside launches holding the GIL, starving the LMPF
    # loader thread (36 ms of its 65 ms per visit in the TP4 harness).
    thr = EN._knob("pff_throttle", int(os.environ.get("ERGO_PFF_THROTTLE", "2"))); gev = []   # runtime knob file
    for gi, grp in enumerate(groups):
        if thr > 0 and len(gev) >= thr:
            gev[-thr].synchronize()
        ge = gex[goff[gi]:goff[gi + 1]]
        e0 = ev() if prof is not None else None
        if ovl:
            if gi + 1 < len(groups):
                dec(gi + 1)
            cur.wait_event(done[gi % 2]); Wg, Wdg = WB[gi % 2]
        else:
            EN.ext().pf_decode(table, ge, Wa, Wd, H, I, 1); Wg, Wdg = Wa, Wd
        e1 = ev() if prof is not None else None
        a0, a1 = gr0[gi], gr1[gi]; n = a1 - a0
        tup = tl_all[:, ou[gi]:ou[gi + 1]]; tdn = tl_all[:, nu_tot + od[gi]:nu_tot + od[gi + 1]]
        if _GEMM[0] == "cublas":
            if "u16" not in ws:
                ws["u16"] = torch.empty(R, I, dtype=torch.float16, device=dev)
                ws["y16"] = torch.empty(R, H, dtype=torch.float16, device=dev)
            sg, u0 = [], 0
            for j, (e, _, m) in enumerate(sgroups[gi]):
                sg.append((j, u0, u0 + m)); u0 += m
            ws["segs"] = sg
        run_group(x, x.stride(0), tok_all[a0:a1], eg_all[a0:a1], ge, n, Wg, Wdg, tup, tup.shape[1], tdn, tdn.shape[1],
                  sc_all, amx, sumax, z_all, lrp, l4f, ybuf, ws, H, I, prof=prof)
        if ovl:
            free[gi % 2].record(cur)
        e2 = ev() if prof is not None else None
        sink(order[a0:a1], ybuf[:n])
        if thr > 0:
            gev.append(torch.cuda.Event()); gev[-1].record()
        if prof is not None:
            e3 = ev()
            prof.setdefault("pf_decode", []).append((e0, e1)); prof.setdefault("kernels", []).append((e1, e2))
            prof.setdefault("sink", []).append((e2, e3))


_OV = {}
