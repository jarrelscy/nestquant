"""T40 Ergo forward math (one decoder layer at a time), mirroring transformers main models/ergo/modeling_ergo.py.

Numerics follow the reference: fp32 residual stream / norms / residual gates; bf16 branch GEMMs; router logits
fp32-accumulated from bf16 operands; top-k weights rounded to bf16 then used in fp32; per-route expert RMSNorm in
fp32 then bf16; routed sum in fp32 then bf16; shared expert output bf16; post-ffn norm of float(routed + shared).
Differences (documented, statistically irrelevant for calibration): routed outputs are accumulated per expert
(index_add_) rather than per token over k, and attention runs in SDPA with an explicit segment/window mask.

Packed documents: every window is [S] tokens with a segment id per token; attention never crosses segments,
positions restart at 0 in each segment.  seg < 0 = padding (attends to itself only).
"""
import math

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import ergo_src as S

EPS = 1e-12
HID, NH, NKV, HD = 8192, 64, 8, 128
THETA = 1e6
WINDOW = 512
TOPK, SCALE = 8, 8 ** 0.5


# test only (opt-in): components computed in fp32 instead of bf16 (env ERGO_FP32 = comma list of attn, router, expert,
# shared; ftp_eval also reads "head"). Empty (default) = the reference numerics above, bit-identical.
PARTS = set(filter(None, __import__("os").environ.get("ERGO_FP32", "").split(",")))


def _dt(part):
    return torch.float32 if part in PARTS else torch.bfloat16


def is_global(L):
    return (L + 1) % 4 == 0


def rms_norm(x, w=None):
    """ErgoRMSNorm math on fp32: F.rms_norm(x.float(), w.float(), eps)."""
    return F.rms_norm(x.float(), (x.shape[-1],), w, EPS)


class Layer:
    """GPU tensors of one decoder layer.  Routed experts stay MXFP4-packed and are dequantised per expert on use."""

    def __init__(self, src, L, device="cuda", experts=True):
        self.L = L
        p = f"layers.{L}."
        g = lambda n, dt=None: (src.get(p + n).to(device) if dt is None else src.get(p + n).to(device, dt))
        self.attn_norm = g("attention_norm.weight", torch.float32)
        self.wqkv = g("attention.wqkv.weight")
        self.wo = g("attention.wo.weight")
        self.q_norm = g("attention.q_norm.weight", torch.float32)
        self.k_norm = g("attention.k_norm.weight", torch.float32)
        self.post_attn_norm = g("post_attention_norm.weight", torch.float32)
        self.attn_gate = g("post_attention_residual.scale", torch.float32)
        self.ffn_norm = g("ffn_norm.weight", torch.float32)
        self.post_ffn_norm = g("post_ffn_norm.weight", torch.float32)
        self.ffn_gate = g("post_ffn_residual.scale", torch.float32)
        self.dense = L == 0
        if self.dense:
            self.up = g("feed_forward.up.weight")          # [32768, 8192] nn.Linear layout
            self.down = g("feed_forward.down.weight")      # [8192, 32768]
            return
        f = "feed_forward."
        self.router = g(f + "gate_kernel")                 # [8192, 256] bf16 (x @ kernel)
        self.router_bias = g(f + "router_bias", torch.float32)
        self.sh_up = g(f + "shared_up_proj")               # stored (in, out): x @ W
        self.sh_down = g(f + "shared_down_proj")
        self.sh_norm = g(f + "shared_expert_output_norm.scale", torch.float32)
        self.ex_norm = g(f + "expert_output_norm.scale", torch.float32)   # [256, 8192]
        self.packed = None
        if experts:
            self.packed = {}
            for n in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
                sl = src.slice(p + f + n)
                shp = sl.get_shape()
                t = torch.empty(shp, dtype=torch.uint8, device=device)
                for a in range(0, shp[0], 32):                 # 32 experts at a time: small host transient
                    t[a:a + 32] = sl[a:a + 32].to(device)
                self.packed[n] = t
        self.override = None     # optional callable e -> (Wu, Wd) bf16 [out, in] replacing the native experts (quant evals)

    def expert_w(self, e, dtype=torch.bfloat16):
        if self.override is not None:
            return self.override(e)
        P = self.packed
        Wu = S.dequant_fast(P["up_proj"][e], P["up_proj_scale"][e], dtype)
        Wd = S.dequant_fast(P["down_proj"][e], P["down_proj_scale"][e], dtype)
        return Wu, Wd


def rope_cos_sin(pos, device):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32, device=device) / HD))
    fr = pos.double()[..., None] * inv.double()
    emb = torch.cat([fr, fr], -1) if _VARIANT == "halfsplit" else torch.repeat_interleave(fr, 2, dim=-1)
    return emb.cos().float(), emb.sin().float()


_VARIANT = __import__("os").environ.get("ERGO_FWD_VARIANT", "")      # test only: "halfsplit" | "rope_global"


def rotate_half(x):
    if _VARIANT == "halfsplit":                                        # Llama convention (wrong for Ergo)
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], -1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


def attn_mask(seg, glob):
    """seg [B, S] int -> bool mask [B, 1, S, S] (True = attend)."""
    S_ = seg.shape[1]
    i = torch.arange(S_, device=seg.device)
    causal = i[:, None] >= i[None, :]
    m = (seg[:, :, None] == seg[:, None, :]) & causal
    if not glob:
        m &= (i[:, None] - i[None, :]) < WINDOW
    m |= torch.eye(S_, dtype=torch.bool, device=seg.device)          # padding rows keep themselves
    return m[:, None]


@torch.no_grad()
def attention_block(lay, h, pos, seg):
    """h [B, S, H] fp32 residual -> h after the attention residual gate (fp32)."""
    B, S_, _ = h.shape
    dt = _dt("attn")
    a = rms_norm(h, lay.attn_norm).to(dt)
    qkv = (a @ lay.wqkv.T.to(dt)).view(B, S_, NH + 2 * NKV, HD)
    q, k, v = qkv.split((NH, NKV, NKV), dim=2)
    q = rms_norm(q, lay.q_norm).to(dt).transpose(1, 2)
    k = rms_norm(k, lay.k_norm).to(dt).transpose(1, 2)
    v = v.transpose(1, 2)
    glob = is_global(lay.L)
    if not glob or _VARIANT == "rope_global":
        cos, sin = rope_cos_sin(pos, h.device)                       # [B, S, HD]
        cos, sin = cos[:, None], sin[:, None]
        qf, kf = q.float(), k.float()
        q = (qf * cos + rotate_half(qf) * sin).to(dt)
        k = (kf * cos + rotate_half(kf) * sin).to(dt)
    rep = NH // NKV                                                   # repeat_kv: query head h uses kv head h // 8
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):               # masked GQA has no fused kernel; math = OOM
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                           attn_mask=attn_mask(seg, glob), scale=HD ** -0.5)
    o = o.transpose(1, 2).reshape(B, S_, NH * HD) @ lay.wo.T.to(dt)
    o = rms_norm(o, lay.post_attn_norm)
    return residual_gate(o, h, lay.attn_gate)


def residual_gate(x, res, w):
    b = torch.sigmoid(w)
    rg = torch.sqrt(1.0 + b) * torch.exp(-0.5 * F.softplus(w))
    return b * x + rg * res


@torch.no_grad()
def route(lay, x):
    """x [N, H] bf16 -> (ids [N, 8] long, p [N, 8] fp32 (bf16-rounded, x routed scale))."""
    if "router" in PARTS:
        logits = torch.mm(x.float(), lay.router.float())
    else:
        logits = torch.mm(x.to(torch.bfloat16), lay.router, out_dtype=torch.float32)
    sc = logits.sigmoid()
    ids = (sc + lay.router_bias).topk(TOPK, dim=-1, sorted=False).indices
    w = sc.gather(1, ids)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * SCALE
    return ids, (w if "router" in PARTS else w.to(torch.bfloat16).float())


@torch.no_grad()
def expert_fwd(Wu, Wd, xs):
    """xs [n, H] bf16 -> (y [n, H] bf16 pre-norm, a [n, I] bf16 down input)."""
    a = torch.relu(xs @ Wu.T).square()
    return a @ Wd.T, a


@torch.no_grad()
def moe(lay, x, ids=None, p=None):
    """x [N, H] bf16 -> z [N, H] bf16 (routed + shared), ids, p.  Routes may be passed in (fixed routing)."""
    if ids is None:
        ids, p = route(lay, x)
    N = x.shape[0]
    flat = ids.flatten()
    order = torch.argsort(flat, stable=True)
    cnt = torch.bincount(flat, minlength=256).tolist()
    tok = order // TOPK
    acc = torch.zeros(N, HID, dtype=torch.float32, device=x.device)
    pf = p.flatten()
    o = 0
    de, ds = _dt("expert"), _dt("shared")
    xe = x.to(de)
    for e, c in enumerate(cnt):
        if c == 0:
            continue
        sel = order[o:o + c]; t = tok[o:o + c]; o += c
        Wu, Wd = lay.expert_w(e)
        y, _ = expert_fwd(Wu.to(de), Wd.to(de), xe[t])
        yn = (rms_norm(y) * lay.ex_norm[e]).to(de)
        acc.index_add_(0, t, yn.float() * pf[sel, None])
    routed = acc.to(de)
    xs_ = x.to(ds)
    sh = torch.relu(xs_ @ lay.sh_up.to(ds)).square() @ lay.sh_down.to(ds)
    sh = rms_norm(sh, lay.sh_norm).to(ds)
    return routed + sh, ids, p


@torch.no_grad()
def dense_mlp(lay, x):
    if x.dtype == torch.float32:                 # opt-in fp32 test mode (ERGO_FP32 non-empty keeps x fp32)
        return torch.relu(x @ lay.up.T.float()).square() @ lay.down.T.float()
    return torch.relu(x @ lay.up.T).square() @ lay.down.T


@torch.no_grad()
def ffn_block(lay, h, ids=None, p=None):
    """h [N, H] fp32 -> (h_out fp32, x bf16 MoE input, ids, p, rho = rms(z) fp32 [N])."""
    x = rms_norm(h, lay.ffn_norm)
    if not PARTS & {"router", "expert", "shared"}:
        x = x.to(torch.bfloat16)
    if lay.dense:
        z = dense_mlp(lay, x); ids = p = None
    else:
        z, ids, p = moe(lay, x, ids, p)
    zf = z.float()
    rho = zf.square().mean(-1).sqrt()
    out = residual_gate(rms_norm(zf, lay.post_ffn_norm), h, lay.ffn_gate)
    return out, x, ids, p, rho
