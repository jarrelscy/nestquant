"""Ergo NQ decode megakernel pieces (mk_decode.cu): fused P2P MoE finalize (mk_fin), one-shot bf16 all-reduce (mk_ar).

ERGO_MK=1 turns on the decode paths in ergo_nq.moe (default off). Knobs:
  ERGO_MK_G      persistent grid of mk_fin (<= 64 blocks), default 32
  ERGO_MK_AGF    T <= this (max 4) uses the all-gather-full finalize mk_fin_agf (1 cross-GPU wait), default 0 = off
  ERGO_MK_WIRE   fp32 (default, partial sums exact as NCCL fp32) | bf16 (half the PCIe bytes, partials bf16-rounded)
  ERGO_MK_AR     1 = attention wo all-reduce through mk_ar (needs the overlay hook), default 0
  ERGO_MK_AR_NB  blocks of mk_ar, default 16
Comm setup (IPC region per rank, handles exchanged over a CPU process group) must run eagerly on every TP rank at the
same point, before any CUDA graph capture: Comm.get() is called from ergo_nq's warmup hook.
"""
import os
import torch

TP, TMAX, RMAX, NPMAX = 4, 16, 144, 8
_M = {}


def ext():
    if "m" not in _M:
        from torch.utils.cpp_extension import load
        d = os.path.dirname(os.path.abspath(__file__))
        b = os.environ.get("ERGO_BUILD", "/data/Jarrel/ergo-nq/ext/moe") + "_mk"
        os.makedirs(b, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0a")
        _M["m"] = load("ergo_mk", [os.path.join(d, "mk_decode.cu")], build_directory=b, verbose=False,
                       extra_cuda_cflags=["-O3", "-lineinfo"])
    return _M["m"]


class Comm:
    """per-process P2P state: IPC region (own + 3 peers), local scratch, epoch counters"""
    _inst = None

    def __init__(s, rank, dev, all_gather_obj, H=8192):
        m = ext()
        s.me, s.dev, s.H = rank, torch.device(dev), H
        with torch.cuda.device(s.dev):
            r = m.ipc_alloc(m.region_bytes(H))
            hs = all_gather_obj((rank, r[1:]))
            hs = dict(hs)
            s.peer = [r[0] if p == rank else m.ipc_open(hs[p]) for p in range(TP)]
        Hc = H // TP; f32, i32 = torch.float32, torch.int32
        s.Y = torch.zeros(RMAX, Hc, dtype=f32, device=s.dev)
        s.SS = torch.zeros(8 * TMAX, dtype=f32, device=s.dev)
        # T <= this: all-gather-full finalize (<= 4). DISABLED in-server: mk_fin_agf has ONE cross-GPU wait then reuses
        # the recv slab / flagd slot, so a fast rank can start call k+1 and overwrite flagd(e) with e+1 (and the peer's recv
        # slab) before a slow peer has observed e -> lost wakeup = 5 s bounded spin per hit (+ data race). Test showed a
        # >5 min spin in test_mk.py. Also slower than mk_fin G32f at T=1-4. Needs an end barrier / double-buffered slots.
        s.agf_max = int(os.environ.get("ERGO_MK_AGF", "0")) if os.environ.get("ERGO_MK_AGF_UNSAFE") == "1" else 0
        s.Yf = torch.zeros(36, H, dtype=f32, device=s.dev) if s.agf_max else None
        s.SSP = torch.zeros(36 * 8, dtype=f32, device=s.dev)
        s.ctl_fin = torch.zeros(4, dtype=i32, device=s.dev)
        s.ctl_ar = torch.zeros(4, dtype=i32, device=s.dev)
        s.G = int(os.environ.get("ERGO_MK_G", "32"))
        s.psync_min = int(os.environ.get("ERGO_MK_PSYNC_MIN", "1"))   # T >= this: grid barrier between push phases
        s.wire16 = int(os.environ.get("ERGO_MK_WIRE", "fp32") == "bf16")
        s.ar_nb = int(os.environ.get("ERGO_MK_AR_NB", "16"))

    def fin(s, rows, shared, ids, w, scale, eps, out=None, G=None, wire16=None, psync=None, agf=None):
        """rows f32 [8T, H] (route partials, route row = t*8+k), shared bf16 [T, H] partial, ids i64 [T, 8],
        w f32 [T, 8], scale f32 [NE, H] -> out f32 [2, T, H] = (routed bf16-exact, shared all-reduced)"""
        T = shared.shape[0]
        out = torch.empty(2, T, s.H, dtype=torch.float32, device=rows.device) if out is None else out
        if agf if agf is not None else T <= s.agf_max:
            if s.Yf is None:
                s.Yf = torch.zeros(36, s.H, dtype=torch.float32, device=rows.device)
            ext().fin_agf(s.peer, s.me, rows, shared, ids, w, scale, float(eps), out, s.Yf, s.SSP, s.ctl_fin,
                          s.G if G is None else G, s.wire16 if wire16 is None else wire16)
            return out
        ext().fin(s.peer, s.me, rows, shared, ids, w, scale, float(eps), out, s.Y, s.SS, s.ctl_fin,
                  s.G if G is None else G, s.wire16 if wire16 is None else wire16,
                  int(T >= s.psync_min if psync is None else psync))
        return out

    def ar(s, x, out=None, nb=None, mode=0):
        out = torch.empty_like(x) if out is None else out
        ext().ar(s.peer, s.me, x, out, s.ctl_ar, nb or s.ar_nb, s.H, mode)
        return out

    def arrn(s, x, residual, post_w, bcoef, rcoef, next_w, eps, G=None):
        """wo partials bf16 [T, H] -> all-reduce + Ergo residual_norm (no shared): (residual f32, next input bf16)"""
        ro = torch.empty_like(residual); ni = torch.empty_like(x)
        ext().arrn(s.peer, s.me, x, residual, post_w, bcoef, rcoef, next_w, float(eps), ro, ni, s.ctl_ar, G or s.ar_nb)
        return ro, ni

    @classmethod
    def get(cls):
        if cls._inst is None:
            from vllm.distributed import get_tp_group
            g = get_tp_group()

            def ago(o):
                r = [None] * g.world_size
                torch.distributed.all_gather_object(r, o, group=g.cpu_group)
                return r
            cls._inst = Comm(g.rank_in_group, torch.cuda.current_device(), ago)
        return cls._inst


def route(logits, bias, rsf, x, cnt=None, pad=None, renorm_mode=None, xh=None):
    """logits f32 [T, 256], bias f32 [256], x bf16 [T, H] -> (ids i64 [T, 8], w f32 [T, 8], x fp16); counts += 1 per
    valid route into cnt f32 [256] (rows with junk picks or pad[t] count 0; junk rows get ids 0..7)"""
    T = x.shape[0]
    ids = torch.empty(T, 8, dtype=torch.int64, device=x.device); w = torch.empty(T, 8, dtype=torch.float32, device=x.device)
    xh = torch.empty(x.shape, dtype=torch.float16, device=x.device) if xh is None else xh
    rm = int(os.environ.get("ERGO_MK_RENORM", "0")) if renorm_mode is None else renorm_mode
    ext().route(logits, bias, float(rsf), rm, x, xh, ids, w, 0 if cnt is None else cnt.data_ptr(),
                0 if pad is None else pad.data_ptr())
    return ids, w, xh


_RD = {}


def router(x, Wg, bias, rsf, cnt=None, pad=None, renorm_mode=None, version=2):
    """fused router GEMV (bf16 x [T, H] . Wg [256, H]^T, fp32) + route(): (ids, w, x fp16, logits)"""
    T = x.shape[0]; dev = x.device
    if dev not in _RD:
        _RD[dev] = torch.zeros(1, dtype=torch.int32, device=dev)
    logits = torch.empty(T, 256, dtype=torch.float32, device=dev)
    ids = torch.empty(T, 8, dtype=torch.int64, device=dev); w = torch.empty(T, 8, dtype=torch.float32, device=dev)
    xh = torch.empty(x.shape, dtype=torch.float16, device=dev)
    rm = int(os.environ.get("ERGO_MK_RENORM", "0")) if renorm_mode is None else renorm_mode
    ext().router(x, Wg, logits, bias, float(rsf), rm, xh, ids, w, 0 if cnt is None else cnt.data_ptr(),
                 0 if pad is None else pad.data_ptr(), _RD[dev], version)
    return ids, w, xh, logits


def moe_ext():
    """mk_moe.cu (generated by mk_patch_moe.py from ergo_moe.cu): decode kernels with a precomputed run table"""
    if "moe" not in _M:
        from torch.utils.cpp_extension import load
        d = os.path.dirname(os.path.abspath(__file__))
        defs = [x for x in os.environ.get("ERGO_NQ_DEFS", "").split(",") if x]
        b = os.environ.get("ERGO_BUILD", "/data/Jarrel/ergo-nq/ext/moe") + "_mkmoe"
        os.makedirs(b, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0a")
        _M["moe"] = load("ergo_mk_moe", [os.path.join(d, "mk_moe.cu")], build_directory=b, verbose=False,
                         extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo", "-DNQ_NO_MASK"] + ["-D" + x for x in defs])
    return _M["moe"]


_RG = {}
_CFGDN = [int(v) for v in os.environ.get("ERGO_MK_CFGDN", "").split(",") if v]
_W16 = {}


def work16(EN, dev):
    """ergo_nq.Work sized for S = 16 tokens x 8 routes (zero on entry/exit, like Work)"""
    if dev not in _W16:
        class W:
            pass
        w = W(); S = 16 * EN.TOPK; f32, i32 = torch.float32, torch.int32; I, H = EN.I, EN.H
        dt = "NQ_DET" in os.environ.get("ERGO_NQ_DEFS", "").split(",")
        w.acc_gu = torch.zeros(S * 2 * I * (4 if dt else 1), dtype=f32, device=dev); w.h = torch.zeros(S, I, dtype=torch.float16, device=dev)
        w.acc_d = torch.zeros(S * (8 if dt else 1), H, dtype=f32, device=dev)
        w.cnt_gu = torch.zeros(S * (I // 128), dtype=i32, device=dev); w.cnt_d = torch.zeros(H // 128, dtype=i32, device=dev)
        w.wq = torch.zeros(4, dtype=i32, device=dev)
        w.zd = torch.zeros(S * (I // 128) * 4, dtype=f32, device=dev); w.cnt_h = torch.zeros(S * (I // 128), dtype=i32, device=dev)
        w.h32 = torch.zeros(S * I, dtype=f32, device=dev); w.hmax = torch.zeros(S, dtype=i32, device=dev)
        w.cnt_all = torch.zeros(1, dtype=i32, device=dev)
        _W16[dev] = w
    return _W16[dev]


def decode2(EN, table, W, x, ids, out, mb=None, pers=None):
    """= ergo_nq.decode with the run table computed once (mk_mbruns: optional mailbox apply + route) and read by every
    block; pers = persistent grid size in % of resident blocks (None/0: grid-mapped kernels)"""
    m = moe_ext(); T = x.shape[0]; dev = x.device
    if dev not in _RG:
        _RG[dev] = torch.zeros(128 * 96 // 4, dtype=torch.int32, device=dev)
    if T > EN.BMAX:                                 # one call for 9..16 tokens: runs split at 8 tokens, S <= 128
        W = work16(EN, dev)
    Rg = _RG[dev]; rw = EN._ones_rw(T, dev)
    if mb is not None:
        m.mbruns(x, ids, rw, table, out, W.acc_gu, W.h, W.acc_d, W.cnt_gu, W.cnt_d, EN.I, W.zd, W.cnt_h, W.h32, W.hmax,
                 W.cnt_all, Rg, mb.stage, mb.seq, mb.applied, mb.applied_host.data_ptr())
    else:
        z = torch.zeros(1, dtype=torch.int32, device=dev)
        if "nomb" not in _M:
            _M["nomb"] = (torch.zeros(EN.NE, EN.TBL_W, dtype=torch.int64, device=dev), torch.zeros(EN.NE, dtype=torch.int32, device=dev),
                          torch.zeros(EN.NE, dtype=torch.int32, device=dev))
        st, sq, ap = _M["nomb"]
        m.mbruns(x, ids, rw, table, out, W.acc_gu, W.h, W.acc_d, W.cnt_gu, W.cnt_d, EN.I, W.zd, W.cnt_h, W.h32, W.hmax,
                 W.cnt_all, Rg, st, sq, ap, 0)
    pg, pd = pers if isinstance(pers, (tuple, list)) else (pers, pers)
    Tc = min(T, EN.BMAX)
    dn = EN.CFG_DN[Tc] if T == 1 or not _CFGDN else _CFGDN      # ERGO_MK_CFGDN (T >= 2): e.g. 1,8,4 (no-split-K 1,8,8)
    cg = list(EN.CFG_GU[Tc]) + ([pg] if pg else []); cd = list(dn) + ([pd] if pd else [])
    m.moe_forward2(x, ids, rw, table, out, W.acc_gu, W.h, W.acc_d, W.cnt_gu, W.cnt_d, W.wq, EN.I, cg, cd, EN.G_RING,
                   W.zd, W.cnt_h, W.h32, W.hmax, W.cnt_all, Rg)
    return out
