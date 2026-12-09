"""Ergo NestQuant 1.5/4 routed experts for vLLM (TP4, SM120). Core: per-rank kernel planes + decode/prefill calls.

Per worker process (TP rank r owns a quarter of every expert: up rows [r*1024, +1024), down input cols the same):
  - every expert resident at level 2: base planes (K 1.5), sign variants, d4 block words, level-2 and level-4 scales,
    low-rank V/U2 and U4, built at load time from layers/L{L}/tp{r}.safetensors (base planes pread + repacked on the GPU)
  - level-4 residual records (up.p4 | down.p4) live in a slot pool; a hot expert's table row points at its slot
  - decode (T <= BMAX tokens): ergo_moe.moe_forward -> per-route partial rows [T*8, H] fp32 (pre-norm, this rank's part)
  - prefill: pf_decode the routed experts once (dense fp16, rotated domain) + GEMMs on the activations
The caller all-reduces the [T, 8+1, H] rows (routes + shared expert) and applies the per-expert RMSNorm + weighted sum.

Table row (int64 x 20, ergo_moe.cu): [0] level 2|4  [1..4] up base, p4, d4, 0  [5..8] down base, p4, d4, 0
  [9] scales half[H su_u | I sv_u | I su_d | H sv_o] of the row's level  [10] up residual code 2 (K 2.5)
  [11] down residual code 10 (K 2.8125)  [12] up var  [13] down var  [14] lr half[V_u ru x H | U2_u ru x I | V_d rd x I |
  U2_d rd x H]  [15] lr4 half[U4_u ru x I | U4_d rd x H]  [16] ru  [17] rd  [18] 0  [19] base code 5 | 5 << 8
"""
import os, sys, json, struct, time, threading
import numpy as np
import torch

NQ_HOME = os.environ.get("NQ_HOME", "/nq")
for _p in (NQ_HOME + "/sm120", NQ_HOME + "/threads/12-reference-encoder", os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

NE, TOPK, BMAX, TBL_W = 256, 8, 8, 20
H, I_FULL, TP = 8192, 4096, 4
I = I_FULL // TP                     # per-rank expert intermediate
U = 4096                             # units (16 x 128) per projection per rank
NREC = U * 32
BITS_BASE, BITS_UP, BITS_DN = 96, 160, 180
RK_UP, RK_DN, BK = 2, 10, 5
G_RING = 4
CFG_GU = [None] + [[1, 8, 8]] * 8     # K1: N = I = 1024 rows, K = H = 8192 (kslice 1024)
CFG_DN = [None] + [[1, 8, 2]] * 8     # K2: N = H rows, K = I = 1024 (kslice 256)


def _pb(n, bits):
    T = bits % 16
    b = n * (bits - T) // 8
    if T:
        b += (n * T + 7) // 8 // 4 * 4 + 4
    return b


BASE_B = _pb(NREC, BITS_BASE)
P4UP_B, P4DN_B = _pb(NREC, BITS_UP), _pb(NREC, BITS_DN)
RAW_UP, RAW_DN = NREC * BITS_UP // 8, NREC * BITS_DN // 8
DN_OFF = (P4UP_B + 255) // 256 * 256
SLOT_B = (DN_OFF + P4DN_B + 255) // 256 * 256
RAW_B = RAW_UP + RAW_DN

_EXT = {}


def ext():
    if "m" not in _EXT:
        import build_ergo
        _EXT["m"] = build_ergo.get()
    return _EXT["m"]


def nqr():
    if "r" not in _EXT:
        import importlib.util                              # by path: ergo_nqdec stubs sys.modules["build"]
        sp = importlib.util.spec_from_file_location("nq_sm120_build", NQ_HOME + "/sm120/build.py")
        b = importlib.util.module_from_spec(sp); sp.loader.exec_module(b)
        _EXT["r"] = b.get_repack()
    return _EXT["r"]


def stack_limit(need=2048):
    """the NQ decode kernels use > 1 KB stack per thread; raise the limit before the GPU fills up"""
    import ctypes, glob
    lib = None
    for n in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            lib = ctypes.CDLL(n); break
        except OSError:
            pass
    if lib is None:
        lib = ctypes.CDLL(glob.glob(os.path.dirname(torch.__file__) + "/../nvidia/cu*/lib/libcudart.so*")[0])
    v = ctypes.c_size_t(); lib.cudaDeviceGetLimit(ctypes.byref(v), 0)
    if v.value < need:
        assert lib.cudaDeviceSetLimit(0, ctypes.c_size_t(need)) == 0


class STFile:
    """tensor index of one tp{r}.safetensors: name -> (absolute offset, bytes, dtype, shape)"""
    DT = {"U8": np.uint8, "I32": np.int32, "F16": np.float16, "F32": np.float32}

    def __init__(s, path):
        s.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        h.pop("__metadata__", None); base = 8 + n
        s.t = {k: (base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])
               for k, v in h.items()}
        s.fd = os.open(path, os.O_RDONLY)

    def read_into(s, name, buf):
        o, n, _, _ = s.t[name]; mv = memoryview(buf); k = 0
        while k < n:
            r = os.preadv(s.fd, [mv[k:n]], o + k); assert r > 0, (s.path, name); k += r

    def get(s, name):
        o, n, dt, sh = s.t[name]; b = np.empty(n, np.uint8); s.read_into(name, b)
        return torch.from_numpy(b.view(s.DT[dt]).reshape(sh))

    def has(s, name):
        return name in s.t


def shard_meta(man, pn):
    m = dict(man["proj_meta"][pn])
    if m["shard_axis"] == "n":
        m.update(n=m["n"] // TP, tn=m["tn"] // TP)
    else:
        m.update(k=m["k"] // TP, tk=m["tk"] // TP)
    m["nsh"] = 1
    return m


def inv_order(m, dev):
    """kernel record order: source unit of kernel unit j (nqload.repack, one TP shard)"""
    import nq_decode as D
    order, _ = D.unit_order(m["tk"], m["tn"], m["shard_axis"], "cpu", 1)
    a, c = order // m["tn"], order % m["tn"]
    rec = torch.empty_like(order); rec[:] = c * m["tk"] + a
    return torch.argsort(rec).to(torch.int32).to(dev)


def layer_dir(root, L):
    return f"{root}/layers/L{L}"


class Layer:
    """The 256 experts of MoE layer L for TP rank `rank` at level 2 (+ device table), slots set by the caller."""

    def __init__(s, root, L, rank, dev, experts=None, threads=8):
        s.L, s.rank, s.dev = L, rank, torch.device(dev)
        d = layer_dir(root, L)
        man = json.load(open(f"{d}/manifest.json"))
        assert man["format"] == "nestquant-v1" and int(man["tp"]) == TP
        s.f = STFile(f"{d}/tp{rank}.safetensors")
        s.pm = {pn: shard_meta(man, pn) for pn in ("up", "down")}
        for pn, K, bk in (("up", 2.5, 1.5), ("down", 2.8125, 1.5)):
            m = s.pm[pn]
            assert m["res_rule"] == {"kind": "uniform", "K": K} and float(m["base_K"]) == bk and m["base_var"] == "sign", m
            assert m["tk"] * m["tn"] == U, (pn, m["tk"], m["tn"])
        assert s.pm["up"]["n"] == I and s.pm["down"]["k"] == I
        s.inv = {pn: inv_order(s.pm[pn], s.dev) for pn in ("up", "down")}
        s.E = list(range(NE)) if experts is None else list(experts)
        s.build(threads)

    def build(s, threads):
        f, dev, E = s.f, s.dev, s.E
        nE = len(E)
        raw = torch.empty(2, nE, NREC * BITS_BASE // 8, dtype=torch.uint8).pin_memory()
        rn = raw.numpy()
        jobs = [(f"E{e}.{pn}.base", rn[i, j]) for i, pn in enumerate(("up", "down")) for j, e in enumerate(E)]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda jb: f.read_into(*jb), jobs))
        R = nqr()
        s.base = torch.zeros(2, NE, BASE_B, dtype=torch.uint8, device=dev)
        for i, pn in enumerate(("up", "down")):
            src = raw[i].to(dev)
            if nE == NE:
                R.repack(src, s.inv[pn], NREC, BITS_BASE, s.base[i], NREC, 0)
            else:
                tmp = torch.zeros(nE, BASE_B, dtype=torch.uint8, device=dev)
                R.repack(src, s.inv[pn], NREC, BITS_BASE, tmp, NREC, 0)
                s.base[i, E] = tmp
            del src
        del raw
        g = lambda n: torch.stack([f.get(f"E{e}.{n}") for e in E])
        def var(pn):
            v = g(f"{pn}.var").to(dev).long().view(nE, U, 8)[:, s.inv[pn].long()]
            return ((v & 1) << torch.arange(8, device=dev)).sum(2).to(torch.uint8)
        def d4(pn):
            return (g(f"{pn}.word").to(dev).long()[:, s.inv[pn].long()] & 0xFFFF).to(torch.int32)
        s.var = torch.zeros(2, NE, U, dtype=torch.uint8, device=dev)
        s.d4 = torch.zeros(2, NE, U, dtype=torch.int32, device=dev)
        for i, pn in enumerate(("up", "down")):
            s.var[i, E] = var(pn); s.d4[i, E] = d4(pn)
        h = lambda n: g(n).reshape(nE, -1).half()
        s.sc = {}
        for lv in (2, 4):
            t = torch.cat([h(f"up.suh{lv}"), h(f"up.svh{lv}"), h(f"down.suh{lv}"), h(f"down.svh{lv}")], 1)
            assert t.shape[1] == 2 * H + 2 * I
            s.sc[lv] = torch.zeros(NE, 2 * H + 2 * I, dtype=torch.half, device=dev)
            s.sc[lv][E] = t.to(dev)
        # low-rank planes (rank 0..4 per expert and projection): ragged flat buffers + offsets
        rk = lambda e, pn: f.t[f"E{e}.{pn}.lrV"][3][0] if f.has(f"E{e}.{pn}.lrV") else 0
        s.ru = torch.zeros(NE, dtype=torch.long); s.rd = torch.zeros(NE, dtype=torch.long)
        L2, L4 = [torch.zeros(0, dtype=torch.half)] * NE, [torch.zeros(0, dtype=torch.half)] * NE
        for e in E:
            ru, rd = rk(e, "up"), rk(e, "down"); s.ru[e], s.rd[e] = ru, rd
            assert ru <= 4 and rd <= 4
            t = lambda n: f.get(f"E{e}.{n}").reshape(-1).half()
            a2, a4 = [], []
            if ru:
                a2 += [t("up.lrV"), t("up.lrU2")]; a4 += [t("up.lrU4")]
            if rd:
                a2 += [t("down.lrV"), t("down.lrU2")]; a4 += [t("down.lrU4")]
            L2[e] = torch.cat(a2) if a2 else L2[e]; L4[e] = torch.cat(a4) if a4 else L4[e]
            assert L2[e].numel() == ru * (H + I) + rd * (I + H) and L4[e].numel() == ru * I + rd * H
        off = lambda Ls: torch.tensor([0] + [x.numel() for x in Ls]).cumsum(0)[:-1]
        s.lr_off, s.lr4_off = off(L2), off(L4)
        s.lr = torch.cat(L2 + [torch.zeros(8, dtype=torch.half)]).to(dev)
        s.lr4 = torch.cat(L4 + [torch.zeros(8, dtype=torch.half)]).to(dev)
        # not needed by the fused prefill (padded factors built on the GPU from s.lr / s.lr4): 63 x 64 MiB pinned per worker
        lrpad_def = "0" if (os.environ.get("ERGO_PF_IMPL") == "fused" and os.environ.get("ERGO_PFF_LRDEV", "1") == "1") else "1"
        if os.environ.get("ERGO_PF_LRPAD", lrpad_def) == "1":
            # padded rank-4 low-rank factors for the batched prefill: pinned host [NE, 4, H+I+I+I+H+H] fp16 =
            # Vu | U2u | U4u | Vd | U2d | U4d (zeros beyond each expert's rank); uploaded once per layer visit
            P = torch.zeros(NE, 4, 3 * H + 3 * I, dtype=torch.half)
            for e in E:
                ru, rd = int(s.ru[e]), int(s.rd[e]); a, b = L2[e], L4[e]
                if ru:
                    P[e, :ru, :H] = a[:ru * H].view(ru, H); P[e, :ru, H:H + I] = a[ru * H:ru * (H + I)].view(ru, I)
                    P[e, :ru, H + I:H + 2 * I] = b[:ru * I].view(ru, I)
                if rd:
                    o = ru * (H + I)
                    P[e, :rd, H + 2 * I:H + 3 * I] = a[o:o + rd * I].view(rd, I)
                    P[e, :rd, H + 3 * I:2 * H + 3 * I] = a[o + rd * I:o + rd * (I + H)].view(rd, H)
                    P[e, :rd, 2 * H + 3 * I:] = b[ru * I:ru * I + rd * H].view(rd, H)
            s.lrpad = P.pin_memory()
        # raw residual locations for streaming (pread order up, down into one staging buffer)
        s.p4src = {e: [f.t[f"E{e}.{pn}.p4"][:2] for pn in ("up", "down")] for e in E}
        for e in E:
            assert s.p4src[e][0][1] == RAW_UP and s.p4src[e][1][1] == RAW_DN
        s.rows2 = s.rows(2)
        s.table = s.rows2.to(dev)
        torch.cuda.synchronize(dev)

    def rows(s, level, slot_ptr=None, e=None):
        """table rows [NE or 1, TBL_W] int64"""
        es = torch.arange(NE) if e is None else torch.as_tensor(e).reshape(-1); n = len(es)
        r = torch.zeros(n, TBL_W, dtype=torch.int64)
        p = lambda t: t.data_ptr() + es * t.stride(0) * t.element_size()
        r[:, 0] = level
        r[:, 1] = p(s.base[0]); r[:, 3] = p(s.d4[0]); r[:, 12] = p(s.var[0])
        r[:, 5] = p(s.base[1]); r[:, 7] = p(s.d4[1]); r[:, 13] = p(s.var[1])
        r[:, 9] = p(s.sc[level]); r[:, 10] = RK_UP; r[:, 11] = RK_DN
        r[:, 14] = s.lr.data_ptr() + 2 * s.lr_off[es]; r[:, 15] = s.lr4.data_ptr() + 2 * s.lr4_off[es]
        r[:, 16] = s.ru[es]; r[:, 17] = s.rd[es]; r[:, 18] = 0; r[:, 19] = BK | BK << 8
        if level == 4:
            r[:, 2] = slot_ptr; r[:, 6] = slot_ptr + DN_OFF
        return r

    def row4(s, slot_ptr, e):
        """ERGO_SWAP_LEAN: == rows(4, slot_ptr, e)[0], from a per-layer template built once (columns 2 / 6 = slot pointer)"""
        t = getattr(s, "_r4", None)
        if t is None:
            t = s._r4 = s.rows(4, 0)
        r = t[e].clone(); r[2] = slot_ptr; r[6] = slot_ptr + DN_OFF
        return r

    def read_raw(s, e, buf):
        """pread the raw level-4 residual of expert e (up.p4 | down.p4) into the uint8 numpy view buf [RAW_B]"""
        o = 0
        for off, n in s.p4src[e]:
            mv = memoryview(buf)[o:o + n]; r = 0
            while r < n:
                m = os.preadv(s.f.fd, [mv[r:]], off + r); assert m > 0; r += m
            o += n

    @staticmethod
    def fill_slot(raw_dev, slot, inv):
        """raw residual (uint8 [RAW_B] on the GPU) -> kernel records in `slot` (uint8 [SLOT_B]); current stream"""
        R = nqr()
        slot[DN_OFF:DN_OFF + P4DN_B].zero_()                 # tail sub-array is or-ed in
        R.repack(raw_dev[:RAW_UP], inv["up"], NREC, BITS_UP, slot[:P4UP_B], NREC, 0)
        R.repack(raw_dev[RAW_UP:RAW_B], inv["down"], NREC, BITS_DN, slot[DN_OFF:DN_OFF + P4DN_B], NREC, 0)


class Work:
    """decode workspace (shared by all layers of a device; zero on entry/exit of every call)"""

    def __init__(s, dev):
        S = BMAX * TOPK; f32, i32 = torch.float32, torch.int32
        # NQ_DET (ERGO_NQ_DEFS=NQ_DET): one fp32 plane per split-K slice (K1 H/1024 = 8 planes of S*I, K2 <= 8 planes of
        # S*H), summed in slice order by the finisher -> bit-reproducible MoE (no float atomics)
        dt = "NQ_DET" in os.environ.get("ERGO_NQ_DEFS", "").split(",")
        s.acc_gu = torch.zeros(S * 2 * I * (4 if dt else 1), dtype=f32, device=dev)
        s.h = torch.zeros(S, I, dtype=torch.float16, device=dev)
        s.acc_d = torch.zeros(S * (8 if dt else 1), H, dtype=f32, device=dev)
        s.cnt_gu = torch.zeros(S * (I // 128), dtype=i32, device=dev); s.cnt_d = torch.zeros(H // 128, dtype=i32, device=dev)
        s.wq = torch.zeros(4, dtype=i32, device=dev)
        s.zd = torch.zeros(S * (I // 128) * 4, dtype=f32, device=dev); s.cnt_h = torch.zeros(S * (I // 128), dtype=i32, device=dev)
        s.h32 = torch.zeros(S * I, dtype=f32, device=dev); s.hmax = torch.zeros(S, dtype=i32, device=dev)
        s.cnt_all = torch.zeros(1, dtype=i32, device=dev)


_RW = {}


def _ones_rw(T, dev):
    k = (T, str(dev))
    if k not in _RW:
        _RW[k] = torch.ones(T, TOPK, dtype=torch.float16, device=dev)
    return _RW[k]


def decode(table, W, x, ids, out=None, hits_ptr=0, force_level=0):
    """x fp16 [T<=BMAX, H], ids int64 [T, 8] -> per-route partial rows fp32 [T*8, H] (this rank's share, pre-norm)."""
    T = x.shape[0]
    rw = _ones_rw(T, x.device)
    out = torch.empty(T * TOPK, H, dtype=torch.float32, device=x.device) if out is None else out
    ext().moe_forward(x, ids, rw, table, out, W.acc_gu, W.h, W.acc_d, W.cnt_gu, W.cnt_d, W.wq, I, 0, 0,
                      CFG_GU[T], CFG_DN[T], G_RING, force_level, 3, hits_ptr, W.zd, W.cnt_h, W.h32, W.hmax, W.cnt_all)
    return out


_HM = {}


def had128(dev):
    k = str(dev)
    if k not in _HM:
        Hm = torch.ones(1, 1)
        while Hm.shape[0] < 128:
            Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
        _HM[k] = (Hm / 128 ** 0.5).to(dev)
    return _HM[k]


def _rot(x, s, Hm):
    """x [r, k] fp32 * s -> WHT128 blocks, rounded to fp16 with an exact power-of-two row scale -> (fp16, scale)"""
    r, k = x.shape
    xr = ((x * s).view(r, k // 128, 128) @ Hm).view(r, k)
    am = xr.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    sc = torch.exp2(torch.floor(torch.log2(am)))
    return (xr / sc).half(), sc


def prefill_rows(ly, table_host_lv, x, ids, Wa, Wd, out=None, G=16, sink=None, table=None):
    """Prefill (T > BMAX): per-route partial rows fp32 [T*8, H] (same math as the decode kernels, fp32 accumulation
    order differs). table_host_lv: np [NE] levels of the live table rows (the device table is what pf_decode reads).
    Wa/Wd: scratch fp16 [G, I, H] / [G, H, I]. sink(route_idx [n] int64, rows [n, H] fp32): called once per expert
    group instead of filling `out` (memory-light prefill). table: device table to decode from (default ly.table)."""
    T = x.shape[0]; dev = x.device; Hm = had128(dev)
    table = ly.table if table is None else table
    if sink is None:
        out = torch.zeros(T * TOPK, H, dtype=torch.float32, device=dev) if out is None else out
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    cnt = torch.bincount(flat, minlength=NE).cpu().tolist()
    exl = [e for e in range(NE) if cnt[e]]
    start = np.concatenate([[0], np.cumsum(cnt)])
    xf = x.float()
    lr, lr4 = ly.lr, ly.lr4
    for g0 in range(0, len(exl), G):
        grp = exl[g0:g0 + G]
        ext().pf_decode(table, torch.tensor(grp, dtype=torch.int32, device=dev), Wa, Wd, H, I, 1)
        gr, gy = [], []
        for j, e in enumerate(grp):
            rows = order[start[e]:start[e + 1]]
            xs = xf[rows // TOPK]
            lv = int(table_host_lv[e]); sc = ly.sc[lv][e].float()
            su_u, sv_u, su_d, sv_o = sc[:H], sc[H:H + I], sc[H + I:H + 2 * I], sc[H + 2 * I:]
            ru, rd = int(ly.ru[e]), int(ly.rd[e]); o2, o4 = int(ly.lr_off[e]), int(ly.lr4_off[e])
            xr, s1 = _rot(xs, su_u, Hm)
            u = torch.mm(xr, Wa[j].t(), out_dtype=torch.float32) * s1
            u = (u.view(-1, I // 128, 128) @ Hm).view(-1, I) * sv_u
            if ru:
                Vu = lr[o2:o2 + ru * H].view(ru, H).float(); U2u = lr[o2 + ru * H:o2 + ru * (H + I)].view(ru, I).float()
                Uu = U2u + (lr4[o4:o4 + ru * I].view(ru, I).float() if lv == 4 else 0)
                u = u + (xs @ Vu.t()) @ Uu
            a = torch.relu(u).square()
            hr, s2 = _rot(a, su_d, Hm)
            y = torch.mm(hr, Wd[j].t(), out_dtype=torch.float32) * s2
            y = (y.view(-1, H // 128, 128) @ Hm).view(-1, H) * sv_o
            if rd:
                b = o2 + ru * (H + I)
                Vd = lr[b:b + rd * I].view(rd, I).float(); U2d = lr[b + rd * I:b + rd * (I + H)].view(rd, H).float()
                Ud = U2d + (lr4[o4 + ru * I:o4 + ru * I + rd * H].view(rd, H).float() if lv == 4 else 0)
                y = y + (a @ Vd.t()) @ Ud
            if sink is None:
                out[rows] = y.to(out.dtype)
            else:
                sink(rows, y)
    return None if sink is not None else out


# ======================================= serving runtime (one per TP worker) =======================================
import queue, logging
from concurrent.futures import ThreadPoolExecutor
try:
    from vllm.logger import init_logger
    log = init_logger("vllm.ergonq")
except Exception:                                   # unit tests without vLLM
    log = logging.getLogger("ergonq")

L0, NL = 1, 63                                      # MoE layers 1..63
PF_DECODE_MAX = int(os.environ.get("ERGO_PF_DECODE_MAX", "512"))
_PROF = [os.environ.get("ERGO_PF_PROF") == "1"]   # also runtime knob pf_prof (read at layer L0 of each prefill chunk)
_PT = {}


_EVT = []                                           # ERGO_PF_EVT=1: (name, cuda event, host time) per _tick, no syncs
_EVT_ON = os.environ.get("ERGO_PF_EVT") == "1"


def _tick(name, t0=[0.0]):
    """ERGO_PF_PROF=1: synchronous wall-time buckets for the prefill path (adds syncs; profiling only)"""
    if _EVT_ON:
        e = torch.cuda.Event(enable_timing=True); e.record(); _EVT.append((name, e, time.time()))
    if not _PROF[0]:
        return
    torch.cuda.synchronize(); t = time.time()
    if name != "start":
        _PT[name] = _PT.get(name, 0.0) + t - t0[0]
    t0[0] = t   # prefill chunks up to this many tokens use the decode kernel
BLOCK = 16                                          # predictor refresh (tokens per stream)
_WARM = [False]                                     # True while vLLM warms up / captures graphs
# Speculative decoding (DSpark draft, ERGO_SPEC=1; default off = behaviour unchanged). A verify batch is
# n_req x (k+1) tokens, so up to SEQS*(k+1) tokens are decode steps, not prefill:
#   * predictor counts are recorded for T <= ERGO_CNT_MAX (default 64 = 4 x 16) instead of T <= 2*BMAX, weighted 0
#     for padding rows (forward_context.is_padding: a static buffer slice, graph-safe) and for rows the junk-id clamp
#     replaced (otherwise padded / dummy rows add counts to experts 0..7);
#   * ERGO_SPEC_RS=1 (default with ERGO_SPEC): decode-kernel batches of ERGO_SPEC_RS_MIN (2) <= T <= PF_DECODE_MAX
#     finalize by reduce-scatter of the fp32 route rows + per-shard RMSNorm (row sum of squares all-reduced) +
#     all-gather, like the prefill path:
#     ~half the PCIe bytes of all-reducing [(8+1)T, H] fp32 (T = 9: 2.65 MB per layer).
_SPEC = os.environ.get("ERGO_SPEC", "0") == "1"
_BLK_DIV = float(os.environ.get("ERGO_BLK_DIV", "1"))
_PRED_ASYNC = os.environ.get("ERGO_PRED_ASYNC", "0") == "1"   # predictor net on a side stream, applied a step later
# ERGO_SALP=1 (default off = unchanged): also accumulate sum p^2 (routing weight incl. routed scale, squared) per expert
# alongside the routing counts, same rows / weights / block scaling, for a salience-feature net (threads/40-ergo/
# salpred_train.py, checkpoint feat "p2": sal feature = p2 * c_e / mL). Off: no extra tensor, no extra op.
_SALP = os.environ.get("ERGO_SALP", "0") == "1"
# ERGO_PROTECT (unset = off, unchanged): N > 0 = an expert promoted by a swap is not demoted by the capped refresh until it
# has been routed at least once since promotion, or for at most N refreshes (evictions go to the lowest-score unprotected
# residents); 0 = only track + log "wasted" swaps (promoted experts evicted with zero hits since promotion).
_PROTECT = int(os.environ["ERGO_PROTECT"]) if os.environ.get("ERGO_PROTECT", "") != "" else None
CNT_MAX = int(os.environ.get("ERGO_CNT_MAX", "64")) if _SPEC else 2 * BMAX
# ERGO_JT2=1 (default off = unchanged; branch jt2, PROGRESS "jT -> oracle gap"): the hot set is refreshed every ERGO_JT2_TOK
# (4) COMMITTED tokens instead of once per BLOCK. The jT checkpoint (ERGO_NET, needs ERGO_SALP=1) is re-run at every refresh
# on history ALIGNED TO THE REFRESH POINT: 32 fine blocks of 16 committed tokens + 32 chunks of 128 before them, rebuilt from
# a host prefix-sum ring of per-step sum-p^2 stats (one entry per engine step, ERGO_JT2_RING steps). Committed tokens come
# from the scheduler's num_output_tokens deltas (fallback: rows / ERGO_JT2_TPS). Selection = Runtime._select (hysteresis
# ERGO_HM, ERGO_PROTECT unchanged) with the per-refresh swap cap as a safety limit plus a token bucket of ERGO_JT2_RATE swaps
# per layer per committed token (burst ERGO_JT2_BURST; RATE 0 = no bucket). jT runs on a side stream; its scores are applied
# at a later engine step (no device sync on the decode path).
_JT2 = os.environ.get("ERGO_JT2", "0") == "1"
_JT2_TOK = float(os.environ.get("ERGO_JT2_TOK", "4"))
_JT2_RATE = float(os.environ.get("ERGO_JT2_RATE", "0.25"))
_JT2_BURST = float(os.environ.get("ERGO_JT2_BURST", "16"))
_JT2_RING = int(os.environ.get("ERGO_JT2_RING", "2048"))
_JT2_TPS = float(os.environ.get("ERGO_JT2_TPS", "2.37"))
# Swap-path host cost (2026-12-07 "Why a swap costs decode time"; all default off = unchanged). The decode streamer is a
# Python thread in the worker process: every promotion runs ~0.2-0.3 ms of GIL-held host work (Layer.rows, two pin_memory
# allocations + H2D in Mailbox.post, ~8 CUDA launches, a new Event) with release points only at reads / syncs, so a 16-promotion
# group can hold the GIL for milliseconds while the worker thread waits to launch the next decode step.
#   ERGO_SWAP_LEAN=1: cached level-4 table-row templates (row = template + slot pointer), per-expert persistent pinned
#     mailbox staging (no pin_memory per post; safe: one outstanding op per expert), reused staging Events.
#   ERGO_SWAP_YIELD=1: release the GIL (time.sleep(0)) after every promotion / demotion post.
#   ERGO_SWITCH_US=N: sys.setswitchinterval(N us) for the whole process (CPython default 5000 us = the longest a thread that
#     never blocks can keep a waiting thread off the GIL).
_SWAP_LEAN = os.environ.get("ERGO_SWAP_LEAN", "0") == "1"
_SWAP_YIELD = os.environ.get("ERGO_SWAP_YIELD", "0") == "1"
if os.environ.get("ERGO_SWITCH_US", ""):
    sys.setswitchinterval(float(os.environ["ERGO_SWITCH_US"]) * 1e-6)
# ERGO_SWAP_PACE=N (default 0 = off): at most N promotions per engine step per rank (credits added in on_step, burst 2N), so
#   the GPU work of a swap burst (H2D of 5.6 MB + 2 repack kernels per promotion) is spread across decode steps.
# ERGO_SWAP_PROF=1 (diagnostic, default off): CUDA events around each promotion's H2D and repack on the streamer stream (read
#   after the streamer's own synchronize: no decode-path sync) + per-window wall time per engine step vs promotions completed
#   in the window, logged every ERGO_SWAP_PROF_WIN (256) steps: the in-situ ms-of-step-time-per-promotion regression.
_SWAP_PACE = int(os.environ.get("ERGO_SWAP_PACE", "0"))
_SWAP_PACE_WAIT = float(os.environ.get("ERGO_SWAP_PACE_WAIT_MS", "50")) / 1e3
_SWAP_PROF = os.environ.get("ERGO_SWAP_PROF", "0") == "1"
# Streamer throughput (2026-12-07 "Swap A/B follow-up": resident lags plan because one serial streamer per rank is ~67% busy
# reading misses at HM 1). Both default off = unchanged.
# ERGO_SWAP_SYNC=1: the streamer drains its queue and syncs the residency to the LATEST plan (Runtime.hot): demotions of every
#   resident that is no longer planned, then promotions of planned non-residents in descending score (Runtime.score) order;
#   a promotion whose expert is no longer planned when its turn comes is skipped. Superseded queue items are never executed.
# ERGO_DEC_PIPE=1 (needs ERGO_DEC_DIO=1 and ERGO_DEC_SETS >= 2): the next group's misses are read (one merged O_DIRECT batch
#   across layers instead of one batch per layer) on a reader thread while the current group's H2D / repack / mailbox
#   posts are issued, so reads overlap the host work and each other's latency.
_SWAP_SYNC = os.environ.get("ERGO_SWAP_SYNC", "0") == "1"
# ERGO_SWAP_SKIP=1: keep FIFO order, but skip a queued PROMOTION whose expert is no longer planned when its turn comes.
#   Demotions always run: skipping a re-planned demotion while the same item's promotion ran consumed a slot that only a
#   LATER queue item would free -> spare slots exhausted -> streamer spun forever (2026-12-08 04:18Z incident).
_SWAP_SKIP = os.environ.get("ERGO_SWAP_SKIP", "0") == "1"
# ERGO_STREAM_FAILSAFE (default 1; 0 = the old unbounded waits): the streamer's waits (free slot, mailbox applied) are bounded.
#   A batch is ABANDONED (remaining promotions dropped, residency resynced to the plan Runtime.hot afterwards) when a slot
#   borrow is pending for ERGO_STREAM_HELD_ABORT_S (0.5), when the pool has no free slot and nothing pending that could free
#   one, or when any single wait exceeds ERGO_STREAM_WAIT_S (30). 2026-12-08 04:18Z incident: a streamer spinning forever in
#   `while not P.free` blocked an LMPFW borrow -> all-reduce hang on the other ranks -> EngineDead.
_STREAM_FAILSAFE = os.environ.get("ERGO_STREAM_FAILSAFE", "1") == "1"
_STREAM_HELD_ABORT = float(os.environ.get("ERGO_STREAM_HELD_ABORT_S", "0.5"))
_STREAM_WAIT = float(os.environ.get("ERGO_STREAM_WAIT_S", "30"))
# ...and the timeout only counts while the engine runs forward steps (ERGO_STREAM_WAIT_STEPS, default 4, engine steps during
# the wait): mailboxes (demotion -> free slot, previous op on an expert) are applied only by a forward, so on an IDLE server a
# wait for them is legitimate, not a hang (2026-12-08 08:38-08:40Z: 16 false abandons after a 1782-slot borrow return, refill
# 1892 ups needed ~110 slots from demotions that only the next request's forward could apply).
_STREAM_WAIT_STEPS = int(os.environ.get("ERGO_STREAM_WAIT_STEPS", "4"))


class _Abandon(Exception):
    """Streamer: give up the current batch (ERGO_STREAM_FAILSAFE)"""
_DEC_PIPE = os.environ.get("ERGO_DEC_PIPE", "0") == "1"
_SWAP_PROF_WIN = int(os.environ.get("ERGO_SWAP_PROF_WIN", "256"))
_SPEC_RS = _SPEC and os.environ.get("ERGO_SPEC_RS", "1") == "1"
SPEC_RS_MIN = int(os.environ.get("ERGO_SPEC_RS_MIN", "2"))  # tokens; T = 1 (plain decode) keeps the all-reduce


def _add_p2(L, ids, w, bad, T):
    """ERGO_SALP: RT.p2[layer] += p^2 per routed expert, with the count weights (0 for padding / junk rows)."""
    RT.p2[L - L0].index_add_(0, ids.reshape(-1), torch.nan_to_num(w.float().reshape(-1).square()) * _count_weights(bad, T))


def _count_weights(bad, T):
    """[T*TOPK] fp32 weights for the predictor's routing counts: 0 for clamped (junk-id) rows and padding rows"""
    w = (~bad).float()
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
        if is_forward_context_available():
            p = get_forward_context().is_padding
            if p is not None and p.shape[0] == T:
                w = w * (~p).float()
    except ImportError:                             # unit tests without vLLM
        pass
    return w[:, None].expand(T, TOPK).reshape(-1)


def finalize_rs_shard(y, ss, w, ids, norm_scale_cols, eps):
    """Reduce-scatter finalize, one TP rank's column shard. y fp32 [T*TOPK, Hc] = the rank's columns of the reduced
    route rows, ss fp32 [T*TOPK] = all-reduced row sums of squares over all H columns, w [T, TOPK] route weights,
    norm_scale_cols fp32 [NE, Hc] -> bf16 [T, Hc]: sum_k w[t,k] * bf16(rmsnorm(row(t,k)) * scale[e]) accumulated in
    fp32 in k order (= ops.expert_rmsnorm_weighted_sum on these columns)."""
    T = w.shape[0]
    rstd = torch.rsqrt(ss / H + eps)[:, None]
    nr = (y * rstd * norm_scale_cols[ids.reshape(-1)]).to(torch.bfloat16).view(T, TOPK, -1)
    return torch.einsum("tkh,tk->th", nr.float(), w.float()).to(torch.bfloat16)   # one kernel (was 3 x TOPK)


class Mailbox:
    """graph-safe table updates (moe.Mailbox): apply() runs on the compute stream before the layer's experts,
    post() stages a row from the streamer's side stream."""

    def __init__(s, ly):
        dev = ly.table.device; s.ly = ly
        s.stage = torch.zeros(NE, TBL_W, dtype=torch.int64, device=dev); s.seq = torch.zeros(NE, dtype=torch.int32, device=dev)
        s.applied = torch.zeros(NE, dtype=torch.int32, device=dev)
        s.applied_host = torch.zeros(NE, dtype=torch.int32).pin_memory()
        s.hseq = [0] * NE; s.pins = []

    def apply(s):
        ext().mailbox(s.ly.table, s.stage, s.seq, s.applied, s.applied_host.data_ptr())

    def post(s, e, row, stream):
        assert s.done(e), "one outstanding op per expert"
        s.hseq[e] += 1
        r = row.pin_memory(); q = torch.tensor([s.hseq[e]], dtype=torch.int32).pin_memory(); s.pins += [r, q]
        with torch.cuda.stream(stream):
            s.stage[e].copy_(r, non_blocking=True); s.seq[e:e + 1].copy_(q, non_blocking=True)

    def post_lean(s, e, row, stream):
        """ERGO_SWAP_LEAN: post() from per-expert persistent pinned staging. Reuse is safe: done(e) (asserted) means the apply
        kernel saw seq[e], whose copy is ordered after stage[e]'s on the same stream, so both earlier H2D reads finished."""
        assert s.done(e), "one outstanding op per expert"
        if not hasattr(s, "pst"):
            s.pst = torch.zeros(NE, TBL_W, dtype=torch.int64).pin_memory(); s.psq = torch.zeros(NE, dtype=torch.int32).pin_memory()
        s.hseq[e] += 1
        s.pst[e].copy_(row); s.psq[e] = s.hseq[e]
        with torch.cuda.stream(stream):
            s.stage[e].copy_(s.pst[e], non_blocking=True); s.seq[e:e + 1].copy_(s.psq[e:e + 1], non_blocking=True)

    def done(s, e):
        return int(s.applied_host[e]) == s.hseq[e]


class SlotPool:
    """level-4 slots in one or more chunks (grow() adds a chunk after the KV cache is allocated)"""

    def __init__(s, n, dev):
        s.dev = dev; s.chunks = []; s.base = []; s.n = 0; s.free = []
        s.grow(n)

    def grow(s, n):
        if n <= 0:
            return
        s.chunks.append(torch.empty(n, SLOT_B, dtype=torch.uint8, device=s.dev)); s.base.append(s.n)
        s.free += list(range(s.n, s.n + n)); s.n += n

    def _loc(s, i):
        for c in range(len(s.base) - 1, -1, -1):
            if i >= s.base[c]:
                return s.chunks[c], i - s.base[c]

    def slot(s, i):
        b, j = s._loc(i); return b[j]

    def ptr(s, i):
        b, j = s._loc(i); return b.data_ptr() + j * SLOT_B


class Streamer:
    """host thread: promote (pread raw residual -> pinned -> H2D -> GPU repack into a slot -> mailbox level-4 row)
    and demote (mailbox level-2 row; the slot returns to the pool once the layer has applied it).

    ERGO_DEC_RAMTIER=1 (default 0 = unchanged): a promotion whose residual sits in the LMPF pinned RAM tier
    (lmpf_fast, ERGO_RING_RAM_GB) is H2D'd straight from the tier row (no read); misses fall back to the read below.
    Same raw bytes into the same GPU staging buffer -> same repack -> byte-identical slot records.
    ERGO_DEC_DIO=1 (default 0, needs the lmpf_fast loader with ERGO_LMPF_DIO=1): misses are read by O_DIRECT (stripe
    records with ERGO_STRIPE, else the shard spans) in one native batch into padded pinned rows instead of buffered
    os.preadv of the shard file. ERGO_DEC_SETS=2: two staging sets alternate between read groups, so group b+1's reads
    do not wait for group b's H2D/repack (default 1 = unchanged)."""

    def __init__(s, rt, nbuf=16):
        s.rt = rt; dev = rt.dev; s.q = queue.Queue(); s.st = torch.cuda.Stream(dev)
        lm = getattr(rt, "lmpf", None)
        s.lm = lm if os.environ.get("ERGO_DEC_RAMTIER", "0") == "1" and hasattr(lm, "tier_row") else None
        s.dio = lm if (os.environ.get("ERGO_DEC_DIO", "0") == "1" and hasattr(lm, "read_rows") and getattr(lm, "dio", False)) else None
        s.nb = nbuf; nsets = max(1, int(os.environ.get("ERGO_DEC_SETS", "1"))); n = nbuf * nsets
        if s.dio is not None:                       # page-aligned padded rows [UPS | DNS] (O_DIRECT targets)
            import lmpf_fast
            row = (RAW_UP + 2 * 4096 - 1) // 4096 * 4096 + (RAW_DN + 2 * 4096 - 1) // 4096 * 4096
            s._hown, s.hb = lmpf_fast._pinned_rows(n, row)
        else:
            s.hb = [torch.empty(RAW_B, dtype=torch.uint8).pin_memory() for _ in range(n)]
        s.gb = [torch.empty(RAW_B, dtype=torch.uint8, device=dev) for _ in range(n)]
        s.ev = [None] * n; s.pend = []; s.busy = False
        s.stats = dict(ups=0, downs=0, bytes=0, t=0.0, read_t=0.0)
        s.credit = 0.0; s.prof = []
        if _SWAP_PROF:
            s.stats.update(h2d_ms=0.0, rep_ms=0.0, nprof=0)
        if s.lm is not None:
            s.stats.update(tier_hit=0, tier_miss=0)
        if s.lm is not None or s.dio is not None or nsets > 1:
            log.info("ergo NQ rank %s: decode streamer %d x %d staging, RAM tier %s, O_DIRECT misses %s", getattr(rt, "rank", "?"),
                     nsets, nbuf, "on" if s.lm is not None else "off", "on" if s.dio is not None else "off")
        s.io = ThreadPoolExecutor(int(os.environ.get("ERGO_IO_THREADS", "16")))
        s.th = threading.Thread(target=s.loop, name="ergo-stream", daemon=True); s.th.start()

    def submit(s, ups, downs, pace=True):
        """pace=False: bulk loads (post-grow topup, slot-borrow refill) bypass ERGO_SWAP_PACE"""
        s.q.put((ups, downs, pace))

    def idle(s):
        return s.q.empty() and not s.busy

    def _reap(s):
        P = s.rt.pool; keep = []
        for L, e, i in s.pend:
            if s.rt.lay[L].MB.done(e):
                P.free.append(i)
            else:
                keep.append((L, e, i))
        s.pend = keep

    def loop(s):
        torch.cuda.set_device(s.rt.dev)
        while True:
            ups, downs, pace = s.q.get(); s.busy = True
            while _WARM[0]:
                time.sleep(0.05)
            if _SWAP_SYNC or (getattr(s, "resync", False) and not getattr(s.rt, "held", False)):
                while True:                         # drop superseded items: sync to the latest plan instead
                    try:
                        _, _, p_ = s.q.get_nowait(); pace = pace and p_
                    except queue.Empty:
                        break
                ups, downs = s.sync_lists(); s.resync = False
            t = time.time()
            try:
                s.run(ups, downs, pace)
                if getattr(s, "resync", False) and not getattr(s.rt, "held", False):   # abandoned outside a borrow
                    ups, downs = s.sync_lists(); s.resync = False
                    s.run(ups, downs, False)
            except Exception:
                log.exception("ergo streamer failed")
            s.stats["t"] += time.time() - t; s.busy = False

    def _wait(s, cond, what):
        """wait until cond(); ERGO_STREAM_FAILSAFE: raise _Abandon on a pending borrow / timeout (else the old spin)"""
        t0 = time.time(); n0 = getattr(s.rt, "nsteps", 0)
        while not cond():
            if _STREAM_FAILSAFE:
                w = time.time() - t0
                if getattr(s.rt, "held", False) and w > _STREAM_HELD_ABORT:
                    raise _Abandon(what + ", slot borrow pending")
                if w > _STREAM_WAIT and getattr(s.rt, "nsteps", 0) - n0 >= _STREAM_WAIT_STEPS:
                    raise _Abandon(what + f", {_STREAM_WAIT:.0f} s and >= {_STREAM_WAIT_STEPS} engine steps without progress")
            time.sleep(0.0005)

    def _free_slot(s):
        """pop a free level-4 slot, reaping applied demotions; ERGO_STREAM_FAILSAFE: abandon at once if the pool is empty
        and nothing pending could free a slot (a spin would never end: the balancing demotions are in later items)"""
        P = s.rt.pool

        def have():
            if not P.free:
                s._reap()
                if not P.free and _STREAM_FAILSAFE and not s.pend:
                    raise _Abandon("pool exhausted, nothing pending")
            return bool(P.free)
        if _STREAM_FAILSAFE:
            s._wait(have, "free slot")
        else:
            while not P.free:
                s._reap()
                if not P.free:
                    time.sleep(0.001)
        return P.free.pop()

    def _abandoned(s, why):
        s.stats["abandoned"] = s.stats.get("abandoned", 0) + 1; s.resync = True
        log.warning("ergo streamer rank %s: batch abandoned (%s), residency resyncs to the plan%s", getattr(s.rt, "rank", "?"),
                    why, " after the slot borrow" if getattr(s.rt, "held", False) else "")

    def sync_lists(s):
        """ERGO_SWAP_SYNC: (ups, downs) taking the residency (Layer.slot) to the latest plan rt.hot; ups by descending score"""
        rt = s.rt
        if getattr(rt, "held", False):              # slot borrow in progress: the return path resyncs
            return [], []
        hot = rt.hot; sc = getattr(rt, "score", None)
        sc = sc.numpy() if sc is not None else np.zeros((NL, NE), np.float32)
        ups, downs, us = [], [], []
        for L in sorted(rt.lay):
            l = L - L0; sl = rt.lay[L].slot
            for e in list(sl):
                if not hot[l, e]:
                    downs.append((L, int(e)))
            for e in np.nonzero(hot[l])[0]:
                if int(e) not in sl:
                    ups.append((L, int(e))); us.append(float(sc[l, e]))
        o = np.argsort(-np.asarray(us), kind="stable") if us else []
        return [ups[i] for i in o], downs

    def run(s, ups, downs, pace=True):
        """pace: ERGO_SWAP_PACE credits apply (the boot load calls run() directly with pace=False: no engine step has added
        credit yet, so a paced boot load would wait forever)"""
        if _DEC_PIPE and s.dio is not None and len(s.hb) // s.nb >= 2:
            return s.run_pipe(ups, downs, pace)
        try:
            return s._run_plain(ups, downs, pace)
        except _Abandon as x:
            s.st.synchronize(); s._reap(); s._abandoned(str(x))
            for ly in s.rt.lay.values():
                ly.MB.pins.clear()

    def _run_plain(s, ups, downs, pace=True):
        rt = s.rt; P = rt.pool
        for L, e in downs:
            ly = rt.lay[L]; i = ly.slot.get(e)
            if i is None:
                continue
            s._wait(lambda: ly.MB.done(e), "mailbox (demotion)")
            if _SWAP_LEAN:
                ly.MB.post_lean(e, ly.rows2[e], s.st)
            else:
                ly.MB.post(e, ly.rows2[e], s.st)
            del ly.slot[e]; s.pend.append((L, e, i)); s.stats["downs"] += 1
            if _SWAP_YIELD:
                time.sleep(0)
        s.st.synchronize()
        ups = [(L, e) for L, e in ups if e not in rt.lay[L].slot]
        nb = s.nb; nset = len(s.hb) // nb
        for gi, b0 in enumerate(range(0, len(ups), nb)):
            if getattr(rt, "held", False):              # slot borrow (ergo_lmpfw) waiting: stop; resynced on return
                break
            grp = ups[b0:b0 + nb]; o = (gi % nset) * nb  # staging set of this group
            for k in range(o, o + len(grp)):
                if s.ev[k] is not None:
                    s.ev[k].synchronize()
            t = time.time()
            src = s.stage(grp, o)
            s.stats["read_t"] += time.time() - t
            for j, (L, e) in enumerate(grp):
                k = o + j
                if _SWAP_SKIP and not rt.hot[L - L0, e]:   # superseded while queued (promotions only: a skipped
                    s.stats["skipped"] = s.stats.get("skipped", 0) + 1   # demotion would leave a slot unfreed)
                    continue
                i = s._free_slot(); ly = rt.lay[L]
                try:
                    s._wait(lambda: ly.MB.done(e), "mailbox (promotion)")
                except _Abandon:
                    P.free.append(i); raise
                if _SWAP_PACE and pace:             # ERGO_SWAP_PACE: wait for a per-step promotion credit
                    tw = time.time()                # no engine steps (idle server): proceed after ERGO_SWAP_PACE_WAIT_MS
                    while s.credit < 1 and not getattr(rt, "held", False) and time.time() - tw < _SWAP_PACE_WAIT:
                        time.sleep(0.0002)
                    s.credit = max(0.0, s.credit - 1)
                with torch.cuda.stream(s.st):
                    if _SWAP_PROF:
                        pe = [torch.cuda.Event(enable_timing=True) for _ in range(3)]; pe[0].record(s.st)
                    if src is None:
                        s.gb[k].copy_(s.hb[k], non_blocking=True)
                    else:
                        for v, off in src[j]:
                            s.gb[k][off:off + v.numel()].copy_(v, non_blocking=True)
                    if _SWAP_PROF:
                        pe[1].record(s.st)
                    Layer.fill_slot(s.gb[k], P.slot(i), ly.inv)
                    if _SWAP_PROF:
                        pe[2].record(s.st); s.prof.append(pe)
                    if _SWAP_LEAN:                  # reused Event per staging buffer
                        if not hasattr(s, "_evs"):
                            s._evs = [torch.cuda.Event() for _ in s.gb]
                        s._evs[k].record(s.st); s.ev[k] = s._evs[k]
                    else:
                        ev = torch.cuda.Event(); ev.record(s.st); s.ev[k] = ev
                if _SWAP_LEAN:
                    ly.MB.post_lean(e, ly.row4(P.ptr(i), e), s.st)
                else:
                    ly.MB.post(e, ly.rows(4, P.ptr(i), e)[0], s.st)
                ly.slot[e] = i
                s.stats["ups"] += 1; s.stats["bytes"] += RAW_B
                if _SWAP_YIELD:
                    time.sleep(0)
        s.st.synchronize(); s._reap()
        if _SWAP_PROF and s.prof:                   # all recorded events have completed (stream synchronized above)
            for a_, b_, c_ in s.prof:
                s.stats["h2d_ms"] += a_.elapsed_time(b_); s.stats["rep_ms"] += b_.elapsed_time(c_)
            s.stats["nprof"] += len(s.prof); s.prof = []
        for ly in rt.lay.values():
            ly.MB.pins.clear()

    def _promote(s, L, e, k, src_j, pace):
        """one promotion from staging buffer k (src_j = [(pinned view, offset)] or None = hb[k] whole)"""
        rt = s.rt; P = rt.pool
        i = s._free_slot(); ly = rt.lay[L]
        try:
            s._wait(lambda: ly.MB.done(e), "mailbox (promotion)")
        except _Abandon:
            P.free.append(i); raise
        if _SWAP_PACE and pace:
            tw = time.time()
            while s.credit < 1 and not getattr(rt, "held", False) and time.time() - tw < _SWAP_PACE_WAIT:
                time.sleep(0.0002)
            s.credit = max(0.0, s.credit - 1)
        with torch.cuda.stream(s.st):
            if _SWAP_PROF:
                pe = [torch.cuda.Event(enable_timing=True) for _ in range(3)]; pe[0].record(s.st)
            if src_j is None:
                s.gb[k].copy_(s.hb[k], non_blocking=True)
            else:
                for v, off in src_j:
                    s.gb[k][off:off + v.numel()].copy_(v, non_blocking=True)
            if _SWAP_PROF:
                pe[1].record(s.st)
            Layer.fill_slot(s.gb[k], P.slot(i), ly.inv)
            if _SWAP_PROF:
                pe[2].record(s.st); s.prof.append(pe)
            if not hasattr(s, "_evs"):
                s._evs = [torch.cuda.Event() for _ in s.gb]
            s._evs[k].record(s.st); s.ev[k] = s._evs[k]
        if _SWAP_LEAN:
            ly.MB.post_lean(e, ly.row4(P.ptr(i), e), s.st)
        else:
            ly.MB.post(e, ly.rows(4, P.ptr(i), e)[0], s.st)
        ly.slot[e] = i
        s.stats["ups"] += 1; s.stats["bytes"] += RAW_B
        if _SWAP_YIELD:
            time.sleep(0)

    def run_pipe(s, ups, downs, pace=True):
        """ERGO_DEC_PIPE: = run() with the next group's stage() (merged O_DIRECT batch) on a reader thread"""
        try:
            return s._run_pipe(ups, downs, pace)
        except _Abandon as x:
            s.st.synchronize(); s._reap(); s._abandoned(str(x))
            for ly in s.rt.lay.values():
                ly.MB.pins.clear()

    def _run_pipe(s, ups, downs, pace=True):
        rt = s.rt
        for L, e in downs:
            ly = rt.lay[L]; i = ly.slot.get(e)
            if i is None:
                continue
            s._wait(lambda: ly.MB.done(e), "mailbox (demotion)")
            if _SWAP_LEAN:
                ly.MB.post_lean(e, ly.rows2[e], s.st)
            else:
                ly.MB.post(e, ly.rows2[e], s.st)
            del ly.slot[e]; s.pend.append((L, e, i)); s.stats["downs"] += 1
        s.st.synchronize()
        ups = [(L, e) for L, e in ups if e not in rt.lay[L].slot]
        nb = s.nb; nset = len(s.hb) // nb
        grps = [ups[b0:b0 + nb] for b0 in range(0, len(ups), nb)]
        if not hasattr(s, "rd"):
            s.rd = ThreadPoolExecutor(1)

        def launch(gi):
            o = (gi % nset) * nb
            for k in range(o, o + len(grps[gi])):     # the set's previous H2D must be done before its rows are rewritten
                if s.ev[k] is not None:
                    s.ev[k].synchronize()
            return s.rd.submit(s.stage, grps[gi], o, True)
        fut = launch(0) if grps else None
        try:
            for gi, grp in enumerate(grps):
                if getattr(rt, "held", False):
                    break
                o = (gi % nset) * nb
                t = time.time(); src = fut.result(); s.stats["read_t"] += time.time() - t
                fut = launch(gi + 1) if gi + 1 < len(grps) else None
                for j, (L, e) in enumerate(grp):
                    if (_SWAP_SYNC or _SWAP_SKIP) and not rt.hot[L - L0, e]:   # superseded while queued / read: skip
                        s.stats["skipped"] = s.stats.get("skipped", 0) + 1
                        continue
                    if e in rt.lay[L].slot:
                        continue
                    s._promote(L, e, o + j, None if src is None else src[j], pace)
        finally:
            if fut is not None:
                fut.result()                            # never leave a read in flight into a staging set
        s.st.synchronize(); s._reap()
        if _SWAP_PROF and s.prof:
            for a_, b_, c_ in s.prof:
                s.stats["h2d_ms"] += a_.elapsed_time(b_); s.stats["rep_ms"] += b_.elapsed_time(c_)
            s.stats["nprof"] += len(s.prof); s.prof = []
        for ly in rt.lay.values():
            ly.MB.pins.clear()

    def stage(s, grp, o, merged=False):
        """make the raw residuals of grp = [(L, e)] available on the host for staging buffers o, o+1, ...
        Default (both flags off): read_raw into hb[o + j], returns None (caller copies hb[k] whole, as before).
        Else returns per item [(pinned source view, byte offset in the raw residual)]: a RAM-tier row (hit) or the
        item's own staging row (miss, read here)."""
        rt = s.rt
        if s.lm is None and s.dio is None:
            list(s.io.map(lambda a: rt.lay[a[1]].read_raw(a[2], s.hb[a[0]].numpy()),
                          [(o + j, L, e) for j, (L, e) in enumerate(grp)]))
            return None
        src = [None] * len(grp); miss = []
        for j, (L, e) in enumerate(grp):
            row = s.lm.tier_row(L, e) if s.lm is not None else None
            if row is not None:
                src[j] = s.lm.segs(rt.lay[L], e, row); s.stats["tier_hit"] += 1
            else:
                miss.append(j)
                if s.lm is not None:
                    s.stats["tier_miss"] += 1
        if s.dio is not None and merged and hasattr(s.dio, "read_rows_multi"):   # ERGO_DEC_PIPE: one batch, all layers
            s.dio.read_rows_multi([(rt.lay[grp[j][0]], grp[j][0], grp[j][1], s.hb[o + j]) for j in miss])
            for j in miss:
                L, e = grp[j]; src[j] = s.dio.segs(rt.lay[L], e, s.hb[o + j])
        elif s.dio is not None:                       # O_DIRECT misses, one native batch per layer
            byL = {}
            for j in miss:
                byL.setdefault(grp[j][0], []).append(j)
            for L, js in byL.items():
                s.dio.read_rows(rt.lay[L], L, [(grp[j][1], s.hb[o + j]) for j in js])
            for j in miss:
                L, e = grp[j]; src[j] = s.dio.segs(rt.lay[L], e, s.hb[o + j])
        else:
            list(s.io.map(lambda j: rt.lay[grp[j][0]].read_raw(grp[j][1], s.hb[o + j].numpy()), miss))
            for j in miss:
                src[j] = [(s.hb[o + j], 0)]
        return src


class Runtime:
    """ERGO_NQ = serve tree root; ERGO_NHOT = level-4 slots per layer; ERGO_SPARE = extra slots (swap headroom);
    ERGO_HOT = float | static; ERGO_PRED = ema (count EMA, half-life ERGO_EMA_HL blocks, hysteresis ERGO_HM);
    ERGO_PRIOR = json {L: [256 routing counts]} for the initial / static set."""

    def __init__(s):
        s.lay = {}; s.dev = None; s.pool = None; s.X = None; s.started = False
        s.mode = os.environ.get("ERGO_HOT", "float"); s.nhot = int(os.environ.get("ERGO_NHOT", "70"))
        s.hl = float(os.environ.get("ERGO_EMA_HL", "4")); s.hm = float(os.environ.get("ERGO_HM", "0.5"))
        s.tok = 0.0; s.nblk = 0; s.swaps = 0; s.hit = np.zeros(3)

    def add_layer(s, L, rank, dev):
        with torch.device("cpu"):
            if not s.lay:
                stack_limit(); s.dev = torch.device(dev); s.rank = rank
                nslot = s.nhot * NL + int(os.environ.get("ERGO_SPARE", "64"))
                s.pool = SlotPool(nslot, s.dev)
                s.cnt = torch.zeros(NL, NE, dtype=torch.float32, device=s.dev)
                if _SALP:
                    s.p2 = torch.zeros(NL, NE, dtype=torch.float32, device=s.dev)
                s.W = Work(s.dev)
                s.pfx = dict(Wa=None, Wd=None)
                s.lmpf = None; s.lmpf_min = int(os.environ.get("ERGO_LMPF_MIN", "2048"))
                if os.environ.get("ERGO_LMPF", "1") == "1" or _LMPFW:
                    # ERGO_LMPFW: no per-chunk ring (n = 0, no device buffer); the object is only the loader (native
                    # O_DIRECT reads + RAM tier) that ergo_lmpfw rebases onto its borrowed slots
                    s.lmpf = (__import__("lmpf_fast").make(sys.modules[__name__]) if (os.environ.get("ERGO_LMPF_IMPL", "fast") == "fast" or _LMPFW)
                              else LMPF)(s, 0 if _LMPFW else min(NE - s.nhot, int(os.environ.get("ERGO_LMPF_RING", "96"))))
                    log.info("ergo NQ rank %d: layer-major prefill ring 2 x %d slots (%.1f GiB), >= %d tokens", rank,
                             s.lmpf.n, 2 * s.lmpf.n * SLOT_B / 2**30, s.lmpf_min)
                log.info("ergo NQ rank %d: %d level-4 slots (%.1f GiB), %d per layer", rank, nslot, nslot * SLOT_B / 2**30, s.nhot)
            t = time.time()
            ly = Layer(os.environ["ERGO_NQ"], L, rank, dev)
            ly.MB = Mailbox(ly); ly.slot = {}
            s.lay[L] = ly
            log.info("ergo NQ L%d rank %d: level 2 resident in %.1fs", L, rank, time.time() - t)
            if len(s.lay) == NL:
                s.start()

    def prior(s):
        p = os.environ.get("ERGO_PRIOR", "")
        for q in ([p] if p else []) + [os.environ["ERGO_NQ"] + "/serving/prior_decode.json", os.environ["ERGO_NQ"] + "/serving/prior.json"]:
            if q and os.path.exists(q):
                d = json.load(open(q)); s.mL = d.get("_mL")
                log.info("ergo NQ: routing prior %s", q)
                return np.array([d[str(L)] for L in range(L0, L0 + NL)], np.float64)
        log.warning("ergo NQ: no prior %s, initial hot set = experts 0..%d", p, s.nhot - 1)
        return np.tile(np.arange(NE, 0, -1, dtype=np.float64), (NL, 1))

    def _load_net(s, npath, pr, fb):
        """ERGO_NET checkpoint -> predictor; a missing / unloadable checkpoint, or a salience net without ERGO_SALP=1,
        falls back to the count net (fb) with a warning, so the server still starts; no file at all -> EMA."""
        for path in ([npath, fb] if npath != fb else [fb]):
            if not os.path.exists(path):
                log.warning("ergo NQ: predictor %s not found%s", path, " -> falling back to " + fb if path != fb else "")
                continue
            try:
                net = make_predictor(path, pr, getattr(s, "mL", None), s.dev)
            except Exception:
                log.exception("ergo NQ: predictor %s failed to load%s", path, " -> falling back to " + fb if path != fb else "")
                continue
            if getattr(net, "salp", False) and not _SALP:
                log.warning("ergo NQ: predictor %s needs sum p^2 block stats (ERGO_SALP=1) -> falling back to %s", path, fb)
                continue
            s.net_path = path
            return net
        return None

    def start(s):
        pr = s.prior(); s.pr = torch.tensor(pr / pr.sum(1, keepdims=True), dtype=torch.float32)
        top = np.argsort(-pr, 1)[:, :s.nhot]
        s.hot = np.zeros((NL, NE), bool); s.hot[np.arange(NL)[:, None], top] = True
        s.ema = torch.zeros(NL, NE)
        if _PROTECT is not None:                    # promoted-by-swap / hit-since-promotion / refreshes-since-promotion
            s.pprom = np.zeros((NL, NE), bool); s.pused = np.zeros((NL, NE), bool); s.page = np.zeros((NL, NE), np.int64)
            s.pwasted = 0; s.pproms = 0
        s.swap_cap = int(os.environ.get("ERGO_SWAP_CAP", "3"))
        s.net = None
        fb = os.environ["ERGO_NQ"] + "/serving/predictor/net_cnt.pt"           # count net: always the fallback
        npath = os.environ.get("ERGO_NET", fb)
        if os.environ.get("ERGO_PRED", "net") == "net":
            s.net = s._load_net(npath, pr, fb)
        s.j2on = False
        if _JT2:
            if isinstance(s.net, JT2Predictor):
                s._jt2_init()
                log.info("ergo NQ rank %d: ERGO_JT2 refresh every %g committed tokens, swap cap %d/layer/refresh, bucket %g "
                         "swaps/layer/token (burst %g), hm %g, ring %d steps", s.rank, _JT2_TOK, s.swap_cap, _JT2_RATE,
                         _JT2_BURST, s.hm, s.net.M)
            else:
                log.warning("ergo NQ: ERGO_JT2=1 needs a jT checkpoint (ERGO_NET) and ERGO_SALP=1 -> JT2 off")
        if s.net is not None:
            log.info("ergo NQ rank %d: hot-set predictor = %s %s (fallback EMA: ERGO_PRED=ema)", s.rank,
                     type(s.net).__name__, s.net_path)
        else:
            log.info("ergo NQ rank %d: hot-set predictor = EMA count, half-life %g blocks", s.rank, s.hl)
        s.X = Streamer(s)
        t = time.time()
        s.X.run([(L0 + l, int(e)) for l in range(NL) for e in np.nonzero(s.hot[l])[0]], [], pace=False)
        torch.cuda.synchronize(s.dev)
        log.info("ergo NQ rank %d: initial hot set (%s, %d/layer) at level 4 in %.1fs (%.1f GB read)", s.rank, s.mode,
                 s.nhot, time.time() - t, s.X.stats["bytes"] / 1e9)

    def grow(s):
        """After the KV cache is final: turn free GPU memory (minus ERGO_GROW_RESERVE_GB for prefill transients) into
        more level-4 slots per layer. The per-layer increase is the minimum over the TP ranks (same hot set size
        everywhere)."""
        res = float(os.environ.get("ERGO_GROW_RESERVE_GB", "3.0"))
        try:                                        # load-time pinned staging cached by torch's host allocator
            torch._C._host_emptyCache()
        except Exception:
            pass
        if os.environ.get("ERGO_GROW_EMPTY", "1") == "1":
            # warmup's MNBT-sized prefill transients sit in the caching allocator: without this they count against the
            # slots on top of the reserve that is meant to hold them
            cached = torch.cuda.memory_reserved(s.dev) - torch.cuda.memory_allocated(s.dev)
            torch.cuda.empty_cache()
            log.info("ergo NQ grow: released %.2f GiB cached allocator memory before sizing (reserve %.1f GiB)",
                     cached / 2**30, res)
        free = torch.cuda.mem_get_info(s.dev)[0] - int(res * 2**30)
        add = max(0, free // SLOT_B // NL)
        try:
            from vllm.distributed import get_tp_group
            t = torch.tensor([add], dtype=torch.int64, device=s.dev)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=get_tp_group().device_group)
            add = int(t.item())
        except Exception:
            log.exception("ergo NQ grow: TP min failed, not growing"); add = 0
        add = min(add, int(os.environ.get("ERGO_NHOT_MAX", "200")) - s.nhot)
        if add > 0:
            s.pool.grow(add * NL); s.nhot += add; s.topup = True
        s.mem_base = torch.cuda.memory_allocated(s.dev); torch.cuda.reset_peak_memory_stats(s.dev)
        log.info("ergo NQ rank %d: slot pool grown by %d/layer -> %d hot slots/layer (%.1f GiB pool, %.1f GiB free left)",
                 s.rank, max(add, 0), s.nhot, s.pool.n * SLOT_B / 2**30, torch.cuda.mem_get_info(s.dev)[0] / 2**30)

    # ---- predictor (host side, after every engine step; identical on every rank: same routing everywhere) ----
    def on_step(s, ntok, nreq, prefill):
        s.nsteps = getattr(s, "nsteps", 0) + 1     # engine steps (streamer failsafe: a wait only times out while stepping)
        if s.X is None:
            return
        if _SWAP_PACE:
            s.X.credit = min(s.X.credit + _SWAP_PACE, 2.0 * _SWAP_PACE)
        if _SWAP_PROF and not prefill:
            s._swap_prof_step()
        if prefill:                                 # forward recorded the prompt tail's routing counts as one block
            if _SALP:
                s._end(s.cnt.clone(), dec=False, p2=s.p2.clone()); s.p2.zero_()
            else:
                s._end(s.cnt.clone(), dec=False)
            s.cnt.zero_(); s.tok = 0.0; s.nrows = 0.0
            if s.lmpf is not None and s.lmpf.stats["routes"]:
                st = s.lmpf.stats
                log.info("ergo LMPF: %d visits, level-4 share of prefill routes %.3f, %.1f GB read, ring wait %.1fs, %d sync | "
                         "torch peak alloc %.2f GiB reserved %.2f GiB free %.2f GiB",
                         st["visits"], st["routes4"] / st["routes"], st["bytes"] / 1e9, st["wait"], st["sync"],
                         (torch.cuda.max_memory_allocated(s.dev) - getattr(s, "mem_base", 0)) / 2**30, torch.cuda.memory_reserved(s.dev) / 2**30,
                         torch.cuda.mem_get_info(s.dev)[0] / 2**30)
                if "tier_hit" in st:
                    log.info("ergo LMPF RAM tier: hit %d fill %d miss %d", st["tier_hit"], st["tier_fill"], st["tier_miss"])
            return
        if getattr(s, "j2on", False):               # ERGO_JT2: fine-cadence refresh path (replaces the BLOCK path)
            return s._jt2_on_step(ntok, nreq)
        np_ = getattr(s, "_npend", None)
        if np_ is not None and np_[1].query():     # ERGO_PRED_ASYNC: the net's scores have landed -> hot-set update
            s._net_done()
        pend = getattr(s, "_pend", None)
        if pend is not None and pend[1].query():   # previous block's counts have landed on the host (no sync)
            s._pend = None
            if _SALP:
                s._end(pend[0][0].clone(), p2=pend[0][1].clone())
            else:
                s._end(pend[0].clone())
        # block length: BLOCK tokens per stream. Spec verify steps carry k+1 rows per stream (mostly rejected drafts), so
        # counting rows ends a block every ~2 verify steps and the predictor then swaps ~3x more often per second than
        # plain decode (streamer saturated, resident hot share far below predicted). ERGO_BLK_DIV / knob blk_div divides
        # the per-step row count (e.g. k+1 = one block per BLOCK verify steps); counts stay normalised per row.
        s.tok += ntok / max(nreq, 1) / _knob("blk_div", _BLK_DIV)
        s.nrows = getattr(s, "nrows", 0.0) + ntok
        if s.tok >= BLOCK and getattr(s, "_pend", None) is None:
            # counts go to pinned host memory asynchronously and are consumed at a later step: a blocking .cpu() here
            # stalled vLLM's async scheduling every block (every ~2 verify steps with DSpark)
            if not hasattr(s, "_cpin"):
                s._cpin = torch.empty((2, NL, NE) if _SALP else (NL, NE), dtype=torch.float32).pin_memory()
            if _SALP:                               # same per-row normalisation as the counts
                c = torch.stack([s.cnt, s.p2]) * (BLOCK / max(s.nrows, 1.0)); s.p2.zero_()
            else:
                c = s.cnt * (BLOCK / max(s.nrows, 1.0))
            s.cnt.zero_(); s.tok = 0.0; s.nrows = 0.0
            s._cpin.copy_(c, non_blocking=True); ev = torch.cuda.Event(); ev.record()
            s._pend = (s._cpin, ev)

    def _end(s, cnt, dec=True, p2=None):
        if getattr(s, "_npend", None) is not None:  # ERGO_PRED_ASYNC: previous block's scores first (keeps the order;
            s._npend[1].synchronize(); s._net_done()   # also before net.reset() frees state the side stream may use)
        c = cnt.cpu()
        if dec:
            s._book(c, p2)
        if s.mode != "float":
            return
        if not dec and s.net is not None:          # new request: the net's chain state restarts (pred_train features)
            s.net.reset()
            if getattr(s, "j2on", False):
                s._jt2_reset()
        a = 0.5 ** (1.0 / s.hl)
        s.ema = a * s.ema + (1 - a) * c
        use_net = s.net is not None and _knob("pred", "net") == "net"
        if s.net is not None and _PRED_ASYNC and dec:
            # ERGO_PRED_ASYNC=1: the net runs on a side stream and its scores land in pinned memory; the hot-set update
            # happens at a later engine step once its event has completed (no device sync on the decode critical path)
            dv = s.net.dev; side = s._pside if hasattr(s, "_pside") else torch.cuda.Stream(dv)
            s._pside = side
            side.wait_stream(torch.cuda.current_stream(dv))
            with torch.cuda.stream(side):
                Sg = s.net.step_dev(c, p2)
                if not hasattr(s, "_spin"):
                    s._spin = torch.empty(Sg.shape, dtype=torch.float32).pin_memory()
                s._spin.copy_(Sg, non_blocking=True); ev = torch.cuda.Event(); ev.record(side)
            s._npend = (use_net, ev)
            return
        if s.net is not None:
            Sn = s.net.step(c, p2)                 # always stepped, so its state is current when switched back on
        if use_net:
            S = Sn
        else:
            S = s.ema + 1e-4 * s.pr
        s._select(S)

    def _swap_prof_step(s):
        """ERGO_SWAP_PROF: wall time per decode engine step vs promotions completed, per window of ERGO_SWAP_PROF_WIN steps"""
        now = time.perf_counter(); st = s.X.stats
        w = getattr(s, "_spw", None)
        if w is None:
            s._spw = dict(t=now, n=0, ups=st["ups"], h=st["h2d_ms"], r=st["rep_ms"], np=st["nprof"]); return
        w["n"] += 1
        if w["n"] >= _SWAP_PROF_WIN:
            dn = st["nprof"] - w["np"]
            log.info("ergo swapprof rank %d: %d decode steps, %.2f ms/step wall, %.2f promotions/step, GPU per promotion: H2D %.3f ms "
                     "repack %.3f ms", s.rank, w["n"], 1e3 * (now - w["t"]) / w["n"], (st["ups"] - w["ups"]) / w["n"],
                     (st["h2d_ms"] - w["h"]) / max(dn, 1), (st["rep_ms"] - w["r"]) / max(dn, 1))
            s._spw = dict(t=now, n=0, ups=st["ups"], h=st["h2d_ms"], r=st["rep_ms"], np=st["nprof"])

    def _book(s, c, p2=None):
        """bookkeeping of a served decode block / refresh interval: hit stats, route log, ERGO_PROTECT, salience log"""
        cn = c.numpy(); applied = np.zeros((NL, NE), bool)
        for l in range(NL):
            ly = s.lay[L0 + l]; applied[l, list(ly.slot)] = True
        rl = os.environ.get("ERGO_ROUTELOG")
        if rl and s.rank == 0:                  # per decode block: counts (f16) + resident mask (bits), for hot_report.py
            if not hasattr(s, "_rl"):
                s._rl = open(f"{rl}.r0.bin", "ab")
            s._rl.write(cn.astype(np.float16).tobytes()); s._rl.write(np.packbits(applied, axis=1).tobytes()); s._rl.flush()
        s.hit += [cn.sum(), (cn * applied).sum(), (cn * s.hot).sum()]
        if _PROTECT is not None:
            s._prot_block(cn)
        if _SALP and p2 is not None:            # salience-weighted 4-bit coverage: sum p^2 * c_e (c_e of a salp net, else 1)
            q = p2.cpu().numpy().astype(np.float64)
            if not hasattr(s, "_salce"):        # ERGO_SALP_CE = json {L: [256]} (logging weights; default: the net's c_e)
                f = os.environ.get("ERGO_SALP_CE", "")
                t = None
                if f:
                    try:
                        t = json.load(open(f))
                    except Exception:
                        log.warning("ergo NQ: ERGO_SALP_CE %s unreadable -> salience log uses the net's c_e", f)
                if t is not None:
                    s._salce = np.array([t[str(L)] for L in range(L0, L0 + NL)], np.float64)
                else:
                    ce = getattr(s.net, "ce", None) if s.net is not None else None
                    s._salce = ce.cpu().numpy().astype(np.float64) if ce is not None else None
            if s._salce is not None:
                q = q * s._salce
            s.hitq = getattr(s, "hitq", np.zeros(3)) + [q.sum(), (q * applied).sum(), (q * s.hot).sum()]
            if s.nblk % 50 == 49 and s.hitq[0] > 0:
                log.info("ergo hot %% of salience (decode, sum p^2 * c_e): resident %.1f predicted %.1f",
                         100 * s.hitq[1] / s.hitq[0], 100 * s.hitq[2] / s.hitq[0])
        s.nblk += 1
        if s.nblk % 50 == 0 and s.hit[0]:
            st = s.X.stats
            mkto = -1
            if _MK:                             # bounded P2P spins that hit MK_SPIN_NS (5 s) since boot; must stay 0
                import mk_decode
                mkto = mk_decode.ext().timeouts()
                if mkto > getattr(s, "_mkto", 0):   # a timed-out wait continues on stale buffers -> output may be WRONG
                    log.error("ergo MK P2P wait TIMEOUT: rank %d, %d new (total %d) in decode blocks %d-%d (layer not "
                              "recorded: device-global counter); outputs since the last check may be wrong",
                              s.rank, mkto - getattr(s, "_mkto", 0), mkto, getattr(s, "_mkto_blk", 0), s.nblk)
                s._mkto, s._mkto_blk = mkto, s.nblk
            log.info("ergo hot %% of activated (decode): resident %.1f predicted %.1f | %d blk %d swaps | io %.1f GB %.0fs read | mk_timeouts %d",
                     100 * s.hit[1] / s.hit[0], 100 * s.hit[2] / s.hit[0], s.nblk, s.swaps, st["bytes"] / 1e9, st["read_t"], mkto)
            if "tier_hit" in st:                # ERGO_DEC_RAMTIER: promotions served from the pinned RAM tier
                n_ = st["tier_hit"] + st["tier_miss"]
                log.info("ergo decode RAM tier: hit %d miss %d (%.1f%% of promotions)", st["tier_hit"], st["tier_miss"],
                         100 * st["tier_hit"] / max(n_, 1))
    # ---- ERGO_JT2: refresh every ERGO_JT2_TOK committed tokens with refresh-aligned jT ----
    def _jt2_init(s):
        s.j2on = True; s._j2no = {}; s._j2c = 0.0; s._j2cp = None; s._j2pend = None; s._j2nocnt = 0
        s._j2stat = np.zeros(4)                     # refreshes, applied, bucket-skipped, swaps
        s._jt2_reset()

    def _jt2_reset(s):
        s._j2acc_c = np.zeros((NL, NE), np.float64); s._j2acc_q = np.zeros((NL, NE), np.float64)
        s._j2rows = 0.0; s._j2toks = 0.0; s._j2tok = 0.0; s._j2b = _JT2_BURST
        s._j2cp = None; s._j2pend = None

    def _jt2_commit(s, so):
        """committed tokens per stream since the previous engine step, from the scheduler's num_output_tokens"""
        try:
            for r in (getattr(so, "scheduled_new_reqs", None) or []):
                s._j2no[r.req_id] = 0
            for r in (getattr(so, "finished_req_ids", None) or ()):
                s._j2no.pop(r, None)
            cr = getattr(so, "scheduled_cached_reqs", None)
            ids, no = getattr(cr, "req_ids", None), getattr(cr, "num_output_tokens", None)
            if ids is None or no is None or len(ids) != len(no):
                raise AttributeError("num_output_tokens")
            if not len(ids):
                return
            d = 0
            for r, n in zip(ids, no):
                d += max(0, int(n) - s._j2no.get(r, 0)); s._j2no[r] = int(n)
            s._j2c += d / len(ids)
        except Exception:                           # fallback: a fixed committed-tokens-per-step estimate
            s._j2nocnt += 1
            if s._j2nocnt == 1:
                log.warning("ergo JT2: scheduler num_output_tokens unavailable -> %g committed tokens per step (ERGO_JT2_TPS)",
                            _JT2_TPS)
            s._j2c += _JT2_TPS

    def _jt2_on_step(s, ntok, nreq):
        pend = s._j2pend
        if pend is not None and pend.query():       # jT scores of an earlier refresh have landed -> select
            s._j2pend = None; s._jt2_apply(s._j2spin.clone())
        cp = s._j2cp
        if cp is not None and cp[0].query():        # stats of earlier steps have landed on the host
            s._j2cp = None
            s._jt2_landed(s._j2cpin[0].numpy().copy(), s._j2cpin[1].numpy().copy(), cp[1], cp[2])
        s._j2rows += ntok; s._j2toks += s._j2c; s._j2c = 0.0
        if s._j2cp is None:                         # one copy in flight; otherwise keep accumulating on the device
            if not hasattr(s, "_j2cpin"):
                s._j2cpin = torch.empty((2, NL, NE), dtype=torch.float32).pin_memory()
            s._j2cpin.copy_(torch.stack([s.cnt, s.p2]), non_blocking=True); s.cnt.zero_(); s.p2.zero_()
            ev = torch.cuda.Event(); ev.record()
            s._j2cp = (ev, s._j2rows, s._j2toks); s._j2rows = 0.0; s._j2toks = 0.0

    def _jt2_landed(s, cn, q, rows, toks):
        """host: one landed stats interval (counts, sum p^2, rows, committed tokens) -> ring; refresh when due"""
        s.net.push(q, rows, toks)
        s._j2acc_c += cn; s._j2acc_q += q; s._j2tok += toks
        if s.net.since >= _JT2_TOK and s._j2pend is None:
            s._book(torch.from_numpy(s._j2acc_c), torch.from_numpy(s._j2acc_q))
            s._j2acc_c[:] = 0; s._j2acc_q[:] = 0
            s._jt2_launch()

    def _jt2_launch(s):
        fine, coarse, rpos = s.net.inputs()
        s._j2stat[0] += 1
        dv = s.net.dev
        if dv.type != "cuda":                       # CPU (tests): synchronous
            s._jt2_apply(s.net.refresh_dev(fine, coarse, rpos).cpu())
            return
        side = s._pside if hasattr(s, "_pside") else torch.cuda.Stream(dv)
        s._pside = side
        side.wait_stream(torch.cuda.current_stream(dv))
        with torch.cuda.stream(side):
            Sg = s.net.refresh_dev(fine, coarse, rpos)
            if not hasattr(s, "_j2spin"):
                s._j2spin = torch.empty(Sg.shape, dtype=torch.float32).pin_memory()
            s._j2spin.copy_(Sg, non_blocking=True); ev = torch.cuda.Event(); ev.record(side)
        s._j2pend = ev

    def _jt2_apply(s, S):
        """token-bucket swap budget (ERGO_JT2_RATE swaps / layer / committed token) + the per-refresh cap -> _select"""
        cap = _knob("swap_cap", s.swap_cap)
        if _JT2_RATE > 0:
            s._j2b = min(_JT2_BURST, s._j2b + _JT2_RATE * s._j2tok); s._j2tok = 0.0
            cap = min(cap, int(s._j2b))
        if cap <= 0:
            s._j2stat[2] += 1
            return
        before = s.hot
        s._select(S, cap=cap)
        n = int((s.hot & ~before).sum())
        s._j2stat[1] += 1; s._j2stat[3] += n
        if _JT2_RATE > 0:
            s._j2b -= n / NL
        if int(s._j2stat[1]) % 500 == 0:
            log.info("ergo JT2: %d refreshes (%d applied, %d bucket-skipped), %.2f swaps/layer/refresh",
                     *s._j2stat[:3].astype(int), s._j2stat[3] / max(s._j2stat[1], 1) / NL)

    def _prot_block(s, cn):
        """ERGO_PROTECT: a decode block served by s.hot finished with counts cn [NL, NE]."""
        s.pused |= (cn > 0) & s.hot
        s.page += 1
        if s.nblk % 50 == 49 and s.pproms:
            log.info("ergo protect(%d): %d promotions, %d evicted with zero hits since promotion (%.1f%%)", _PROTECT,
                     s.pproms, s.pwasted, 100 * s.pwasted / s.pproms)

    def _protected(s):
        """[NL, NE] bool: residents that the capped refresh must not demote (ERGO_PROTECT = N > 0)."""
        if not _PROTECT:
            return np.zeros((NL, NE), bool)
        return s.hot & s.pprom & ~s.pused & (s.page <= _PROTECT)

    def _net_done(s):
        use_net, ev = s._npend; s._npend = None
        S = s._spin.clone() if use_net else s.ema + 1e-4 * s.pr
        s._select(S)

    def _select(s, S, cap=None):
        """cap: per-layer swap cap override (ERGO_JT2 token bucket); None = knob swap_cap / ERGO_SWAP_CAP (unchanged)"""
        sc = S * torch.where(torch.from_numpy(s.hot), 1.0 + s.hm, 1.0)
        s.score = sc                                # slot-borrow victims (ergo_lmpfw): lowest-score residents
        if cap is None:
            cap = _knob("swap_cap", s.swap_cap)     # runtime knob swap_cap (ERGO_SWAP_CAP at boot)
        bulk = False
        if getattr(s, "topup", False) or int(s.hot.sum(1).min()) < s.nhot:   # after grow(): fill up to nhot by score
            s.topup = False; bulk = True
            hot = np.zeros((NL, NE), bool); hot[np.arange(NL)[:, None], torch.topk(sc, s.nhot, 1).indices.numpy()] = True
        elif cap > 0:                               # pred_train.replay_sets SWAP_CAP: best outsiders replace worst residents
            R = torch.from_numpy(s.hot)
            ci, cidx = torch.topk(torch.where(R, torch.full_like(sc, -1e30), sc), cap, 1)
            if _PROTECT:                            # protected residents are never eviction candidates
                Rv = R & ~torch.from_numpy(s._protected())
                wo, widx = torch.topk(torch.where(Rv, -sc, torch.full_like(sc, -1e30)), cap, 1)
            else:
                wo, widx = torch.topk(torch.where(R, -sc, torch.full_like(sc, -1e30)), cap, 1)
            ok = ci > -wo
            hot = s.hot.copy(); rr = np.arange(NL)[:, None].repeat(cap, 1)
            hot[rr[ok.numpy()], cidx.numpy()[ok.numpy()]] = True; hot[rr[ok.numpy()], widx.numpy()[ok.numpy()]] = False
        else:
            hot = np.zeros((NL, NE), bool); hot[np.arange(NL)[:, None], torch.topk(sc, s.nhot, 1).indices.numpy()] = True
        if _PROTECT is not None:
            up, down = hot & ~s.hot, s.hot & ~hot
            s.pwasted += int((down & s.pprom & ~s.pused).sum()); s.pproms += int(up.sum())
            s.pprom = (s.pprom & hot & ~up) | up; s.pused = s.pused & hot & ~up; s.page = np.where(up, 0, s.page)
        ups = [(L0 + l, int(e)) for l, e in zip(*np.nonzero(hot & ~s.hot))]
        downs = [(L0 + l, int(e)) for l, e in zip(*np.nonzero(~hot & s.hot))]
        s.hot = hot
        if (ups or downs) and not getattr(s, "held", False):   # held = slot borrow: resynced on return
            if bulk:
                s.X.submit(ups, downs, pace=False)
            else:
                s.X.submit(ups, downs)
            s.swaps += len(ups)

    def stats(s):
        return dict(hit=s.hit.tolist(), swaps=s.swaps, nblk=s.nblk, io=dict(s.X.stats) if s.X else None)


class NetPredictor:
    """threads/40-ergo/pred_train.py Net (count target) run online: per block the 13 features of pred_train.features
    (cnt / sal EMAs at half-lives 1, 4, 16, 64 blocks, this block, blocks since last hit, block position, routing prior),
    scores = exp(net(X, L)) per layer over the 256 experts."""
    HL = (1, 4, 16, 64)

    def __init__(s, path, prior_counts, mL, dev):
        import torch.nn as nn
        ck = torch.load(path, map_location="cpu")
        a = ck["args"]; K = ck.get("K", 13); d, nl = a["d"], a["nl"]
        assert tuple(ck.get("HL", s.HL)) == s.HL and K == 13

        class Net(nn.Module):
            def __init__(m, d=96, nl=2, heads=4):
                super().__init__()
                m.inp = nn.Sequential(nn.Linear(K, d), nn.GELU(), nn.Linear(d, d))
                m.lemb = nn.Embedding(64, d)
                enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
                m.tf = nn.TransformerEncoder(enc, nl, enable_nested_tensor=False)
                m.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

            def forward(m, X, L):
                h = m.inp(X.float()) + m.lemb(L)[:, None]
                return m.out(m.tf(h))[..., 0]
        s.net = Net(d, nl).float().to(dev).eval(); s.net.load_state_dict(ck["state"]); s.dev = dev   # vLLM loads under default dtype bf16
        P = torch.tensor(prior_counts, dtype=torch.float32)
        s.prior = torch.log(P / P.sum(1, keepdim=True) * NE + 1e-3).to(dev)
        ml = [mL[str(L)] for L in range(L0, L0 + NL)] if mL else [0.5] * NL
        s.mL = torch.tensor(ml, dtype=torch.float32, device=dev)[:, None]
        s.L = torch.arange(L0, L0 + NL, device=dev)
        s.salp = ck.get("feat") == "p2"             # salpred net: sal feature = sum p^2 * c_e / mL (its own mL, c_e)
        if s.salp:
            s.ce = torch.tensor([ck["ce"][str(L)] for L in range(L0, L0 + NL)], dtype=torch.float32, device=dev)
            s.mLp = torch.tensor([ck["mL"][str(L)] for L in range(L0, L0 + NL)], dtype=torch.float32, device=dev)[:, None]
        s.a = [0.5 ** (1.0 / h) for h in s.HL]
        s.reset()

    def reset(s):
        s.em = torch.zeros(8, NL, NE, device=s.dev); s.since = torch.full((NL, NE), 64.0, device=s.dev); s.pos = 0

    @torch.no_grad()
    def step(s, cnt, p2=None):
        """cnt [NL, NE] routing counts of the finished 16-token block -> scores [NL, NE] (cpu)"""
        return s.step_dev(cnt, p2).cpu()

    @torch.no_grad()
    def step_dev(s, cnt, p2=None):
        """as step, scores stay on the device (ERGO_PRED_ASYNC: run on a side stream)"""
        c = cnt.to(s.dev, non_blocking=True).float(); cn = c / 16.0
        if s.salp:
            sal = p2.to(s.dev, non_blocking=True).float() * s.ce / s.mLp
        else:
            sal = c / s.mL
        for i, a in enumerate(s.a):
            s.em[i] = a * s.em[i] + (1 - a) * cn
            s.em[4 + i] = a * s.em[4 + i] + (1 - a) * sal
        s.since = torch.where(c > 0, torch.zeros_like(s.since), (s.since + 1).clamp(max=128))
        X = torch.stack([torch.log1p(e * 8) for e in s.em] + [cn, torch.log1p(sal), torch.log1p(s.since),
                        torch.full_like(cn, float(np.log1p(s.pos))), s.prior], -1).half()
        s.pos += 1
        return s.net(X, s.L).float().exp()


def make_predictor(path, prior_counts, mL, dev):
    """ERGO_NET checkpoint -> NetPredictor (pred_train / salpred_train nets) or JTPredictor (jt_ergo.py: has "win")."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "win" in ck:
        return JT2Predictor(ck, dev) if _JT2 else JTPredictor(ck, dev)
    return NetPredictor(path, prior_counts, mL, dev)


class JTPredictor:
    """jT (threads/36-tfpred TFPred, ported to Ergo by threads/40-ergo/jt_ergo.py) run online. Per refresh: the block's
    salience sum p^2 * c_e / sc_in (ERGO_SALP stats) is appended to a per-request history; inputs = the last F = 32 blocks
    and C = 32 chunks of 8 blocks before them (chunk phase = request-relative, as offline where it is arbitrary), the
    request's prefill routing fraction pf (the prefill seed block / 16), ans = 0, rpos = blocks since request start.
    Scores = predicted salience in the next 64 tokens (windows [0,16) + [16,64)), like jt_ergo.py score."""
    salp = True
    HMAX = 32 + 32 * 8 + 8

    def __init__(s, ck, dev):
        sys.path.insert(0, os.path.join(NQ_HOME, "threads", "36-tfpred"))
        import model as JM
        JM.NL = ck.get("NL", NL); assert JM.NL == NL
        cfg = {k: v for k, v in ck["cfg"].items() if k in ("d", "nh", "nblk", "W", "content", "P")}
        s.net = JM.TFPred(**cfg).float().to(dev).eval(); s.net.load_state_dict(ck["state"]); s.dev = dev
        s.F, s.C, s.CK = 32, 32, 8
        s.ce = torch.tensor([ck["ce"][str(L)] for L in range(L0, L0 + NL)], dtype=torch.float32, device=dev)
        s.sc = torch.tensor(ck["sc_in"], dtype=torch.float32, device=dev)[:, None]
        wl = np.diff(ck["win"]).astype(np.float32); s.w0, s.w1 = float(wl[0]), float(wl[1])
        s.hist = torch.zeros(s.HMAX, NL, NE, device=dev)               # ring of block salience, newest at (n-1) % HMAX
        s.pf = torch.zeros(NL, NE, device=dev)
        s.reset()

    def reset(s):
        s.n = 0; s.want_pf = True; s.hist.zero_(); s.pf.zero_()

    @torch.no_grad()
    def step(s, cnt, p2=None):
        return s.step_dev(cnt, p2).cpu()

    @torch.no_grad()
    def step_dev(s, cnt, p2=None):
        c = cnt.to(s.dev, non_blocking=True).float()
        if s.want_pf:                                   # first call after reset() = the prefill seed block (dec=False)
            s.want_pf = False; s.pf = c / 16.0
        else:
            s.hist[s.n % s.HMAX] = p2.to(s.dev, non_blocking=True).float() * s.ce / s.sc; s.n += 1
        r = s.n - 1                                     # request-relative index of the newest block (-1: none yet)
        idx = torch.arange(r - s.F + 1, r + 1, device=s.dev)
        fine = torch.where((idx >= 0)[:, None, None], s.hist[idx % s.HMAX], torch.zeros((), device=s.dev))
        c_end = (r - s.F + 1) // s.CK
        coarse = torch.zeros(s.C, NL, NE, device=s.dev)
        for j, ci in enumerate(range(c_end - s.C, c_end)):
            if ci >= 0:
                b = torch.arange(ci * s.CK, ci * s.CK + s.CK, device=s.dev)
                coarse[j] = s.hist[b % s.HMAX].sum(0)
        lr = s.net(fine[None], coarse[None], s.pf[None], torch.zeros(1, s.F, device=s.dev),
                   torch.tensor([float(max(r, 0))], device=s.dev))[0].float()
        return lr[..., 0].exp() * s.w0 + lr[..., 1].exp() * s.w1


class JT2Predictor(JTPredictor):
    """ERGO_JT2: the same jT checkpoint, scored at fine refresh points on history aligned to the refresh point (= threads/
    41-jt2/jtscore.py, the offline evaluation). Host ring of per-engine-step prefix sums: P (sum p^2 [NL*NE], f32, rebased
    when the ring wraps), R (rows) and T (committed tokens since the request start); a window [a, b) in committed tokens is
    linearly interpolated inside a step, its value = sum p^2 / rows * tokens (per-row mean like the BLOCK path; = the plain
    sum when every row is committed). fine[f] = [e-16(32-f), e-16(31-f)), coarse[k] = 128-token chunks before e-512."""
    salp = True

    def __init__(s, ck, dev, ring=None):
        super().__init__(ck, dev)
        s.M = int(ring or _JT2_RING)
        s.P = np.zeros((s.M + 1, NL * NE), np.float32); s.R = np.zeros(s.M + 1); s.T = np.zeros(s.M)
        s.scale = (s.ce / s.sc).reshape(-1).cpu().numpy().astype(np.float32)     # p^2 -> jT input units
        s.reset()

    def reset(s):
        super().reset()
        if hasattr(s, "P"):
            s.k = 0; s.base = np.zeros(NL * NE, np.float32); s.rbase = 0.0; s.since = 0.0

    def push(s, q, rows, toks):
        """one engine step's stats: q [NL, NE] sum p^2 (raw), rows (routed rows incl. rejected drafts), committed tokens"""
        i = s.k % s.M
        if s.k and i == 0:                          # ring wrap: rebase the f32 prefix sums on the oldest kept entry
            o = s.P[(s.k - s.M) % s.M].copy(); s.P[:s.M] -= o[None]; s.base += o
            ro = s.R[(s.k - s.M) % s.M]; s.R[:s.M] -= ro; s.rbase += ro
        pi = (s.k - 1) % s.M
        prevP = s.P[pi] if s.k else -s.base         # value of the prefix at the request start, in rebased units
        prevR = s.R[pi] if s.k else -s.rbase
        prevT = s.T[pi] if s.k else 0.0
        np.add(prevP, np.asarray(q, np.float32).reshape(-1), out=s.P[i]); s.R[i] = prevR + float(rows); s.T[i] = prevT + float(toks)
        s.k += 1; s.since += float(toks)

    def _at(s, xs):
        """interpolated prefix values (P [n, NL*NE], R [n]) and clamped positions at committed-token positions xs; positions
        before the oldest kept entry clamp to it (history beyond the ring = missing, like positions before the request start
        offline). Row M of P / R holds the request-start value."""
        n = min(s.k, s.M); lo = s.k - n
        order = np.arange(lo, s.k) % s.M
        T = s.T[order]
        if lo == 0:                                 # request start still in the ring: virtual entry M at T = 0
            s.P[s.M] = -s.base; s.R[s.M] = -s.rbase
            T = np.concatenate([[0.0], T]); order = np.concatenate([[s.M], order])
        xs = np.clip(np.asarray(xs, np.float64), T[0], T[-1])
        j = np.clip(np.searchsorted(T, xs, side="left"), 1, max(len(T) - 1, 1)) if len(T) > 1 else np.zeros(len(xs), np.int64)
        ia, ib = order[np.maximum(j - 1, 0)], order[j]
        Ta, Tb = T[np.maximum(j - 1, 0)], T[j]
        w = np.where(Tb > Ta, (xs - Ta) / np.maximum(Tb - Ta, 1e-9), 1.0)
        Pa = s.P[ia]; Pb = s.P[ib]
        Pb -= Pa; Pb *= w.astype(np.float32)[:, None]; Pb += Pa
        return Pb, s.R[ia] + w * (s.R[ib] - s.R[ia]), xs

    def inputs(s):
        """fine [F, NL, NE], coarse [C, NL, NE] (jT input units), rpos, at the current refresh point e"""
        F, C, B, CK = s.F, s.C, 16, s.CK
        e = s.T[(s.k - 1) % s.M] if s.k else 0.0
        xs = np.concatenate([e - F * B - CK * B * np.arange(C, 0, -1), e - B * np.arange(F, -1, -1)])   # C + F + 1 ascending
        P, R, X = s._at(xs)
        rows = np.diff(R); tok = np.diff(X)
        f = np.where(rows > 0, tok / np.maximum(rows, 1e-9), 0.0).astype(np.float32)
        D = np.diff(P, axis=0); D *= f[:, None]; D *= s.scale[None]
        return D[C:].reshape(F, NL, NE), D[:C].reshape(C, NL, NE), float(e / B - 1)

    @torch.no_grad()
    def refresh_dev(s, fine=None, coarse=None, rpos=None):
        """jT scores [NL, NE] on s.dev for the current refresh point (inputs built on the host unless given)"""
        if fine is None:
            fine, coarse, rpos = s.inputs()
        f = torch.from_numpy(fine); c = torch.from_numpy(coarse)
        if s.dev.type == "cuda":                    # persistent pinned staging (one refresh in flight at a time)
            if not hasattr(s, "_fpin"):
                s._fpin = torch.empty(f.shape, dtype=torch.float32).pin_memory()
                s._cpin2 = torch.empty(c.shape, dtype=torch.float32).pin_memory()
            s._fpin.copy_(f); s._cpin2.copy_(c)
            f = s._fpin.to(s.dev, non_blocking=True); c = s._cpin2.to(s.dev, non_blocking=True)
        lr = s.net(f[None], c[None], s.pf[None], torch.zeros(1, s.F, device=s.dev),
                   torch.tensor([rpos], dtype=torch.float32, device=s.dev))[0].float()
        s.since = 0.0
        return lr[..., 0].exp() * s.w0 + lr[..., 1].exp() * s.w1

    @torch.no_grad()
    def step_dev(s, cnt, p2=None):
        if s.want_pf:                               # prefill seed: pf as JTPredictor; scores from pf + empty history
            s.want_pf = False; s.pf = cnt.to(s.dev, non_blocking=True).float() / 16.0
            z = np.zeros((s.F, NL, NE), np.float32)
            return s.refresh_dev(z, np.zeros((s.C, NL, NE), np.float32), 0.0)
        return super().step_dev(cnt, p2)


RT = Runtime()
_DEF = [None]                                       # list: the prefill branch appends its finalize closure, returns None
_WIN = [None]                                       # dict: window-level MoE call (ergo_lmpfw wmoe), see moe()
_CARVE = [None]                                     # callable(shape, dtype) -> tensor | None: per-call transient buffers


def _palloc(shape, dtype, dev, zero=False):
    """prefill-branch buffer: from the ergo_lmpfw carve (borrowed slots) when set, else the caching allocator"""
    c = _CARVE[0]
    t = c(shape, dtype) if c is not None else None
    if t is None:
        return torch.zeros(shape, dtype=dtype, device=dev) if zero else torch.empty(shape, dtype=dtype, device=dev)
    return t.zero_() if zero else t


_LMPFW = os.environ.get("ERGO_LMPFW", "0") == "1"
LMW = [None]                                        # ergo_lmpfw.LMW (windowed layer-major prefill, ERGO_LMPFW=1)

# ---- decode megakernel (ERGO_MK=1, default off): fused router epilogue + P2P MoE finalize for T <= 16 tokens ----
_MK = os.environ.get("ERGO_MK", "0") == "1"
_MK_ROUTE = os.environ.get("ERGO_MK_ROUTE", "1") == "1"
MK_TMAX = 16
_MKC = [None]
_MK_RUNS = os.environ.get("ERGO_MK_RUNS", "0") == "1"   # run table + single NQ decode call for T <= 16 (mk_moe.cu)
_MK_PERS = int(os.environ.get("ERGO_MK_PERS", "0"))        # persistent NQ decode grid, % of resident blocks (0 = grid)
_MK_SHOVL = os.environ.get("ERGO_MK_SHOVL", "0") == "1"   # overlay passes x as `shared`; computed here
_MK_TOGGLE = os.environ.get("ERGO_MK_TOGGLE", "0") == "1"   # per-call knob read (exact in-boot MK on/off gate, eager)
SHMOD = {}                                          # layer -> ErgoMoEFeedForward (overlay registers every MoE layer)
_MKS = {}


def _mk_side(dev):
    if dev not in _MKS:
        _MKS[dev] = torch.cuda.Stream(device=dev)
    return _MKS[dev]


class _MkResNormKernel:
    """stands in for vllm.models.ergo.ops._residual_norm_kernel (looked up at call time by _residual_norm_impl):
    decode rows (T <= 16, H 8192) run mk_resnorm (4-CTA cluster per row), everything else the original Triton kernel"""

    def __init__(s, orig):
        s.orig = orig

    def __getitem__(s, grid):
        def launch(branch, shared, sscale, post_w, bcoef, rcoef, residual, next_w, res_out, next_in, hidden, eps, **kw):
            T = residual.shape[0]
            if (T <= MK_TMAX and hidden == 8192 and next_in.dtype == torch.bfloat16 and residual.dtype == torch.float32
                    and (not kw.get("HAS_SHARED") or shared.dtype == torch.float32)):
                import mk_decode
                mk_decode.ext().resnorm(branch, shared if kw.get("HAS_SHARED") else None, sscale if kw.get("HAS_SHARED") else None,
                                        post_w, bcoef, rcoef, residual, next_w, float(eps), res_out, next_in)
            else:
                s.orig[grid](branch, shared, sscale, post_w, bcoef, rcoef, residual, next_w, res_out, next_in, hidden, eps, **kw)
        return launch


def _mk_init():
    """IPC comm setup: eagerly, on every TP rank, before graph capture (warmup hook)"""
    if os.environ.get("ERGO_MK_RN", "0") == "1":
        import vllm.models.ergo.ops as _ops
        if not isinstance(_ops._residual_norm_kernel, _MkResNormKernel):
            _ops._residual_norm_kernel = _MkResNormKernel(_ops._residual_norm_kernel)
            log.info("ergo MK: residual_norm -> mk_resnorm for T <= %d", MK_TMAX)
    if _MK and _MKC[0] is None:
        import mk_decode
        _MKC[0] = mk_decode.Comm.get()
        log.info("ergo MK: decode megakernel on (route %d, G %d, wire %s)", _MK_ROUTE, _MKC[0].G,
                 "bf16" if _MKC[0].wire16 else "fp32")


def _mk_pad(T):
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
        if is_forward_context_available():
            p = get_forward_context().is_padding
            if p is not None and p.shape[0] == T and p.dtype == torch.bool:
                return p.contiguous()
    except ImportError:
        pass
    return None


def mk_arrn(x, residual, post_w, bcoef, rcoef, next_w, eps):
    """attention boundary (ERGO_MK_AR=1 overlay): wo partials bf16 [T, H] -> all-reduce + residual_norm"""
    if x.shape[0] <= MK_TMAX and _MKC[0] is not None:
        return _MKC[0].arrn(x.contiguous(), residual.contiguous(), post_w, bcoef, rcoef, next_w, eps)
    from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
    from vllm.models.ergo.ops import residual_norm
    return residual_norm(tensor_model_parallel_all_reduce(x), residual, post_w, bcoef, rcoef, next_w, eps)


def _mk_moe(L, ly, x, logits, router_bias, norm_scale, shared, scale, eps, shmod=None, gate_kernel=None):
    import mk_decode as MK
    T = x.shape[0]; dev = x.device
    if shmod is not None:                           # shared expert on a side stream, overlapping router + NQ decode
        main = torch.cuda.current_stream(dev); side = _mk_side(dev)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            shared = shmod._shared_expert(x)
        logits = torch.mm(x, gate_kernel.t(), out_dtype=torch.float32)
    counting = (T <= CNT_MAX) if _SPEC else (T <= 2 * BMAX)
    cnt = RT.cnt[L - L0] if counting else None
    if _MK_ROUTE and (not _MK_TOGGLE or torch.cuda.is_current_stream_capturing() or _knob("mk_route", 1) == 1):
        ids, w, xh = MK.route(logits, router_bias, scale, x.contiguous(), cnt=cnt, pad=_mk_pad(T))
        if _SALP and cnt is not None:
            _add_p2(L, ids, w, torch.zeros(T, dtype=torch.bool, device=dev), T)
    else:
        from vllm.models.ergo.model import ergo_route
        w, ids = ergo_route(logits, router_bias, TOPK, scale)
        ids = ids.long()
        bad = ((ids < 0) | (ids >= NE)).any(1) | ((ids[:, :, None] == ids[:, None, :]).sum((1, 2)) > TOPK)
        ids = torch.where(bad[:, None], torch.arange(TOPK, device=dev)[None], ids)
        if cnt is not None:
            cnt.index_add_(0, ids.reshape(-1), _count_weights(bad, T))
            if _SALP:
                _add_p2(L, ids, w, bad, T)
        xh = x.half(); w = w.float().contiguous()
    rows = torch.empty(TOPK * T, H, dtype=torch.float32, device=dev)
    if _MK_RUNS and T > 1:                          # mk_moe.cu: mailbox + run table once, ONE call for 2 <= T <= 16 tokens
                                                    # (T = 1: the 1-block run-table kernel costs ~4 us more than the mailbox)
        MK.decode2(sys.modules[__name__], ly.table, RT.W, xh, ids, rows, mb=ly.MB, pers=_MK_PERS)
        if shmod is not None:
            main.wait_stream(side); shared.record_stream(main)
        return _MKC[0].fin(rows, shared.contiguous(), ids, w, norm_scale, eps)
    ly.MB.apply()
    for i in range(0, T, BMAX):
        j = min(T, i + BMAX)
        xs, ii, oo = (xh[i:j].contiguous() if T > BMAX else xh), (ids[i:j].contiguous() if T > BMAX else ids), rows[TOPK * i:TOPK * j]
        decode(ly.table, RT.W, xs, ii, out=oo)
    if shmod is not None:
        main.wait_stream(side); shared.record_stream(main)
    return _MKC[0].fin(rows, shared.contiguous(), ids, w, norm_scale, eps)


def moe(L, x, gate_kernel, router_bias, norm_scale, shared, top_k, scale, eps):
    """x bf16 [T, H], shared bf16 [T, H] (this rank's partial, pre-norm) -> [2, T, H] fp32: routed (finalized, values
    bf16-exact) and the all-reduced shared expert output (pre-norm)."""
    from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
    from vllm.models.ergo.model import ergo_route
    from vllm.models.ergo.ops import expert_rmsnorm_weighted_sum
    import types
    T = x.shape[0]; ly = RT.lay[L]; dev = x.device
    _wt = LMW[0].table(L, ly) if LMW[0] is not None else None   # (table, host levels) of a windowed-LMPF visit
    if L == L0 and T > 2 * BMAX and not torch.cuda.is_current_stream_capturing():
        RT.lmpf_min = _knob("lmpf_min", int(os.environ.get("ERGO_LMPF_MIN", "2048")))
    mk = _MK and T <= MK_TMAX and _MKC[0] is not None and _wt is None
    if mk and _MK_TOGGLE and not torch.cuda.is_current_stream_capturing():
        mk = _knob("mk", 1) == 1                    # ERGO_MK_TOGGLE=1 (eager gate boots only): knob mk=0 -> NCCL path
    shovl = _MK_SHOVL and (not _MK_TOGGLE or torch.cuda.is_current_stream_capturing() or _knob("mk_shovl", 1) == 1)
    if shovl and mk:                                # shared expert starts before the router logits
        return _mk_moe(L, ly, x, None, router_bias, norm_scale, None, scale, eps, shmod=SHMOD[L], gate_kernel=gate_kernel)
    if _MK_SHOVL and _WIN[0] is None:
        # window-level call (ergo_lmpfw wmoe_layer): the caller already ran the shared expert per sub-chunk and
        # reduce-scattered it into _WIN[0]["sh_cols"]; the window branch never reads `shared`. Running it here over
        # all W window rows wasted ~1.5 GiB of unbudgeted transients at W = 65536 (2026-12-09 06:21Z OOM, all ranks).
        shared = SHMOD[L]._shared_expert(x)
    logits = torch.mm(x, gate_kernel.t(), out_dtype=torch.float32)
    if mk:                                          # decode megakernel path (mk_decode.py)
        return _mk_moe(L, ly, x, logits, router_bias, norm_scale, shared, scale, eps)
    w, ids = ergo_route(logits, router_bias, top_k, scale)
    ids = ids.long()
    # warmup / graph-capture dummy inputs (NaN logits) can give out-of-range or repeated ids; the decode kernel assumes
    # 8 distinct experts per token (<= BMAX tokens per expert run), so such rows get experts 0..7 (graph-safe, no sync)
    # (pairwise compare instead of a sort: the bitonic sort cost ~1.5 ms per verify step over 63 layers)
    bad = ((ids < 0) | (ids >= NE)).any(1) | ((ids[:, :, None] == ids[:, None, :]).sum((1, 2)) > TOPK)
    ids = torch.where(bad[:, None], torch.arange(TOPK, device=dev)[None], ids)
    ly.MB.apply()
    if _wt is not None:
        LMW[0].count(ids)
    if _SPEC and T <= CNT_MAX:
        RT.cnt[L - L0].index_add_(0, ids.reshape(-1), _count_weights(bad, T))
        if _SALP:
            _add_p2(L, ids, w, bad, T)
    elif T <= 2 * BMAX:
        RT.cnt[L - L0].index_add_(0, ids.reshape(-1), torch.ones(ids.numel(), device=dev))
        if _SALP:
            RT.p2[L - L0].index_add_(0, ids.reshape(-1), torch.nan_to_num(w.float().reshape(-1).square()))
    elif not torch.cuda.is_current_stream_capturing():
        tail = ids[-min(T, 256):].reshape(-1)       # prompt tail = the seed block of the decode predictor
        c = RT.cnt[L - L0]; c.zero_(); c.index_add_(0, tail, torch.ones(tail.numel(), device=dev)); c.mul_(BLOCK / min(T, 256))
        if _SALP:
            q = RT.p2[L - L0]; q.zero_()
            q.index_add_(0, tail, torch.nan_to_num(w[-min(T, 256):].float().reshape(-1).square())); q.mul_(BLOCK / min(T, 256))
    if T <= BMAX:
        buf = torch.empty((TOPK + 1) * T, H, dtype=torch.float32, device=dev)
        decode(ly.table if _wt is None else _wt[0], RT.W, x.half(), ids, out=buf[:TOPK * T])
        buf[TOPK * T:].copy_(shared)
    elif T <= PF_DECODE_MAX and not (RT.lmpf is not None and T >= RT.lmpf_min):
        # short prefill: the fused decode kernel on 8-token slices (no per-expert python loop, no dense decode)
        buf = torch.empty((TOPK + 1) * T, H, dtype=torch.float32, device=dev); xh = x.half()
        for i in range(0, T, BMAX):
            j = min(T, i + BMAX)
            decode(ly.table if _wt is None else _wt[0], RT.W, xh[i:j].contiguous(), ids[i:j].contiguous(),
                   out=buf[TOPK * i:TOPK * j])
        buf[TOPK * T:].copy_(shared)
    else:                                           # prefill: per expert group all-reduce + norm + weighted sum
        if RT.pfx["Wa"] is None:
            G = int(os.environ.get("ERGO_PF_G", "16"))
            RT.pfx["Wa"] = torch.empty(G, I, H, dtype=torch.float16, device=dev)
            RT.pfx["Wd"] = torch.empty(G, H, I, dtype=torch.float16, device=dev)
        lv = ly.table[:, 0].cpu().numpy() if _wt is None else _wt[1]
        # per-route normed rows (bf16, = the reference's rounding) written once each, then summed over k in a fixed
        # order: deterministic, so every rank gets bit-identical outputs (an atomic index_add differs per rank in the
        # last bits -> different routing downstream -> TP partial sums of different experts = garbage)
        # reduce-scatter finalize (ERGO_PF_RS=1): each rank normalises its H/TP columns of the reduced route rows
        # (row sum of squares all-reduced, [n] fp32) and all-gathers the [T, H] result: ~half the bytes of a full
        # all-reduce of the route rows
        from vllm.distributed import get_tensor_model_parallel_world_size, get_tensor_model_parallel_rank
        from vllm.distributed.communication_op import tensor_model_parallel_reduce_scatter, tensor_model_parallel_all_gather
        tp = get_tensor_model_parallel_world_size(); RS = os.environ.get("ERGO_PF_RS", "1") == "1" and tp > 1
        Hc = H // tp if RS else H; c0 = get_tensor_model_parallel_rank() * Hc if RS else 0
        nr = _palloc((T * TOPK, Hc), torch.bfloat16, dev, zero=True)
        wf, idf = w.reshape(-1).float(), ids.reshape(-1)

        RC = _knob("pf_rows", int(os.environ.get("ERGO_PF_ROWS", "8192")))  # route rows per collective (bf16 [RC, H] buffers; runtime knob, change only while idle: a benign summation-order control for KL gates)
        ASYNC = RS and os.environ.get("ERGO_PF_ASYNC", "1") == "1"
        nbuf = _knob("pf_nbuf", int(os.environ.get("ERGO_PF_NBUF", "2"))) if ASYNC else 1   # route-row RS buffers in flight (knob)
        if ASYNC and _WIN[0] is not None:          # window MoE: a 16K-row group sinks 2 RC buffers back to back -> more in flight
            nbuf = _knob("pf_nbuf_win", int(os.environ.get("ERGO_PF_NBUF_WIN", str(nbuf))))
        bufs = [_palloc((RC, H), torch.bfloat16, dev) for _ in range(nbuf)]
        bris = [_palloc((RC,), torch.long, dev) for _ in range(nbuf)]
        cur = [0]; fill = [0]; pend = [None] * nbuf
        if ASYNC:
            from vllm.distributed import get_tp_group
            pg = get_tp_group().device_group
            outs = [_palloc((RC, Hc), torch.bfloat16, dev) for _ in range(nbuf)]
        # ERGO_PF_COMM=norm8: exchange the route rows only in fp8 (all-to-all of column chunks, exact power-of-two scale
        # per row and chunk) to get each route's full-row sum of squares (bias-corrected by the senders' exact fp8
        # rounding error), then accumulate the weighted normed rows of this rank's own (exact, bf16) partials into a
        # [T, H] fp32 sum and reduce-scatter only that: ~384 + 192 MB moved per 8K layer instead of 768
        N8 = ASYNC and os.environ.get("ERGO_PF_COMM", "rs") == "norm8"
        if N8:
            outs = None; nr = None
            P8 = torch.zeros(T, H, dtype=torch.float32, device=dev)
            snd = [torch.empty(tp * RC * Hc, dtype=torch.uint8, device=dev) for _ in range(nbuf)]   # flat: [tp, n, Hc]
            rcv = [torch.empty(tp * RC * Hc, dtype=torch.uint8, device=dev) for _ in range(nbuf)]
            ssc = [torch.empty(tp * RC, dtype=torch.float32, device=dev) for _ in range(nbuf)]
            rsc = [torch.empty(tp * RC, dtype=torch.float32, device=dev) for _ in range(nbuf)]
            bia = [torch.empty(RC, dtype=torch.float32, device=dev) for _ in range(nbuf)]
            tokf = (torch.arange(T * TOPK, device=dev) // TOPK)
        sh_work = None
        # ERGO_PF_SHARED_FOLD=1: reduce-scatter the shared partial (96 MB moved at 8K instead of the all-reduce's 192),
        # normalise our columns (row sum of squares all-reduced) and add bf16(shared / rms * scale) into the routed
        # columns before the existing all-gather = the boundary's bf16(branch + bf16(...)); the op then returns
        # shared = 0, which the boundary norm turns into an exact + 0
        FOLD = ASYNC and RS and os.environ.get("ERGO_PF_SHARED_FOLD", "1") == "1" and L in _SHN
        WIN = _WIN[0]                               # window-level call (ergo_lmpfw): shared cols pre-scattered by the
        if WIN is not None:                         # caller per sub-chunk, finalize per sub-chunk into WIN['out']
            assert FOLD, "window MoE needs the shared fold"
            sh_cols, sh_work = WIN["sh_cols"], None
        elif FOLD:
            sh_cols = _palloc((T, Hc), shared.dtype, dev)
            sh_work = torch.distributed.reduce_scatter_tensor(
                sh_cols, shared.contiguous().view(T, tp, Hc).transpose(0, 1).contiguous(), group=pg, async_op=True)
        elif ASYNC and os.environ.get("ERGO_PF_SHARED_ASYNC", "1") == "1":
            # the shared expert's partial is ready on entry: all-reduce it now, hidden under the routed MoE compute
            shared = shared.contiguous().clone()
            sh_work = torch.distributed.all_reduce(shared, group=pg, async_op=True)

        CE = None
        if ASYNC and not N8 and _knob("pf_ce", int(os.environ.get("ERGO_PF_CE", "0"))) == 1 and nbuf <= 4 and RC <= 8192:
            import ce_rs                            # copy-engine RS (no SMs): same collective points on every rank
            CE = ce_rs.get(get_tensor_model_parallel_rank(), tp, dev, 8192, Hc, 4)

        def finish(k):
            """complete buffer k's reduce-scatter: norm over the full row (sum of squares all-reduced) on our columns"""
            work, n = pend[k]; pend[k] = None
            if CE is not None:
                cinp, sent = work
                CE.finish(k, cinp, n, outs[k][:n], sent)
                del cinp
                y = outs[k][:n].float(); ri = bris[k][:n]
                ss = y.square().sum(-1)
                torch.distributed.all_reduce(ss, group=pg)
                nr[ri] = (y * torch.rsqrt(ss / H + eps)[:, None] * norm_scale[idf[ri], c0:c0 + Hc]).to(torch.bfloat16)
                return
            if N8:
                for wk in work:
                    wk.wait()
                ri = bris[k][:n]
                rq = rcv[k][:tp * n * Hc].view(torch.float8_e4m3fn).view(tp, n, Hc)
                yc = (rq.float() * rsc[k][:tp * n].view(tp, n, 1)).sum(0)           # [n, Hc] approx. full sum, our cols
                st = torch.stack([yc.square().sum(-1), bia[k][:n]])                  # [2, n]
                torch.distributed.all_reduce(st, group=pg)
                nsq = (st[0] - st[1]).clamp_min(0)                                    # unbiased full-row sum of squares
                c = wf[ri] * torch.rsqrt(nsq / H + eps)
                P8.index_add_(0, tokf[ri], bufs[k][:n].float() * c[:, None] * norm_scale[idf[ri]])
                return
            work.wait()
            y = outs[k][:n].float(); ri = bris[k][:n]
            ss = y.square().sum(-1)
            torch.distributed.all_reduce(ss, group=pg)
            nr[ri] = (y * torch.rsqrt(ss / H + eps)[:, None] * norm_scale[idf[ri], c0:c0 + Hc]).to(torch.bfloat16)

        def flush():
            n = fill[0]
            if not n:
                return
            _tick("pf_sink")
            k = cur[0]; buf = bufs[k]; ri = bris[k][:n]
            if N8:
                v = buf[:n].float().view(n, tp, Hc)
                am = v.abs().amax(-1).clamp_min(1e-30)                                   # [n, tp]
                sc = torch.exp2(torch.floor(torch.log2(am))) / 128                     # |v / sc| < 256 < 448
                q = (v / sc[..., None]).to(torch.float8_e4m3fn)
                bia[k][:n] = ((q.float() * sc[..., None] - v).square()).sum((1, 2))
                snd[k][:tp * n * Hc].view(torch.float8_e4m3fn).view(tp, n, Hc).copy_(q.transpose(0, 1))
                ssc[k][:tp * n].view(tp, n).copy_(sc.t())
                w1 = torch.distributed.all_to_all_single(rcv[k][:tp * n * Hc], snd[k][:tp * n * Hc], group=pg, async_op=True)
                w2 = torch.distributed.all_to_all_single(rsc[k][:tp * n], ssc[k][:tp * n], group=pg, async_op=True)
                pend[k] = ((w1, w2), n); cur[0] = (k + 1) % nbuf
                if pend[cur[0]] is not None:
                    finish(cur[0])
            elif ASYNC:
                # issue this buffer's reduce-scatter (NCCL runs on its own stream, overlapping the next groups' math);
                # it is completed when the buffer comes round again or at the end: the same collective order on all ranks
                inp = buf[:n].view(n, tp, Hc).transpose(0, 1).contiguous()          # [tp, n, Hc]: chunk r -> rank r
                nx = (k + 1) % nbuf
                if pend[nx] is not None and os.environ.get("ERGO_PF_FIN_FIRST", "1") == "1":
                    # complete the other buffer BEFORE issuing this one's RS: finish() ends in a blocking ss all-reduce
                    # on the NCCL stream, which otherwise queues behind the new RS and stalls compute for a whole RS
                    finish(nx)
                if CE is not None:
                    w = (inp, CE.send(k, inp, n))
                else:
                    w = torch.distributed.reduce_scatter_tensor(outs[k][:n], inp, group=pg, async_op=True)
                pend[k] = (w, n); cur[0] = nx
                if pend[cur[0]] is not None:
                    finish(cur[0])
            elif RS:
                y = tensor_model_parallel_reduce_scatter(buf[:n], dim=-1).float()          # [n, H/tp] reduced
                ss = tensor_model_parallel_all_reduce(y.square().sum(-1))                   # [n] fp32
                rstd = torch.rsqrt(ss / H + eps)[:, None]
                nr[ri] = (y * rstd * norm_scale[idf[ri], c0:c0 + Hc]).to(torch.bfloat16)
            else:
                y = tensor_model_parallel_all_reduce(buf[:n]).float()
                nr[ri] = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * norm_scale[idf[ri]]).to(torch.bfloat16)
            fill[0] = 0
            _tick("pf_flush")

        def drain():
            flush()
            if ASYNC:
                for _ in range(nbuf):
                    k = cur[0]
                    if pend[k] is not None:
                        finish(k)
                    cur[0] = (k + 1) % nbuf

        def sink(ri, y):
            # one expert's route rows. The buffer is always filled to exactly RC rows before a flush, so the number and
            # sizes of the all-reduces depend only on T (never on routing): a routing tie resolved differently on one
            # rank can then corrupt a route row but never desynchronise the collectives (= hang).
            a0, n = 0, len(ri)
            while a0 < n:
                m = min(n - a0, RC - fill[0])
                bufs[cur[0]][fill[0]:fill[0] + m] = y[a0:a0 + m]; bris[cur[0]][fill[0]:fill[0] + m] = ri[a0:a0 + m]
                fill[0] += m; a0 += m
                if fill[0] == RC:
                    flush()
        if L == L0:
            _PROF[0] = os.environ.get("ERGO_PF_PROF") == "1" or _knob("pf_prof", 0) == 1
        _tick("start")
        tab, lv, h = lmpf_table(L, ly, ids, lv) if _wt is None else (_wt[0], _wt[1], None)
        _tick("lmpf_table")
        impl = os.environ.get("ERGO_PF_IMPL", "gmm")
        if WIN is not None:
            assert impl == "fused", "window MoE needs ERGO_PF_IMPL=fused"
        if impl == "fused":                         # pf_fused.py: Triton GEMMs with fused epilogues (bf16 rows)
            import pf_fused
            lrp = RT.pfx.get("lrpad")
            if lrp is None:
                lrp = RT.pfx["lrpad"] = torch.empty(NE, 4, 3 * H + 3 * I, dtype=torch.half, device=dev)
            if os.environ.get("ERGO_PFF_LRDEV", "1") == "1":   # padded low rank built on the GPU (no 56 MB H2D)
                pf_fused.lrpad_dev(ly, lrp, H, I)
            else:
                lrp.copy_(ly.lrpad, non_blocking=True)
            pf_fused.prefill_rows_fused(sys.modules[__name__], ly, lv, x, ids, RT.pfx["Wa"], RT.pfx["Wd"], sink,
                                        table=tab, lrp=lrp, rmax=WIN["rmax"] if WIN is not None else None)
        elif impl == "gmm":
            prefill_rows_gmm(ly, lv, x, ids, RT.pfx["Wa"], RT.pfx["Wd"], sink, table=tab)
        elif impl == "batched":
            prefill_rows_batched(ly, lv, x, ids, RT.pfx["Wa"], RT.pfx["Wd"], sink, table=tab)
        else:
            prefill_rows(ly, lv, x, ids, RT.pfx["Wa"], RT.pfx["Wd"], G=RT.pfx["Wa"].shape[0], sink=sink, table=tab)
        def _wtail():                               # window call: finalize sub-chunk by sub-chunk (same math per token)
            drain()
            for wk in WIN["sh_works"]:
                wk.wait()
            sc_, eps_ = _SHN[L]; nr3 = nr.view(T, TOPK, Hc); wt = w.float()
            fr = _knob("wfin_rows", int(os.environ.get("ERGO_WFIN_ROWS", "0")))   # >0: finalize merged ranges of <= fr rows
            rng = list(WIN["offs"])
            if fr > 0:                              # fewer, larger collectives (same per-row math)
                rng, cur_ = [], None
                for o, nk in WIN["offs"]:
                    if cur_ is not None and cur_[1] + nk <= fr and cur_[0] + cur_[1] == o:
                        cur_ = (cur_[0], cur_[1] + nk)
                    else:
                        if cur_ is not None:
                            rng.append(cur_)
                        cur_ = (o, nk)
                rng.append(cur_)
            wff = _knob("wfin_fused", int(os.environ.get("ERGO_WFIN_FUSED", "0"))) == 1
            if wff:
                import pf_fused
                scf = sc_[c0:c0 + Hc].float().contiguous()
            for o, nk in rng:
                if wff:                             # one Triton pass (same rounding points, FMA may contract)
                    sf = WIN["sh_cols"][o:o + nk]; ss = sf.float().square().sum(-1)
                    torch.distributed.all_reduce(ss, group=pg)
                    out = torch.empty(nk, Hc, dtype=torch.bfloat16, device=dev)
                    pf_fused.wfin(nr3[o:o + nk], wt[o:o + nk].contiguous(), sf, torch.rsqrt(ss / H + eps_), scf, out)
                    WIN["out"][o:o + nk].copy_(tensor_model_parallel_all_gather(out, dim=-1))
                    continue
                acc = torch.zeros(nk, Hc, dtype=torch.float32, device=dev)
                for k in range(TOPK):
                    acc += nr3[o:o + nk, k].float() * wt[o:o + nk, k, None]
                out = acc.to(torch.bfloat16)
                sf = WIN["sh_cols"][o:o + nk].float(); ss = sf.square().sum(-1)
                torch.distributed.all_reduce(ss, group=pg)
                sn = (sf * torch.rsqrt(ss / H + eps_)[:, None] * sc_[c0:c0 + Hc].float()).to(torch.bfloat16)
                out = (out.float() + sn.float()).to(torch.bfloat16)
                WIN["out"][o:o + nk].copy_(tensor_model_parallel_all_gather(out, dim=-1))
            _tick("pf_finalize")
            return None
        if WIN is not None:
            return _wtail()

        def _tail():                                # finalize (deferrable: ergo_lmpfw pipelines it behind the next
            # sub-chunk's attention + MoE compute)
            drain()
            if h is not None:
                RT.lmpf.release(h)
            _tick("pf_tail")
            res = torch.empty(2, T, H, dtype=torch.float32, device=dev)
            if N8:
                if os.environ.get("ERGO_PF_N8_OUT", "fp32") == "fp32":
                    acc = torch.empty(T, Hc, dtype=torch.float32, device=dev)
                    torch.distributed.reduce_scatter_tensor(acc, P8.view(T, tp, Hc).transpose(0, 1).contiguous(), group=pg)
                else:
                    acc = tensor_model_parallel_reduce_scatter(P8.to(torch.bfloat16), dim=-1).float()
            else:
                acc = torch.zeros(T, Hc, dtype=torch.float32, device=dev); nr3 = nr.view(T, TOPK, Hc); wt = w.float()
                for k in range(TOPK):
                    acc += nr3[:, k].float() * wt[:, k, None]
            out = acc.to(torch.bfloat16)
            if FOLD:
                sh_work.wait()
                sc_, eps_ = _SHN[L]
                sf = sh_cols.float(); ss = sf.square().sum(-1)
                torch.distributed.all_reduce(ss, group=pg)
                sn = (sf * torch.rsqrt(ss / H + eps_)[:, None] * sc_[c0:c0 + Hc].float()).to(torch.bfloat16)
                out = (out.float() + sn.float()).to(torch.bfloat16)
                out = tensor_model_parallel_all_gather(out, dim=-1)
                res[0].copy_(out); res[1].zero_()
            elif RS:
                out = tensor_model_parallel_all_gather(out, dim=-1)
            if FOLD:
                pass
            elif sh_work is not None:
                sh_work.wait(); res[0].copy_(out); res[1].copy_(shared)
            else:
                res[0].copy_(out); res[1].copy_(tensor_model_parallel_all_reduce(shared))
            _tick("pf_finalize")
            if _PROF[0] and L == L0 + NL - 1:
                log.info("ergo PF prof (cumulative s): %s", {k: round(v, 2) for k, v in sorted(_PT.items())})
            return res
        if _DEF[0] is not None:
            _DEF[0].append(_tail)
            return None
        return _tail()
    if _SPEC_RS and T >= SPEC_RS_MIN:              # spec-decode verify batches: reduce-scatter finalize (T-only branch)
        from vllm.distributed import get_tensor_model_parallel_world_size, get_tensor_model_parallel_rank
        from vllm.distributed.communication_op import (tensor_model_parallel_reduce_scatter,
                                                       tensor_model_parallel_all_gather)
        tp = get_tensor_model_parallel_world_size()
        if tp > 1:
            Hc = H // tp; c0 = get_tensor_model_parallel_rank() * Hc
            # route rows AND the shared expert's rows in one reduce-scatter; one all-gather returns both
            ya = tensor_model_parallel_reduce_scatter(buf, dim=-1)                       # [9T, H/tp] fp32 reduced
            y = ya[:TOPK * T]
            ss = tensor_model_parallel_all_reduce(y.square().sum(-1))                     # [8T] fp32
            part = finalize_rs_shard(y, ss, w, ids, norm_scale[:, c0:c0 + Hc], eps)
            g = tensor_model_parallel_all_gather(torch.stack([part.float(), ya[TOPK * T:]]), dim=-1)   # [2, T, H]
            return g
    buf = tensor_model_parallel_all_reduce(buf)
    res = torch.empty(2, T, H, dtype=torch.float32, device=dev)
    routed = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
    u = types.SimpleNamespace(gemm2_permuted=buf[:TOPK * T],
                              expanded_idx_to_permuted_idx=torch.arange(TOPK * T, dtype=torch.int32, device=dev).view(T, TOPK),
                              topk_ids=ids, expert_weights=w)
    expert_rmsnorm_weighted_sum(u, norm_scale, None, eps, routed)
    res[0].copy_(routed); res[1].copy_(buf[TOPK * T:])
    return res


class LMPF:
    """Layer-major prefill: prefill chunks of >= ERGO_LMPF_MIN tokens run every MoE layer with (up to the ring size) all
    non-hot experts at level 4. A forward pass over a big chunk is already layer-major over its tokens, so with a large
    --max-num-batched-tokens the window = the chunk. Two ring halves of ERGO_LMPF_RING slots each: while layer L runs
    from half L%2, a loader thread streams layer L+1's non-hot residuals (by routing prior) into the other half
    (after the compute stream has finished with it). Layer L's table is a copy of the live table with the ring rows."""

    def __init__(s, rt, n):
        s.rt, s.n, dev = rt, n, rt.dev
        s.buf = torch.empty(2, n, SLOT_B, dtype=torch.uint8, device=dev)
        s.st = torch.cuda.Stream(dev)
        s.hb = [torch.empty(RAW_B, dtype=torch.uint8).pin_memory() for _ in range(16)]
        s.gb = [torch.empty(RAW_B, dtype=torch.uint8, device=dev) for _ in range(16)]
        s.io = ThreadPoolExecutor(int(os.environ.get("ERGO_IO_THREADS", "16")))
        s.half = [None, None]                       # (L, [experts], done event) per half
        s.free_ev = [None, None]                    # compute-stream event after the half's last use
        s.fut = [None, None]
        s.th = ThreadPoolExecutor(1)
        s.stats = dict(visits=0, sync=0, bytes=0, routes=0, routes4=0, wait=0.0)

    def pick(s, L):
        hot = s.rt.hot[L - L0]
        pr = s.rt.pr[L - L0].numpy()
        cand = [int(e) for e in np.argsort(-pr) if not hot[e]]
        return cand[:s.n]

    def _load(s, h, L, ex):
        torch.cuda.set_device(s.rt.dev)
        if s.free_ev[h] is not None:
            s.free_ev[h].synchronize()
        ly = s.rt.lay[L]; nb = len(s.hb)
        for b0 in range(0, len(ex), nb):
            grp = ex[b0:b0 + nb]
            s.st.synchronize()
            list(s.io.map(lambda a: ly.read_raw(a[1], s.hb[a[0]].numpy()), list(enumerate(grp))))
            with torch.cuda.stream(s.st):
                for k, e in enumerate(grp):
                    s.gb[k].copy_(s.hb[k], non_blocking=True)
                    Layer.fill_slot(s.gb[k], s.buf[h, b0 + k], ly.inv)
        ev = torch.cuda.Event(); ev.record(s.st)
        s.stats["bytes"] += len(ex) * RAW_B
        return ev

    def issue(s, L):
        h = L % 2
        ex = s.pick(L)
        s.half[h] = (L, ex, None)
        s.fut[h] = s.th.submit(s._load, h, L, ex)

    def table(s, L, ly, ids, lv):
        h = L % 2
        t = time.time()
        if s.half[h] is None or s.half[h][0] != L:
            s.stats["sync"] += 1; s.issue(L)
        ev = s.fut[h].result()
        s.stats["wait"] += time.time() - t
        torch.cuda.current_stream().wait_event(ev)
        _, ex, _ = s.half[h]
        tab = ly.table.clone(); lv = lv.copy()
        if ex:
            ptrs = s.buf[h].data_ptr() + torch.arange(len(ex), dtype=torch.int64) * SLOT_B
            rows = ly.rows(4, ptrs, ex).to(tab.device)
            tab[torch.tensor(ex, device=tab.device)] = rows; lv[ex] = 4
        nxt = L + 1 if L < L0 + NL - 1 else L0
        s.issue(nxt)                                 # into the other half, after its last use (free_ev)
        c = torch.bincount(ids.reshape(-1), minlength=NE).cpu().numpy()
        s.stats["visits"] += 1; s.stats["routes"] += int(c.sum()); s.stats["routes4"] += int(c[lv == 4].sum())
        return tab, lv, h

    def release(s, h):
        ev = torch.cuda.Event(); ev.record(torch.cuda.current_stream()); s.free_ev[h] = ev


def _knob(name, default):
    """runtime override: a file $ERGO_KNOBS/<name> (default /ergobuild/knobs) holding the value"""
    p = os.path.join(os.environ.get("ERGO_KNOBS", "/ergobuild/knobs"), name)
    try:
        return type(default)(open(p).read().strip()) if os.path.exists(p) else default
    except Exception:
        return default


def lmpf_table(L, ly, ids, lv):
    """layer-major prefill hook: (table, levels, ring half or None)"""
    lm = RT.lmpf
    if _LMPFW:                                      # windowed LMPF build: no per-chunk ring (ergo_lmpfw hook only)
        if LMW[0] is not None and not _WARM[0] and not torch.cuda.is_current_stream_capturing():
            LMW[0].unhooked(ids.shape[0])
        return ly.table, lv, None
    if lm is None or ids.shape[0] < RT.lmpf_min or _WARM[0]:   # no async ring loads while vLLM warms up / captures
        return ly.table, lv, None
    return lm.table(L, ly, ids, lv)


_SHN = {}                                           # layer_id -> (shared_expert_output_norm.scale, post_ffn_norm eps)


def _capture_shared_norm(worker):
    """for the prefill shared-expert fold: each MoE block's shared output norm scale and boundary eps"""
    mr = worker.model_runner
    model = getattr(mr, "model", None) or mr.get_model()
    for _, m in model.named_modules():
        ff = getattr(m, "feed_forward", None)
        if ff is not None and hasattr(ff, "shared_expert_output_norm") and hasattr(ff, "layer_id") and hasattr(m, "post_ffn_norm"):
            _SHN[int(ff.layer_id)] = (ff.shared_expert_output_norm.scale, float(m.post_ffn_norm.eps))
    log.info("ergo: shared-norm fold ready for %d MoE layers", len(_SHN))


def hook_worker():
    """Worker.execute_model -> RT.on_step after each step; graph warmup gate for the streamer thread"""
    from vllm.v1.worker import gpu_worker as GW
    W = GW.Worker
    if getattr(W, "_ergonq", False):
        return
    ex0 = W.execute_model

    def execute_model(self, so, *a, **k):
        n = int(getattr(so, "total_num_scheduled_tokens", 0) or 0)
        if n and not RT.started and not _WARM[0]:
            RT.started = True; RT.cnt.zero_(); RT.tok = 0.0
            if _SALP:
                RT.p2.zero_()
            if os.environ.get("ERGO_GROW", "1") == "1":
                try:
                    RT.grow()
                except Exception:
                    log.exception("ergo NQ grow failed")
            RT.grown = True                         # final nhot known (ERGO_TIER_NHOT=grown waits for this)
        r = ex0(self, so, *a, **k)
        try:
            if n:
                ns = dict(getattr(so, "num_scheduled_tokens", {}) or {})
                nreq = len(ns) or 1
                if getattr(RT, "j2on", False):      # ERGO_JT2: committed tokens since the previous step
                    RT._jt2_commit(so)
                with torch.inference_mode():        # RT.cnt / pinned count buffers may be inference tensors
                    RT.on_step(n, nreq, prefill=max(ns.values() or [1]) > 2 * BMAX)
        except Exception:
            log.exception("ergo predictor step failed")
        return r
    W.execute_model = execute_model; W._ergonq = True
    if os.environ.get("ERGO_KLD_HOOK", "0") == "1":    # teacher-forced decode KLD capture (ergo_kld.py), default off
        import ergo_kld
        ergo_kld.install_force()
    wu0 = W.compile_or_warm_up_model

    def compile_or_warm_up_model(self, *a, **k):
        try:
            _capture_shared_norm(self)
        except Exception:
            log.exception("ergo: shared-norm capture failed (prefill keeps the shared all-reduce)")
        _WARM[0] = True
        _mk_init()
        while RT.X is not None and not RT.X.idle():
            time.sleep(0.01)
        if RT.lmpf is not None:                     # an in-flight ring prefetch would run CUDA work during capture
            for f in RT.lmpf.fut:
                if f is not None:
                    try:
                        f.result()
                    except Exception:
                        pass
            torch.cuda.synchronize()
        try:
            return wu0(self, *a, **k)
        finally:
            _WARM[0] = False
    W.compile_or_warm_up_model = compile_or_warm_up_model
    if os.environ.get("ERGO_LMPFW", "0") == "1":    # windowed layer-major prefill, worker side (setup after warmup)
        try:
            import ergo_lmpfw
            ergo_lmpfw.install(RT, sys.modules[__name__])
        except Exception:
            log.exception("ergo LMPFW install failed (off)")
    try:                                            # prompt-logprob logits chunk: 1024 x 262144 fp32 gathered = 1 GiB
        import vllm.v1.worker.gpu.sample.prompt_logprob as PL
        PL.CHUNK_SIZE = int(os.environ.get("ERGO_PLP_CHUNK", "256"))
    except Exception:
        log.exception("ergo: prompt-logprob chunk patch failed")


def prefill_rows_batched(ly, table_host_lv, x, ids, Wa, Wd, sink, table=None, rows_budget=None):
    """Prefill (T > BMAX), batched over expert groups: same math as prefill_rows (per expert: Had128(x * su) with an
    exact power-of-two row scale -> fp16 GEMM vs the decoded fp16 Q -> Had128 * sv + low rank -> relu^2 -> same for
    down) but each group of experts runs as padded bmm's with gathered scales / low-rank factors, so a layer is ~20
    launches per group instead of ~15 per expert. sink(route_idx, rows fp32) per group (valid rows only)."""
    T = x.shape[0]; dev = x.device; Hm = had128(dev); G = Wa.shape[0]
    table = ly.table if table is None else table
    RB = rows_budget or int(os.environ.get("ERGO_PF_ROWS_BUDGET", "8192"))
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    cnt_t = torch.bincount(flat, minlength=NE)
    cnt = cnt_t.cpu().tolist()
    start = np.concatenate([[0], np.cumsum(cnt)])
    exl = [e for e in range(NE) if cnt[e]]
    lv_t = torch.as_tensor(np.asarray(table_host_lv, np.int64), device=dev)
    sc2, sc4 = ly.sc[2], ly.sc[4]
    lr, lr4 = ly.lr, ly.lr4
    ru_t, rd_t = ly.ru.to(dev), ly.rd.to(dev)
    o2_t, o4_t = ly.lr_off.to(dev), ly.lr4_off.to(dev)
    k4 = torch.arange(4, device=dev)
    xf = x.float()
    # greedy groups: <= G experts and (n experts) x (max rows) <= RB
    groups, cur, mx = [], [], 0
    for e in exl:
        m = max(mx, cnt[e])
        if cur and (len(cur) == G or (len(cur) + 1) * m > RB):
            groups.append(cur); cur, m = [], cnt[e]
        cur.append(e); mx = m
    if cur:
        groups.append(cur)

    def gat(flatbuf, off, n, width, mask):
        """[g, 4, width] fp32 from flatbuf at off[g] + k * width + j, k < n[g] (else 0)"""
        ix = off[:, None, None] + k4[None, :, None] * width + torch.arange(width, device=dev)[None, None]
        v = flatbuf[ix.clamp(max=flatbuf.numel() - 1)].float()
        return v * mask[:, :, None]

    lrp = None
    if getattr(ly, "lrpad", None) is not None:
        buf = RT.pfx.get("lrpad")
        if buf is None or buf.device != dev:
            buf = RT.pfx["lrpad"] = torch.empty(NE, 4, 3 * H + 3 * I, dtype=torch.half, device=dev)
        buf.copy_(ly.lrpad, non_blocking=True); lrp = buf
    tf0 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True              # Hadamards in TF32 (~5e-4 rel, below the bf16 output rounding)

    for grp in groups:
        _tick("pf_misc")
        g = len(grp); R = max(cnt[e] for e in grp)
        gt = torch.tensor(grp, device=dev)
        ext().pf_decode(table, gt.to(torch.int32), Wa, Wd, H, I, 1)
        _tick("pf_decode")
        ri = torch.full((g, R), -1, dtype=torch.long, device=dev)
        for j, e in enumerate(grp):
            ri[j, :cnt[e]] = order[start[e]:start[e + 1]]
        valid = ri >= 0; ric = ri.clamp(min=0)
        xs = xf[ric // TOPK]                                            # [g, R, H]
        lv = lv_t[gt]
        sc = torch.where((lv == 4)[:, None], sc4[gt], sc2[gt]).float()  # [g, 2H+2I]
        su_u, sv_u, su_d, sv_o = sc[:, :H], sc[:, H:H + I], sc[:, H + I:H + 2 * I], sc[:, H + 2 * I:]
        l4 = (lv == 4).float()[:, None, None]
        if lrp is not None:
            Pg = lrp[gt].float()
            Vu, Uu = Pg[..., :H], Pg[..., H:H + I] + l4 * Pg[..., H + I:H + 2 * I]
            Vd, Ud = Pg[..., H + 2 * I:H + 3 * I], Pg[..., H + 3 * I:2 * H + 3 * I] + l4 * Pg[..., 2 * H + 3 * I:]
        else:
            ru, rd = ru_t[gt], rd_t[gt]; o2, o4 = o2_t[gt], o4_t[gt]
            mu = (k4[None] < ru[:, None]).float(); md = (k4[None] < rd[:, None]).float()
            Vu = gat(lr, o2, ru, H, mu); Uu = gat(lr, o2 + ru * H, ru, I, mu) + l4 * gat(lr4, o4, ru, I, mu)
            bd = o2 + ru * (H + I)
            Vd = gat(lr, bd, rd, I, md); Ud = gat(lr, bd + rd * I, rd, H, md) + l4 * gat(lr4, o4 + ru * I, rd, H, md)
        _tick("pf_gather")
        # up
        xr = ((xs * su_u[:, None]).view(g, R, H // 128, 128) @ Hm).view(g, R, H)
        s1 = torch.exp2(torch.floor(torch.log2(xr.abs().amax(-1, keepdim=True).clamp_min(1e-30))))
        # fp16 x fp16 -> fp16 (fp32 accumulate, tensor cores; out_dtype=fp32 bmm takes a ~50x slower path), inputs scaled
        # into [-1/8, 1/8) so the fp16 output cannot overflow; the exact power-of-two scale is undone in fp32
        s1 = s1 * 16
        u = torch.bmm((xr / s1).half(), Wa[:g].transpose(1, 2)).float() * s1
        del xr
        u = (u.view(g, R, I // 128, 128) @ Hm).view(g, R, I) * sv_u[:, None]
        u = u + torch.bmm(torch.bmm(xs, Vu.transpose(1, 2)), Uu)
        del xs
        a = torch.relu(u).square(); del u
        hr = ((a * su_d[:, None]).view(g, R, I // 128, 128) @ Hm).view(g, R, I)
        s2 = torch.exp2(torch.floor(torch.log2(hr.abs().amax(-1, keepdim=True).clamp_min(1e-30))))
        s2 = s2 * 16
        y = torch.bmm((hr / s2).half(), Wd[:g].transpose(1, 2)).float() * s2
        del hr
        y = (y.view(g, R, H // 128, 128) @ Hm).view(g, R, H) * sv_o[:, None]
        y = y + torch.bmm(torch.bmm(a, Vd.transpose(1, 2)), Ud)
        _tick("pf_math")
        sink(ri[valid], y[valid])
        _tick("pf_sink")
    torch.backends.cuda.matmul.allow_tf32 = tf0


_PG = {}


def _gmm_mod():
    if "m" not in _PG:
        import importlib.util
        sp = importlib.util.spec_from_file_location("nq_pf_gemm", NQ_HOME + "/sm120/pf_gemm.py")
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); _PG["m"] = m
    return _PG["m"]


def _had_rows(v, Hm):
    """blockwise Had128 over the last dim of a 2-D fp32 tensor (TF32 matmul)"""
    r, k = v.shape
    return (v.view(r, k // 128, 128) @ Hm).view(r, k)


def _p2rows(v):
    """exact power-of-two row scale s with v/s in [-2, 2); returns (v/(16 s) as fp16, 16 s)"""
    s = torch.exp2(torch.floor(torch.log2(v.abs().amax(-1, keepdim=True).clamp_min(1e-30)))) * 16
    return (v / s).half(), s


def prefill_rows_gmm(ly, table_host_lv, x, ids, Wa, Wd, sink, table=None, G=None):
    """Prefill (T > BMAX) on expert-sorted route rows: per group of <= G experts one dense decode (pf_decode) and one
    Triton grouped GEMM per projection over all of the group's rows (no padding, no per-expert launches); scales and
    low-rank factors gathered per row; the up low-rank z = x V^T for all 256 experts in one GEMM per layer.
    Same math as prefill_rows. sink(route_idx, rows fp32) per group."""
    PG = _gmm_mod()
    T = x.shape[0]; dev = x.device; Hm = had128(dev); G = G or Wa.shape[0]
    table = ly.table if table is None else table
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    cnt = torch.bincount(flat, minlength=NE).cpu().tolist()
    start = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    exl = [e for e in range(NE) if cnt[e]]
    lv_t = torch.as_tensor(np.asarray(table_host_lv, np.int64), device=dev)
    lrp = None
    if getattr(ly, "lrpad", None) is not None:
        buf = RT.pfx.get("lrpad") if hasattr(RT, "pfx") and RT.pfx else None
        if buf is None or buf.device != dev:
            buf = torch.empty(NE, 4, 3 * H + 3 * I, dtype=torch.half, device=dev)
            if hasattr(RT, "pfx") and RT.pfx is not None:
                RT.pfx["lrpad"] = buf
        buf.copy_(ly.lrpad, non_blocking=True); lrp = buf
    assert lrp is not None, "prefill_rows_gmm needs the padded low-rank factors (ERGO_PF_LRPAD=1)"
    tf0 = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = True
    xf = x.float()
    # up low rank for every expert at once: z_all [T, NE*4] = x @ Vu_all^T
    z_all = torch.mm(xf, lrp[:, :, :H].reshape(NE * 4, H).float().t())
    sc_all = torch.where((lv_t == 4)[:, None], ly.sc[4], ly.sc[2])            # [NE, 2H+2I] fp16 (small)
    l4_all = (lv_t == 4).half()[:, None, None]
    for g0 in range(0, len(exl), G):
        grp = exl[g0:g0 + G]; g = len(grp)
        gt = torch.tensor(grp, device=dev)
        ext().pf_decode(table, gt.to(torch.int32), Wa, Wd, H, I, 1)
        a0, a1 = int(start[grp[0]]), int(start[grp[-1] + 1])
        ri = order[a0:a1]; n = a1 - a0
        le = torch.repeat_interleave(torch.arange(g, device=dev), torch.tensor([cnt[e] for e in grp], device=dev))
        eg = gt[le]                                                            # global expert of each row
        segs, u0 = [], 0
        for j, e in enumerate(grp):
            segs.append((j, u0, u0 + cnt[e])); u0 += cnt[e]
        tl_, nt = PG.tiles(segs, 64, dev)
        tok = ri // TOPK
        # up: u = Had(Had(x * su) Q^T) * sv + z U
        xr, s1 = _p2rows(_had_rows(xf[tok] * sc_all[eg, :H], Hm))
        u = torch.empty(n, I, dtype=torch.float32, device=dev)
        PG.gmm(xr, Wa, u, tl_, nt, I, H)
        u = _had_rows(u * s1, Hm) * sc_all[eg, H:H + I]
        Pg = lrp[gt]                                                           # [g, 4, 3H+3I] fp16
        Uu = (Pg[..., H:H + I] + l4_all[gt] * Pg[..., H + I:H + 2 * I]).float()   # [g, 4, I]
        zu = z_all.view(T, NE, 4)[tok, eg]                                      # [n, 4]
        u = u + torch.einsum("nk,nki->ni", zu, Uu[le])
        a = torch.relu(u).square(); del u
        # down: y = Had(Had(a * su_d) Qd^T) * sv_o + (a V_d^T) U_d
        hr, s2 = _p2rows(_had_rows(a * sc_all[eg, H + I:H + 2 * I], Hm))
        y = torch.empty(n, H, dtype=torch.float32, device=dev)
        PG.gmm(hr, Wd, y, tl_, nt, H, I)
        y = _had_rows(y * s2, Hm) * sc_all[eg, H + 2 * I:]
        Vd = Pg[..., H + 2 * I:H + 3 * I].float()                              # [g, 4, I]
        zd = torch.einsum("ni,nki->nk", a, Vd[le])
        Ud = Pg[..., H + 3 * I:2 * H + 3 * I].float() + l4_all[gt].float() * Pg[..., 2 * H + 3 * I:].float()   # [g, 4, H]
        if os.environ.get("ERGO_PF_LRGMM", "1") == "1":
            # rank-4 down low rank as one grouped GEMM (K padded to 16; exact power-of-two row scale for fp16)
            zs, s3 = _p2rows(zd)
            z16 = torch.zeros(n, 16, dtype=torch.float16, device=dev); z16[:, :4] = zs
            U16 = torch.zeros(g, H, 16, dtype=torch.float16, device=dev); U16[:, :, :4] = Ud.transpose(1, 2).half()
            ylr = torch.empty(n, H, dtype=torch.float32, device=dev)
            PG.gmm(z16, U16, ylr, tl_, nt, H, 16, BK=16)
            y += ylr * s3
        else:
            for j, u_, v_ in segs:                                             # rank-4 outer products per expert block
                if v_ > u_:
                    y[u_:v_] += zd[u_:v_] @ Ud[j]
        sink(ri, y)
    torch.backends.cuda.matmul.allow_tf32 = tf0
