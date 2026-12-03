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
        # raw residual locations for streaming (pread order up, down into one staging buffer)
        s.p4src = {e: [f.t[f"E{e}.{pn}.p4"][:2] for pn in ("up", "down")] for e in E}
        for e in E:
            assert s.p4src[e][0][1] == RAW_UP and s.p4src[e][1][1] == RAW_DN
        s.rows2 = s.rows(2)
        s.table = s.rows2.to(dev)
        torch.cuda.synchronize(dev)

    def rows(s, level, slot_ptr=None, e=None):
        """table rows [NE or 1, TBL_W] int64"""
        es = torch.arange(NE) if e is None else torch.tensor([e]); n = len(es)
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
        s.acc_gu = torch.zeros(S * 2 * I, dtype=f32, device=dev)
        s.h = torch.zeros(S, I, dtype=torch.float16, device=dev)
        s.acc_d = torch.zeros(S, H, dtype=f32, device=dev)
        s.cnt_gu = torch.zeros(S * (I // 128), dtype=i32, device=dev); s.cnt_d = torch.zeros(H // 128, dtype=i32, device=dev)
        s.wq = torch.zeros(4, dtype=i32, device=dev)
        s.zd = torch.zeros(S * (I // 128) * 4, dtype=f32, device=dev); s.cnt_h = torch.zeros(S * (I // 128), dtype=i32, device=dev)
        s.h32 = torch.zeros(S * I, dtype=f32, device=dev); s.hmax = torch.zeros(S, dtype=i32, device=dev)
        s.cnt_all = torch.zeros(1, dtype=i32, device=dev)


def decode(table, W, x, ids, out=None, hits_ptr=0, force_level=0):
    """x fp16 [T<=BMAX, H], ids int64 [T, 8] -> per-route partial rows fp32 [T*8, H] (this rank's share, pre-norm)."""
    T = x.shape[0]
    rw = torch.ones(T, TOPK, dtype=torch.float16, device=x.device)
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


def prefill_rows(ly, table_host_lv, x, ids, Wa, Wd, G=16):
    """Prefill (T > BMAX): per-route partial rows fp32 [T*8, H] (same math as the decode kernels, fp32 accumulation
    order differs). table_host_lv: np [NE] levels of the live table rows (the device table is what pf_decode reads).
    Wa/Wd: scratch fp16 [G, I, H] / [G, H, I]."""
    T = x.shape[0]; dev = x.device; Hm = had128(dev)
    out = torch.zeros(T * TOPK, H, dtype=torch.float32, device=dev)
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    cnt = torch.bincount(flat, minlength=NE).cpu().tolist()
    exl = [e for e in range(NE) if cnt[e]]
    start = np.concatenate([[0], np.cumsum(cnt)])
    xf = x.float()
    lr, lr4 = ly.lr, ly.lr4
    for g0 in range(0, len(exl), G):
        grp = exl[g0:g0 + G]
        ext().pf_decode(ly.table, torch.tensor(grp, dtype=torch.int32, device=dev), Wa, Wd, H, I, 1)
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
            out[rows] = y
    return out
