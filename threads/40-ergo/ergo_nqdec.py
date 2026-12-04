"""T40 Ergo NQ expert provider for the local trace decoder: finalized TP4 shards -> kernel planes on the GPU -> dense
bf16 expert weights per decode step (the NQ model's own weights at level 2 or 4).

    import ergo_nqdec as ND
    lay = ND.NQLayer(root, L, experts=range(256), hot={e: True/False}, device="cuda:0")
    for Wu, Wd in lay.dense(expert_ids):     # bf16 [4096, 8192], [8192, 4096] (== nq_decode.decode_matrix -> bf16)
        ...

Pipeline per projection (all exact except the documented fp16 rounding of exllamav3's Hadamard pre-apply):
  shards (tp{0..3}.safetensors, nq25 container) -> fin_layer.assemble_from_parts -> sm120 nqload.repack (kernel record
  order, base K 1.5 = code 5 in the P4 sub-array layout, residual up K 2.5 = code 2, down 2.8125 = code 10)
  -> csrc/ergo_pfdec.cu pf_decode: rotated fp16 Q [out, in] (bit-exact nqdec values)
  -> W = svh (.) Had128_out(Had128_in(Q)) (.) suh  (exllamav3 dense_from_rotated order, fp16 Hadamards)  + U^T V (lr)
  -> bf16.
Level per expert: 4 if hot (base + P4 resident), else 2 (P4 not loaded at all).
"""
import os, sys, time, types

import numpy as np

import torch

import nqe                                                   # noqa: F401  (env, sys.path, nq15 patterns, TP4 unit order)
D = nqe.D
HERE = os.path.dirname(os.path.abspath(__file__))
SM120 = f"{nqe.REPO}/sm120"
if SM120 not in sys.path:
    sys.path.append(SM120)
sys.modules.setdefault("build", types.SimpleNamespace(get=lambda *a, **k: None))   # moe.py compiles nqmoe.cu at import
import moe as _moe                                           # noqa: E402
import nqload as NLD                                         # noqa: E402
import fin_layer as FL                                       # noqa: E402

_moe.RKP[10] = (2, 0xFBDE)                                   # K 2.8125 = nq15 bres(13)
_moe.RK_OF[2.8125] = 10
assert D.PATTERNS[2.8125] == (2, 0xFBDE) and D.PATTERNS[1.5] == (1, 0xAAAA) and D.PATTERNS[2.5] == (2, 0xAAAA)
NLD.D.PATTERNS.setdefault(2.8125, (2, 0xFBDE))
H_, I_ = 8192, 4096

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        d = os.environ.get("ERGO_PFDEC_BUILD", "/data/Jarrel/ergo-nq/ext/pfdec")
        os.makedirs(d, exist_ok=True)
        _EXT = load("ergo_pfdec", [f"{HERE}/csrc/ergo_pfdec.cu"], build_directory=d, verbose=False,
                    extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo", "-DNQ_NO_MASK"])
    return _EXT


def load_parts(root, L):
    d = NLD.layer_dir(root, L)
    import json
    man = json.load(open(f"{d}/manifest.json"))
    assert man["format"] == "nestquant-v1" and int(man["tp"]) == 4, (man["format"], man.get("tp"))
    parts = [NLD.load_part(d, s) for s in range(4)]
    return man, parts


def expert_art(man, parts, E):
    """full (all 4 shards) artifact of expert E, proj meta from the manifest (nsh = 4)."""
    sub = [{pn: parts[s][E][pn] for pn in nqe.PROJ} for s in range(4)]
    meta = {pn: dict(meta=dict(man["proj_meta"][pn])) for pn in nqe.PROJ}
    for pn in nqe.PROJ:
        lm = man.get("per_expert", {}).get(str(E), {}).get("lr_meta", {}).get(pn)
        if lm is not None:
            meta[pn]["meta"]["lr"] = lm
    return FL.assemble_from_parts(sub, meta)


def _had(n, dev):
    """exllamav3's Hadamard (fp32, 1/sqrt(n)), the one dense_from_rotated uses."""
    import math
    from exllamav3.modules.quant.exl3_lib import quantize as Qm
    return Qm.get_hadamard_dt(n, torch.device(dev), torch.float, 1 / math.sqrt(n))


ALIGN = 256


class PinnedPool:
    """Pinned host memory for the RAM tier: ONE pageable buffer of exactly max_bytes, page-locked with cudaHostRegister
    (no power-of-two round-up, no slab packing waste), bump-allocated (256 B aligned)."""

    SLAB = 1 << 62                                           # (no slab limit: regions of any size fit)

    def __init__(self, max_bytes):
        self.max_bytes = int(max_bytes)
        self.buf = torch.empty(self.max_bytes, dtype=torch.uint8)
        rc = torch.cuda.cudart().cudaHostRegister(self.buf.data_ptr(), self.max_bytes, 0)
        assert int(rc) == 0, f"cudaHostRegister failed: {rc}"
        self.off = 0

    def alloc(self, n):
        n = (n + ALIGN - 1) // ALIGN * ALIGN
        assert self.off + n <= self.max_bytes, f"RAM tier over budget ({self.off + n} > {self.max_bytes})"
        t = self.buf[self.off:self.off + n]
        self.off += n
        return t

    def nbytes(self):
        return self.max_bytes

    def used(self):
        return self.off


class RowPool:
    """pinned rows of a fixed stride (= Stage row size) for one layer's RAM tier: blobs contiguous in slot order, so a
    whole layer stages with ONE copy."""

    def __init__(self, pool, n, stride):
        self.stride, self.n = stride, n
        self.region = pool.alloc(n * stride) if n else None
        self.j = 0

    def alloc(self, nbytes):
        assert nbytes <= self.stride and self.j < self.n
        t = self.region[self.j * self.stride:self.j * self.stride + nbytes]
        self.j += 1
        return t


class Stage:
    """Per-GPU staging for RAM-tier residuals: two buffers of `slots` blobs (alternating by use), one copy stream.
    A buffer is refilled only after the compute stream has finished with its previous contents (event)."""

    def __init__(self, dev, blob_bytes, slots):
        self.dev, self.slots, self.bb = torch.device(dev), slots, blob_bytes
        self.buf = [torch.empty(max(slots, 1), blob_bytes, dtype=torch.uint8, device=self.dev) for _ in range(2)]
        self.free = [None, None]
        self.cs = torch.cuda.Stream(device=self.dev)
        self.k = 0

    def acquire(self):
        b = self.k % 2
        self.k += 1
        if self.free[b] is not None:
            self.cs.wait_event(self.free[b])
        return b, self.buf[b]

    def release(self, b):
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.dev))
        self.free[b] = ev

    def nbytes(self):
        return 2 * self.buf[0].numel()


class NQExpert:
    """Kernel planes of one expert on `dev`. Base (level 2: base planes, sign variants, level-2 and level-4 scales,
    low-rank V / U2) always resident; the level-4 residual (P4 records, d4 block words, U4 padded to rank 4, fp32) is
    one blob of fixed layout: tier "gpu" = resident on the GPU, "ram" = pinned host (staged per step when routed),
    "l2" = not kept (always level 2)."""

    def __init__(self, art, dev, tier="l2", pool=None):
        self.tier = tier
        self.p = {}
        parts, self.layout, off = [], {}, 0
        for pn in nqe.PROJ:
            pr, _ = NLD.repack(art[pn], dev)
            for k in ("p4w", "bw"):
                if hasattr(pr, k):
                    delattr(pr, k)
            P = art[pn]
            pr.sc = {lv: (P[D.SCALE_PLANE[lv]]["suh"].to(dev), P[D.SCALE_PLANE[lv]]["svh"].to(dev)) for lv in (2, 4)}
            n, k = P["meta"]["n"], P["meta"]["k"]
            lr = P["base"].get("lr")
            pr.lrV = pr.lrU2 = None
            U4 = torch.zeros(4, n, dtype=torch.float32, device=dev)
            if lr is not None:
                pr.lrV, pr.lrU2 = lr["V"].to(dev, torch.float32), lr["U2"].to(dev, torch.float32)
                U4[:pr.lrV.shape[0]] = P["p4"]["lr"]["U4"].to(dev, torch.float32)
            pr.lrU4p = U4                                  # padded rank-4 U4, always resident (small; used by the fast path)
            for name, t in ((f"{pn}.p4", pr.p4), (f"{pn}.d4", pr.d4), (f"{pn}.U4", U4)):
                bt = t.contiguous().view(torch.uint8).reshape(-1)
                self.layout[name] = (off, bt.numel(), t.dtype, tuple(t.shape))
                parts.append((off, bt))
                off = (off + bt.numel() + ALIGN - 1) // ALIGN * ALIGN
            pr.p4 = pr.d4 = None
            self.p[pn] = pr
        self.blob_bytes = off
        self.blob = None
        if tier != "l2":
            blob = torch.zeros(off, dtype=torch.uint8, device=dev)
            for o, bt in parts:
                blob[o:o + bt.numel()] = bt
            if tier == "gpu":
                self.blob = blob
            else:
                self.blob = pool.alloc(off)[:off]
                self.blob.copy_(blob)
        del parts

    def view(self, blob, name):
        o, nb, dt, shp = self.layout[name]
        return blob[o:o + nb].view(dt).view(shp)

    def entry(self, blob=None):
        """table row: level 4 with residual pointers into `blob` (device), else level 2."""
        e = torch.zeros(20, dtype=torch.int64)
        e[0] = 2 if blob is None else 4
        for off, pn in ((1, "up"), (5, "down")):
            pr = self.p[pn]
            e[off] = pr.base.data_ptr()
            if blob is not None:
                e[off + 1] = blob.data_ptr() + self.layout[f"{pn}.p4"][0]
                e[off + 2] = blob.data_ptr() + self.layout[f"{pn}.d4"][0]
        e[10], e[11] = self.p["up"].rk, self.p["down"].rk
        e[12], e[13] = self.p["up"].var.data_ptr(), self.p["down"].var.data_ptr()
        e[19] = int(self.p["up"].bk) | int(self.p["down"].bk) << 8
        return e

    def nbytes(self, part="base"):
        if part == "res":
            return self.blob_bytes
        n = 0
        for pr in self.p.values():
            for t in (pr.base, pr.var):
                if t is not None:
                    n += t.numel() * t.element_size()
        return n


class NQLayer:
    """Routed experts of layer L owned by one GPU. tiers: {E: "gpu" | "ram" | "l2"} (default all "l2"; `hot` = legacy
    list forced to "gpu"). Router-exact level 4: before the layer's experts run, prepare(active) stages the routed
    RAM-tier residuals (copy stream) and uploads the table, so every routed expert with a resident or staged
    residual decodes at level 4 and the rest at level 2."""

    def __init__(self, root, L, experts=range(256), hot=(), dev="cuda", parts=None, tiers=None, pool=None, stage=None):
        self.L, self.dev = L, torch.device(dev)
        man, parts = parts if parts is not None else load_parts(root, L)
        tiers = dict(tiers or {})
        for e in hot:
            tiers[int(e)] = "gpu"
        self.ex = {}
        self.ram_order = [int(E) for E in experts if tiers.get(int(E), "l2") == "ram"]
        rows = None
        if pool is not None and stage is not None and self.ram_order and pool.SLAB >= len(self.ram_order) * stage.bb:
            rows = RowPool(pool, len(self.ram_order), stage.bb)  # contiguous RAM tier of this (layer, GPU)
        for E in experts:
            t_ = tiers.get(int(E), "l2")
            self.ex[int(E)] = NQExpert(expert_art(man, parts, int(E)), self.dev, t_, rows if (t_ == "ram" and rows) else pool)
        self.rows = rows
        self.stage = stage
        self.Hm = _had(128, self.dev)
        # stacked per-layer tensors (local index li = position in sorted(experts)) for the fast path: one gather per
        # group instead of per-expert python work; they replace the per-expert scale / low-rank tensors
        self.loc = sorted(self.ex)
        self.li = np.full(256, -1, np.int64); self.li[self.loc] = np.arange(len(self.loc))
        self.tier4 = np.zeros(256, bool)
        for E, x in self.ex.items():
            self.tier4[E] = x.tier in ("gpu", "ram")
        self.st, self.rank = {}, {}
        for pn in nqe.PROJ:
            prs = [self.ex[E].p[pn] for E in self.loc]
            n, k = prs[0].sc[2][1].numel(), prs[0].sc[2][0].numel()
            V = torch.zeros(len(prs), 4, k, device=self.dev); U2 = torch.zeros(len(prs), 4, n, device=self.dev)
            rk = []
            for j, p_ in enumerate(prs):
                r = 0 if p_.lrV is None else p_.lrV.shape[0]
                if r:
                    V[j, :r] = p_.lrV; U2[j, :r] = p_.lrU2
                rk.append(r)
            self.rank[pn] = rk
            self.st[pn] = dict(su2=torch.stack([p_.sc[2][0] for p_ in prs]), sv2=torch.stack([p_.sc[2][1] for p_ in prs]),
                               su4=torch.stack([p_.sc[4][0] for p_ in prs]), sv4=torch.stack([p_.sc[4][1] for p_ in prs]),
                               V=V.half(), U2=U2.half(), U4=torch.stack([p_.lrU4p for p_ in prs]).half())
            for p_ in prs:                                 # (low-rank factors are fp16 in the artifact: exact)
                p_.lrU4p = p_.sc = p_.lrV = p_.lrU2 = None
                for k_ in ("Mb", "Nn"):                       # repack bookkeeping, not read by the kernel
                    if hasattr(p_, k_):
                        delattr(p_, k_)
        self._compact()
        self.base_tbl = torch.zeros(256, 20, dtype=torch.int64)
        self.lv0 = np.full(256, 2, np.int64)
        self.u40 = {}
        for E, x in self.ex.items():
            self.base_tbl[E] = x.entry(x.blob if x.tier == "gpu" else None)
            if x.tier == "gpu":
                self.lv0[E] = 4
                self.u40[E] = (x.view(x.blob, "up.U4"), x.view(x.blob, "down.U4"))
        self.ring = [self.base_tbl.clone().pin_memory() for _ in range(8)]
        self.rk = 0
        self.table = self.base_tbl.to(self.dev)
        self.lv, self.u4 = self.lv0.copy(), dict(self.u40)
        self.pf_tables = None

    def build_prefetch(self):
        """two device tables (stage buffer 0 / 1) with every RAM-tier row at level 4 pointing at its fixed slot."""
        if not self.ram_order or self.rows is None:
            return False
        st = self.stage
        assert len(self.ram_order) <= st.slots, (self.L, len(self.ram_order), st.slots)
        self.pf_tables = []
        for b in range(2):
            t = self.base_tbl.clone()
            for j, E in enumerate(self.ram_order):
                t[E] = self.ex[E].entry(st.buf[b][j])
            self.pf_tables.append(t.to(self.dev))
        self.lv_pf = self.lv0.copy(); self.lv_pf[self.ram_order] = 4
        return True

    def prefetch_stage(self):
        """stage the whole RAM tier with one copy into the next stage buffer -> (copy event, buffer id)."""
        st = self.stage
        b, buf = st.acquire()
        n = len(self.ram_order)
        with torch.cuda.stream(st.cs):
            buf[:n].view(-1).copy_(self.rows.region[:n * st.bb], non_blocking=True)
            ev = torch.cuda.Event(); ev.record(st.cs)
        self.table = self.pf_tables[b]
        self.lv = self.lv_pf
        return ev, b

    def _compact(self):
        """Move every persistent device tensor of the layer into ONE contiguous arena (its own allocator segment), so
        the repack transients interleaved with them can be returned to the driver (empty_cache) instead of leaving
        ~370 MiB/layer of unreleasable fragments (measured 2026-12-04)."""
        refs = []                                              # (setter, tensor)
        for E in self.loc:
            x = self.ex[E]
            for pn in nqe.PROJ:
                pr = x.p[pn]
                for k_ in ("base", "var"):
                    t = getattr(pr, k_)
                    refs.append((lambda v, pr=pr, k_=k_: setattr(pr, k_, v), t))
            if x.tier == "gpu":
                refs.append((lambda v, x=x: setattr(x, "blob", v), x.blob))
        for pn in nqe.PROJ:
            for k_, t in self.st[pn].items():
                refs.append((lambda v, pn=pn, k_=k_: self.st[pn].__setitem__(k_, v), t))
        offs, tot = [], 0
        for _, t in refs:
            offs.append(tot); tot = (tot + t.numel() * t.element_size() + ALIGN - 1) // ALIGN * ALIGN
        self.arena = torch.empty(max(tot, ALIGN), dtype=torch.uint8, device=self.dev)
        for (setf, t), o in zip(refs, offs):
            nb = t.numel() * t.element_size()
            v = self.arena[o:o + nb].view(t.dtype).view(t.shape)
            v.copy_(t)
            setf(v)
        del refs

    def arena_bytes(self):
        return self.arena.numel()

    def nbytes(self, part="base"):
        if part == "base":
            return self.arena_bytes() - sum(x.blob_bytes for x in self.ex.values() if x.tier == "gpu")
        return sum(x.nbytes("res") for x in self.ex.values() if x.tier == part)

    def prepare(self, active):
        """active: routed experts of this step. Resets the table to the base state, then stages the first round of
        routed RAM-tier experts. -> (rounds: list of RAM-tier expert lists, one per staging round). Round 0 is staged
        here; call stage(rounds[k]) before running round k >= 1 (after releasing the previous round's buffer)."""
        ram = [E for E in active if self.ex[E].tier == "ram"]
        self.lv, self.u4 = self.lv0.copy(), dict(self.u40)
        self._th = self.base_tbl.clone()
        S = max(1, self.stage.slots) if self.stage is not None else 1
        rounds = [ram[i:i + S] for i in range(0, len(ram), S)]
        if not rounds:
            self._upload()
        return rounds

    def _upload(self):
        th = self.ring[self.rk % len(self.ring)]; self.rk += 1
        th.copy_(self._th)
        self.table.copy_(th, non_blocking=True)

    def stage_round(self, ram):
        """copy one round of RAM-tier residuals into a staging buffer (copy stream), point their table rows at it,
        upload the table (compute stream). -> (copy event, buffer id)."""
        st = self.stage
        b, buf = st.acquire()
        with torch.cuda.stream(st.cs):
            for j, E in enumerate(ram):
                buf[j, :self.ex[E].blob_bytes].copy_(self.ex[E].blob, non_blocking=True)
            ev = torch.cuda.Event(); ev.record(st.cs)
        for j, E in enumerate(ram):
            x = self.ex[E]
            self._th[E] = x.entry(buf[j])
            self.lv[E] = 4
            self.u4[E] = (x.view(buf[j], "up.U4"), x.view(buf[j], "down.U4"))
        self._upload()
        return ev, b

    def rotated(self, experts, Wa=None, Wd=None):
        """-> Qup [G, I, H], Qdn [G, H, I] fp16 (rotated domain, bit-exact nqdec)."""
        G = len(experts)
        if Wa is None:
            Wa = torch.empty(G, I_, H_, dtype=torch.float16, device=self.dev)
            Wd = torch.empty(G, H_, I_, dtype=torch.float16, device=self.dev)
        idx = torch.tensor(list(experts), dtype=torch.int32).to(self.dev, non_blocking=True)
        with torch.cuda.device(self.dev):
            ext().pf_decode(self.table, idx, Wa, Wd, H_, I_, 1)
        return Wa[:G], Wd[:G]

    def _stack(self, group, pn):
        """per-group scales of each expert's current level + rank-4-padded low-rank factors (from the stacks)."""
        li = torch.as_tensor(self.li[list(group)], device=self.dev)
        lv4 = torch.as_tensor([float(self.lv[E] == 4) for E in group], device=self.dev)
        return self._stack_fast(li, lv4, pn)

    def _proj(self, x, Q, su, sv, V, U):
        """x [g, r, k] fp32 -> [g, r, n] fp32 = x W^T with W = diag(sv) Had_out Q Had_in diag(su) + U^T V, computed on
        the activations: x' = Had128(x * su) in fp32, rounded to fp16 with an exact power-of-two scale per row (relu^2
        activations exceed the fp16 range), fp16 x fp16 GEMM with fp32 accumulation, Had128 over out, * sv, + (x V^T) U."""
        g, r, k = x.shape
        n = Q.shape[1]
        xr = ((x * su[:, None, :]).view(g, r, k // 128, 128) @ self.Hm).view(g, r, k)
        am = xr.abs().amax(-1, keepdim=True).clamp_min(1e-30)
        sc = torch.exp2(torch.floor(torch.log2(am)))                       # xr / sc in [-2, 2)
        y = torch.bmm((xr / sc).half(), Q.transpose(1, 2), out_dtype=torch.float32) * sc
        y = (y.view(g, r, n // 128, 128) @ self.Hm).view(g, r, n) * sv[:, None, :]
        return y + torch.bmm(torch.bmm(x, V.transpose(1, 2)), U)

    def fast_args(self, group):
        """host -> device index tensors of a group: (global ids int32, local idx int64, level-4 flag fp32)."""
        lv4 = np.asarray([float(self.lv[E] == 4) for E in group], np.float32)
        return (torch.as_tensor(group, dtype=torch.int32).to(self.dev), torch.as_tensor(self.li[group]).to(self.dev),
                torch.from_numpy(lv4).to(self.dev))

    def _stack_fast(self, li, lv4, pn):
        t = self.st[pn]
        m = lv4[:, None] > 0
        su = torch.where(m, t["su4"][li], t["su2"][li]).float()
        sv = torch.where(m, t["sv4"][li], t["sv2"][li]).float()
        return su, sv, t["V"][li].float(), t["U2"][li].float() + lv4[:, None, None] * t["U4"][li].float()

    def mlp_fast(self, e32, li, lv4, xs):
        """xs [g, r, H] bf16 -> y [g, r, H] bf16 (pre-norm); e32/li/lv4 device tensors (see fast_args)."""
        P = getattr(self, "prof", None)
        G = e32.numel()
        e0 = P.ev(self.dev) if P else None
        Qa = torch.empty(G, I_, H_, dtype=torch.float16, device=self.dev)
        Qd = torch.empty(G, H_, I_, dtype=torch.float16, device=self.dev)
        with torch.cuda.device(self.dev):                  # the extension launches on the CURRENT device's stream
            ext().pf_decode(self.table, e32, Qa, Qd, H_, I_, 1)
        if P:
            P.add("decode_kernel", e0, P.ev(self.dev))
        su, sv, V, U = self._stack_fast(li, lv4, "up")
        u = self._proj(xs.float(), Qa, su, sv, V, U).to(torch.bfloat16)
        a = torch.relu(u).square()
        su, sv, V, U = self._stack_fast(li, lv4, "down")
        return self._proj(a.float(), Qd, su, sv, V, U).to(torch.bfloat16)

    def mlp(self, group, xs):
        """xs [g, r, H] bf16 (rows routed to group[j], zero-padded) -> y = down(relu(up x)^2) [g, r, H] bf16 (pre-norm)."""
        P = getattr(self, "prof", None)
        e0 = P.ev(self.dev) if P else None
        Qa, Qd = self.rotated(group)
        if P:
            P.add("decode_kernel", e0, P.ev(self.dev))
        su, sv, V, U = self._stack(group, "up")
        u = self._proj(xs.float(), Qa, su, sv, V, U).to(torch.bfloat16)
        a = torch.relu(u).square()                                          # bf16, as ergo_model.expert_fwd
        su, sv, V, U = self._stack(group, "down")
        return self._proj(a.float(), Qd, su, sv, V, U).to(torch.bfloat16)

    def dense_from_q(self, E, Q, pn):
        """Q [out, in] fp16 (rotated) -> W [out, in] bf16 at the expert's current level; same ops/roundings as
        nq_decode.dense_from_rotated (fp32 Hadamards -> fp16, in-place scales) + apply_ocol's U2^T V (+ U4^T V)."""
        t, j = self.st[pn], int(self.li[E])
        lv = int(self.lv[E])
        suh, svh = (t["su4"][j], t["sv4"][j]) if lv == 4 else (t["su2"][j], t["sv2"][j])
        n, k = Q.shape
        w = (Q.float().view(n, k // 128, 128) @ self.Hm).view(n, k).half()
        w *= suh.unsqueeze(0)
        w = (self.Hm @ w.float().view(n // 128, 128, k)).view(n, k).half()
        w *= svh.unsqueeze(1)
        W = w.float()
        r = self.rank[pn][j]
        if r:
            V = t["V"][j, :r].float()
            W = W + t["U2"][j, :r].float().T @ V
            if lv == 4:
                W = W + t["U4"][j, :r].float().T @ V
        return W.to(torch.bfloat16)

    def dense(self, experts, G=8):
        """yield (E, Wu bf16 [I, H], Wd bf16 [H, I]) for each expert, decoding G at a time."""
        experts = list(experts)
        for g0 in range(0, len(experts), G):
            grp = experts[g0:g0 + G]
            Qa, Qd = self.rotated(grp)
            for j, E in enumerate(grp):
                yield E, self.dense_from_q(E, Qa[j], "up"), self.dense_from_q(E, Qd[j], "down")


def ref_dense(art, level, dev):
    """reference: nq_decode (nq15 base) -> fp32 [out, in] per projection."""
    return [D.decode_matrix(art[pn], level, dev) for pn in nqe.PROJ]


if __name__ == "__main__":
    # self-check on one finalized layer: kernel+rebuild vs nq_decode reference (L2 and L4)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/pool/jarrelscy/models/Ergo-NestQuant-1.5-4bit")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--experts", default="0,77,255")
    a = ap.parse_args()
    dev = "cuda"
    t0 = time.time()
    man, parts = load_parts(a.root, a.layer)
    print(f"load L{a.layer} shards {time.time() - t0:.1f}s", flush=True)
    es = [int(x) for x in a.experts.split(",")]
    for lv in (2, 4):
        lay = NQLayer(a.root, a.layer, es, hot=es if lv == 4 else (), dev=dev, parts=(man, parts))
        Qa, Qd = lay.rotated(es)
        for j, E in enumerate(es):
            art = expert_art(man, parts, E)
            for pn, Q in (("up", Qa[j]), ("down", Qd[j])):
                P = art[pn]
                rl = nqe.nq15.ring_levels(P, dev)
                m = P["meta"]
                Qr = D.to_matrix(rl[f"Q{lv}"], rl["order"], m["tk"], m["tn"], m["k"], m["n"], dev)   # [k, n]
                eqQ = torch.equal(Qr.T.contiguous().half(), Q)
                Wr = D.decode_matrix(P, lv, dev)
                W = lay.dense_from_q(E, Q, pn).float()
                rel = float((W - Wr).norm() / Wr.norm())
                relb = float((Wr.to(torch.bfloat16).float() - Wr).norm() / Wr.norm())
                eqW = torch.equal(W, Wr.to(torch.bfloat16).float())
                print(f"L{lv} E{E} {pn}: Q bit-exact {eqQ}  dense bf16 == ref bf16 {eqW}  rel {rel:.2e} "
                      f"(bf16 cast alone {relb:.2e})", flush=True)
        # activation-side path vs dense bf16 reference weights (MoE-input-like rows: rms 1, a few large channels)
        g = torch.Generator(device=dev); g.manual_seed(0)
        xs = torch.randn(len(es), 16, H_, device=dev, generator=g)
        xs[..., :8] *= 30
        xs = xs.to(torch.bfloat16)
        ya = lay.mlp(es, xs).float()
        yd = []
        for j, E in enumerate(es):
            Wu = lay.dense_from_q(E, Qa[j], "up"); Wd = lay.dense_from_q(E, Qd[j], "down")
            yd.append((torch.relu(xs[j] @ Wu.T).square() @ Wd.T).float())
        yd = torch.stack(yd)
        print(f"L{lv} activation-side mlp vs dense-bf16 mlp: rel {float((ya - yd).norm() / yd.norm()):.2e}, "
              f"per-row cos min {float(torch.nn.functional.cosine_similarity(ya, yd, dim=-1).min()):.6f}", flush=True)
    # tiers: the same experts resident on the GPU vs served from the pinned RAM tier vs l2-only, after prepare()
    pool = PinnedPool(2 << 30)
    A = NQLayer(a.root, a.layer, es, dev=dev, parts=(man, parts), tiers={E: "gpu" for E in es})
    st = Stage(dev, A.ex[es[0]].blob_bytes, len(es))
    Bl = NQLayer(a.root, a.layer, es, dev=dev, parts=(man, parts), tiers={E: "ram" for E in es}, pool=pool, stage=st)
    C = NQLayer(a.root, a.layer, es, dev=dev, parts=(man, parts), tiers={E: "l2" for E in es}, stage=st)
    xs = torch.randn(len(es), 16, H_, device=dev, generator=g).to(torch.bfloat16)
    res = {}
    fast_eq = []
    for name, lay in (("gpu", A), ("ram", Bl), ("l2", C)):
        for rep in range(2):                                   # twice: both stage buffers
            rounds = lay.prepare(es)
            ev = b = None
            if rounds:
                assert len(rounds) == 1
                ev, b = lay.stage_round(rounds[0])
                torch.cuda.current_stream().wait_event(ev)
            Qa, Qd = lay.rotated(es)
            y = lay.mlp(es, xs)
            yf = lay.mlp_fast(*lay.fast_args(es), xs)
            fast_eq.append(torch.equal(y, yf))
            if b is not None:
                lay.stage.release(b)
            res[(name, rep)] = (Qa.clone(), Qd.clone(), y.clone())
    eq = lambda u, v: all(torch.equal(x, y) for x, y in zip(res[u], res[v]))
    art0 = expert_art(man, parts, es[0])
    rl = nqe.nq15.ring_levels(art0["up"], dev); m = art0["up"]["meta"]
    q4 = torch.equal(D.to_matrix(rl["Q4"], rl["order"], m["tk"], m["tn"], m["k"], m["n"], dev).T.contiguous().half(), res[("ram", 1)][0][0])
    q2 = torch.equal(D.to_matrix(rl["Q2"], rl["order"], m["tk"], m["tn"], m["k"], m["n"], dev).T.contiguous().half(), res[("l2", 0)][0][0])
    print(f"TIERS: ram-tier (staged) == gpu-tier: Q and mlp output bit-identical {eq(('ram', 0), ('gpu', 0)) and eq(('ram', 1), ('gpu', 0))}; "
          f"ram Q == reference Q4 {q4}; l2 Q == reference Q2 {q2}; l2 != gpu {not eq(('l2', 0), ('gpu', 0))}; "
          f"lv after prepare ram {Bl.lv[es].tolist()} l2 {C.lv[es].tolist()}", flush=True)
    print(f"fast path (stacked gathers) == per-expert path, bit-identical: {all(fast_eq)} ({len(fast_eq)} cases)", flush=True)
    print(f"blob (L4 residual) {A.ex[es[0]].blob_bytes / 2**20:.2f} MiB/expert, base {A.ex[es[0]].nbytes() / 2**20:.2f} MiB/expert", flush=True)
    # staging copy bandwidth (pinned -> GPU, copy stream)
    big = NQLayer(a.root, a.layer, range(24), dev=dev, parts=(man, parts), tiers={E: "ram" for E in range(24)}, pool=pool,
                  stage=Stage(dev, A.ex[es[0]].blob_bytes, 24))
    for rep in range(3):
        torch.cuda.synchronize(); t0 = time.time()
        rounds = big.prepare(list(range(24)))
        ev, b = big.stage_round(rounds[0])
        ev.synchronize(); dt = time.time() - t0
        big.stage.release(b)
    print(f"staging 24 residuals {24 * big.ex[0].blob_bytes / 2**20:.0f} MiB in {dt * 1e3:.1f} ms = "
          f"{24 * big.ex[0].blob_bytes / dt / 1e9:.1f} GB/s", flush=True)
    del A, Bl, C, big, pool
    # speed: repack (load), pf_decode, activation-side mlp, dense rebuild; 64 experts, groups of 8
    for lv in (2, 4):
        torch.cuda.synchronize(); tl = time.time()
        lay = NQLayer(a.root, a.layer, range(64), hot=range(64) if lv == 4 else (), dev=dev, parts=(man, parts))
        lay.prepare([])
        torch.cuda.synchronize(); t0 = time.time()
        for G in range(0, 64, 8):
            Qa, Qd = lay.rotated(list(range(G, G + 8)))
        torch.cuda.synchronize(); t1 = time.time()
        xs = torch.randn(8, 4, H_, device=dev).to(torch.bfloat16)
        for G in range(0, 64, 8):
            lay.mlp(list(range(G, G + 8)), xs)
        torch.cuda.synchronize(); t2 = time.time()
        for E, Wu, Wd in lay.dense(range(64)):
            pass
        torch.cuda.synchronize(); t3 = time.time()
        print(f"L{lv}: repack {1e3 * (t0 - tl) / 64:.0f} ms/expert; pf_decode {1e3 * (t1 - t0) / 64:.2f} ms/expert; "
              f"decode+mlp (4 rows) {1e3 * (t2 - t1) / 64:.2f} ms/expert; decode+dense bf16 {1e3 * (t3 - t2) / 64:.2f} ms/expert; "
              f"resident {(lay.nbytes() + lay.nbytes('gpu')) / 64 / 2**20:.1f} MiB/expert; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
              flush=True)
