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


class NQExpert:
    """kernel planes of one expert (up, down) on `dev`, level 2 or 4; scales and lr in fp32 for the dense rebuild."""

    def __init__(self, art, level, dev):
        self.level = level
        self.p = {}
        for pn in nqe.PROJ:
            pr, _ = NLD.repack(art[pn], dev)
            for k in ("p4w", "bw"):
                if hasattr(pr, k):
                    delattr(pr, k)
            if level == 2:
                pr.p4 = pr.d4 = None                         # level 2: residual planes not resident
            P = art[pn]
            pl = D.SCALE_PLANE[level]
            pr.suh = P[pl]["suh"].to(dev)                  # dtype as stored (the reference multiplies in place)
            pr.svh = P[pl]["svh"].to(dev)
            lr = P["base"].get("lr")
            pr.lrV = pr.lrU2 = pr.lrU4 = None
            if lr is not None:
                pr.lrV, pr.lrU2 = lr["V"].to(dev, torch.float32), lr["U2"].to(dev, torch.float32)
                if level == 4:
                    pr.lrU4 = P["p4"]["lr"]["U4"].to(dev, torch.float32)
            self.p[pn] = pr

    def entry(self):
        e = torch.zeros(20, dtype=torch.int64)
        e[0] = self.level
        for off, pr in ((1, self.p["up"]), (5, self.p["down"])):
            e[off] = pr.base.data_ptr()
            e[off + 1] = 0 if pr.p4 is None else pr.p4.data_ptr()
            e[off + 2] = 0 if pr.d4 is None else pr.d4.data_ptr()
            e[off + 3] = 0
        e[10], e[11] = self.p["up"].rk, self.p["down"].rk
        e[12], e[13] = self.p["up"].var.data_ptr(), self.p["down"].var.data_ptr()
        e[19] = int(self.p["up"].bk) | int(self.p["down"].bk) << 8
        return e

    def nbytes(self):
        n = 0
        for pr in self.p.values():
            for t in (pr.base, pr.p4, pr.d4, pr.var, pr.suh, pr.svh, pr.lrV, pr.lrU2, pr.lrU4):
                if t is not None:
                    n += t.numel() * t.element_size()
        return n


class NQLayer:
    """The routed experts of layer L (a subset `experts`) resident on `dev` as kernel planes; hot experts at level 4."""

    def __init__(self, root, L, experts=range(256), hot=(), dev="cuda", parts=None):
        self.L, self.dev = L, torch.device(dev)
        man, parts = parts if parts is not None else load_parts(root, L)
        hot = set(int(e) for e in hot)
        self.ex = {}
        for E in experts:
            self.ex[int(E)] = NQExpert(expert_art(man, parts, int(E)), 4 if int(E) in hot else 2, self.dev)
        self.table = torch.zeros(256, 20, dtype=torch.int64)
        for E, x in self.ex.items():
            self.table[E] = x.entry()
        self.table = self.table.to(self.dev)
        self.Hm = _had(128, self.dev)

    def nbytes(self):
        return sum(x.nbytes() for x in self.ex.values())

    def rotated(self, experts, Wa=None, Wd=None):
        """-> Qup [G, I, H], Qdn [G, H, I] fp16 (rotated domain, bit-exact nqdec)."""
        G = len(experts)
        if Wa is None:
            Wa = torch.empty(G, I_, H_, dtype=torch.float16, device=self.dev)
            Wd = torch.empty(G, H_, I_, dtype=torch.float16, device=self.dev)
        idx = torch.tensor(list(experts), dtype=torch.int32).to(self.dev, non_blocking=True)
        ext().pf_decode(self.table, idx, Wa, Wd, H_, I_, 1)
        return Wa[:G], Wd[:G]

    def _stack(self, group, pn):
        """per-group fp32 scale vectors + rank-4-padded low-rank factors (zeros add nothing)."""
        prs = [self.ex[E].p[pn] for E in group]
        su = torch.stack([p.suh.float() for p in prs]); sv = torch.stack([p.svh.float() for p in prs])
        n, k = sv.shape[1], su.shape[1]
        V = torch.zeros(len(group), 4, k, device=self.dev); U = torch.zeros(len(group), 4, n, device=self.dev)
        for j, p in enumerate(prs):
            if p.lrV is not None:
                r = p.lrV.shape[0]
                V[j, :r] = p.lrV
                U[j, :r] = p.lrU2 if p.lrU4 is None else p.lrU2 + p.lrU4
        return su, sv, V, U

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

    def mlp(self, group, xs):
        """xs [g, r, H] bf16 (rows routed to group[j], zero-padded) -> y = down(relu(up x)^2) [g, r, H] bf16 (pre-norm)."""
        Qa, Qd = self.rotated(group)
        su, sv, V, U = self._stack(group, "up")
        u = self._proj(xs.float(), Qa, su, sv, V, U).to(torch.bfloat16)
        a = torch.relu(u).square()                                          # bf16, as ergo_model.expert_fwd
        su, sv, V, U = self._stack(group, "down")
        return self._proj(a.float(), Qd, su, sv, V, U).to(torch.bfloat16)

    def dense_from_q(self, E, Q, pn):
        """Q [out, in] fp16 (rotated) -> W [out, in] bf16; same ops/roundings as nq_decode.dense_from_rotated (on Q^T:
        fp32 Hadamard over in -> fp16, *= suh, fp32 Hadamard over out -> fp16, *= svh) + apply_ocol's U2^T V (+ U4^T V)."""
        pr = self.ex[E].p[pn]
        n, k = Q.shape
        w = (Q.float().view(n, k // 128, 128) @ self.Hm).view(n, k).half()
        w *= pr.suh.unsqueeze(0)
        w = (self.Hm @ w.float().view(n // 128, 128, k)).view(n, k).half()
        w *= pr.svh.unsqueeze(1)
        W = w.float()
        if pr.lrV is not None:
            W = W + pr.lrU2.T @ pr.lrV
            if pr.lrU4 is not None:
                W = W + pr.lrU4.T @ pr.lrV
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
    # speed: repack (load), pf_decode, activation-side mlp, dense rebuild; 64 experts, groups of 8
    for lv in (2, 4):
        torch.cuda.synchronize(); tl = time.time()
        lay = NQLayer(a.root, a.layer, range(64), hot=range(64) if lv == 4 else (), dev=dev, parts=(man, parts))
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
              f"resident {lay.nbytes() / 64 / 2**20:.1f} MiB/expert; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
              flush=True)
