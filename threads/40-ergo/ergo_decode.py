"""T40 local batched decode for Ergo (decode traces for the hot-set predictor; nothing leaves the box).

    python ergo_decode.py run --mode nq|native --gpus 0,1,2,3 --batch 96 --maxctx 8192 --max-new 4096 --out RUN_DIR
    python ergo_decode.py check --layers 0-3 ...        # incremental decode == full teacher-forced forward
    python ergo_decode.py bench --mode nq --layers 1 ... # per-layer step timing

Layer-major decode over a batch of sequences (continuous batching: finished slots are refilled, prompts prefill in
chunks inside the same layer passes as the decode rows). Per step, per layer:
  attention on the layer's home GPU (KV cache resident; sliding layers keep a 512-position ring, global layers the
  whole context; rope / norms / gates exactly as ergo_model.attention_block, attention as grouped bmm + fp32 softmax);
  router + shared expert on the home GPU; routed experts expert-parallel over the GPUs (each GPU owns a fixed subset of
  every layer's experts): the owner gets the MoE input rows, materialises its experts' weights for this step and
  returns its fp32 partial routed sum (== ergo_model.moe up to fp32 summation order).
Expert weights per mode:
  nq      the NestQuant release (OUT/layers/L*/tp*.safetensors): resident as kernel planes, level 4 for the layer's hot
          set (static top-H by train routing share, H = 58) and level 2 for the rest; dense bf16 rebuilt per step
          (ergo_nqdec: csrc/ergo_pfdec.cu decode + nq_decode.dense_from_rotated math).  Layers not finalized yet
          fall back to native (logged).
  native  MXFP4 packed experts (dequant per expert per step, bit-exact); as many layers as fit stay in VRAM, the rest
          stream from /pool every step (prefetch thread).
Sampling: Ergo generation_config (temperature 1.0, top_p 0.99), stop at <eos> (1) / <ctrl100> (248), max-new or ctx.
Per finished sequence RUN/seq/{n}.npz: tokens (prompt + generated), n_prompt, ids [n_proc, 63, 8] u8 and p fp16 of the
decoding model's own routing for every processed token, logp of the sampled tokens; RUN/meta.jsonl one line each.
"""
import argparse, json, math, os, queue, sys, threading, time

import numpy as np
import torch
import torch.nn.functional as F

import ergo_src as S
import ergo_model as M

HID, NH, NKV, HD, WIN = M.HID, M.NH, M.NKV, M.HD, M.WINDOW
EOS = (1, 248)
NQ_ROOT = "/pool/jarrelscy/models/Ergo-NestQuant-1.5-4bit"
bf16, f32 = torch.bfloat16, torch.float32


class Prof:
    """CUDA-event interval profiler (bench only): add(cat, e0, e1) on the same stream; flush() sums elapsed ms."""

    def __init__(self):
        self.on, self.iv, self.ms = False, [], {}

    def ev(self, dev=None):
        if not self.on:
            return None
        e = torch.cuda.Event(enable_timing=True)
        e.record(torch.cuda.current_stream(dev))
        return e

    def add(self, cat, e0, e1):
        if self.on and e0 is not None:
            self.iv.append((cat, e0, e1))

    def flush(self):
        torch.cuda.synchronize()
        out = {}
        for cat, e0, e1 in self.iv:
            out[cat] = out.get(cat, 0.0) + e0.elapsed_time(e1)
        self.iv = []
        return out


PROF = Prof()


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def parse_layers(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


# ----------------------------------------------------------------------------------------------- attention + KV cache
class Home:
    """Non-expert weights of layer L + its KV cache, on the layer's home GPU."""

    def __init__(self, src, L, dev, B, maxctx):
        self.L, self.dev = L, dev
        self.lay = M.Layer(src, L, dev, experts=False)
        self.glob = M.is_global(L)
        self.n = maxctx if self.glob else WIN
        if B:
            self.alloc(B)

    def slot_bytes(self):
        return 2 * NKV * self.n * HD * 2

    def alloc(self, B):
        self.K = torch.zeros(B, NKV, self.n, HD, dtype=bf16, device=self.dev)
        self.V = torch.zeros(B, NKV, self.n, HD, dtype=bf16, device=self.dev)

    def kv_bytes(self):
        return 2 * self.K.numel() * 2

    @torch.no_grad()
    def attention(self, h, plan):
        """h [R, HID] fp32 -> fp32 after the attention residual gate.  plan: row layout of this step (Plan)."""
        lay = self.lay
        R = h.shape[0]
        a = M.rms_norm(h, lay.attn_norm).to(bf16)
        qkv = (a @ lay.wqkv.T).view(R, NH + 2 * NKV, HD)
        q, k, v = qkv.split((NH, NKV, NKV), dim=1)
        q = M.rms_norm(q, lay.q_norm).to(bf16)
        k = M.rms_norm(k, lay.k_norm).to(bf16)
        if not self.glob:
            cos, sin = plan.rope(self.dev)                                  # [R, HD]
            cos, sin = cos[:, None], sin[:, None]
            qf, kf = q.float(), k.float()
            q = (qf * cos + M.rotate_half(qf) * sin).to(bf16)
            k = (kf * cos + M.rotate_half(kf) * sin).to(bf16)
        o = torch.empty(R, NH * HD, dtype=bf16, device=self.dev)
        sc = HD ** -0.5
        nd = plan.nd
        if nd:                                                              # decode rows 0..nd-1, one per slot
            sd, pd = plan.dslot(self.dev), plan.dpos(self.dev)
            ci = pd if self.glob else pd % WIN
            self.K[sd, :, ci] = k[:nd]
            self.V[sd, :, ci] = v[:nd]
            B = self.K.shape[0]
            Lm = min(plan.dlen_max if self.glob else min(plan.dlen_max, WIN), self.K.shape[2])
            qa = torch.zeros(B, NH, HD, dtype=bf16, device=self.dev)
            qa[sd] = q[:nd]
            Kv = self.K[:, :, :Lm].reshape(B * NKV, Lm, HD)
            Vv = self.V[:, :, :Lm].reshape(B * NKV, Lm, HD)
            s = torch.bmm(qa.view(B * NKV, NH // NKV, HD), Kv.transpose(1, 2), out_dtype=f32) * sc   # [B*8, 8, Lm]
            ln = plan.slot_len_after(self.dev)                              # [B] cached length incl. this token (0 = idle)
            if not self.glob:
                ln = ln.clamp(max=WIN)
            valid = torch.arange(Lm, device=self.dev)[None, :] < ln[:, None]   # [B, Lm]
            valid[:, 0] |= ln == 0                                          # idle slots: keep softmax finite
            s = s.view(B, NKV, NH // NKV, Lm).masked_fill_(~valid[:, None, None, :], float("-inf"))
            pr = torch.softmax(s, -1).to(bf16).view(B * NKV, NH // NKV, Lm)
            oa = torch.bmm(pr, Vv, out_dtype=f32).to(bf16).view(B, NH * HD)
            o[:nd] = oa[sd]
        for (s_, r0, c, p0) in plan.chunks:                                 # prefill chunks: rows r0..r0+c-1, pos p0..
            qs, ks, vs = q[r0:r0 + c], k[r0:r0 + c], v[r0:r0 + c]
            t = torch.arange(c, device=self.dev)
            if self.glob:
                self.K[s_, :, p0:p0 + c] = ks.transpose(0, 1)
                self.V[s_, :, p0:p0 + c] = vs.transpose(0, 1)
                Kk, Vk = self.K[s_, :, :p0 + c], self.V[s_, :, :p0 + c]       # [8, n, 128]
                kpos = torch.arange(p0 + c, device=self.dev)
                valid = kpos[None, :] <= (p0 + t)[:, None]                  # [c, n]
            else:
                no = min(p0, WIN)                                           # old ring entries (positions p0-no .. p0-1)
                jr = torch.arange(WIN, device=self.dev)
                ring_pos = p0 - 1 - ((p0 - 1 - jr) % WIN)                   # position held by ring slot j
                Kk = torch.cat([self.K[s_], ks.transpose(0, 1)], 1)         # [8, WIN + c, 128]
                Vk = torch.cat([self.V[s_], vs.transpose(0, 1)], 1)
                kpos = torch.cat([ring_pos, p0 + t])
                okk = torch.cat([(jr < no) & (ring_pos >= 0), torch.ones(c, dtype=torch.bool, device=self.dev)])
                qp = (p0 + t)[:, None]
                valid = okk[None, :] & (kpos[None, :] <= qp) & (qp - kpos[None, :] < WIN)
                w0 = max(0, c - WIN)                                        # write the chunk's last <= WIN keys
                ci = (p0 + torch.arange(w0, c, device=self.dev)) % WIN
                self.K[s_, :, ci] = ks[w0:].transpose(0, 1)
                self.V[s_, :, ci] = vs[w0:].transpose(0, 1)
            n = Kk.shape[1]
            qg = qs.view(c, NKV, NH // NKV, HD).permute(1, 0, 2, 3).reshape(NKV, c * (NH // NKV), HD)
            s = torch.bmm(qg, Kk.transpose(1, 2), out_dtype=f32) * sc        # [8, c*8, n]
            s = s.view(NKV, c, NH // NKV, n).masked_fill_(~valid[None, :, None, :], float("-inf"))
            pr = torch.softmax(s, -1).to(bf16).view(NKV, c * (NH // NKV), n)
            og = torch.bmm(pr, Vk, out_dtype=f32).to(bf16)                   # [8, c*8, 128]
            o[r0:r0 + c] = og.view(NKV, c, NH // NKV, HD).permute(1, 0, 2, 3).reshape(c, NH * HD)
        o = o @ lay.wo.T
        o = M.rms_norm(o, lay.post_attn_norm)
        return M.residual_gate(o, h, lay.attn_gate)


class Plan:
    """Row layout of one step: decode rows first (slot order), then prefill chunks (contiguous rows per slot)."""

    def __init__(self, dslots, dpos, chunks, slot_len_after, B):
        self.nd = len(dslots)
        self._ds, self._dp = dslots, dpos
        self.chunks = chunks                                    # [(slot, row0, n, pos0)]
        self._la = slot_len_after                               # np [B]: cached length after this step for decode slots
        self.dlen_max = int(max(self._la)) if self.nd else 0
        pos = list(dpos)
        for (_, _, c, p0) in chunks:
            pos += range(p0, p0 + c)
        self.pos = np.asarray(pos, np.int64)
        self.R = len(self.pos)
        self._c = {}

    def _get(self, key, dev, mk):
        k = (key, str(dev))
        if k not in self._c:
            self._c[k] = mk()
        return self._c[k]

    def dslot(self, dev):
        return self._get("ds", dev, lambda: torch.as_tensor(self._ds, dtype=torch.long).to(dev))

    def dpos(self, dev):
        return self._get("dp", dev, lambda: torch.as_tensor(self._dp, dtype=torch.long).to(dev))

    def slot_len_after(self, dev):
        return self._get("la", dev, lambda: torch.as_tensor(self._la, dtype=torch.long).to(dev))

    def rope(self, dev):
        return self._get("rope", dev, lambda: M.rope_cos_sin(torch.as_tensor(self.pos).to(dev), dev))


# ----------------------------------------------------------------------------------------------- routed experts (EP)
def hot_sets(H, blk="/data/Jarrel/ergo-nq/pred/blk", cap="/pool/jarrelscy/ergo-nq-cap"):
    """static top-H per layer by routing share (train split of the predictor blocks; capture load as fallback)."""
    f = f"/data/Jarrel/ergo-nq/decode/hot{H}.json"
    if os.path.exists(f):
        return {int(k): v for k, v in json.load(open(f)).items()}
    out = {}
    for L in range(1, 64):
        if os.path.exists(f"{blk}/L{L}.npz"):
            d = np.load(f"{blk}/L{L}.npz")
            sh = d["cnt"][d["split"] == 0].astype(np.int64).sum(0)
        else:
            sh = sum(np.asarray(json.load(open(f"{cap}/L{L}/r{r}.done.json"))["load"]) for r in range(2))
        out[L] = sorted(int(e) for e in np.argsort(-sh, kind="stable")[:H])
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(out, open(f, "w"))
    return out


class NativeLayerExperts:
    """MXFP4 experts of layer L owned by one GPU: resident (VRAM) or streamed per step."""

    def __init__(self, src, L, experts, dev, resident):
        self.src, self.L, self.dev, self.ex = src, L, dev, sorted(experts)
        assert self.ex == list(range(self.ex[0], self.ex[-1] + 1)), "native mode: contiguous expert ranges"
        self.e0, self.e1 = self.ex[0], self.ex[-1] + 1
        self.packed = self.read(dev) if resident else None
        self.resident = resident

    def read(self, dev):
        p = f"layers.{self.L}.feed_forward."
        out = {}
        for n in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
            sl = self.src.slice(p + n)
            t = torch.empty((self.e1 - self.e0,) + tuple(sl.get_shape()[1:]), dtype=torch.uint8, device=dev)
            for a in range(self.e0, self.e1, 16):
                b = min(self.e1, a + 16)
                t[a - self.e0:b - self.e0] = sl[a:b].to(dev, non_blocking=False)
            out[n] = t
        return out

    def nbytes(self):
        return (self.e1 - self.e0) * 256 * 4096 * (4096 + 256 + 2048 + 128) // 256

    def mlp(self, group, xs, packed):
        Wu, Wd = self.weights(group, packed)
        return torch.bmm(torch.relu(torch.bmm(xs, Wu.transpose(1, 2))).square(), Wd.transpose(1, 2))

    def weights(self, group, packed):
        Wu = torch.stack([S.dequant_fast(packed["up_proj"][e - self.e0], packed["up_proj_scale"][e - self.e0]) for e in group])
        Wd = torch.stack([S.dequant_fast(packed["down_proj"][e - self.e0], packed["down_proj_scale"][e - self.e0]) for e in group])
        return Wu, Wd


class NQLayerExperts:
    dense = False                                    # True: rebuild dense bf16 W per step (reference path, slow)

    def __init__(self, nql):
        self.nql, self.ex, self.dev = nql, sorted(nql.ex), nql.dev
        self.resident = True
        self.packed = None

    def mlp(self, group, xs, packed=None):
        if not self.dense:
            return self.nql.mlp(group, xs)
        Wu, Wd = self.weights(group)
        return torch.bmm(torch.relu(torch.bmm(xs, Wu.transpose(1, 2))).square(), Wd.transpose(1, 2))

    def nbytes(self):
        return self.nql.nbytes()

    def weights(self, group, packed=None):
        Qa, Qd = self.nql.rotated(group)
        Wu = torch.stack([self.nql.dense_from_q(E, Qa[j], "up") for j, E in enumerate(group)])
        Wd = torch.stack([self.nql.dense_from_q(E, Qd[j], "down") for j, E in enumerate(group)])
        return Wu, Wd


class Prefetch:
    """Streams non-resident native layers (host read in a thread, depth 1 layer ahead per owner GPU)."""

    def __init__(self, order):
        self.order = order                                       # [(L, provider)] in step order
        self.q = queue.Queue(maxsize=2)
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while True:
            for L, prov in self.order:
                self.q.put((L, prov, prov.read("cpu")))

    def get(self, L, prov):
        L2, p2, data = self.q.get()
        assert L2 == L and p2 is prov, (L2, L)
        return {k: v.to(prov.dev, non_blocking=False) for k, v in data.items()}


BASE_MIB, RES_MIB = 12.41, 21.56          # measured per expert (arena, 2026-12-04): resident base incl. stacked scales /
                                          # low-rank, L4 residual blob
LAYER_FIXED_MIB = 10.0                    # per layer per GPU outside the arena: expert_output_norm (8 MiB) + table / misc


def expert_freq(blk="/data/Jarrel/ergo-nq/pred/blk", cap="/pool/jarrelscy/ergo-nq-cap"):
    """per MoE layer: routed-slot share of each expert on the predictor train split (ranking) and on the corpus val
    windows (split 2: expected-coverage estimate). Native capture routing."""
    f = "/data/Jarrel/ergo-nq/decode/expert_freq.json"
    if os.path.exists(f):
        d = json.load(open(f))
        return {int(L): (np.asarray(v[0]), np.asarray(v[1])) for L, v in d.items()}
    out = {}
    for L in range(1, 64):
        z = np.load(f"{blk}/L{L}.npz")
        cnt, sp = z["cnt"], z["split"]
        tr = cnt[sp == 0].astype(np.int64).sum(0); va = cnt[sp == 2].astype(np.int64).sum(0)
        out[L] = (tr / tr.sum(), va / va.sum())
    json.dump({L: [v[0].tolist(), v[1].tolist()] for L, v in out.items()}, open(f, "w"))
    return out


def plan_tiers(layers_nq, free, headroom_gib, ram_bytes, freq, base_mib=BASE_MIB, res_mib=RES_MIB, stage_slots=32,
               gpu_tier_cap_gib=None, prefetch=False):
    """Ownership + residual tiers for router-exact L4.
    free[g]: GPU bytes free after non-expert weights, head and KV. Owners per layer: experts by train share, each GPU
    gets a share chosen so free memory after the base planes is equal on all GPUs. GPU tier: each GPU keeps the
    residuals of its own (layer, expert) pairs with the highest train share that fit after base planes, headroom and
    two staging buffers. RAM tier: the next pairs by share, globally, up to ram_bytes. Rest: L2 only."""
    ng = len(free)
    MB, RB = base_mib * 2**20, res_mib * 2**20
    free = np.asarray(free, np.float64)
    rest = (free.sum() - MB * 256 * len(layers_nq)) / ng
    share = np.maximum(free - rest, 0.05 * free.max()); w = share / share.sum()
    own = {}
    for L in layers_nq:
        o = np.zeros(256, np.int64); cnt = np.zeros(ng)
        for i, e in enumerate(np.argsort(-freq[L][0], kind="stable")):
            g = int(np.argmax(w * (i + 1) - cnt)); o[e] = g; cnt[g] += 1
        own[L] = o
    tiers = {L: {} for L in layers_nq}
    used = np.zeros(ng)
    for g in range(ng):
        nbase = sum(int((own[L] == g).sum()) for L in layers_nq)
        budget = (free[g] - nbase * MB - len(layers_nq) * LAYER_FIXED_MIB * 2**20 - headroom_gib * 2**30
                  - 2 * stage_slots * RB - 0.5 * 2**30)          # 0.5 GiB: one-off staging / cuBLAS / Hadamard buffers
        if gpu_tier_cap_gib is not None:                          # tests: force a small GPU tier
            budget = min(budget, gpu_tier_cap_gib * 2**30)
        n = max(0, int(budget // RB))
        cand = sorted(((freq[L][0][e], L, int(e)) for L in layers_nq for e in np.nonzero(own[L] == g)[0]), reverse=True)
        for _, L, e in cand[:n]:
            tiers[L][e] = "gpu"
        used[g] = nbase * MB + min(n, len(cand)) * RB
    nram = int(ram_bytes // ((RB + 255) // 256 * 256))
    cand = sorted(((freq[L][0][e], L, e) for L in layers_nq for e in range(256) if e not in tiers[L]), reverse=True)
    for _, L, e in cand[:nram]:
        tiers[L][e] = "ram"
    slots = [max([sum(1 for e, t in tiers[L].items() if t == "ram" and own[L][e] == g) for L in layers_nq] + [0])
             for g in range(ng)]
    if not prefetch:
        slots = [min(stage_slots, x) for x in slots]
    cov = {L: float(sum(freq[L][1][e] for e in tiers[L])) for L in layers_nq}
    cov_gpu = {L: float(sum(freq[L][1][e] for e, t in tiers[L].items() if t == "gpu")) for L in layers_nq}
    summ = dict(n_gpu=sum(1 for L in layers_nq for t in tiers[L].values() if t == "gpu"),
                n_ram=sum(1 for L in layers_nq for t in tiers[L].values() if t == "ram"),
                per_layer_resident_mean=float(np.mean([len(tiers[L]) for L in layers_nq])) if layers_nq else 0,
                per_layer_resident_min=min([len(tiers[L]) for L in layers_nq] or [0]),
                exp_l4_share_val=float(np.mean(list(cov.values()))) if cov else 0,
                exp_l4_share_val_gpu_only=float(np.mean(list(cov_gpu.values()))) if cov else 0,
                exp_l4_share_min_layer=min(cov.values()) if cov else 0,
                gpu_tier_gib=[round(float(u) / 2**30, 1) for u in used], stage_slots=slots,
                ram_tier_gib=round(nram * RB / 2**30, 1))
    return own, tiers, slots, summ


class Experts:
    """owner GPU of every (layer, expert) + per-(layer, GPU) providers. NQ layers: router-exact level 4 from the
    GPU / pinned-RAM residual tiers (plan_tiers); layers without a finalized NQ artifact fall back to native MXFP4."""

    def __init__(self, src, layers, devs, mode, G=8, nq_root=NQ_ROOT, plan=None, pool=None, native_budget_gib=None):
        self.devs, self.G, self.mode = devs, G, mode
        self.prov, self.owner, self.exnorm, self.kind = {}, {}, {}, {}
        self.l4 = {}                                              # L -> (routes at L4, routes) of the last step
        ng = len(devs)
        stream = []
        own_p, tiers_p, slots = plan if plan is not None else ({}, {}, [0] * ng)
        self.stage = {}
        if mode == "nq":
            import ergo_nqdec as ND
            self.stage = {gi: ND.Stage(dev, int((RES_MIB * 2**20 + 255) // 256 * 256) + 2**16, max(1, slots[gi]))
                          for gi, dev in enumerate(devs)}
        native_used = [0] * ng
        for L in layers:
            if L == 0:
                continue
            nq_ok = mode == "nq" and L in own_p
            if mode == "nq" and not nq_ok:
                log(f"L{L}: NQ layer not finalized -> native experts")
            self.kind[L] = "nq" if nq_ok else "native"
            own = own_p[L] if nq_ok else (np.arange(256) * ng // 256)
            self.owner[L] = own
            if nq_ok:
                t0 = time.time()
                parts = ND.load_parts(nq_root, L)
                t1 = time.time()
            for gi, dev in enumerate(devs):
                ex = [e for e in range(256) if own[e] == gi]
                if not ex:
                    continue
                if nq_ok:
                    nql = ND.NQLayer(nq_root, L, ex, dev=dev, parts=parts, tiers={e: t for e, t in tiers_p[L].items() if own[e] == gi},
                                     pool=pool, stage=self.stage[gi])
                    self.prov[(L, gi)] = NQLayerExperts(nql)
                else:
                    nb = len(ex) * 256 * 4096 * (4096 + 256 + 2048 + 128) // 256
                    res = native_budget_gib is None or native_used[gi] + nb <= native_budget_gib * 2**30
                    if res:
                        native_used[gi] += nb
                    p = NativeLayerExperts(src, L, ex, dev, res)
                    self.prov[(L, gi)] = p
                    if not res:
                        stream.append((L, p))
            self.exnorm[L] = {gi: src.get(f"layers.{L}.feed_forward.expert_output_norm.scale").to(dev, f32)
                              for gi, dev in enumerate(devs)}
            if nq_ok:
                del parts
                torch.cuda.empty_cache()
                _malloc_trim()
                nl = [self.prov[(L, gi)].nql for gi in range(ng) if (L, gi) in self.prov]
                log(f"L{L}: NQ base {sum(n.nbytes() for n in nl) / 2**30:.2f} GiB, residuals gpu "
                    f"{sum(1 for n in nl for x in n.ex.values() if x.tier == 'gpu')} ram "
                    f"{sum(1 for n in nl for x in n.ex.values() if x.tier == 'ram')} (read {t1 - t0:.1f}s, repack "
                    f"{time.time() - t1:.1f}s); host avail {host_avail_gb():.0f} GB; GPU free "
                    f"{[round(torch.cuda.mem_get_info(d)[0] / 2**30, 1) for d in devs]} GiB")
        self.pref = Prefetch(stream) if stream else None
        # layer-ahead prefetch of the WHOLE RAM tier (2026-12-04): with >= ~24 rows almost every RAM-tier expert is routed
        # every layer, so stage all of them one MoE layer early (double-buffered per GPU) and overlap the copy with the
        # previous layer's compute instead of copying after routing
        self.prefetch = False
        moe = [L for L in layers if L != 0]
        self.next_moe = {L: moe[(i + 1) % len(moe)] for i, L in enumerate(moe)}
        self.pf = {}                                              # (L, gi) -> (event, buffer id) of the staged layer
        self.n_stream = len(stream)
        torch.cuda.empty_cache()

    def _stage_all(self, L, gi):
        """reset layer L's table on GPU gi and stage ALL its RAM-tier residuals -> (copy event | None, buffer id | None)."""
        nql = self.prov[(L, gi)].nql
        if nql.pf_tables is not None:                             # one copy, precomputed tables
            return nql.prefetch_stage()
        ram = [e for e in nql.loc if nql.ex[e].tier == "ram"]
        nql.prepare([])
        if not ram:
            return (None, None)
        assert len(ram) <= nql.stage.slots, (L, gi, len(ram), nql.stage.slots)
        return nql.stage_round(ram)

    @torch.no_grad()
    def forward(self, L, x, ids, p, home):
        """x [R, HID] bf16 (home), ids [R, 8], p [R, 8] fp32 -> routed sum [R, HID] fp32 on home."""
        R = x.shape[0]
        flat = ids.flatten()
        order = torch.argsort(flat, stable=True)
        cnt = torch.bincount(flat, minlength=256).cpu().numpy()
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        tok = (order // M.TOPK)
        pw = p.flatten()[order]
        own = self.owner[L]
        parts = []
        n4 = 0
        for gi, dev in enumerate(self.devs):
            prov = self.prov.get((L, gi))
            packed = None
            if prov is not None and not prov.resident:
                packed = self.pref.get(L, prov)                   # every streamed layer is consumed every step
            act = [e for e in range(256) if cnt[e] and own[e] == gi]
            if not act:
                continue
            rounds = []
            nql = getattr(prov, "nql", None)
            pf = None
            if nql is not None and self.prefetch:
                pf = self.pf.pop((L, gi), None)
                if pf is None:
                    pf = self._stage_all(L, gi)
                rounds = [[e for e in act if nql.ex[e].tier == "ram"]] if pf[0] is not None else []
            elif nql is not None:
                rounds = nql.prepare(act)                         # RAM-tier routed experts, in staging rounds
            rs = set(e for r_ in rounds for e in r_)
            first = sorted((e for e in act if e not in rs), key=lambda e: -cnt[e])   # similar row counts per group
            phases = [(None, first)] + [(k, sorted(r_, key=lambda e: -cnt[e])) for k, r_ in enumerate(rounds)]
            es = [e for _, lst in phases for e in lst]
            sel = np.concatenate([np.arange(start[e], start[e] + cnt[e]) for e in es])
            selt = torch.from_numpy(sel).to(home, non_blocking=True)
            tg = tok[selt].to(dev, non_blocking=True)
            pg = pw[selt].to(dev, non_blocking=True)
            xg = x.to(dev, non_blocking=True)
            acc = torch.zeros(R + 1, HID, dtype=f32, device=dev)
            xz = torch.cat([xg, torch.zeros(1, HID, dtype=bf16, device=dev)])
            en = self.exnorm[L][gi]
            o = 0
            # all index data of this (layer, GPU) in one host->device copy: [global ids | local idx | L4 flag | pair locs]
            glist = [(k, lst[g0:g0 + self.G]) for k, lst in phases for g0 in range(0, len(lst), self.G)]
            ng_ = sum(len(g) for _, g in glist)
            eg = np.concatenate([np.asarray(g, np.int64) for _, g in glist]) if glist else np.zeros(0, np.int64)
            li = nql.li[eg] if nql is not None else np.zeros(ng_, np.int64)
            l4f = nql.tier4[eg].astype(np.int64) if nql is not None else np.zeros(ng_, np.int64)
            locs, shapes = [], []
            for _, grp in glist:
                cs = [int(cnt[e]) for e in grp]
                rmax = max(cs)
                lc_ = np.full((len(grp), rmax), -1, np.int64)
                for j, c in enumerate(cs):
                    lc_[j, :c] = o + np.arange(c)
                    o += c
                locs.append(lc_.reshape(-1)); shapes.append((len(grp), rmax))
            blob = torch.from_numpy(np.concatenate([eg, li, l4f] + locs)).to(dev, non_blocking=True)
            EG, LI, L4F = blob[:ng_], blob[ng_:2 * ng_], blob[2 * ng_:3 * ng_].float()
            E32 = EG.int()
            lpos = 3 * ng_
            gpos = 0
            staged = None
            if pf is not None:
                staged = pf if pf[0] is not None else None
                nx = self.next_moe[L]                              # start the next layer's copies now
                if self.kind.get(nx) == "nq" and (nx, gi) in self.prov and (nx, gi) not in self.pf:
                    self.pf[(nx, gi)] = self._stage_all(nx, gi)
            elif len(rounds) >= 1:
                staged = nql.stage_round(rounds[0])               # copies overlap with the non-RAM groups
            kprev = None
            for (k, grp), (gn, rmax) in zip(glist, shapes):
                if k is not None and k != kprev:
                    if k >= 1 and pf is None:
                        nql.stage.release(staged[1])
                        staged = nql.stage_round(rounds[k])
                    w0 = PROF.ev(dev)
                    torch.cuda.current_stream(dev).wait_event(staged[0])
                    PROF.add("ram_copy_wait", w0, PROF.ev(dev))
                kprev = k
                loc = blob[lpos:lpos + gn * rmax].view(gn, rmax); lpos += gn * rmax
                ok = loc >= 0
                lc = loc.clamp(min=0)
                rows = torch.where(ok, tg[lc], torch.full_like(lc, R))                  # token row (R = dummy zero row)
                wts = torch.where(ok, pg[lc], torch.zeros_like(pg[lc]))
                xs = xz[rows]                                                             # [g, rmax, HID] bf16
                if nql is not None:
                    y = nql.mlp_fast(E32[gpos:gpos + gn], LI[gpos:gpos + gn], L4F[gpos:gpos + gn], xs)
                else:
                    y = prov.mlp(grp, xs, packed if packed is not None else prov.packed)
                yn = (M.rms_norm(y) * en[EG[gpos:gpos + gn]][:, None, :]).to(bf16)
                acc.index_add_(0, rows.flatten(), (yn.float() * wts[..., None]).view(-1, HID))
                gpos += gn
                del y, yn, xs
            if staged is not None:
                nql.stage.release(staged[1])
            if nql is not None:
                n4 += int(sum(cnt[e] for e in act if nql.lv[e] == 4))
            parts.append(acc[:R].to(home, non_blocking=True))
        self.l4[L] = (n4, int(cnt.sum()))
        out = parts[0]
        for t in parts[1:]:
            out = out + t
        return out


def _malloc_trim():
    """hand freed heap (shard bytes, repack host temporaries) back to the OS after each layer."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def host_avail_gb():
    return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) * 1024 / 1e9


# ----------------------------------------------------------------------------------------------- the model
class Model:
    def __init__(self, layers, devs, mode, B, maxctx, G=8, native_budget_gib=None, nq_root=NQ_ROOT, ram_tier_gb=0.0,
                 headroom_gib=6.0, plan_out=None, gpu_tier_cap_gib=None, tiers_file=None, no_head=False, stage_slots=32,
                 ram_reserve_gb=112.0, prefetch=False, ram_cap_gb=130.0):
        """ram_tier_gb < 0: auto = MemAvailable now - ram_reserve_gb (keeps >= ~85 GB available after the load, >= ~75 GB
        during it: process heap + shard-read transients measured ~15-25 GB), capped at 130 GB."""
        self.src = S.Source()
        self.layers = layers
        self.devs = devs
        ng = len(devs)
        self.home = {L: devs[min(ng - 1, L * ng // 64)] for L in layers}
        t0 = time.time()
        self.H = {L: Home(self.src, L, self.home[L], 0, maxctx) for L in layers}
        log(f"non-expert weights for {len(layers)} layers ({time.time() - t0:.0f}s)")
        self.emb = self.src.mmap("tok_embeddings.weight")
        last = self.home[layers[-1]]
        self.norm = self.src.get("norm.weight").to(last, f32)
        self.head = None if no_head else self.src.get("output.weight").to(last)
        self.last = last
        assert B > 0
        for h in self.H.values():
            h.alloc(B)
        torch.cuda.empty_cache()
        free = [torch.cuda.mem_get_info(d)[0] for d in devs]
        log(f"KV {sum(h.slot_bytes() for h in self.H.values()) * B / 2**30:.1f} GiB (B {B}, maxctx {maxctx}); "
            f"GPU free {[round(f / 2**30, 1) for f in free]} GiB; host avail {host_avail_gb():.0f} GB")
        plan, pool = None, None
        self.plan_summary = None
        if mode == "nq":
            import ergo_nqdec as ND
            nq_layers = [L for L in layers if L and os.path.exists(f"{nq_root}/layers/L{L}/manifest.json")]
            if ram_tier_gb < 0:
                ram_tier_gb = max(0.0, min(ram_cap_gb, host_avail_gb() - ram_reserve_gb))
            freq = expert_freq()
            if tiers_file:                         # bench: a given (multi-GPU) plan's tiers, all experts on these GPUs
                tp = json.load(open(tiers_file))
                tiers = {L: {int(e): t for e, t in tp["tiers"][str(L)].items()} for L in nq_layers}
                own = {L: np.zeros(256, np.int64) for L in nq_layers}
                slots = [max(sum(1 for t in tiers[L].values() if t == "ram") for L in nq_layers)] + [0] * (len(devs) - 1)
                if not prefetch:
                    slots = [min(stage_slots, x) for x in slots]
                nram = sum(1 for L in nq_layers for t in tiers[L].values() if t == "ram")
                ram_tier_gb = nram * (RES_MIB * 2**20 + 256) / 1e9 + 1
                summ = dict(from_plan=tiers_file, n_gpu=sum(1 for L in nq_layers for t in tiers[L].values() if t == "gpu"),
                            n_ram=nram, exp_l4_share_val={L: float(sum(freq[L][1][e] for e in tiers[L])) for L in nq_layers},
                            stage_slots=slots)
            else:
                own, tiers, slots, summ = plan_tiers(nq_layers, free, headroom_gib, ram_tier_gb * 1e9, freq,
                                                     gpu_tier_cap_gib=gpu_tier_cap_gib, stage_slots=stage_slots, prefetch=prefetch)
            self.plan_summary = dict(summ, ram_tier_gb_budget=round(ram_tier_gb, 1), batch=B, maxctx=maxctx,
                                     headroom_gib=headroom_gib, gpu_free_before_experts_gib=[round(f / 2**30, 1) for f in free])
            log(f"tier plan: {json.dumps(self.plan_summary)}")
            if plan_out:
                json.dump(dict(self.plan_summary, tiers={L: tiers[L] for L in nq_layers},
                               owner={L: own[L].tolist() for L in nq_layers}), open(plan_out, "w"))
            bb = int((RES_MIB * 2**20 + 255) // 256 * 256) + 2**16                     # = Stage row stride
            pool = ND.PinnedPool(summ["n_ram"] * bb + len(nq_layers) * len(devs) * 4096 + 2**26) if summ["n_ram"] else None
            plan = (own, tiers, slots)
        self.E = Experts(self.src, layers, devs, mode, G=G, nq_root=nq_root, plan=plan, pool=pool,
                         native_budget_gib=native_budget_gib)
        self.E.prefetch = prefetch
        if prefetch:
            nb = sum(1 for p_ in self.E.prov.values() if hasattr(p_, "nql") and p_.nql.build_prefetch())
            log(f"prefetch tables built for {nb} (layer, GPU) pairs")
        self.pool = pool
        log(f"loaded: GPU free {[round(torch.cuda.mem_get_info(d)[0] / 2**30, 1) for d in devs]} GiB; pinned "
            f"{(pool.nbytes() if pool else 0) / 1e9:.0f} GB; host avail {host_avail_gb():.0f} GB")
        self.B, self.maxctx = B, maxctx
        self.moe_layers = [L for L in layers if L != 0]

    def embed(self, toks):
        e = np.ascontiguousarray(self.emb[np.asarray(toks, np.int64)])
        t = torch.from_numpy(e)
        if t.dtype == torch.int16 or e.dtype == np.uint16:
            t = torch.from_numpy(e.view(np.int16)).view(bf16)
        return t.to(self.home[self.layers[0]], f32)

    @torch.no_grad()
    def forward(self, toks, plan, want_rows, route_log=True, tf_hidden=None):
        """toks [R] -> (logits fp32 [len(want_rows), V], ids u8 [R, nL, 8], p fp16 [R, nL, 8])."""
        h = self.embed(toks)
        ids_all, p_all = [], []
        tl = {}
        for L in self.layers:
            hm = self.H[L]
            t0 = time.time() if self.timing else 0
            h = h.to(hm.dev)
            e0 = PROF.ev(hm.dev)
            h = hm.attention(h, plan)
            PROF.add("attention", e0, PROF.ev(hm.dev))
            lay = hm.lay
            x = M.rms_norm(h, lay.ffn_norm).to(bf16)
            if lay.dense:
                z = M.dense_mlp(lay, x)
            else:
                ids, p = M.route(lay, x)
                sh = torch.relu(x @ lay.sh_up).square() @ lay.sh_down
                sh = M.rms_norm(sh, lay.sh_norm).to(bf16)
                e1 = PROF.ev(hm.dev); th = time.perf_counter()
                routed = self.E.forward(L, x, ids, p, hm.dev)
                PROF.add("experts_total", e1, PROF.ev(hm.dev))
                if PROF.on:
                    PROF.host = getattr(PROF, "host", 0.0) + (time.perf_counter() - th) * 1e3
                z = routed.to(bf16) + sh
                if route_log:
                    ids_all.append(ids.to(torch.uint8)); p_all.append(p.to(torch.float16))
            h = M.residual_gate(M.rms_norm(z.float(), lay.post_ffn_norm), h, lay.ffn_gate)
            if tf_hidden is not None:
                tf_hidden[L] = h.clone()
            if self.timing:
                torch.cuda.synchronize(hm.dev)
                tl[L] = time.time() - t0
        self.tl = tl
        hl = h.to(self.last)[torch.as_tensor(want_rows, dtype=torch.long, device=self.last)]
        lg = (torch.mm(M.rms_norm(hl, self.norm).to(bf16), self.head.T, out_dtype=f32)
              if len(want_rows) and self.head is not None else None)
        ids_c = torch.stack([t.to(self.last) for t in ids_all], 1) if ids_all else None
        p_c = torch.stack([t.to(self.last) for t in p_all], 1) if p_all else None
        return lg, ids_c, p_c

    timing = False


def sample(lg, gen, temp=1.0, top_p=0.99):
    """lg [n, V] fp32 -> (tokens [n] long, logp [n] of the sampled token under the untempered distribution)."""
    lp = torch.log_softmax(lg, -1)
    z = lg / temp if temp > 0 else lg
    if temp <= 0:
        tok = lg.argmax(-1)
    else:
        pr = torch.softmax(z, -1)
        ps, ix = pr.sort(-1, descending=True)
        cs = ps.cumsum(-1)
        ps = ps.masked_fill((cs - ps) > top_p, 0.0)
        j = torch.multinomial(ps, 1, generator=gen)[:, 0]
        tok = ix.gather(1, j[:, None])[:, 0]
    tv, ti = lp.topk(64, -1)
    return tok, lp.gather(1, tok[:, None])[:, 0], ti.int(), tv


# ----------------------------------------------------------------------------------------------- scheduler
class Slot:
    def __init__(self, qi, rec):
        self.qi, self.rec = qi, rec
        self.toks = list(rec["ids"])
        self.n_prompt = len(self.toks)
        self.cached = 0                     # tokens whose KV is cached
        self.ids, self.p, self.logp = [], [], []
        self.tix, self.tlp = [], []                # NQ top-64 (token ids, log-probs) of every sampling distribution
        self.t0 = time.time()


def preflight(a, model, slots, hist, devs, t_start):
    """Speed / memory / coherence gate on the first minutes of the real run (in process: no second 40-min load).
    Coherence: mean log-prob of the sampled tokens (garbage text from a broken model sits near -5) and the share of
    distinct 4-grams in each slot's generated tokens (loops collapse it); a text sample is written for a human."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{a.tok}/tokenizer.json")
    now = time.time()
    t1, n1 = hist[-1]
    old = [h for h in hist if h[0] <= t1 - 120] or hist[:1]
    t0, n0 = old[-1]
    tps = (n1 - n0) / max(t1 - t0, 1e-9)
    lps, d4s, samples = [], [], []
    for s_ in slots:
        if s_ is None or len(s_.logp) < 32:
            continue
        lps += s_.logp
        g = s_.toks[s_.n_prompt:]
        grams = [tuple(g[i:i + 4]) for i in range(len(g) - 3)]
        d4s.append(len(set(grams)) / max(len(grams), 1))
        if len(samples) < 4:
            samples.append(f"===== {s_.rec['id']} ({len(g)} generated, mean logp {np.mean(s_.logp):.3f})\n"
                           + tok.decode(g, skip_special_tokens=False)[-1500:])
    mem = [round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in devs]
    tot = [round(torch.cuda.get_device_properties(d).total_memory / 2**30, 1) for d in devs]
    host = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2**20
    r = dict(t=time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()), elapsed_s=round(now - t_start), tok_per_s_last2min=round(tps, 2),
             sampled=n1, n_slots_scored=len(d4s), mean_logp=float(np.mean(lps)) if lps else None,
             distinct4_mean=float(np.mean(d4s)) if d4s else None, gpu_peak_gib=mem, gpu_total_gib=tot,
             host_avail_gb=round(host * 1.073741824, 1), batch=model.B,
             l4_share_routed=float(model.l4_tot[0] / max(model.l4_tot[1], 1)), tier_plan=model.plan_summary,
             thresholds=dict(min_tps=a.preflight_min_tps, min_logp=a.preflight_min_logp, min_distinct4=a.preflight_min_d4,
                             min_l4_share=a.preflight_min_l4))
    ok = (tps >= a.preflight_min_tps and r["mean_logp"] is not None and r["mean_logp"] >= a.preflight_min_logp
          and r["distinct4_mean"] >= a.preflight_min_d4 and r["l4_share_routed"] >= a.preflight_min_l4)
    r["pass"] = bool(ok)
    json.dump(r, open(f"{a.out}/preflight.json", "w"), indent=1)
    open(f"{a.out}/preflight_samples.txt", "w").write("\n\n".join(samples))
    log(f"PREFLIGHT {'PASS' if ok else 'FAIL'}: {json.dumps(r)}")
    return ok


def run(a):
    NQLayerExperts.dense = a.nq_dense
    devs = [torch.device(f"cuda:{i}") for i in range(len(a.gpus.split(",")))] if a.gpus else [torch.device("cuda:0")]
    layers = parse_layers(a.layers)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(a.seed)
    os.makedirs(f"{a.out}/seq", exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/args.{int(time.time())}.json", "w"), indent=1)
    recs = [json.loads(l) for l in open(f"{a.prompts}/prompts.jsonl")]
    qorder = json.load(open(f"{a.prompts}/queue.json"))
    done = set()
    if os.path.exists(f"{a.out}/meta.jsonl"):
        done = {json.loads(l)["qi"] for l in open(f"{a.out}/meta.jsonl")}
    todo = [qi for qi in qorder if qi not in done and (a.split == "all" or recs[qi]["split"] == a.split)]
    if a.max_prompts:
        todo = todo[:a.max_prompts]
    maxp = a.maxctx - a.min_gen
    todo = [qi for qi in todo if recs[qi]["n_tok"] <= maxp]
    log(f"{len(todo)} prompts to decode ({len(done)} done before)")
    model = Model(layers, devs, a.mode, a.batch, a.maxctx, G=a.group, native_budget_gib=a.native_vram_gib,
                  ram_tier_gb=a.ram_tier_gb, headroom_gib=a.headroom, gpu_tier_cap_gib=a.gpu_tier_cap_gib, stage_slots=a.stage_slots, ram_reserve_gb=a.ram_reserve_gb, prefetch=a.prefetch, ram_cap_gb=a.ram_cap_gb, plan_out=f"{a.out}/tier_plan.json")
    B = model.B
    gen = torch.Generator(device=model.last); gen.manual_seed(a.seed + len(done))
    slots = [None] * B
    nseq = len(done)
    gen_done = 0
    if done:
        gen_done = sum(json.loads(l)["n_gen"] for l in open(f"{a.out}/meta.jsonl"))
    meta_f = open(f"{a.out}/meta.jsonl", "a")
    stats = dict(steps=0, dec_tok=0, pf_tok=0, t=0.0)
    t_start = time.time(); t_rep = t_start
    hist = []                                                   # (time, sampled tokens so far)
    l4_f = open(f"{a.out}/l4frac.f32", "ab")                    # per step: [n MoE layers] share of routes at L4
    l4_tot = np.zeros(2)
    model.l4_tot = l4_tot
    pre_done = not a.preflight_s
    prof_left = 0 if a.preflight_s else a.profile_steps
    prof_rec = []
    while True:
        inflight = sum(len(x.toks) - x.n_prompt for x in slots if x is not None)
        for i in range(B):
            if slots[i] is None and todo and not (a.target_gen and gen_done + inflight >= a.target_gen) \
                    and not (a.stop_at and time.time() > a.stop_at - 1800):
                qi = todo.pop(0)
                slots[i] = Slot(qi, recs[qi])
        act = [i for i in range(B) if slots[i] is not None]
        if not act:
            break
        dsl = [i for i in act if slots[i].cached >= slots[i].n_prompt]
        chunks, budget, row = [], a.prefill_budget, len(dsl)
        toks = [slots[i].toks[slots[i].cached] for i in dsl]
        want, want_slot = list(range(len(dsl))), list(dsl)
        for i in act:
            s = slots[i]
            if s.cached >= s.n_prompt or budget <= 0:
                continue
            c = min(a.chunk, budget, s.n_prompt - s.cached)
            chunks.append((i, row, c, s.cached))
            toks += s.toks[s.cached:s.cached + c]
            if s.cached + c == s.n_prompt:
                want.append(row + c - 1); want_slot.append(i)
            row += c; budget -= c
        la = np.zeros(B, np.int64)
        for i in dsl:
            la[i] = slots[i].cached + 1
        plan = Plan(dsl, [slots[i].cached for i in dsl], chunks, la, B)
        t0 = time.time()
        PROF.on = prof_left > 0
        lg, ids, p = model.forward(toks, plan, want)
        tk, lp, tix, tlp = sample(lg, gen, a.temp, a.top_p) if lg is not None else (None, None, None, None)
        tix = tix.cpu().numpy() if tix is not None else None
        tlp = tlp.cpu().numpy() if tlp is not None else None
        l4 = np.asarray([model.E.l4.get(L, (0, 0)) for L in model.moe_layers], np.float64)
        if len(l4):
            l4_f.write((l4[:, 0] / np.maximum(l4[:, 1], 1)).astype(np.float32).tobytes()); l4_f.flush()
            l4_tot += l4.sum(0)
        ids = ids.cpu().numpy() if ids is not None else None
        p = p.cpu().numpy() if p is not None else None
        tk = tk.cpu().tolist() if tk is not None else []
        lp = lp.cpu().tolist() if lp is not None else []
        dt = time.time() - t0
        if PROF.on:
            pr_ = PROF.flush(); prof_left -= 1
            kind = "decode-only" if plan.R == len(dsl) else "prefill-mixed"
            prof_rec.append(dict(kind=kind, rows=plan.R, dec=len(dsl), wall_ms=dt * 1e3, **pr_))
            log(f"PROFILE {kind} step: rows {plan.R} (decode {len(dsl)}), wall {dt * 1e3:.0f} ms; GPU-0 event sums ms: "
                + ", ".join(f"{k} {v:.0f}" for k, v in sorted(pr_.items())))
            if prof_left == 0:
                PROF.on = False
                json.dump(prof_rec, open(f"{a.out}/profile.json", "w"), indent=1)
        stats["steps"] += 1; stats["dec_tok"] += len(want); stats["pf_tok"] += plan.R - len(dsl); stats["t"] += dt
        # bookkeeping: routing of processed rows, cache advance, sampled tokens
        for j, i in enumerate(dsl):
            s = slots[i]
            if ids is not None:
                s.ids.append(ids[j:j + 1]); s.p.append(p[j:j + 1])
            s.cached += 1
        for (i, r0, c, p0) in chunks:
            s = slots[i]
            if ids is not None:
                s.ids.append(ids[r0:r0 + c]); s.p.append(p[r0:r0 + c])
            s.cached += c
        for j, i in enumerate(want_slot):
            s = slots[i]
            s.toks.append(int(tk[j])); s.logp.append(float(lp[j])); s.tix.append(tix[j]); s.tlp.append(tlp[j])
            ngen = len(s.toks) - s.n_prompt
            fin = "eos" if tk[j] in EOS else ("max_new" if ngen >= a.max_new else ("ctx" if len(s.toks) >= a.maxctx else None))
            if fin:
                np.savez(f"{a.out}/seq/{s.qi}.npz", tokens=np.asarray(s.toks, np.int32), n_prompt=s.n_prompt,
                         ids=np.concatenate(s.ids) if s.ids else np.zeros((0,), np.uint8),
                         p=np.concatenate(s.p) if s.p else np.zeros((0,), np.float16), logp=np.asarray(s.logp, np.float32),
                         top_idx=np.stack(s.tix).astype(np.int32), top_lp=np.stack(s.tlp).astype(np.float32),
                         layers=np.asarray(model.moe_layers, np.int16))
                r = s.rec
                meta_f.write(json.dumps(dict(qi=s.qi, id=r["id"], source=r["source"], category=r["category"], split=r["split"],
                                             n_prompt=s.n_prompt, n_gen=ngen, finish=fin, s=round(time.time() - s.t0, 1),
                                             mode=a.mode, mean_logp=float(np.mean(s.logp)))) + "\n")
                meta_f.flush()
                nseq += 1
                gen_done += ngen
                slots[i] = None
        hist.append((time.time(), stats["dec_tok"]))
        ready = (stats["dec_tok"] >= a.preflight_min_gen
                 and sum(1 for x in slots if x is not None and len(x.logp) >= 32) >= min(4, B))
        if not pre_done and time.time() - t_start > a.preflight_s and (ready or time.time() - t_start > 3 * a.preflight_s):
            pre_done = True
            if not preflight(a, model, slots, hist, devs, t_start):
                log("PREFLIGHT FAILED: stopping (in-flight sequences dropped, finished ones kept)")
                meta_f.close()
                sys.exit(3)
            prof_left = a.profile_steps
        if a.mem_trace:                                          # host-memory leak hunt: one line per step
            st_ = open("/proc/self/status").read()
            rss = int(st_.split("VmRSS:")[1].split()[0]) / 2**20
            try:
                hs = torch.cuda.host_memory_stats(); hp = hs.get("allocated_bytes.current", hs.get("reserved_bytes.current", 0)) / 2**30
            except Exception:
                hp = -1
            log(f"MEM step {stats['steps']} rows {plan.R} (dec {len(dsl)}): rss {rss:.2f} GiB, avail {host_avail_gb():.1f} GB, "
                f"torch host-alloc {hp:.2f} GiB, slots live {sum(1 for x in slots if x is not None)}, "
                f"held tokens {sum(len(x.ids) for x in slots if x is not None)}")
        if time.time() - t_rep > a.report_s or not any(slots):
            el = time.time() - t_start
            log(f"step {stats['steps']}: {len(dsl)} decode + {plan.R - len(dsl)} prefill rows, {dt:.2f}s; run total "
                f"{gen_done} decoded in finished seqs (target {a.target_gen}); this session {stats['dec_tok']} sampled ({stats['dec_tok'] / el:.2f} tok/s), {stats['pf_tok']} prefilled, {nseq} seqs done, "
                f"{len(todo)} queued; L4 share of routed (this session) {l4_tot[0] / max(l4_tot[1], 1):.4f}; gpu mem "
                f"{[round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in devs]} GiB; host avail {host_avail_gb():.0f} GB")
            t_rep = time.time()
        if a.max_steps and stats["steps"] >= a.max_steps:
            break
        if a.stop_at and time.time() > a.stop_at:
            log(f"deadline reached: stopping with {sum(1 for x in slots if x is not None)} sequences in flight (dropped)")
            break
    el = time.time() - t_start
    log(f"finished: {stats['steps']} steps, {stats['dec_tok']} sampled tokens in {el:.0f}s ({stats['dec_tok'] / el:.2f} tok/s); "
        f"L4 share of routed {l4_tot[0] / max(l4_tot[1], 1):.4f}")
    json.dump(dict(steps=stats["steps"], sampled=stats["dec_tok"], prefilled=stats["pf_tok"], seconds=round(el),
                   tok_per_s=stats["dec_tok"] / el, l4_share_routed=float(l4_tot[0] / max(l4_tot[1], 1)),
                   tier_plan=model.plan_summary), open(f"{a.out}/session.{int(t_start)}.json", "w"), indent=1)
    return stats


# ----------------------------------------------------------------------------------------------- check / bench
@torch.no_grad()
def check(a):
    NQLayerExperts.dense = a.nq_dense
    """Incremental decode (chunked prefill + teacher-forced decode steps, 2 slots) vs the full-sequence reference
    forward (ergo_model.attention_block / ffn_block with the same expert weights), hidden after every layer."""
    torch.backends.cuda.matmul.allow_tf32 = False
    layers = parse_layers(a.layers)
    dev = torch.device("cuda:0")
    recs = [json.loads(l) for l in open(f"{a.prompts}/prompts.jsonl")]
    long_ = [r for r in recs if 700 <= r["n_tok"] <= 1400][:2]
    seqs = [r["ids"] for r in long_]
    model = Model(layers, [dev], a.mode, 2, 2048, G=a.group, ram_tier_gb=a.ram_tier_gb, headroom_gib=a.headroom, gpu_tier_cap_gib=a.gpu_tier_cap_gib, stage_slots=a.stage_slots, ram_reserve_gb=a.ram_reserve_gb, prefetch=a.prefetch, ram_cap_gb=a.ram_cap_gb)
    ndec = a.check_decode
    # reference: whole sequences (prompt + the next ndec "decoded" tokens = taken from the other prompt as filler)
    full = [s + seqs[1 - i][:ndec] for i, s in enumerate(seqs)]
    ref = {}
    for b, sq in enumerate(full):
        T = len(sq)
        h = model.embed(sq).view(1, T, HID)
        pos = torch.arange(T, device=dev)[None]; seg = torch.zeros(1, T, dtype=torch.long, device=dev)
        for L in layers:
            lay = model.H[L].lay
            h = M.attention_block(lay, h, pos, seg)
            hf = h.view(-1, HID)
            x = M.rms_norm(hf, lay.ffn_norm).to(bf16)
            if lay.dense:
                z = M.dense_mlp(lay, x)
            else:
                ids, p = M.route(lay, x)
                sh = M.rms_norm(torch.relu(x @ lay.sh_up).square() @ lay.sh_down, lay.sh_norm).to(bf16)
                routed = model.E.forward(L, x, ids, p, dev)
                if b == 0:                                  # EP/padded-bmm path vs a plain per-expert loop (ergo_model.moe)
                    acc = torch.zeros_like(routed)
                    flat = ids.flatten(); pf = p.flatten()
                    for e in torch.unique(flat).tolist():
                        prov = model.E.prov[(L, int(model.E.owner[L][e]))]
                        Wu, Wd = prov.weights([e], prov.packed)
                        sel = torch.nonzero(flat == e)[:, 0]; t = sel // M.TOPK
                        y, _ = M.expert_fwd(Wu[0], Wd[0], x[t])
                        yn = (M.rms_norm(y) * model.E.exnorm[L][0][e]).to(bf16)
                        acc.index_add_(0, t, yn.float() * pf[sel, None])
                    log(f"L{L} routed sum EP vs per-expert loop: rel {float((routed - acc).norm() / acc.norm()):.2e}, "
                        f"bf16 equal {torch.equal(routed.to(bf16), acc.to(bf16))}")
                z = routed.to(bf16) + sh
            h = M.residual_gate(M.rms_norm(z.float(), lay.post_ffn_norm), hf, lay.ffn_gate).view(1, T, HID)
            ref[(b, L)] = h[0].clone()
    # incremental: prefill in chunks of a.chunk, then ndec single-token steps (both slots each step)
    inc = {(b, L): [] for b in range(2) for L in layers}
    cached = [0, 0]
    n_prompt = [len(s) for s in seqs]
    while cached[0] < n_prompt[0] or cached[1] < n_prompt[1]:
        chunks, toks, row = [], [], 0
        for b in range(2):
            if cached[b] < n_prompt[b]:
                c = min(a.chunk, n_prompt[b] - cached[b])
                chunks.append((b, row, c, cached[b])); toks += full[b][cached[b]:cached[b] + c]; row += c
        plan = Plan([], [], chunks, np.zeros(2, np.int64), 2)
        th = {}
        model.forward(toks, plan, [], route_log=False, tf_hidden=th)
        for (b, r0, c, p0) in chunks:
            for L in layers:
                inc[(b, L)].append(th[L][r0:r0 + c])
            cached[b] += c
    for t in range(ndec):
        plan = Plan([0, 1], [cached[0], cached[1]], [], np.asarray([cached[0] + 1, cached[1] + 1]), 2)
        th = {}
        model.forward([full[0][cached[0]], full[1][cached[1]]], plan, [], route_log=False, tf_hidden=th)
        for b in range(2):
            for L in layers:
                inc[(b, L)].append(th[L][b:b + 1])
            cached[b] += 1
    res = {}
    for L in layers:
        rr = []
        for b in range(2):
            hi = torch.cat(inc[(b, L)]); hr = ref[(b, L)]
            d = (hi - hr).norm(dim=-1) / hr.norm(dim=-1)
            npf = n_prompt[b]
            rr.append(dict(prefill_rel_mean=float(d[:npf].mean()), prefill_rel_max=float(d[:npf].max()),
                           decode_rel_mean=float(d[npf:].mean()), decode_rel_max=float(d[npf:].max())))
        res[L] = rr
        log(f"L{L}: " + " | ".join(f"seq{b} (T={len(full[b])}) prefill rel mean {r['prefill_rel_mean']:.2e} max "
                                    f"{r['prefill_rel_max']:.2e}; decode mean {r['decode_rel_mean']:.2e} max {r['decode_rel_max']:.2e}"
                                    for b, r in enumerate(rr)))
    return res


@torch.no_grad()
def bench(a):
    """Per-layer step time with synthetic decode rows (B slots at context ctx) on one GPU."""
    NQLayerExperts.dense = a.nq_dense
    torch.backends.cuda.matmul.allow_tf32 = False
    layers = parse_layers(a.layers)
    dev = torch.device("cuda:0")
    model = Model(layers, [dev], a.mode, a.batch, a.maxctx, G=a.group, native_budget_gib=a.native_vram_gib,
                  ram_tier_gb=a.ram_tier_gb, headroom_gib=a.headroom, gpu_tier_cap_gib=a.gpu_tier_cap_gib, stage_slots=a.stage_slots, ram_reserve_gb=a.ram_reserve_gb, prefetch=a.prefetch, ram_cap_gb=a.ram_cap_gb)
    model.timing = True
    for hm in model.H.values():                         # fill caches with random keys so attention cost is real
        hm.K.normal_(); hm.V.normal_()
    B = a.batch
    ctx = a.bench_ctx
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    out = []
    for it in range(a.bench_iters):
        pos = [ctx + it] * B
        plan = Plan(list(range(B)), pos, [], np.asarray([ctx + it + 1] * B), B)
        toks = list(np.random.RandomState(it).randint(1000, 200000, size=B))
        torch.cuda.synchronize(); t0 = time.time()
        lg, ids, p = model.forward(toks, plan, list(range(B)))
        sample(lg, gen)
        torch.cuda.synchronize(); dt = time.time() - t0
        out.append(dict(it=it, s=dt, per_layer={L: round(v, 4) for L, v in model.tl.items()}))
        log(f"iter {it}: {dt:.3f}s  per layer " + " ".join(f"L{L} {v * 1e3:.0f}ms" for L, v in model.tl.items()))
    log(f"peak GPU mem {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB")
    if a.bench_out:
        json.dump(dict(args=vars(a), iters=out, peak_gib=torch.cuda.max_memory_allocated(dev) / 2**30), open(a.bench_out, "w"), indent=1)
    return out


@torch.no_grad()
def tfbench(a):
    """Measured decode speed on a real layer slice: B real long prompts prefilled to (n - steps) tokens, then `steps`
    teacher-forced single-token decode steps (real routing), tiers from a multi-GPU plan file, CUDA-event split."""
    torch.backends.cuda.matmul.allow_tf32 = False
    layers = parse_layers(a.layers)
    dev = torch.device("cuda:0")
    B, nd, warm = a.batch, a.bench_iters, a.bench_warm
    recs = [json.loads(l) for l in open(f"{a.prompts}/prompts.jsonl")]
    cand = sorted((r for r in recs if r["n_tok"] >= a.bench_ctx + nd), key=lambda r: r["n_tok"])
    pick = [cand[int(i)] for i in np.linspace(0, len(cand) - 1, B)]
    seqs = [r["ids"] for r in pick]
    model = Model(layers, [dev], "nq", B, a.maxctx, G=a.group, tiers_file=a.tiers_file, no_head=True,
                  headroom_gib=a.headroom, stage_slots=a.stage_slots)
    for prov in model.E.prov.values():
        if hasattr(prov, "nql"):
            prov.nql.prof = PROF
    npf = [len(x) - nd for x in seqs]
    cached = [0] * B
    t0 = time.time()
    while any(cached[i] < npf[i] for i in range(B)):
        chunks, toks, row = [], [], 0
        for i in range(B):
            if cached[i] < npf[i] and row < 4096:
                c = min(512, npf[i] - cached[i], 4096 - row)
                chunks.append((i, row, c, cached[i])); toks += seqs[i][cached[i]:cached[i] + c]; row += c
        model.forward(toks, Plan([], [], chunks, np.zeros(B, np.int64), B), [], route_log=False)
        for (i, r0, c, p0) in chunks:
            cached[i] += c
    torch.cuda.synchronize()
    log(f"prefilled {sum(npf)} tokens of {B} prompts (ctx {min(npf)}..{max(npf)}) in {time.time() - t0:.0f}s")
    nmoe = sum(1 for L in layers if L)
    rec = []
    for t in range(nd):
        plan = Plan(list(range(B)), list(cached), [], np.asarray(cached) + 1, B)
        toks = [seqs[i][cached[i]] for i in range(B)]
        PROF.on = t >= warm; PROF.host = 0.0
        torch.cuda.synchronize(); w0 = time.time()
        if a.cprofile and t == nd - 1:
            import cProfile, pstats, io
            pf = cProfile.Profile(); pf.enable()
            model.forward(toks, plan, [], route_log=False)
            torch.cuda.synchronize(); pf.disable()
            sio = io.StringIO(); pstats.Stats(pf, stream=sio).sort_stats("tottime").print_stats(25); log(sio.getvalue())
        else:
            model.forward(toks, plan, [], route_log=False)
        torch.cuda.synchronize(); wall = (time.time() - w0) * 1e3
        pr = PROF.flush() if PROF.on else {}
        l4 = {L: model.E.l4[L] for L in layers if L}
        if t >= warm:
            rec.append(dict(wall=wall, host_experts=PROF.host, l4=l4, **pr))
        cached = [c + 1 for c in cached]
    PROF.on = False
    m = lambda k: float(np.mean([r.get(k, 0.0) for r in rec]))
    l4n = sum(r["l4"][L][0] for r in rec for L in r["l4"]); l4d = sum(r["l4"][L][1] for r in rec for L in r["l4"])
    perL = {L: sum(r["l4"][L][0] for r in rec) / max(1, sum(r["l4"][L][1] for r in rec)) for L in layers if L}
    ex, dec, cw = m("experts_total"), m("decode_kernel"), m("ram_copy_wait")
    res = dict(layers=layers, batch=B, ctx=[min(npf), max(npf)], steps=len(rec), warmup=warm, step_wall_ms=m("wall"),
               per_moe_layer_ms=dict(experts_total=ex / nmoe, decode_kernel=dec / nmoe, ram_copy_wait=cw / nmoe,
                                     expert_mlp_and_dispatch=(ex - dec - cw) / nmoe,
                                     host_issue_experts=m("host_experts") / nmoe),
               attention_ms_per_layer=m("attention") / len(layers),
               other_ms_step=m("wall") - ex - m("attention"),
               l4_share_routed=l4n / max(l4d, 1), l4_share_per_layer=perL, plan=model.plan_summary)
    log(json.dumps(res))
    if a.bench_out:
        json.dump(dict(res, steps_raw=rec), open(a.bench_out, "w"), indent=1, default=str)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "check", "bench", "tfbench"])
    ap.add_argument("--mode", choices=["nq", "native"], default="nq")
    ap.add_argument("--gpus", default="", help="comma list of logical GPU indices (CUDA_VISIBLE_DEVICES picks them)")
    ap.add_argument("--layers", default="0-63")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--maxctx", type=int, default=8192)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--min-gen", type=int, default=512, help="skip prompts longer than maxctx - min_gen")
    ap.add_argument("--chunk", type=int, default=512, help="prefill chunk per slot per step")
    ap.add_argument("--prefill-budget", type=int, default=2048, help="prefill tokens per step (all slots)")
    ap.add_argument("--group", type=int, default=8, help="experts materialised at once per GPU")
    ap.add_argument("--ram-tier-gb", type=float, default=0.0, help="pinned host RAM for L4 residuals; < 0 = auto")
    ap.add_argument("--headroom", type=float, default=6.0, help="GiB per GPU kept free for activations")
    ap.add_argument("--gpu-tier-cap-gib", type=float, default=None, help="tests: cap the GPU residual tier per GPU")
    ap.add_argument("--nq-dense", action="store_true", help="nq: dense bf16 W rebuild per step (reference, slow)")
    ap.add_argument("--native-vram-gib", type=float, default=None, help="native mode: VRAM budget for resident experts/GPU")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", default="/data/Jarrel/ergo-nq/decode/prompts")
    ap.add_argument("--split", default="all", choices=["all", "train", "holdout"])
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--target-gen", type=int, default=0, help="stop admitting prompts once decoded tokens reach this")
    ap.add_argument("--preflight-s", type=float, default=0, help="speed/memory/coherence gate after this many seconds")
    ap.add_argument("--preflight-min-gen", type=int, default=3000)
    ap.add_argument("--preflight-min-tps", type=float, default=15.0)
    ap.add_argument("--preflight-min-logp", type=float, default=-2.0)
    ap.add_argument("--preflight-min-d4", type=float, default=0.5)
    ap.add_argument("--preflight-min-l4", type=float, default=0.0, help="min share of routed experts served at L4")
    ap.add_argument("--tok", default="/data/Jarrel/ergo-nq/tok")
    ap.add_argument("--report-s", type=float, default=60)
    ap.add_argument("--out", default="/data/Jarrel/ergo-nq/decode/runs/test")
    ap.add_argument("--check-decode", type=int, default=24)
    ap.add_argument("--bench-ctx", type=int, default=2048)
    ap.add_argument("--bench-iters", type=int, default=3)
    ap.add_argument("--bench-out", default="")
    ap.add_argument("--bench-warm", type=int, default=10)
    ap.add_argument("--cprofile", action="store_true")
    ap.add_argument("--mem-trace", action="store_true")
    ap.add_argument("--prefetch", action="store_true", help="stage each layer's whole RAM tier one MoE layer ahead")
    ap.add_argument("--stop-at", type=float, default=0, help="unix time: no new prompts 30 min before, stop at it")
    ap.add_argument("--profile-steps", type=int, default=0, help="after the preflight: CUDA-event profile of N steps")
    ap.add_argument("--ram-cap-gb", type=float, default=130.0, help="max pinned RAM tier (auto mode)")
    ap.add_argument("--tiers-file", default="")
    ap.add_argument("--stage-slots", type=int, default=32, help="RAM-tier staging slots per buffer per GPU (rounds beyond)")
    ap.add_argument("--ram-reserve-gb", type=float, default=112.0, help="auto RAM tier = MemAvailable - this (cap 130 GB)")
    a = ap.parse_args()
    {"run": run, "check": check, "bench": bench, "tfbench": tfbench}[a.cmd](a)


if __name__ == "__main__":
    main()
