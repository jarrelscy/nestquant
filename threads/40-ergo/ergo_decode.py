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


class Experts:
    """owner GPU of every (layer, expert) + per-(layer, GPU) providers."""

    def __init__(self, src, layers, devs, mode, hot, G=4, nq_root=NQ_ROOT, native_budget_gib=None, share=None):
        self.devs, self.G, self.mode = devs, G, mode
        self.prov = {}                                            # (L, gi) -> provider
        self.owner = {}
        self.exnorm = {}
        self.kind = {}
        ng = len(devs)
        stream = []
        native_used = [0] * ng
        for L in layers:
            if L == 0:
                continue
            nq_ok = mode == "nq" and os.path.exists(f"{nq_root}/layers/L{L}/manifest.json")
            if mode == "nq" and not nq_ok:
                log(f"L{L}: NQ layer not finalized -> native experts")
            self.kind[L] = "nq" if nq_ok else "native"
            own = np.zeros(256, np.int64)
            if nq_ok:                    # hot and cold experts each split by GPU share (free memory), largest deficit first
                hs = list(hot.get(L, []))
                w = np.asarray(share if share is not None else [1.0] * ng, np.float64); w = w / w.sum()
                for grp in (hs, [e for e in range(256) if e not in set(hs)]):
                    cnt_ = np.zeros(ng)
                    for i, e in enumerate(grp):
                        g_ = int(np.argmax(w * (i + 1) - cnt_))
                        own[e] = g_; cnt_[g_] += 1
            else:
                own[:] = np.arange(256) * ng // 256
            self.owner[L] = own
            parts = None
            if nq_ok:
                import ergo_nqdec as ND
                t0 = time.time()
                parts = ND.load_parts(nq_root, L)
                t1 = time.time()
            for gi, dev in enumerate(devs):
                ex = [e for e in range(256) if own[e] == gi]
                if not ex:
                    continue
                if nq_ok:
                    self.prov[(L, gi)] = NQLayerExperts(ND.NQLayer(nq_root, L, ex, hot=hot.get(L, []), dev=dev, parts=parts))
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
                nb = sum(self.prov[(L, gi)].nbytes() for gi in range(ng) if (L, gi) in self.prov)
                log(f"L{L}: NQ planes {nb / 2**30:.2f} GiB over {ng} GPU(s) (read {t1 - t0:.1f}s, repack {time.time() - t1:.1f}s)")
        self.pref = Prefetch(stream) if stream else None
        self.n_stream = len(stream)
        torch.cuda.empty_cache()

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
        for gi, dev in enumerate(self.devs):
            es = sorted((e for e in range(256) if cnt[e] and own[e] == gi), key=lambda e: -cnt[e])   # similar row counts per group
            prov = self.prov.get((L, gi))
            packed = None
            if prov is not None and not prov.resident:
                packed = self.pref.get(L, prov)                   # every streamed layer is consumed every step
            if not es:
                continue
            sel = np.concatenate([np.arange(start[e], start[e] + cnt[e]) for e in es])
            selt = torch.from_numpy(sel).to(home, non_blocking=True)
            tg = tok[selt].to(dev, non_blocking=True)
            pg = pw[selt].to(dev, non_blocking=True)
            xg = x.to(dev, non_blocking=True)
            acc = torch.zeros(R + 1, HID, dtype=f32, device=dev)
            xz = torch.cat([xg, torch.zeros(1, HID, dtype=bf16, device=dev)])
            en = self.exnorm[L][gi]
            o = 0
            for g0 in range(0, len(es), self.G):
                grp = es[g0:g0 + self.G]
                cs = [int(cnt[e]) for e in grp]
                rmax = max(cs)
                loc = np.full((len(grp), rmax), -1, np.int64)                    # index into this GPU's pair list
                for j, c in enumerate(cs):
                    loc[j, :c] = o + np.arange(c)
                    o += c
                loc = torch.from_numpy(loc).to(dev, non_blocking=True)
                ok = loc >= 0
                lc = loc.clamp(min=0)
                rows = torch.where(ok, tg[lc], torch.full_like(lc, R))                  # token row (R = dummy zero row)
                wts = torch.where(ok, pg[lc], torch.zeros_like(pg[lc]))
                xs = xz[rows]                                                             # [g, rmax, HID] bf16
                y = prov.mlp(grp, xs, packed if packed is not None else prov.packed)
                yn = (M.rms_norm(y) * en[torch.as_tensor(grp, device=dev)][:, None, :]).to(bf16)
                acc.index_add_(0, rows.flatten(), (yn.float() * wts[..., None]).view(-1, HID))
                del y, yn, xs
            parts.append(acc[:R].to(home, non_blocking=True))
        out = parts[0]
        for t in parts[1:]:
            out = out + t
        return out


# ----------------------------------------------------------------------------------------------- the model
class Model:
    def __init__(self, layers, devs, mode, B, maxctx, G=4, hot_H=58, native_budget_gib=None, nq_root=NQ_ROOT):
        self.src = S.Source()
        self.layers = layers
        self.devs = devs
        ng = len(devs)
        self.home = {L: devs[min(ng - 1, L * ng // 64)] for L in layers}
        t0 = time.time()
        self.H = {L: Home(self.src, L, self.home[L], 0, maxctx) for L in layers}
        log(f"non-expert weights for {len(layers)} layers ({time.time() - t0:.0f}s)")
        self.hot = hot_sets(hot_H) if mode == "nq" else {}
        self.emb = self.src.mmap("tok_embeddings.weight")
        last = self.home[layers[-1]]
        self.norm = self.src.get("norm.weight").to(last, f32)
        self.head = self.src.get("output.weight").to(last)
        self.last = last
        torch.cuda.empty_cache()
        free = np.asarray([torch.cuda.mem_get_info(d)[0] for d in devs], np.float64)
        # NQ planes ~4.3 GiB per layer (198 x 12.2 MiB at L2 + 58 x 33.7 MiB at L4): split them so every GPU keeps the
        # same free memory afterwards (= the KV budget), i.e. share_g = free_g - (sum(free) - planes) / n
        n_nq = sum(1 for L in layers if L and mode == "nq" and os.path.exists(f"{nq_root}/layers/L{L}/manifest.json"))
        rest = (free.sum() - 4.3 * 2**30 * n_nq) / len(devs)
        share = np.maximum(free - rest, 0.05 * free.max()) if n_nq else free
        log(f"free before experts {[round(float(f) / 2**30, 1) for f in free]} GiB -> expert shares {np.round(share / share.sum(), 3).tolist()}")
        self.E = Experts(self.src, layers, devs, mode, self.hot, G=G, nq_root=nq_root, native_budget_gib=native_budget_gib,
                         share=share)
        if B <= 0:                     # auto: largest batch whose KV fits next to the weights, -B = cap, keep headroom
            torch.cuda.empty_cache()
            cap = -B or 128
            per = {d: sum(h.slot_bytes() for h in self.H.values() if h.dev == d) for d in devs}
            fit = []
            for d in devs:
                free, _ = torch.cuda.mem_get_info(d)
                fit.append(int((free - self.headroom_gib * 2**30) // max(per[d], 1)))
            B = max(1, min(cap, min(fit)))
            log(f"auto batch {B} (fits per GPU {fit}, cap {cap}, headroom {self.headroom_gib} GiB, "
                f"KV/slot/GPU {[round(per[d] / 2**20) for d in devs]} MiB)")
        for h in self.H.values():
            h.alloc(B)
        log(f"KV {sum(h.slot_bytes() for h in self.H.values()) * B / 2**30:.1f} GiB (B {B}, maxctx {maxctx}); "
            f"GPU free {[round(torch.cuda.mem_get_info(d)[0] / 2**30, 1) for d in devs]} GiB")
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
            h = hm.attention(h, plan)
            lay = hm.lay
            x = M.rms_norm(h, lay.ffn_norm).to(bf16)
            if lay.dense:
                z = M.dense_mlp(lay, x)
            else:
                ids, p = M.route(lay, x)
                sh = torch.relu(x @ lay.sh_up).square() @ lay.sh_down
                sh = M.rms_norm(sh, lay.sh_norm).to(bf16)
                routed = self.E.forward(L, x, ids, p, hm.dev)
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
        lg = torch.mm(M.rms_norm(hl, self.norm).to(bf16), self.head.T, out_dtype=f32) if len(want_rows) else None
        ids_c = torch.stack([t.to(self.last) for t in ids_all], 1) if ids_all else None
        p_c = torch.stack([t.to(self.last) for t in p_all], 1) if p_all else None
        return lg, ids_c, p_c

    timing = False
    headroom_gib = 6.0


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
    return tok, lp.gather(1, tok[:, None])[:, 0]


# ----------------------------------------------------------------------------------------------- scheduler
class Slot:
    def __init__(self, qi, rec):
        self.qi, self.rec = qi, rec
        self.toks = list(rec["ids"])
        self.n_prompt = len(self.toks)
        self.cached = 0                     # tokens whose KV is cached
        self.ids, self.p, self.logp = [], [], []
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
             thresholds=dict(min_tps=a.preflight_min_tps, min_logp=a.preflight_min_logp, min_distinct4=a.preflight_min_d4))
    ok = (tps >= a.preflight_min_tps and r["mean_logp"] is not None and r["mean_logp"] >= a.preflight_min_logp
          and r["distinct4_mean"] >= a.preflight_min_d4)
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
    model = Model(layers, devs, a.mode, a.batch, a.maxctx, G=a.group, hot_H=a.hot, native_budget_gib=a.native_vram_gib)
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
    pre_done = not a.preflight_s
    while True:
        inflight = sum(len(x.toks) - x.n_prompt for x in slots if x is not None)
        for i in range(B):
            if slots[i] is None and todo and not (a.target_gen and gen_done + inflight >= a.target_gen):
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
        lg, ids, p = model.forward(toks, plan, want)
        tk, lp = sample(lg, gen, a.temp, a.top_p) if lg is not None else (None, None)
        ids = ids.cpu().numpy() if ids is not None else None
        p = p.cpu().numpy() if p is not None else None
        tk = tk.cpu().tolist() if tk is not None else []
        lp = lp.cpu().tolist() if lp is not None else []
        dt = time.time() - t0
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
            s.toks.append(int(tk[j])); s.logp.append(float(lp[j]))
            ngen = len(s.toks) - s.n_prompt
            fin = "eos" if tk[j] in EOS else ("max_new" if ngen >= a.max_new else ("ctx" if len(s.toks) >= a.maxctx else None))
            if fin:
                np.savez(f"{a.out}/seq/{s.qi}.npz", tokens=np.asarray(s.toks, np.int32), n_prompt=s.n_prompt,
                         ids=np.concatenate(s.ids) if s.ids else np.zeros((0,), np.uint8),
                         p=np.concatenate(s.p) if s.p else np.zeros((0,), np.float16), logp=np.asarray(s.logp, np.float32),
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
        if time.time() - t_rep > a.report_s or not any(slots):
            el = time.time() - t_start
            log(f"step {stats['steps']}: {len(dsl)} decode + {plan.R - len(dsl)} prefill rows, {dt:.2f}s; run total "
                f"{gen_done} decoded in finished seqs (target {a.target_gen}); this session {stats['dec_tok']} sampled ({stats['dec_tok'] / el:.2f} tok/s), {stats['pf_tok']} prefilled, {nseq} seqs done, "
                f"{len(todo)} queued; gpu mem {[round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in devs]} GiB")
            t_rep = time.time()
        if a.max_steps and stats["steps"] >= a.max_steps:
            break
    el = time.time() - t_start
    log(f"finished: {stats['steps']} steps, {stats['dec_tok']} sampled tokens in {el:.0f}s ({stats['dec_tok'] / el:.2f} tok/s)")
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
    model = Model(layers, [dev], a.mode, 2, 2048, G=a.group, hot_H=a.hot)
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
    model = Model(layers, [dev], a.mode, a.batch, a.maxctx, G=a.group, hot_H=a.hot, native_budget_gib=a.native_vram_gib)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "check", "bench"])
    ap.add_argument("--mode", choices=["nq", "native"], default="nq")
    ap.add_argument("--gpus", default="", help="comma list of logical GPU indices (CUDA_VISIBLE_DEVICES picks them)")
    ap.add_argument("--layers", default="0-63")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--maxctx", type=int, default=8192)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--min-gen", type=int, default=512, help="skip prompts longer than maxctx - min_gen")
    ap.add_argument("--chunk", type=int, default=512, help="prefill chunk per slot per step")
    ap.add_argument("--prefill-budget", type=int, default=2048, help="prefill tokens per step (all slots)")
    ap.add_argument("--group", type=int, default=4, help="experts materialised at once per GPU")
    ap.add_argument("--hot", type=int, default=58)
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
    ap.add_argument("--tok", default="/data/Jarrel/ergo-nq/tok")
    ap.add_argument("--report-s", type=float, default=60)
    ap.add_argument("--out", default="/data/Jarrel/ergo-nq/decode/runs/test")
    ap.add_argument("--check-decode", type=int, default=24)
    ap.add_argument("--bench-ctx", type=int, default=2048)
    ap.add_argument("--bench-iters", type=int, default=3)
    ap.add_argument("--bench-out", default="")
    a = ap.parse_args()
    {"run": run, "check": check, "bench": bench}[a.cmd](a)


if __name__ == "__main__":
    main()
