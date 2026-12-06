"""T41 base2: downstream Fisher pass for the "fisher" encoder statistics (b2lib.make_fisher_stats).

For a subset of the capture's FIT windows (capture rank r, windows i % stride == offset), native model, capture
routing held fixed (so every route lines up with the capture rows the encoder reads):
  forward 0..63 (fp32), sample y_t ~ p_model(. | t) at every non-pad position, loss = sum_t -log p(y_t)
  reverse sweep 63..Lmin: per MoE layer L the gradient g_acc = d loss / d (routed sum of layer L), and per route (t, e)
      g_y = (u - yhat (yhat . u)) / rms(y),   u = s_e * p_te * g_acc[t]      (y = W_d relu(W_u x)^2, pre expert norm)
  i.e. the exact gradient of the sampled loss wrt the expert's pre-norm output, through layers L+1..63 and the head.
  E_y[g g^T] = Fisher of the output distribution pulled back to y (single sample per token: unbiased; cross-token
  terms vanish in expectation), so |g_y|^2 = first-order KL sensitivity of route (t, e) and E[g_y^2] per channel the
  output metric.  Written:
    OUT/L{L}/r{r}.fw.f32   [T_r, 8] |g_y|^2 per (row, route slot) (memmap; 0 = window not processed)
    OUT/L{L}/gdiag.r{r}.o{offset}.f64 [256, 8192] sum over processed routes of g_y^2 (merge: fisher_cap.py --merge)
    OUT/meta.json          processed windows per (rank, offset)
  Numerics: fp32 everywhere (the bf16 path has a ~2e-3 ulp noise floor that saturates early-layer gradients, see the
  2026-12-06 KL isolation notes); routed experts are a custom autograd Function (forward saves only x and p, the
  backward re-dequantises the expert and records g_y), so memory is O(tokens), not O(experts).
  Layer-major with segment checkpointing: windows in batches of --batch; the forward keeps h at every --seg-th layer;
  the reverse sweep recomputes one segment at a time.  Per batch every layer's weights are loaded 3x (fwd, recompute,
  bwd uses the recompute's copy) -> ~2.9x a capture forward + the backward.

    python fisher_cap.py --rank 0 --stride 4 --offset 0 --batch 16 --out /pool/jarrelscy/ergo-nq-base2/fisher --lmin 1
    python fisher_cap.py --merge --out ROOT
    python fisher_cap.py --selftest            # CPU: tiny random Ergo-shaped model, sweep vs plain autograd
    python fisher_cap.py --rank 0 ... --dry-run  # CPU: windows, files, memory/time estimate
"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T40 = os.path.join(os.path.dirname(HERE), "40-ergo")
if T40 not in sys.path:
    sys.path.insert(0, T40)
import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-12
SCALE = 8 ** 0.5
WINDOW = 512
THETA = 1e6
SEQ = 2048


# ------------------------------------------------------------------------------------------------ fp32 layer math
def f32(t):
    """fp32 (the real model); float64 stays float64 (CPU self-test runs the same code in double)."""
    return t if t.dtype == torch.float64 else t.float()


def rms_norm(x, w=None):
    return F.rms_norm(f32(x), (x.shape[-1],), w, EPS)


def residual_gate(x, res, w):
    b = torch.sigmoid(w)
    return b * x + torch.sqrt(1.0 + b) * torch.exp(-0.5 * F.softplus(w)) * res


def is_global(L):
    return (L + 1) % 4 == 0


def rotate_half(x):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


def attn_mask(seg, glob):
    S_ = seg.shape[1]
    i = torch.arange(S_, device=seg.device)
    m = (seg[:, :, None] == seg[:, None, :]) & (i[:, None] >= i[None, :])
    if not glob:
        m &= (i[:, None] - i[None, :]) < WINDOW
    m |= torch.eye(S_, dtype=torch.bool, device=seg.device)
    return m[:, None]


def attention(lay, h, pos, seg):
    """== ergo_model.attention_block in fp32, autograd-enabled.  h [B, S, H]."""
    B, S_, H = h.shape
    HD = lay.q_norm.shape[0]; NH = lay.wo.shape[1] // HD; NKV = (lay.wqkv.shape[0] // HD - NH) // 2
    a = rms_norm(h, lay.attn_norm)
    qkv = (a @ f32(lay.wqkv.T)).view(B, S_, NH + 2 * NKV, HD)
    q, k, v = qkv.split((NH, NKV, NKV), dim=2)
    q = rms_norm(q, lay.q_norm).transpose(1, 2)
    k = rms_norm(k, lay.k_norm).transpose(1, 2)
    v = v.transpose(1, 2)
    glob = is_global(lay.L)
    if not glob:
        inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32, device=h.device) / HD))
        fr = pos.double()[..., None] * inv.double()
        emb = torch.repeat_interleave(fr, 2, dim=-1)
        cos, sin = emb.cos().float()[:, None], emb.sin().float()[:, None]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
    rep = NH // NKV
    mask = attn_mask(seg, glob)
    if h.is_cuda:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            o = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                               attn_mask=mask, scale=HD ** -0.5)
    else:
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                           attn_mask=mask, scale=HD ** -0.5)
    o = o.transpose(1, 2).reshape(B, S_, NH * HD) @ f32(lay.wo.T)
    return residual_gate(rms_norm(o, lay.post_attn_norm), h, lay.attn_gate)


class Rec:
    """Per-layer recorder filled by RoutedExperts.backward: w [N, K] |g_y|^2, gdiag [E, H] sum g_y^2."""

    def __init__(self, N, K, E, H, dev):
        self.w = torch.zeros(N, K, dtype=torch.float32, device=dev)
        self.gdiag = torch.zeros(E, H, dtype=torch.float64, device=dev)


class RoutedExperts(torch.autograd.Function):
    """acc[t] = sum_k p[t,k] * s_e * y_te / rms(y_te),  y = W_d relu(W_u x_t)^2,  e = ids[t,k] (fixed).
    Forward saves x, p only; backward re-dequantises each expert (fp32), returns g_x, g_p and records g_y."""

    @staticmethod
    def forward(ctx, x, p, lay, ids, rec):
        N, H = x.shape
        K = ids.shape[1]
        acc = torch.zeros(N, H, dtype=x.dtype, device=x.device)
        flat = ids.flatten()
        order = torch.argsort(flat, stable=True)
        cnt = torch.bincount(flat, minlength=lay.ex_norm.shape[0]).tolist()
        pf = p.flatten()
        o = 0
        for e, c in enumerate(cnt):
            if c == 0:
                continue
            sel = order[o:o + c]; o += c
            t = sel // K
            Wu, Wd = lay.expert_w(e, x.dtype)
            y = torch.relu(x[t] @ Wu.T).square() @ Wd.T
            acc.index_add_(0, t, rms_norm(y) * lay.ex_norm[e] * pf[sel, None])
        ctx.save_for_backward(x, p)
        ctx.lay, ctx.ids, ctx.rec, ctx.order, ctx.cnt = lay, ids, rec, order, cnt
        return acc

    @staticmethod
    def backward(ctx, g_acc):
        x, p = ctx.saved_tensors
        lay, ids, rec, order, cnt = ctx.lay, ctx.ids, ctx.rec, ctx.order, ctx.cnt
        N, H = x.shape
        K = ids.shape[1]
        g_x = torch.zeros_like(x); g_p = torch.zeros_like(p)
        gpf = g_p.view(-1); pf = p.reshape(-1)
        o = 0
        for e, c in enumerate(cnt):
            if c == 0:
                continue
            sel = order[o:o + c]; o += c
            t = sel // K
            Wu, Wd = lay.expert_w(e, x.dtype)
            u = x[t] @ Wu.T
            r = torch.relu(u)
            a = r.square()
            y = a @ Wd.T
            rms = (y.square().mean(-1, keepdim=True) + EPS).sqrt()
            yn = y / rms * lay.ex_norm[e]
            ga = g_acc[t]
            gpf[sel] = (yn * ga).sum(-1)
            uu = lay.ex_norm[e] * ga * pf[sel, None]                         # d loss / d (y / rms(y))
            yh = y / rms
            g_y = (uu - yh * (yh * uu).mean(-1, keepdim=True)) / rms        # (I - y y^T / (H rms^2)) uu / rms
            if rec is not None:
                rec.w.view(-1)[sel] = g_y.square().sum(-1).to(rec.w.dtype)
                rec.gdiag[e] += g_y.double().square().sum(0)
            g_u = (g_y @ Wd) * 2.0 * r
            g_x.index_add_(0, t, g_u @ Wu)
        return g_x, g_p, None, None, None


def ffn(lay, h, ids, rec):
    """== ergo_model.ffn_block in fp32 with routing ids fixed (p recomputed from the router, differentiable)."""
    x = rms_norm(h, lay.ffn_norm)
    if lay.dense:
        z = torch.relu(x @ f32(lay.up.T)).square() @ f32(lay.down.T)
    else:
        sc = (x @ f32(lay.router)).sigmoid()
        w = sc.gather(1, ids)
        p = w / (w.sum(-1, keepdim=True) + 1e-20) * SCALE
        routed = RoutedExperts.apply(x, p, lay, ids, rec)
        sh = torch.relu(x @ f32(lay.sh_up)).square() @ f32(lay.sh_down)
        z = routed + rms_norm(sh, lay.sh_norm)
    return residual_gate(rms_norm(z, lay.post_ffn_norm), h, lay.ffn_gate)


def layer_fwd(lay, h, pos, seg, ids, rec=None):
    B, S_, H = h.shape
    hm = attention(lay, h, pos, seg)
    return ffn(lay, hm.reshape(-1, H), ids, rec).view(B, S_, H)


def sample_loss(hT, norm, head, seg, gen, chunk=512):
    """hT [B, S, H] -> sum over non-pad positions of -log p(y), y ~ p (seeded, chunk order); whole graph (self-test ref)."""
    B, S_, H = hT.shape
    hn = rms_norm(hT, norm).view(-1, H)
    ok = (seg.reshape(-1) >= 0)
    tot = hn.new_zeros(())
    for c in range(0, hn.shape[0], chunk):
        lp = torch.log_softmax(hn[c:c + chunk] @ f32(head).T, -1)
        with torch.no_grad():
            y = torch.multinomial(lp.exp(), 1, generator=gen).squeeze(1)
        tot = tot - (lp.gather(1, y[:, None]).squeeze(1) * ok[c:c + chunk]).sum()
    return tot


def sample_grad(hT, norm, head, seg, gen, chunk=512):
    """== d sample_loss / d hT with the same samples, one logits chunk alive at a time (vocab 262K: a whole-graph
    version would hold B*S*V fp32 logits)."""
    B, S_, H = hT.shape
    hf = hT.reshape(-1, H)
    ok = (seg.reshape(-1) >= 0)
    g = torch.zeros_like(hf)
    hd = f32(head)
    for c in range(0, hf.shape[0], chunk):
        hc = hf[c:c + chunk].detach().requires_grad_(True)
        with torch.enable_grad():
            lp = torch.log_softmax(rms_norm(hc, norm) @ hd.T, -1)
            with torch.no_grad():
                y = torch.multinomial(lp.exp(), 1, generator=gen).squeeze(1)
            loss = -(lp.gather(1, y[:, None]).squeeze(1) * ok[c:c + chunk]).sum()
            g[c:c + chunk], = torch.autograd.grad(loss, hc)
    return g.view(B, S_, H)


def sweep(model, tok, pos, seg, ids_of, lmin, seg_len, gen, on_layer):
    """Layer-major forward (keeps h at every seg_len-th layer), sampled loss, reverse sweep 63..lmin with segment
    recompute.  model: n_layers, layer(L) -> weights (loaded on demand), embed(tok), norm, head.
    ids_of(L) -> fixed routing [B*S, K] (None for the dense layer).  on_layer(L, rec) receives each MoE layer's record."""
    nL = model.n_layers
    ck = {}
    with torch.no_grad():
        h = model.embed(tok)
        for L in range(nL):
            if L % seg_len == 0:
                ck[L] = h
            lay = model.layer(L)
            h = layer_fwd(lay, h, pos, seg, ids_of(L))
            model.release(L)
    g = sample_grad(h, model.norm, model.head, seg, gen)
    del h
    top = nL
    while top > lmin:
        s0 = ((top - 1) // seg_len) * seg_len
        hs = {}
        with torch.no_grad():                                    # recompute segment inputs s0..top-1
            h = ck[s0]
            for L in range(s0, top):
                hs[L] = h
                if L + 1 < top:
                    lay = model.layer(L)
                    h = layer_fwd(lay, h, pos, seg, ids_of(L))
                    model.release(L)
        for L in range(top - 1, max(s0, lmin) - 1, -1):
            lay = model.layer(L)
            hin = hs[L].detach().requires_grad_(True)
            rec = None if lay.dense else Rec(hin.shape[0] * hin.shape[1], ids_of(L).shape[1], lay.ex_norm.shape[0],
                                             hin.shape[2], hin.device)
            with torch.enable_grad():
                hout = layer_fwd(lay, hin, pos, seg, ids_of(L), rec)
                g, = torch.autograd.grad(hout, hin, g)
            model.release(L)
            if rec is not None:
                on_layer(L, rec)
            del hs[L], hin, hout
        top = s0
    return g


# ------------------------------------------------------------------------------------------------ real model
class ErgoModel:
    def __init__(self, src, dev, cache_layers=0):
        import ergo_model as M
        self.M, self.src, self.dev = M, src, dev
        self.n_layers = 64
        self.norm = src.get("norm.weight").float().to(dev)
        self.head = src.get("output.weight").to(dev).float()      # fp32 resident [262144, 8192] = 8 GiB
        self.emb = src.mmap("tok_embeddings.weight")
        self._cur = {}

    def embed(self, tok):
        ids = tok.flatten().cpu().numpy()
        return torch.from_numpy(np.ascontiguousarray(self.emb[ids])).float().view(*tok.shape, -1).to(self.dev)

    def layer(self, L):
        if L not in self._cur:
            self._cur.clear(); torch.cuda.empty_cache()
            lay = self.M.Layer(self.src, L, self.dev)
            if not lay.dense:
                P = lay.packed
                lay.expert_w = lambda e, dt=torch.float32, P=P: (self.M.S.dequant_fast(P["up_proj"][e], P["up_proj_scale"][e], dt),
                                                                 self.M.S.dequant_fast(P["down_proj"][e], P["down_proj_scale"][e], dt))
            self._cur[L] = lay
        return self._cur[L]

    def release(self, L):
        pass                                                       # one layer cached; the next load evicts it


def windows_for(cap, r, stride, offset):
    rk = json.load(open(f"{cap}/rows.r{r}.json"))
    nf = rk["n_fit_windows"]
    return rk, [i for i in range(nf) if i % stride == offset]


def run(a):
    import ergo_src as S
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    rk, sel = windows_for(a.cap, a.rank, a.stride, a.offset)
    if a.limit:
        sel = sel[:a.limit]
    T = rk["T"]
    corpus = rk["corpus"]
    tokens = np.load(f"{corpus}/tokens.npy", mmap_mode="r"); segs = np.load(f"{corpus}/seg.npy", mmap_mode="r")
    poss = np.load(f"{corpus}/pos.npy", mmap_mode="r")
    wins = np.array(rk["windows"])
    os.makedirs(a.out, exist_ok=True)
    done_p = f"{a.out}/done.r{a.rank}.o{a.offset}.json"
    done = set(json.load(open(done_p))["windows"]) if os.path.exists(done_p) else set()
    model = ErgoModel(S.Source(), dev)
    ids_mm = {L: np.fromfile(f"{a.cap}/L{L}/r{a.rank}.ids.u8", np.uint8).reshape(T, 8) for L in range(1, 64)}
    fw = {}
    gd = {}
    for L in range(a.lmin, 64):
        d = f"{a.out}/L{L}"; os.makedirs(d, exist_ok=True)
        p = f"{d}/r{a.rank}.fw.f32"
        if not os.path.exists(p):
            np.memmap(p, dtype=np.float32, mode="w+", shape=(T, 8)).flush()
        fw[L] = np.memmap(p, dtype=np.float32, mode="r+", shape=(T, 8))
        gp = f"{d}/gdiag.r{a.rank}.o{a.offset}.f64"
        gd[L] = torch.from_numpy(np.fromfile(gp, np.float64).reshape(256, -1)) if os.path.exists(gp) else torch.zeros(256, 8192, dtype=torch.float64)
    todo = [i for i in sel if i not in done]
    print(f"rank {a.rank} offset {a.offset}: {len(sel)} windows selected, {len(todo)} to do", flush=True)
    for b0 in range(0, len(todo), a.batch):
        bi = todo[b0:b0 + a.batch]
        t0 = time.time()
        tok = torch.from_numpy(np.ascontiguousarray(tokens[wins[bi]])).to(dev).long()
        seg = torch.from_numpy(np.ascontiguousarray(segs[wins[bi]])).to(dev)
        pos = torch.from_numpy(np.ascontiguousarray(poss[wins[bi]])).to(dev)
        rows = np.concatenate([np.arange(i * SEQ, (i + 1) * SEQ) for i in bi])
        ids_t = {L: torch.from_numpy(ids_mm[L][rows].astype(np.int64)).to(dev) for L in ids_mm}
        gen = torch.Generator(device=dev); gen.manual_seed(1000003 * a.rank + bi[0])

        def on_layer(L, rec):
            fw[L][rows] = rec.w.cpu().numpy()
            gd[L] += rec.gdiag.cpu()
        sweep(model, tok, pos, seg, lambda L: ids_t.get(L), a.lmin, a.seg, gen, on_layer)
        for L in fw:
            fw[L].flush()
            np.ascontiguousarray(gd[L].numpy()).tofile(f"{a.out}/L{L}/gdiag.r{a.rank}.o{a.offset}.f64.tmp")
            os.replace(f"{a.out}/L{L}/gdiag.r{a.rank}.o{a.offset}.f64.tmp", f"{a.out}/L{L}/gdiag.r{a.rank}.o{a.offset}.f64")
        done |= set(bi)
        json.dump(dict(windows=sorted(done)), open(done_p + ".tmp", "w")); os.replace(done_p + ".tmp", done_p)
        print(f"batch {b0 // a.batch}: {len(bi)} windows in {time.time() - t0:.0f}s "
              f"(peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)", flush=True)


def merge(a):
    """gdiag.r*.o*.f64 -> gdiag.f64 per layer; meta.json (processed windows) for b2lib.FisherRows."""
    meta = dict(windows={})
    for f in sorted(os.listdir(a.out)):
        if f.startswith("done.r") and f.endswith(".json"):
            meta["windows"][f[5:-5]] = json.load(open(f"{a.out}/{f}"))["windows"]
    for L in range(1, 64):
        d = f"{a.out}/L{L}"
        if not os.path.isdir(d):
            continue
        parts = [f for f in os.listdir(d) if f.startswith("gdiag.r") and f.endswith(".f64")]
        g = sum(np.fromfile(f"{d}/{f}", np.float64) for f in parts)
        np.asarray(g).tofile(f"{d}/gdiag.f64")
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    print("merged", {k: len(v) for k, v in meta["windows"].items()})


# ------------------------------------------------------------------------------------------------ CPU self-test
class _Tiny:
    """Random Ergo-shaped model (same tensor names/layout as ergo_model.Layer) at toy sizes, CPU fp32 (double OK)."""

    def __init__(self, nL=6, H=64, NH=4, NKV=2, HD=16, I=32, E=8, K=3, V=50, seed=0, dt=torch.float64):
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc).to(dt)
        self.n_layers, self.dt = nL, dt
        self.E_ = rn(V, H)
        self.norm = 1 + 0.1 * rn(H); self.head = rn(V, H, sc=H ** -0.5)
        self.L_ = []
        for L in range(nL):
            o = type("Lay", (), {})()
            o.L = L; o.dense = L == 0
            o.attn_norm = 1 + 0.1 * rn(H); o.wqkv = rn((NH + 2 * NKV) * HD, H, sc=H ** -0.5); o.wo = rn(H, NH * HD, sc=(NH * HD) ** -0.5)
            o.q_norm = 1 + 0.1 * rn(HD); o.k_norm = 1 + 0.1 * rn(HD); o.post_attn_norm = 1 + 0.1 * rn(H)
            o.attn_gate = rn(H); o.ffn_norm = 1 + 0.1 * rn(H); o.post_ffn_norm = 1 + 0.1 * rn(H); o.ffn_gate = rn(H)
            if o.dense:
                o.up = rn(4 * I, H, sc=H ** -0.5); o.down = rn(H, 4 * I, sc=I ** -0.5)
            else:
                o.router = rn(H, E, sc=H ** -0.5); o.sh_up = rn(H, I, sc=H ** -0.5); o.sh_down = rn(I, H, sc=I ** -0.5)
                o.sh_norm = 1 + 0.1 * rn(H); o.ex_norm = (1 + 0.3 * rn(E, H)).abs()
                o.Wu = rn(E, I, H, sc=H ** -0.5); o.Wd = rn(E, H, I, sc=I ** -0.5)
                o.expert_w = lambda e, dt=None, o=o: (o.Wu[e], o.Wd[e])
            self.L_.append(o)
        self.K = K

    def embed(self, tok):
        return self.E_[tok]

    def layer(self, L):
        return self.L_[L]

    def release(self, L):
        pass


def _ref_autograd(m, tok, pos, seg, ids_of, gen_seed):
    """Plain autograd through the whole tiny model with per-route y as graph nodes -> {L: |g_y|^2 [N, K]}, gdiag."""
    ys = {}

    def ffn_ref(lay, h, ids):
        x = rms_norm(h, lay.ffn_norm)
        if lay.dense:
            z = torch.relu(x @ lay.up.T).square() @ lay.down.T
        else:
            sc = (x @ lay.router).sigmoid(); w = sc.gather(1, ids); p = w / (w.sum(-1, keepdim=True) + 1e-20) * SCALE
            N, K = ids.shape
            acc = torch.zeros_like(x)
            Ys = torch.zeros(N, K, x.shape[1], dtype=x.dtype)
            Yl = []
            for k in range(K):
                rows = []
                for t in range(N):
                    e = int(ids[t, k])
                    y = torch.relu(x[t] @ lay.Wu[e].T).square() @ lay.Wd[e].T
                    y.retain_grad(); rows.append(y)
                Yl.append(rows)
                acc = acc + torch.stack([rms_norm(rows[t]) * lay.ex_norm[int(ids[t, k])] for t in range(N)]) * p[:, k:k + 1]
            ys[lay.L] = (Yl, ids)
            sh = torch.relu(x @ lay.sh_up).square() @ lay.sh_down
            z = acc + rms_norm(sh, lay.sh_norm)
        return residual_gate(rms_norm(z, lay.post_ffn_norm), h, lay.ffn_gate)
    h = m.embed(tok).clone().requires_grad_(True)
    for L in range(m.n_layers):
        lay = m.layer(L)
        B, S_, H = h.shape
        hm = attention(lay, h, pos, seg)
        h = ffn_ref(lay, hm.reshape(-1, H), ids_of(L)).view(B, S_, H)
    gen = torch.Generator().manual_seed(gen_seed)
    loss = sample_loss(h, m.norm, m.head, seg, gen)
    loss.backward()
    out = {}
    for L, (Yl, ids) in ys.items():
        N, K = ids.shape
        w = torch.zeros(N, K, dtype=torch.float64); gdg = torch.zeros(m.L_[L].ex_norm.shape[0], h.shape[2], dtype=torch.float64)
        for k in range(K):
            for t in range(N):
                gy = Yl[k][t].grad.double()
                w[t, k] = gy.square().sum(); gdg[int(ids[t, k])] += gy.square()
        out[L] = (w, gdg)
    return out


def selftest():
    torch.manual_seed(0)
    m = _Tiny()
    B, S_ = 2, 24
    g = torch.Generator().manual_seed(1)
    tok = torch.randint(0, 50, (B, S_), generator=g)
    seg = torch.zeros(B, S_, dtype=torch.long); seg[0, 14:] = 1; seg[1, -3:] = -1     # packed docs + padding
    pos = torch.cat([torch.arange(14), torch.arange(10)])[None].repeat(B, 1); pos[1] = torch.arange(S_)
    pos[1, -3:] = 0
    ids = {L: torch.stack([torch.randperm(8, generator=g)[:m.K] for _ in range(B * S_)]) for L in range(1, m.n_layers)}
    ids_of = lambda L: ids.get(L)
    got = {}
    sweep(m, tok, pos, seg, ids_of, lmin=1, seg_len=2, gen=torch.Generator().manual_seed(7),
          on_layer=lambda L, rec: got.__setitem__(L, (rec.w.double().clone(), rec.gdiag.clone())))
    ref = _ref_autograd(m, tok, pos, seg, ids_of, 7)
    worst = 0.0
    for L in ref:
        for i in (0, 1):
            d = float((got[L][i] - ref[L][i]).abs().max() / ref[L][i].abs().max().clamp_min(1e-300))
            worst = max(worst, d)
        print(f"selftest L{L}: |w| mean {float(ref[L][0].mean()):.3e}  rel max diff w {float((got[L][0]-ref[L][0]).abs().max()/ref[L][0].abs().max()):.2e}"
              f"  gdiag {float((got[L][1]-ref[L][1]).abs().max()/ref[L][1].abs().max()):.2e}")
    assert set(got) == set(ref), (sorted(got), sorted(ref))
    assert worst < 1e-5, worst                        # fp32 record of |g_y|^2 (rel 1e-7) vs fp64 autograd
    print(f"SELFTEST OK (worst rel diff {worst:.2e}; layers {sorted(got)}; segment recompute seg_len=2)")


def dry_run(a):
    rk, sel = windows_for(a.cap, a.rank, a.stride, a.offset)
    if a.limit:
        sel = sel[:a.limit]
    nb = math.ceil(len(sel) / a.batch)
    tok = a.batch * SEQ
    gib = dict(checkpoints=round((64 // a.seg) * tok * 8192 * 4 / 2**30, 1), segment=round(a.seg * tok * 8192 * 4 / 2**30, 1),
               grad=round(tok * 8192 * 4 / 2**30, 1), layer_weights=9.6)
    # capture forward: ~50 s/layer/rank for 928 windows (bf16) = 54 ms/window/layer; fp32 ~2x; fwd + recompute + bwd(~2x)
    s_win = 0.054 * 64 * 2 * 4.0
    print(json.dumps(dict(rank=a.rank, stride=a.stride, offset=a.offset, windows=len(sel), batches=nb, gpu_mem_gib=gib,
                          est_gpu_h=round(len(sel) * s_win / 3600 + nb * 64 * 3 * 3 / 3600, 2),
                          out=a.out, rows_files=[f"{a.out}/L{L}/r{a.rank}.fw.f32" for L in (a.lmin, 63)],
                          fw_file_gib=round(rk["T"] * 8 * 4 / 2**30, 3)), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16, help="windows per layer-major batch")
    ap.add_argument("--seg", type=int, default=8, help="checkpoint every seg layers")
    ap.add_argument("--lmin", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--out", default="/pool/jarrelscy/ergo-nq-base2/fisher")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        torch.set_num_threads(8)
        return selftest()
    if a.dry_run:
        return dry_run(a)
    if a.merge:
        return merge(a)
    run(a)


if __name__ == "__main__":
    main()
