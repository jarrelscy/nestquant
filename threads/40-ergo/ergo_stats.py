"""T40 Ergo: per-expert encoder statistics (H_in for up and down, output metrics G) from the capture rows.

    st = ErgoStats(cap_root)                    # /pool/jarrelscy/ergo-nq-cap
    HG = st.HG(L, E, Wu, Wd)                    # {"H": [H_x 8192^2, H_a 4096^2], "G": [G_up, G_down], "meta": {...}}

Error weighting (derivation in PROGRESS.md "Expert-output RMSNorm"):
  token t routed to e with weight p_t:  y = W_d a,  a = relu(W_u x)^2,  out_e = s_e * y / rms(y),
  MLP output z = sum_k p out + shared,  layer output += gate_w * post_ffn_w * z / rms(z).
  First order, an error dW_d gives d(layer out) = p_t gout * (I - yy^T/|y|^2) dW_d a / (rms(y_t) rho_t),
  gout = |s_e * post_ffn_norm * sigmoid(ffn_gate)| (per output channel), rho_t = rms(z_t).  So every routed row
  carries the scalar nu_t = 1 / (rms(y_t)^2 rho_t^2) on top of the router p_t^2 (the radial term, 1 of 8192
  output directions, is dropped).  An error dW_u reaches y through diag(2 relu(u)) and W_d, so the up output
  metric (diagonal) is sum_t w_t (2 relu(u_ti))^2 * kappa_i^2, kappa_i = |gout * W_d[:, i]|.
Recipe (GLM thread-08 "unif0.75" with nu folded in, rows of the expert + a per-layer context sample):
  W = sum_routed p^2 nu xx^T + cp2 * sum_ctx nu xx^T,     cp2 = 0.25 sum_routed p^2 nu / sum_ctx nu
  U = sum_routed nu xx^T + sum_ctx nu xx^T                 (ctx = 25% of all fit tokens, sampled, rescaled)
  H = 0.25 W / mean diag W + 0.75 U / mean diag U          (same for the down input a)
  G_up = diag(sqrt(kappa^2 * dmix(g_w + cp2 g_c, g_u + g_c))), G_down = diag(sqrt(gout^2)) = diag(gout)
  (G as sqrt of the diagonal metric = the GLM convention: nq19_load.glm_H passes diag(metric^0.5) as H_out).
nu is clipped at NU_CLIP x its median over the routed rows (relu^2 makes some y tiny; unclipped, a handful of
rows would own H).
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HID, INTER, SEQ = 8192, 4096, 2048
ALPHA = 0.25          # weighted share (thread 08)
CTX_MASS = 0.25       # context rows carry 1/4 of the routed weighted mass (thread 08)
CTX_FRAC = 0.25       # context rows = 25% of all fit tokens (thread 19)
N_CTX = 131072        # sampled context rows per layer (thread 19 n_dc)
NU_CLIP = float(os.environ.get("ERGO_NU_CLIP", "20"))
MAX_ROUTED = int(os.environ.get("ERGO_MAX_ROUTED", str(393216)))   # hot experts: uniform subsample, rows x n/MAX
CHUNK = 16384


def _pread_rows(path, rows, D, itemsize, out, pool):
    """rows sorted int64 -> out [len(rows), D] (numpy), threaded pread (rows are scattered 16 KB records)."""
    rb = D * itemsize
    fd = os.open(path, os.O_RDONLY)
    try:
        def job(lo, hi):
            for i in range(lo, hi):
                n = os.preadv(fd, [memoryview(out[i]).cast("B")], int(rows[i]) * rb)
                assert n == rb
        n = len(rows); step = max(1, (n + 63) // 64)
        list(pool.map(lambda lo: job(lo, min(n, lo + step)), range(0, n, step)))
    finally:
        os.close(fd)


class ErgoStats:
    def __init__(self, root="/pool/jarrelscy/ergo-nq-cap", corpus=None, device="cuda", threads=16):
        self.root = root
        self.dev = device
        self.ranks = []
        i = 0
        while os.path.exists(f"{root}/rows.r{i}.json"):
            self.ranks.append(json.load(open(f"{root}/rows.r{i}.json"))); i += 1
        assert self.ranks, root
        corpus = corpus or self.ranks[0]["corpus"]
        seg = np.load(f"{corpus}/seg.npy", mmap_mode="r")
        self.fit_rows = []          # per rank: rank-local row ids of fit, non-pad tokens
        self.val_rows = []
        for rk in self.ranks:
            w = np.array(rk["windows"]); nf = rk["n_fit_windows"]
            ok = (np.asarray(seg[w]) >= 0).reshape(-1)
            self.fit_rows.append(np.nonzero(ok[:nf * SEQ])[0])
            self.val_rows.append(np.nonzero(ok[nf * SEQ:])[0] + nf * SEQ)
        self.n_fit = sum(len(r) for r in self.fit_rows)
        self.pool = ThreadPoolExecutor(threads)
        self._layer = None
        self._ctx = None

    # ------------------------------------------------------------------ per-layer cache
    def _open(self, L):
        if self._layer == L:
            return
        self._layer = L; self._ctx = None
        d = f"{self.root}/L{L}"
        self.ids = []; self.p = []; self.rho = []
        for r, rk in enumerate(self.ranks):
            T = rk["T"]
            self.ids.append(np.fromfile(f"{d}/r{r}.ids.u8", np.uint8).reshape(T, 8))
            self.p.append(np.fromfile(f"{d}/r{r}.p.f32", np.float32).reshape(T, 8))
            self.rho.append(np.fromfile(f"{d}/r{r}.rho.f32", np.float32))

    def rows_x(self, L, r, rows):
        """bf16 x rows (rank-local ids) -> GPU tensor [n, 8192] bf16, chunked host buffer."""
        out = torch.empty(len(rows), HID, dtype=torch.bfloat16, device=self.dev)
        buf = np.empty((min(CHUNK, max(1, len(rows))), HID), np.uint16)
        path = f"{self.root}/L{L}/r{r}.x.bf16"
        for a in range(0, len(rows), CHUNK):
            rr = rows[a:a + CHUNK]
            _pread_rows(path, rr, HID, 2, buf, self.pool)
            out[a:a + len(rr)] = torch.from_numpy(buf[:len(rr)].view(np.int16)).to(self.dev).view(torch.bfloat16)
        return out

    def routed(self, L, E):
        """-> x [n, H] bf16 (GPU), p [n] fp32, rho [n] fp32, mult (rows each kept row stands for), n_total, for the
        fit rows routed to E.  More than MAX_ROUTED rows: uniform seeded subsample, mult = n_total / MAX_ROUTED."""
        self._open(L)
        sel_rows = []
        for r in range(len(self.ranks)):
            fr = self.fit_rows[r]
            hit = self.ids[r][fr] == E
            sel_rows.append(fr[hit.any(1)])
        n_tot = sum(len(x) for x in sel_rows)
        mult = 1.0
        if n_tot > MAX_ROUTED:
            g = np.random.default_rng(7919 * L + E)
            keep = np.sort(g.choice(n_tot, size=MAX_ROUTED, replace=False))
            off = 0; out = []
            for rows in sel_rows:
                k = keep[(keep >= off) & (keep < off + len(rows))] - off; off += len(rows)
                out.append(rows[k])
            sel_rows = out; mult = n_tot / MAX_ROUTED
        xs, ps, rs = [], [], []
        for r, rows in enumerate(sel_rows):
            hit = self.ids[r][rows] == E
            xs.append(self.rows_x(L, r, rows))
            ps.append(torch.from_numpy((self.p[r][rows] * hit).sum(1)))
            rs.append(torch.from_numpy(self.rho[r][rows]))
        return torch.cat(xs), torch.cat(ps).to(self.dev), torch.cat(rs).to(self.dev), mult, n_tot

    def ctx(self, L):
        """Per-layer context sample (same rows for every expert of the layer): x, rho, multiplicity m."""
        self._open(L)
        if self._ctx is None:
            g = np.random.default_rng(1000 + L)
            tot = [len(r) for r in self.fit_rows]
            pick = np.sort(g.choice(sum(tot), size=min(N_CTX, sum(tot)), replace=False))
            xs, rs = [], []
            off = 0
            for r, n in enumerate(tot):
                sel = pick[(pick >= off) & (pick < off + n)] - off; off += n
                rows = self.fit_rows[r][sel]
                xs.append(self.rows_x(L, r, rows)); rs.append(torch.from_numpy(self.rho[r][rows]))
            m = CTX_FRAC * self.n_fit / len(pick)
            self._ctx = (torch.cat(xs), torch.cat(rs).to(self.dev), m)
        return self._ctx

    # ------------------------------------------------------------------ statistics
    @torch.no_grad()
    def _fwd(self, Wu16, Wd16, x):
        """x bf16 [n, H] -> (a fp32 [n, I], ms_y = mean(y^2) fp32 [n]).  (da/du)^2 = (2 relu u)^2 = 4 a."""
        a = torch.relu(torch.mm(x, Wu16.T, out_dtype=torch.float32)).square()
        y = torch.mm(a.to(torch.bfloat16), Wd16.T, out_dtype=torch.float32)
        return a, y.square().mean(-1)

    @torch.no_grad()
    def HG(self, L, E, Wu, Wd, gout, recipe="full"):
        """Wu [I, H], Wd [H, I] fp32 teacher; gout [H] = |s_e * post_ffn_w * sigmoid(ffn_gate)|.
        recipe "full" = the Ergo weighting above; "full1s" = same but down one-sided (no G_down: GLM's down layout,
        ~25% faster encode); "glm" = GLM's (nu = 1, kappa = 1, no down output metric)."""
        dev = self.dev
        Wu16, Wd16 = Wu.to(dev, torch.bfloat16), Wd.to(dev, torch.bfloat16)
        x, p, rho, mult, n_tot = self.routed(L, E)
        xc, rhoc, m = self.ctx(L)
        n = x.shape[0]

        def pass1(X, R):
            nu, A = [], []
            for a0 in range(0, X.shape[0], CHUNK):
                a, msy = self._fwd(Wu16, Wd16, X[a0:a0 + CHUNK])
                nu.append(1.0 / (msy * R[a0:a0 + CHUNK].square()).clamp_min(1e-30))
                A.append(a.to(torch.bfloat16))
            return torch.cat(nu), A
        nu_r, A_r = pass1(x, rho) if n else (torch.zeros(0, device=dev), [])
        nu_c, A_c = pass1(xc, rhoc)
        med = float(nu_r.median()) if n else float(nu_c.median())
        clip = NU_CLIP * med
        q = lambda v, f: float(torch.quantile(v[:min(len(v), 1 << 24)].float(), f)) if len(v) else float("nan")
        nu_stats = dict(med=med, q01=q(nu_r, .01), q99=q(nu_r, .99), max=float(nu_r.max()) if n else None,
                        clipped=float((nu_r > clip).float().mean()) if n else None,
                        ctx_med=float(nu_c.median()), ctx_clipped=float((nu_c > clip).float().mean()))
        nu_r = nu_r.clamp_max(clip); nu_c = nu_c.clamp_max(clip)
        if recipe == "glm":
            nu_r = torch.ones_like(nu_r); nu_c = torch.ones_like(nu_c)
        nu_r = nu_r * mult                                  # subsampled hot expert: each kept row = mult rows
        p2 = p.square()
        sw_r = p2 * nu_r                                    # routed weighted
        cp2 = CTX_MASS * float(sw_r.sum()) / max(float(m * nu_c.sum()), 1e-30)
        # mean diag of W and U (row-norm sums) for the single combined Gram
        xr2 = x.float().square().sum(-1) if n else torch.zeros(0, device=dev)
        xc2 = xc.float().square().sum(-1)
        ar2 = torch.cat([a.float().square().sum(-1) for a in A_r]) if n else torch.zeros(0, device=dev)
        ac2 = torch.cat([a.float().square().sum(-1) for a in A_c])
        mWx = (float((sw_r * xr2).sum()) + cp2 * m * float((nu_c * xc2).sum())) / HID
        mUx = (float((nu_r * xr2).sum()) + m * float((nu_c * xc2).sum())) / HID
        mWa = (float((sw_r * ar2).sum()) + cp2 * m * float((nu_c * ac2).sum())) / INTER
        mUa = (float((nu_r * ar2).sum()) + m * float((nu_c * ac2).sum())) / INTER
        # combined per-row coefficients: H = sum_rows c (row row^T)
        cr_x = ALPHA * sw_r / mWx + (1 - ALPHA) * nu_r / mUx
        cc_x = m * (ALPHA * cp2 * nu_c / mWx + (1 - ALPHA) * nu_c / mUx)
        cr_a = ALPHA * sw_r / mWa + (1 - ALPHA) * nu_r / mUa
        cc_a = m * (ALPHA * cp2 * nu_c / mWa + (1 - ALPHA) * nu_c / mUa)
        Hx = torch.zeros(HID, HID, device=dev); Ha = torch.zeros(INTER, INTER, device=dev)

        def gram(Hm, X, c):
            for a0 in range(0, X.shape[0], CHUNK):
                Xs = (X[a0:a0 + CHUNK].float() * c[a0:a0 + CHUNK, None].sqrt()).to(torch.bfloat16)
                Hm += torch.mm(Xs.T, Xs, out_dtype=torch.float32)
        gram(Hx, x, cr_x); gram(Hx, xc, cc_x)
        for Ab, cr, cc in ((A_r, cr_a, None), (A_c, None, cc_a)):
            c = cr if cr is not None else cc
            o = 0
            for a in Ab:
                gram(Ha, a, c[o:o + a.shape[0]]); o += a.shape[0]
        # up output metric
        gw = torch.zeros(INTER, device=dev, dtype=torch.float64); gu = torch.zeros_like(gw); gc = torch.zeros_like(gw)
        o = 0
        for a in A_r:                                   # cu^2 = 4 a (constant 4 drops out of dmix)
            k = a.shape[0]
            gw += (sw_r[o:o + k] @ a.float()).double(); gu += (nu_r[o:o + k] @ a.float()).double(); o += k
        o = 0
        for a in A_c:
            k = a.shape[0]
            gc += m * (nu_c[o:o + k] @ a.float()).double(); o += k
        dmix = lambda A, B: (ALPHA * A / A.mean() + (1 - ALPHA) * B / B.mean()).float()
        kappa2 = (gout.to(dev).float()[:, None] * Wd.to(dev).float()).square().sum(0)          # [I]
        if recipe == "glm":
            kappa2 = torch.ones_like(kappa2)
        g_up = (dmix(gw + cp2 * gc, gu + gc) * kappa2 / kappa2.mean()).clamp_min(1e-30)
        G_up = torch.diag(g_up.sqrt())
        G_dn = torch.diag((gout.to(dev).float() / gout.float().mean()).clamp_min(1e-30)) if recipe == "full" else None   # full1s / glm: one-sided down
        meta = dict(layer=L, expert=E, recipe=recipe, n_routed=n_tot, n_routed_used=n, routed_mult=mult, n_ctx=int(xc.shape[0]), ctx_mult=m, cp2=cp2,
                    ess=float(sw_r.sum() ** 2 / sw_r.square().sum()) if n else 0.0, nu=nu_stats,
                    kappa_cv=float(kappa2.sqrt().std() / kappa2.sqrt().mean()),
                    gout_cv=float(gout.float().std() / gout.float().mean()))
        return dict(H=[Hx, Ha], G=[G_up, G_dn], meta=meta)
