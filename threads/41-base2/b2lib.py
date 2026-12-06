"""T41 base2: a better L2 (1.5 bpw) base for Ergo NestQuant.  Arm definitions + encoder hooks (no new format).

Arms change only encoder-side choices; every arm writes the shipped nestquant-v1 format (base 1.5 = (1, 0xAAAA),
residual up 2.5 / down 2.8125, sign variants, low-rank plane rank <= 4 per projection), so fin_layer.py, the TP4 shard
format and the sm120 serve kernels take an arm's experts unchanged.

Knobs (ARMS below; campaign = "base"):
  lam        nesting blend: base target = (1 - lam) T2 + lam T4 (campaign 0.3 = Flash's 0.7/0.3)
  plane      "lr"   = campaign: top eigen directions of H with share >= lr_tau (0.05), <= 4   (nq_encode.lr_detect)
             "ocol" = Flash outlier channels (H_cc / tr H >= oc_tau, <= oc_max) as ONE-HOT rows of the same low-rank
                      plane, plus eigen directions of the H with those channels removed, merged by trace share, <= 4
                      total (the serve kernels allow r <= 4; one-hot V == the T12 ocol plane: lr_H(H, e_c) == ocol_H,
                      the LS fit on span(e_c) == the exact column correction, both in fp16).  Also avoids the T12
                      encode_expert quirk where lr_H(H) overwrites ocol_H(H) when both planes are on.
  stats      "full"   = campaign ergo_stats recipe (p^2 nu rows, gout output metric, kappa for up)
             "fisher" = same structure with the routed weighted part from a downstream Fisher pass (fisher_cap.py):
                        row weight |g_y|^2 (gradient of the sampled-token NLL wrt the expert's pre-norm output y, i.e.
                        exact first-order KL sensitivity incl. layers L+1..63 + head) instead of p^2 nu * gout, and the
                        per-expert output metric diag E[g_y^2] (shrunk to the layer mean) instead of gout^2.
  base_var, inner, base_K: passed through (screen-only; base_K != 1.5 is NOT servable without kernel work).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
T40 = os.path.join(os.path.dirname(HERE), "40-ergo")
if T40 not in sys.path:
    sys.path.insert(0, T40)

import numpy as np
import torch

BASE = dict(lam=0.3, plane="lr", lr_tau=0.05, rmax=4, oc_tau=0.01, oc_max=4, stats="full", base_var="sign", inner=0,
            base_K=1.5, cfg="b15", recipe="full", base_K_up=None, base_K_dn=None, res_up=None, res_dn=None,
            plane_proj="both", asym=None)
ARMS = {
    "base": dict(),                                                  # == the campaign (reference; not re-encoded)
    # pilot stage B (2x2 over {lam, fisher} on top of the Flash plane)
    "P": dict(plane="ocol", lr_tau=0.02),
    "PL0": dict(plane="ocol", lr_tau=0.02, lam=0.0),
    "PF": dict(plane="ocol", lr_tau=0.02, stats="fisher"),
    "PFL0": dict(plane="ocol", lr_tau=0.02, stats="fisher", lam=0.0),
    # stage A screen only (16 experts / layer, local held-out metrics)
    "O": dict(plane="ocol"),                                         # Flash rule exactly (lr tau 0.05)
    "R2": dict(lr_tau=0.02),                                         # lower eigen threshold only
    "L0": dict(lam=0.0),
    "L15": dict(lam=0.15),
    "PL15": dict(plane="ocol", lr_tau=0.02, lam=0.15),
    "F": dict(stats="fisher"),
    # asymmetric base at the same average (up and down have equal size): L2 = 1.5 avg, L4 kept ~4.06 / 4.31
    #   AU: up 1.25 + res 2.8125 (4.06), down 1.75 + res 2.5625 (4.31)   -> more base bits on down
    #   AD: up 1.75 + res 2.25 (4.00),   down 1.25 + res 2.8125 (4.06)   -> more base bits on up
    # Encoder: all four patterns exist (nq15 PATTERNS + ergo_fracvit instances); serving needs kernel work (README).
    "AU": dict(base_K_up=1.25, res_up=2.8125, base_K_dn=1.75, res_dn=2.5625),
    "AD": dict(base_K_up=1.75, res_up=2.25, base_K_dn=1.25, res_dn=2.8125),
    "PAU": dict(plane="ocol", lr_tau=0.02, base_K_up=1.25, res_up=2.8125, base_K_dn=1.75, res_dn=2.5625),
    # MAIN asymmetric arms (user-approved 12-06): layer rule ASYM_RULES[asym] picks (up base, up res, down base, down res)
    "AS": dict(asym="early12"),
    "ASP": dict(asym="early12", plane="ocol", lr_tau=0.02, plane_proj="down"),
}
# early layers (L <= 12): down dominates the L2 output error 3-10x (proj_eval: rel_out up/down L1 .010/.114, L3 .026/.124,
# L9 .048/.135) -> up 1.0 + res 3.0 (L4 4.0) / down 2.0 + res 2.3125 (L4 4.33, the GLM production down pattern);
# later layers (up ~ down: L33 .153/.169, L50 .183/.203) -> mild tilt 1.25 + 2.8125 / 1.75 + 2.5625 (the L33 control)
ASYM_RULES = {"early12": lambda L: (1.0, 3.0, 2.0, 2.3125) if L <= 12 else (1.25, 2.8125, 1.75, 2.5625)}


def install_patterns(D):
    """Base 1.0 = (1, 0x0000) for the pattern tables (exllamav3 integer K=1 Viterbi; decoder widths need the entry).
    Call in every process that encodes or DECODES an AS/ASP artifact (b2enc, ftp_eval_b2, proj_eval)."""
    D.PATTERNS.setdefault(1.0, (1, 0x0000))


def layer_cfg(cfg, L):
    """Resolve a layer rule (asym) into base_K_up/res_up/base_K_dn/res_dn for layer L."""
    c = dict(cfg)
    if c.get("asym"):
        c["base_K_up"], c["res_up"], c["base_K_dn"], c["res_dn"] = ASYM_RULES[c["asym"]](L)
    return c


def servable(cfg):
    """True if the shipped sm120 Ergo kernels decode this arm as is (base 1.5 both, residual 2.5 / 2.8125, r <= 4)."""
    return cfg["base_K_up"] is None and cfg["base_K_dn"] is None and cfg["base_K"] == 1.5 and cfg["rmax"] <= 4


class ProjBaseHook:
    """Per-projection base K: NE.BASE_K is a module global read by nq15.prep / base_quant / pack during ONE projection's
    encode_projection, so setting it in a prep wrapper (projection told apart by shape: up [4096, 8192], down
    [8192, 4096]) gives each projection its own base pattern; the planes record meta.base_K per projection and the
    reference decoder (nq15.ring_levels) reads it from there."""

    def __init__(self, NE, cfg):
        self.NE, self.cfg = NE, cfg

    def __enter__(self):
        NE, c = self.NE, self.cfg
        self._prep, self._K = NE.prep, NE.BASE_K
        if c["base_K_up"] is None and c["base_K_dn"] is None:
            return self
        prep0 = NE.prep

        def prep(W, *a, **k):
            NE.BASE_K = c["base_K_up"] if W.shape[0] < W.shape[1] else c["base_K_dn"]
            return prep0(W, *a, **k)
        NE.prep = prep
        return self

    def __exit__(self, *exc):
        self.NE.prep, self.NE.BASE_K = self._prep, self._K


def arm_cfg(name):
    if name not in ARMS:
        raise KeyError(f"unknown arm {name}; known: {sorted(ARMS)}")
    c = dict(BASE); c.update(ARMS[name]); c["name"] = name
    return c


# ------------------------------------------------------------------------------------------------ low-rank plane
def ocol_channels(H, tau, nmax):
    """== nq_encode.ocol_detect: input channels with H_cc / tr H >= tau (<= nmax), ascending ids."""
    d = H.diagonal().double()
    v, i = torch.sort(d / d.sum(), descending=True)
    return i[:nmax][v[:nmax] >= tau].sort().values, v[:nmax][v[:nmax] >= tau]


def lr_H(H, V):
    """== nq_encode.lr_H: (I-P) H (I-P) + m P, P = projector on span(V rows), m = mean diag (fp64 inside)."""
    if V.shape[0] == 0:
        return H
    Vf = V.to(H.device).double()
    P = Vf.T @ torch.linalg.solve(Vf @ Vf.T, Vf)
    I = torch.eye(H.shape[0], device=H.device, dtype=torch.float64)
    Hd = (I - P) @ H.double() @ (I - P)
    m = Hd.diagonal().mean()
    return (Hd + m * P).to(H.dtype)


def plane_V(H, cfg):
    """-> V [r, in] fp16, r <= cfg rmax, plus a description.  plane "lr" reproduces nq_encode.lr_detect (sparse_m 0)."""
    Hd = H.double()
    tr = float(Hd.diagonal().clamp_min(0).sum())
    if cfg["plane"] == "lr":
        w, Q = torch.linalg.eigh(Hd)
        share = w.flip(0) / w.clamp_min(0).sum()
        r = int((share[:cfg["rmax"]] >= cfg["lr_tau"]).sum())
        return Q.flip(1)[:, :r].T.contiguous().half(), dict(kind="lr", eig=[round(float(s), 5) for s in share[:r]])
    assert cfg["plane"] == "ocol", cfg["plane"]
    oc, osh = ocol_channels(Hd, cfg["oc_tau"], cfg["oc_max"])
    n = Hd.shape[0]
    E1 = torch.zeros(len(oc), n, dtype=torch.float64, device=Hd.device)
    E1[torch.arange(len(oc)), oc.to(Hd.device)] = 1.0
    Hq = lr_H(Hd, E1) if len(oc) else Hd
    w, Q = torch.linalg.eigh(Hq)
    es = w.flip(0) / tr                                              # eigen shares of the ORIGINAL trace (comparable)
    cand = [(float(s), "c", int(c)) for s, c in zip(osh, oc)]
    cand += [(float(es[j]), "e", j) for j in range(cfg["rmax"]) if float(es[j]) >= cfg["lr_tau"]]
    cand.sort(key=lambda t: -t[0])
    cand = cand[:cfg["rmax"]]
    rows = []
    for s, k, j in cand:
        if k == "c":
            v = torch.zeros(n, dtype=torch.float64, device=Hd.device); v[j] = 1.0
        else:
            v = Q[:, n - 1 - j]
        rows.append(v)
    V = torch.stack(rows).half() if rows else torch.zeros(0, n, dtype=torch.half, device=Hd.device)
    return V, dict(kind="ocol", channels=[j for _, k, j in cand if k == "c"], shares=[round(s, 5) for s, _, _ in cand],
                   dropped_channels=[int(c) for c in oc if int(c) not in [j for _, k, j in cand if k == "c"]])


class PlaneHook:
    """Context manager: NE.lr_detect -> plane_V(H, cfg) for every projection; records the plane descriptions.
    encode_expert(..., lr=dict(LR)) then applies lr_H + lr_apply to whatever V we return (same code path as the
    campaign), so the artifact format is the campaign's."""

    def __init__(self, NE, cfg):
        self.NE, self.cfg, self.log = NE, cfg, []

    def __enter__(self):
        self._orig = self.NE.lr_detect

        def det(H, **kw):
            pj = "up" if H.shape[0] == 8192 else "down"                 # up input = hidden 8192, down input = 4096
            c = self.cfg if self.cfg["plane_proj"] in ("both", pj) else dict(BASE, rmax=self.cfg["rmax"])
            V, info = plane_V(H, c)
            info["proj"] = pj
            self.log.append(info)
            return V.to(H.device)
        self.NE.lr_detect = det
        return self

    def __exit__(self, *exc):
        self.NE.lr_detect = self._orig


# ------------------------------------------------------------------------------------------------ Fisher statistics
class FisherRows:
    """Per-route Fisher weights from fisher_cap.py: ROOT/L{L}/r{r}.fw.f32 [T_r, 8] (|g_y|^2 of route slot k of row t;
    0 = row not processed) + ROOT/L{L}/gdiag.f64 [256, H] (sum over routes of g_y^2 per output channel) +
    ROOT/meta.json (windows processed per rank)."""

    def __init__(self, root):
        import json
        self.root = root
        self.meta = json.load(open(f"{root}/meta.json"))

    def fw(self, L, r, T):
        return np.memmap(f"{self.root}/L{L}/r{r}.fw.f32", dtype=np.float32, mode="r", shape=(T, 8))

    def gdiag(self, L):
        return torch.from_numpy(np.fromfile(f"{self.root}/L{L}/gdiag.f64", dtype=np.float64).reshape(256, -1))


def make_fisher_stats(ST, fisher_root, shrink=0.25, clip=None):
    """ErgoStats subclass whose HG (recipe "full" structure) takes the routed weighted part from Fisher rows.

    Changes vs ergo_stats.ErgoStats.HG (marked CHANGED below; everything else is the campaign recipe):
      1. routed weighted row coefficient sw_r = p^2 nu  ->  fw (|g_y|^2), over the routed rows that have a Fisher value
         (processed windows), rescaled by n_routed / n_with_fisher; rows without one get 0 in the weighted part only
         (the unweighted U part still uses every routed row, as in the campaign).  Clipped at NU_CLIP x median like nu.
      2. down output metric gout^2  ->  m_e = (1 - shrink) gdiag_e / mean + shrink gdiag_layer / mean;
         G_down = diag(sqrt(m_e)) (same square-root tempering as the campaign's diag(gout)).
      3. kappa_i^2 = sum_j m_e[j] W_d[j, i]^2 (was gout_j^2).
    """
    FR = FisherRows(fisher_root)

    class FisherStats(ST.ErgoStats):
        def routed_rows(self, L, E):
            """ErgoStats.routed + the Fisher weight of each kept row (0 = no Fisher value)."""
            self._open(L)
            sel_rows = []
            for r in range(len(self.ranks)):
                fr = self.fit_rows[r]
                hit = self.ids[r][fr] == E
                sel_rows.append(fr[hit.any(1)])
            n_tot = sum(len(x) for x in sel_rows)
            mult = 1.0
            if n_tot > ST.MAX_ROUTED:                                       # same seeded subsample as the campaign
                g = np.random.default_rng(7919 * L + E)
                keep = np.sort(g.choice(n_tot, size=ST.MAX_ROUTED, replace=False))
                off = 0; out = []
                for rows in sel_rows:
                    k = keep[(keep >= off) & (keep < off + len(rows))] - off; off += len(rows)
                    out.append(rows[k])
                sel_rows = out; mult = n_tot / ST.MAX_ROUTED
            xs, ps, rs, fws = [], [], [], []
            for r, rows in enumerate(sel_rows):
                hit = self.ids[r][rows] == E
                xs.append(self.rows_x(L, r, rows))
                ps.append(torch.from_numpy((self.p[r][rows] * hit).sum(1)))
                rs.append(torch.from_numpy(self.rho[r][rows]))
                fwm = FR.fw(L, r, self.ranks[r]["T"])
                fws.append(torch.from_numpy((np.asarray(fwm[rows]) * hit).sum(1).astype(np.float32)))
            dev = self.dev
            return (torch.cat(xs), torch.cat(ps).to(dev), torch.cat(rs).to(dev), mult, n_tot, torch.cat(fws).to(dev))

        @torch.no_grad()
        def HG(self, L, E, Wu, Wd, gout, recipe="full"):
            dev = self.dev
            HID, INTER, ALPHA, CTX_MASS, CHUNK = ST.HID, ST.INTER, ST.ALPHA, ST.CTX_MASS, ST.CHUNK
            Wu16, Wd16 = Wu.to(dev, torch.bfloat16), Wd.to(dev, torch.bfloat16)
            x, p, rho, mult, n_tot, fw = self.routed_rows(L, E)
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
            nclip = (clip or ST.NU_CLIP) * med
            nu_r = nu_r.clamp_max(nclip); nu_c = nu_c.clamp_max(nclip)
            nu_r = nu_r * mult
            # ---- CHANGED 1: routed weighted coefficient from the Fisher rows
            has = fw > 0
            nf = int(has.sum())
            if nf >= 64:
                fmed = float(fw[has].median())
                fwc = fw.clamp_max((clip or ST.NU_CLIP) * fmed)
                sw_r = fwc * mult * (n / nf)
                fisher_used = True
            else:                                                           # too few Fisher rows: campaign weighting
                sw_r = p.square() * nu_r
                fisher_used = False
            cp2 = CTX_MASS * float(sw_r.sum()) / max(float(m * nu_c.sum()), 1e-30)
            xr2 = x.float().square().sum(-1) if n else torch.zeros(0, device=dev)
            xc2 = xc.float().square().sum(-1)
            ar2 = torch.cat([a.float().square().sum(-1) for a in A_r]) if n else torch.zeros(0, device=dev)
            ac2 = torch.cat([a.float().square().sum(-1) for a in A_c])
            mWx = (float((sw_r * xr2).sum()) + cp2 * m * float((nu_c * xc2).sum())) / HID
            mUx = (float((nu_r * xr2).sum()) + m * float((nu_c * xc2).sum())) / HID
            mWa = (float((sw_r * ar2).sum()) + cp2 * m * float((nu_c * ac2).sum())) / INTER
            mUa = (float((nu_r * ar2).sum()) + m * float((nu_c * ac2).sum())) / INTER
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
            o = 0
            for a in A_r:
                gram(Ha, a, cr_a[o:o + a.shape[0]]); o += a.shape[0]
            o = 0
            for a in A_c:
                gram(Ha, a, cc_a[o:o + a.shape[0]]); o += a.shape[0]
            gw = torch.zeros(INTER, device=dev, dtype=torch.float64); gu = torch.zeros_like(gw); gc = torch.zeros_like(gw)
            o = 0
            for a in A_r:
                k = a.shape[0]
                gw += (sw_r[o:o + k] @ a.float()).double(); gu += (nu_r[o:o + k] @ a.float()).double(); o += k
            o = 0
            for a in A_c:
                k = a.shape[0]
                gc += m * (nu_c[o:o + k] @ a.float()).double(); o += k
            dmix = lambda A, B: (ALPHA * A / A.mean() + (1 - ALPHA) * B / B.mean()).float()
            # ---- CHANGED 2/3: output metric from the Fisher diag (shrunk to the layer mean) instead of gout^2
            gd = FR.gdiag(L)
            ge, gl = gd[E], gd.sum(0)
            if fisher_used and float(ge.sum()) > 0:
                me = ((1 - shrink) * ge / ge.mean() + shrink * gl / gl.mean()).float().to(dev)
            else:
                g2 = gout.to(dev).float().square(); me = g2 / g2.mean()
            kappa2 = (me[:, None] * Wd.to(dev).float().square()).sum(0)
            g_up = (dmix(gw + cp2 * gc, gu + gc) * kappa2 / kappa2.mean()).clamp_min(1e-30)
            G_up = torch.diag(g_up.sqrt())
            G_dn = torch.diag(me.clamp_min(1e-30).sqrt() / me.clamp_min(1e-30).sqrt().mean())
            meta = dict(layer=L, expert=E, recipe="fisher", n_routed=n_tot, n_routed_used=n, n_fisher=nf,
                        fisher_used=fisher_used, routed_mult=mult, n_ctx=int(xc.shape[0]), ctx_mult=m, cp2=cp2,
                        ess=float(sw_r.sum() ** 2 / sw_r.square().sum()) if n else 0.0,
                        kappa_cv=float(kappa2.sqrt().std() / kappa2.sqrt().mean()), shrink=shrink)
            return dict(H=[Hx, Ha], G=[G_up, G_dn], meta=meta)

    return FisherStats
