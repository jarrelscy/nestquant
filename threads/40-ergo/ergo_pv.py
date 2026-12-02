"""T40 PV-tune: continuous post-tuning of one Ergo NestQuant expert (port of threads/27-pv-tune/nq27_tune.py).

Trainable (fp16 in the artifact; codes, tree, shapes, dtypes unchanged -> layout_check):
  per projection p in (up, down) and level l in {2 (base plane), 4 (p4 plane)}: suh_l [in], svh_l [out]
  low-rank plane (r > 0): V [r, in], U2 [r, out], U4 [r, out]   (Ergo: up and down each have their own V)
Decode model (nq_decode.dense_from_rotated + apply_ocol, fp32 here, fp16 in the decoder):
  W_{p,l} = (su_l * Had Q_l Had * sv_l)^T + U2^T V (+ U4^T V at l = 4)
Expert model: y = W_d relu(W_u x)^2, out = s_e * y / rms(y)   (teacher = native MXFP4 experts, bf16 GEMMs as the model)
Objective = the layer-visible error of the encode (ergo_stats / pilot "rel_down"): every output channel scaled by
  gout / rho_t (gout = |s_e * post_ffn_w * sigmoid(ffn_gate)|, rho_t = rms of the token's MLP output), router weight p^2:
  err_l = sum_t p_t^2 |g (out_l - out_T) / rho_t|^2 / sum_t p_t^2 |g out_T / rho_t|^2
  loss  = a err_2 / err_2(0) + (1 - a) err_4 / err_4(0) + gamma * (same on non-routed context rows, weight 1)
  (T27 robust recipe: level-normalised, row weights capped at the cap_q energy quantile, gamma = 1 forced regulariser,
  Adam + warmup + cosine, early stop on held-out FIT windows (window % 10 == 0); the val windows are never used.)
"""
import copy, math, time
import numpy as np
import torch

import nqe
D = nqe.D
PROJ = nqe.PROJ


def had(n, dev):
    from exllamav3.modules.quant.exl3_lib import quantize as Qm
    return Qm.get_hadamard_dt(n, dev, torch.float32, 1 / math.sqrt(n))


def rotB(Q, dev):
    Hh = had(128, dev)
    k, n = Q.shape
    X = (Hh @ Q.float().view(-1, 128, n)).view(k, n)
    return (X.view(k, -1, 128) @ Hh).view(k, n)


class ExpertParams(torch.nn.Module):
    def __init__(self, art, dev, tune=("su", "sv", "U", "V")):
        super().__init__()
        self.B, self.s0, self.lr0 = {}, {}, {}
        for p in PROJ:
            P = art[p]
            rot = D.rotated_levels(P, dev)
            for l in (2, 4):
                pl = P[D.SCALE_PLANE[l]]
                self.B[p, l] = rotB(rot[l], dev)
                self.s0[p, l] = (pl["suh"].to(dev).float(), pl["svh"].to(dev).float())
                self.register_parameter(f"a_{p}{l}", torch.nn.Parameter(torch.zeros_like(self.s0[p, l][0]), requires_grad="su" in tune))
                self.register_parameter(f"b_{p}{l}", torch.nn.Parameter(torch.zeros_like(self.s0[p, l][1]), requires_grad="sv" in tune))
            del rot
            lr = P["base"].get("lr")
            if lr is not None and lr["V"].shape[0] > 0:
                V, U2, U4 = lr["V"].to(dev).float(), lr["U2"].to(dev).float(), P["p4"]["lr"]["U4"].to(dev).float()
                rms = lambda t: t.square().mean(1, keepdim=True).sqrt().clamp_min(1e-8)
                self.lr0[p] = dict(V=V, U2=U2, U4=U4, sV=rms(V), sU2=rms(U2), sU4=rms(U4))
                for n, t in (("u2", U2), ("u4", U4)):
                    self.register_parameter(f"{n}_{p}", torch.nn.Parameter(torch.zeros_like(t), requires_grad="U" in tune))
                self.register_parameter(f"v_{p}", torch.nn.Parameter(torch.zeros_like(V), requires_grad="V" in tune))

    def scales(self, p, l):
        su0, sv0 = self.s0[p, l]
        return su0 * (1 + getattr(self, f"a_{p}{l}")), sv0 * (1 + getattr(self, f"b_{p}{l}"))

    def lr(self, p):
        if p not in self.lr0:
            return None
        z = self.lr0[p]
        return (z["V"] + z["sV"] * getattr(self, f"v_{p}"), z["U2"] + z["sU2"] * getattr(self, f"u2_{p}"),
                z["U4"] + z["sU4"] * getattr(self, f"u4_{p}"))

    def W(self, p, l):
        su, sv = self.scales(p, l)
        W = (su[:, None] * self.B[p, l] * sv[None, :]).T
        z = self.lr(p)
        if z is not None:
            V, U2, U4 = z
            W = W + U2.T @ V
            if l == 4:
                W = W + U4.T @ V
        return W

    def weights(self, l):
        return [self.W(p, l) for p in PROJ]

    @torch.no_grad()
    def write(self, art):
        new = copy.deepcopy(art)
        for p in PROJ:
            for l in (2, 4):
                su, sv = self.scales(p, l)
                pl = new[p][D.SCALE_PLANE[l]]
                pl["suh"] = su.half().cpu(); pl["svh"] = sv.half().cpu()
            z = self.lr(p)
            if z is not None:
                V, U2, U4 = z
                new[p]["base"]["lr"]["V"] = V.half().cpu()
                new[p]["base"]["lr"]["U2"] = U2.half().cpu()
                new[p]["p4"]["lr"]["U4"] = U4.half().cpu()
        return new


def layout_check(a, b, path=""):
    TUNED = ("suh", "svh", "V", "U2", "U4")
    if isinstance(a, dict):
        assert set(a) == set(b), (path, set(a) ^ set(b))
        for k in a:
            layout_check(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            layout_check(x, y, f"{path}[{i}]")
    elif torch.is_tensor(a):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        if path.split("/")[-1] not in TUNED:
            assert torch.equal(a, b), path
    else:
        assert a == b, path


def out_student(x, W, s):
    Wu, Wd = W
    y = torch.relu(x @ Wu.T).square() @ Wd.T
    return s * y / y.square().mean(-1, keepdim=True).add(1e-24).sqrt()


@torch.no_grad()
def out_teacher(x, T16, s):
    Wu, Wd = T16
    y = (torch.relu(x @ Wu.T).square() @ Wd.T).float()
    return s * y / y.square().mean(-1, keepdim=True).add(1e-24).sqrt()


@torch.no_grad()
def errs(x, w, rho, T16, s, g, Ws, batch=4096):
    """relative (not squared) layer-visible error per weight set; w = row weight (p^2 or 1)."""
    num = {k: 0. for k in Ws}; den = 0.
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]; sc = (g[None] / rho[i:i + batch, None]); wb = w[i:i + batch].double()
        oT = out_teacher(xb, T16, s) * sc
        den += float((oT.double().square().sum(-1) * wb).sum())
        for k, W in Ws.items():
            num[k] += float(((out_student(xb.float(), W, s) * sc - oT).double().square().sum(-1) * wb).sum())
    return {k: (v / max(den, 1e-300)) ** .5 for k, v in num.items()}


def tune(art, teacher, d, s, g, *, a=0.5, steps=500, lr=3e-3, batch=4096, eval_every=25, patience=6, warmup=25,
         cap_q=0.99, gamma=1.0, fbatch=1024, dev="cuda", seed=0, log=print, tf32=True):
    """d: dict(xt, pt, rt [train routed], xh, ph, rh [held routed], ft, frt, fh, frh [context rows train/held])."""
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.manual_seed(seed)
    M = ExpertParams(art, dev)
    T16 = [t.to(dev, torch.bfloat16) for t in teacher]
    params = [q for q in M.parameters() if q.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1., (st + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(st, steps) / steps)))
    ntr = len(d["xt"])
    with torch.no_grad():
        en = []
        for i in range(0, ntr, batch):
            sc = g[None] / d["rt"][i:i + batch, None]
            en.append((out_teacher(d["xt"][i:i + batch], T16, s) * sc).double().square().sum(-1) * d["pt"][i:i + batch].double().square())
        en = torch.cat(en)
        den_b = float(en.sum()) / ntr
        cw = (en.float().quantile(cap_q) / en.float()).clamp(max=1.).float() if cap_q else torch.ones(ntr, device=dev)
        ess = float(en.sum() ** 2 / en.square().sum())
        nf = len(d["ft"])
        fden_b = sum(float((out_teacher(d["ft"][i:i + 4096], T16, s) * (g[None] / d["frt"][i:i + 4096, None])).double().square().sum())
                     for i in range(0, nf, 4096)) / nf
    ones_h = torch.ones(len(d["fh"]), device=dev)
    ph2 = d["ph"].square()

    def held():
        W = {2: M.weights(2), 4: M.weights(4)}
        e = errs(d["xh"], ph2, d["rh"], T16, s, g, W)
        f = errs(d["fh"], ones_h, d["frh"], T16, s, g, W)
        return {2: e[2], 4: e[4], "f2": f[2], "f4": f[4]}
    with torch.no_grad():
        e0 = held()
    n2 = {l: max(e0[l] ** 2, 1e-12) for l in (2, 4)}; fn2 = {l: max(e0[f"f{l}"] ** 2, 1e-12) for l in (2, 4)}
    J = lambda e: a * e[2] ** 2 / n2[2] + (1 - a) * e[4] ** 2 / n2[4] + gamma * (a * e["f2"] ** 2 / fn2[2] + (1 - a) * e["f4"] ** 2 / fn2[4])
    best = dict(step=0, j=J(e0), e=e0, state={k: v.detach().clone() for k, v in M.state_dict().items()})
    gen = torch.Generator(device=dev).manual_seed(seed)
    bad = 0; t0 = time.time(); hist = []
    for step in range(1, steps + 1):
        i = torch.randint(0, ntr, (batch,), device=dev, generator=gen)
        xb = d["xt"][i]; sc = g[None] / d["rt"][i, None]; w = d["pt"][i].square() * cw[i]
        fi = torch.randint(0, nf, (fbatch,), device=dev, generator=gen)
        fb = d["ft"][fi]; fsc = g[None] / d["frt"][fi, None]
        with torch.no_grad():
            oT = out_teacher(xb, T16, s) * sc
            foT = out_teacher(fb, T16, s) * fsc
        loss = 0.
        for l, wl in ((2, a), (4, 1 - a)):
            W = M.weights(l)
            e = ((out_student(xb.float(), W, s) * sc - oT).square().sum(-1) * w).mean() / den_b
            ef = (out_student(fb.float(), W, s) * fsc - foT).square().sum(-1).mean() / fden_b
            loss = loss + wl * e / n2[l] + gamma * wl * ef / fn2[l]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                e = held()
            j = J(e)
            hist.append(dict(step=step, L2=e[2], L4=e[4], f2=e["f2"], f4=e["f4"], j=j))
            if j < best["j"]:
                best = dict(step=step, j=j, e=e, state={k: v.detach().clone() for k, v in M.state_dict().items()}); bad = 0
            else:
                bad += 1
            if bad >= patience:
                break
    M.load_state_dict(best["state"])
    log(f"  held L2 {100*e0[2]:.3f}->{100*best['e'][2]:.3f} L4 {100*e0[4]:.3f}->{100*best['e'][4]:.3f} "
        f"F2 {100*e0['f2']:.3f}->{100*best['e']['f2']:.3f} F4 {100*e0['f4']:.3f}->{100*best['e']['f4']:.3f} "
        f"best@{best['step']} ({time.time()-t0:.0f}s)")
    return M, dict(best_step=best["step"], held0={str(k): v for k, v in e0.items()},
                   held_best={str(k): v for k, v in best["e"].items()}, hist=hist, n_train=ntr, n_hold=len(d["xh"]),
                   energy_ess=ess, time=time.time() - t0, a=a, gamma=gamma, cap_q=cap_q, steps=steps, lr=lr)
