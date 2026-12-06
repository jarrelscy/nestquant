"""[T41 base2 copy of the main-worktree threads/40-ergo/ftp_eval.py (12-06 sha256 c4db332f..., incl. the uncommitted
--fp32/--wins/--extra work of the KL-isolation agent) + one new --extra form: proj:<arm>:<lv>:<up|down>.
Run with PYTHONPATH=/data/Jarrel/ergo-nq/nq/threads/40-ergo so ergo_model (fp32 PARTS) etc. come from that worktree.]

T40 full-depth single-layer gate (T35 nq35_ftp style): native layers before L (exact: the capture's val-row MLP input
x and residual h at layer L), layer L's routed experts from an arm, native layers L+1..63 + head after, lockstep.

    python ftp_eval.py --layer 33 --arms base=/pool/jarrelscy/ergo-nq-work,pv=/pool/jarrelscy/ergo-nq-pv [--levels 2,4]

Arms: native (MXFP4 experts at L, recomputed from the same bf16 h, so every comparison is exactly paired) and, per
artifact dir and level, all 256 experts of L decoded at that level.  64 val windows (131K tokens, never used in
calibration or tuning).
Reported per arm vs native:
  KL(native || arm) of the next-token distribution at the output (full 262K vocab), mean over scored tokens and
  per window; paired differences between arms (e.g. pv - base) as mean +- SE over the 64 windows.
  downstream routing at L+1, L+2, L+4, L+8, 63: top-8 overlap |S_arm & S_nat| / 8 and KL between the renormalised
  router score distributions (sigmoid scores / sum), mean over tokens.
"""
import argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F
import nqe
nqe.D.PATTERNS.setdefault(1.0, (1, 0x0000))   # T41: base 1.0 (AS/ASP early layers) for the decoder widths
import ergo_src as S
import ergo_model as M
import ergo_stats as ST

SEQ = 2048


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--arms", required=True, help="name=work_dir,...")
    ap.add_argument("--levels", default="2,4")
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--corpus", default="/data/Jarrel/ergo-nq/corpus")
    ap.add_argument("--out", required=True)
    ap.add_argument("--moe-windows", type=int, default=8, help="windows per layer-L MoE call (64 = decode each expert once)")
    ap.add_argument("--extra", default="", help="diagnostic arms: ident | half:<arm>:<lv> | noise:<arm>:<lv> (comma list)")
    ap.add_argument("--werr", action="store_true", help="record per-expert rel weight error vs native for quant arms")
    ap.add_argument("--wins", default="", help="subset of val windows (indices into the 64), comma list")
    ap.add_argument("--fp32", default="", help="downstream layers + head in fp32 for these parts (attn,router,expert,shared,head; "
                    "all = every part); arms x_bf16* stay bf16 downstream")
    ap.add_argument("--curve", action="store_true", help="per downstream layer |H_arm - H_ref| / |H_ref| (ref = native, or x_bf16nat for x_bf16* arms)")
    ap.add_argument("--tokstats", action="store_true", help="per-token KL stats (tail share, by segment position)")
    a = ap.parse_args()
    L = a.layer
    dev = "cuda"
    src = S.Source(); st = ST.ErgoStats(a.cap)
    seg = np.load(f"{a.corpus}/seg.npy", mmap_mode="r"); pos_ = np.load(f"{a.corpus}/pos.npy", mmap_mode="r")
    tok = np.load(f"{a.corpus}/tokens.npy", mmap_mode="r")
    # val windows of both ranks, in rank row order
    H0, X0, wins = [], [], []
    for r, rk in enumerate(st.ranks):
        nf = rk["n_fit_windows"]; w = rk["windows"][nf:]
        wins += w
        rows = np.arange(nf * SEQ, rk["T"])
        X0.append(st.rows_x(L, r, rows))
        hv = np.fromfile(f"{a.cap}/L{L}/r{r}.hval.bf16", np.int16).reshape(-1, M.HID)
        H0.append(torch.from_numpy(hv).to(dev).view(torch.bfloat16).float())
    wins = np.array(wins); W = len(wins)
    h0 = torch.cat(H0).view(W, SEQ, M.HID); x0 = torch.cat(X0)
    if a.wins:
        sel_ = [int(i) for i in a.wins.split(",")]
        h0 = h0[sel_].contiguous(); x0 = x0.view(W, SEQ, M.HID)[sel_].reshape(-1, M.HID).contiguous()
        wins = wins[sel_]; W = len(wins)
    FP = {"attn", "router", "expert", "shared", "head"} if a.fp32 == "all" else set(filter(None, a.fp32.split(",")))
    M.PARTS = set()
    segt = torch.from_numpy(np.ascontiguousarray(seg[wins])).to(dev); post = torch.from_numpy(np.ascontiguousarray(pos_[wins])).to(dev)
    tokt = torch.from_numpy(np.ascontiguousarray(tok[wins])).to(dev).long()
    lay = M.Layer(src, L, dev)
    arms = {"native": None}
    for spec in a.arms.split(","):
        name, d = spec.split("=")
        for lv in map(int, filter(lambda s_: s_ not in ("", "none"), a.levels.split(","))):
            arms[f"{name}.L{lv}"] = (d, lv)
    # layer L FFN per arm (native routing: same x -> same routes)
    for spec in filter(None, a.extra.split(",")):
        k = spec.split(":")
        if k[0] == "ident":
            arms["x_ident.Lnat"] = ("ident",)
        elif k[0] == "hnoise":                    # hnoise:<f>  native layer, then h_out *= (1 + f * N(0,1)) elementwise (fp32)
            arms[f"x_hnoise{k[1]}.Lnat"] = ("hnoise", float(k[1]))
        elif k[0] == "bf16hnoise":                # same, downstream kept bf16 when --fp32 is set
            arms[f"x_bf16hnoise{k[1]}.Lnat"] = ("hnoise", float(k[1]))
        elif k[0] == "bf16nat":                   # native, downstream kept bf16 when --fp32 is set
            arms["x_bf16nat.Lnat"] = ("bf16nat",)
        else:
            dd = dict(s_.split("=") for s_ in a.arms.split(","))[k[1]]
            if k[0] == "proj":                    # proj:<arm>:<lv>:<up|down>  that projection at lv, the other native (T41)
                arms[f"x_proj{k[3]}.L{k[2]}"] = ("proj", dd, int(k[2]), k[3])
            elif k[0] == "scale":                 # scale:<arm>:<lv>:<f>  W = W_nat + f * (W_lv - W_nat)
                arms[f"x_scale{k[3]}.L{k[2]}"] = ("scale", dd, int(k[2]), float(k[3]))
            else:
                arms[f"x_{k[0]}.L{k[2]}"] = (k[0], dd, int(k[2]))
    ids, p = M.route(lay, x0)
    werr = {}

    def nat(e, dt=torch.float32):
        P = lay.packed
        return (S.dequant_fast(P["up_proj"][e], P["up_proj_scale"][e], dt),
                S.dequant_fast(P["down_proj"][e], P["down_proj_scale"][e], dt))

    def qdec(d, lv, e):
        art = torch.load(f"{d}/L{L}/experts/E{e}.pt", weights_only=False, map_location="cpu")
        return nqe.decode_expert(art, lv)
    H = {}
    ZN, local = [], {}
    t0 = time.time()
    for name, spec in arms.items():
        if spec is None:
            lay.override = None
        elif spec[0] in ("hnoise", "bf16nat"):
            lay.override = None
        elif spec[0] == "ident":                  # native weights through the override (quant-arm) path
            lay.override = lambda e: tuple(w.to(torch.bfloat16) for w in nat(e))
        elif spec[0] == "proj":                   # T41: one projection quantized, the other native
            _, d, lv, pj = spec
            pi = ("up", "down").index(pj)

            def ov(e, d=d, lv=lv, pi=pi):
                wn = nat(e); wq = qdec(d, lv, e)
                return tuple((wq[i].to(wn[i].device, torch.float32) if i == pi else wn[i]).to(torch.bfloat16) for i in range(2))
            lay.override = ov
        elif spec[0] in ("half", "noise", "scale"):
            kind, d, lv = spec[:3]; fr = 0.5 if kind == "half" else (spec[3] if kind == "scale" else 1.0)
            gen = torch.Generator(device=dev); gen.manual_seed(1234)

            def ov(e, d=d, lv=lv, kind=kind, name=name, gen=gen, fr=fr):
                out = []
                for wn, wq in zip(nat(e), qdec(d, lv, e)):
                    wq = wq.to(wn.device, torch.float32); dlt = wq - wn
                    if kind in ("half", "scale"):
                        w = wn + fr * dlt
                    else:                         # isotropic noise with the same Frobenius norm as the L error
                        z = torch.randn(wn.shape, generator=gen, device=wn.device)
                        w = wn + z * (dlt.norm() / z.norm())
                    out.append(w.to(torch.bfloat16))
                return tuple(out)
            lay.override = ov
        else:
            d, lv = spec

            def ov(e, d=d, lv=lv, name=name):
                art = torch.load(f"{d}/L{L}/experts/E{e}.pt", weights_only=False, map_location="cpu")
                Wu, Wd = nqe.decode_expert(art, lv)
                if a.werr:
                    nu, nd = nat(e)
                    werr.setdefault(name, {})[e] = [float((Wu.to(nu.device, torch.float32) - nu).norm() / nu.norm()),
                                                    float((Wd.to(nd.device, torch.float32) - nd).norm() / nd.norm())]
                return Wu.to(torch.bfloat16), Wd.to(torch.bfloat16)
            lay.override = ov
        hs = []
        mw = a.moe_windows
        zsq = [0.0, 0.0]
        for i in range(0, W, mw):
            hb = h0[i:i + mw].reshape(-1, M.HID)
            z, _, _ = M.moe(lay, x0[i * SEQ:(i + mw) * SEQ], ids[i * SEQ:(i + mw) * SEQ], p[i * SEQ:(i + mw) * SEQ])
            hs.append(M.residual_gate(M.rms_norm(z.float(), lay.post_ffn_norm), hb, lay.ffn_gate).view(-1, SEQ, M.HID))
            if name == "native":
                ZN.append(z)
            else:
                zn_ = ZN[i // mw]
                for c in range(0, z.shape[0], 16384):
                    zsq[0] += float((z[c:c + 16384].float() - zn_[c:c + 16384].float()).square().sum())
                    zsq[1] += float(zn_[c:c + 16384].float().square().sum())
            del z
        H[name] = torch.cat(hs)
        if spec is not None and spec[0] == "hnoise":
            g_ = torch.Generator(device=dev); g_.manual_seed(4321)
            for j in range(W):
                H[name][j] *= 1 + spec[1] * torch.randn(H[name][j].shape, generator=g_, device=H[name].device)
        if name != "native":
            dl = sum(float((H[name][j] - H["native"][j]).square().sum()) for j in range(W))
            nl = sum(float(H["native"][j].square().sum()) for j in range(W))
            local[name] = dict(rel_z=(zsq[0] / zsq[1]) ** 0.5, rel_layer=(dl / nl) ** 0.5)
            print(f"  local {name}: {local[name]}", flush=True)
        print(f"layer {L} arm {name} done ({time.time() - t0:.0f}s)", flush=True)
    lay.override = None
    del lay, h0, x0, ZN; torch.cuda.empty_cache()
    probe = sorted({L + 1, L + 2, L + 4, L + 8, 63} & set(range(L + 1, 64)))
    route = {}
    curve = {}
    for Lj in range(L + 1, 64):
        lj = M.Layer(src, Lj, dev)
        rec = {}
        for name in arms:
            M.PARTS = set() if name.startswith("x_bf16") else FP
            hn = []
            for i in range(0, W, 8):
                hb = M.attention_block(lj, H[name][i:i + 8], post[i:i + 8], segt[i:i + 8])
                if Lj in probe:
                    M.PARTS, _pp = set(), M.PARTS
                    x = M.rms_norm(hb.reshape(-1, M.HID), lj.ffn_norm).to(torch.bfloat16)
                    sc = torch.mm(x, lj.router, out_dtype=torch.float32).sigmoid()
                    top = (sc + lj.router_bias).topk(8, -1).indices
                    rec.setdefault(name, []).append((sc / sc.sum(-1, keepdim=True), top))
                    M.PARTS = _pp
                out, _, _, _, _ = M.ffn_block(lj, hb.reshape(-1, M.HID))
                hn.append(out.view(-1, SEQ, M.HID))
            H[name] = torch.cat(hn)
        if a.curve:
            for name in arms:
                if name in ("native", "x_bf16nat.Lnat"):
                    continue
                rf = "x_bf16nat.Lnat" if (name.startswith("x_bf16") and "x_bf16nat.Lnat" in arms) else "native"
                dd_ = sum(float((H[name][j] - H[rf][j]).square().sum()) for j in range(W))
                nn_ = sum(float(H[rf][j].square().sum()) for j in range(W))
                curve.setdefault(name, {})[Lj] = (dd_ / nn_) ** 0.5
            print(f"  curve L{Lj}: " + " ".join(f"{n} {v[Lj]:.3e}" for n, v in curve.items()), flush=True)
        if Lj in probe:
            pn = torch.cat([q for q, _ in rec["native"]]); tn = torch.cat([t for _, t in rec["native"]])
            route[Lj] = {}
            for name in arms:
                if name == "native":
                    continue
                pa = torch.cat([q for q, _ in rec[name]]); ta = torch.cat([t for _, t in rec[name]])
                ov_ = (ta[:, :, None] == tn[:, None, :]).any(-1).float().sum(-1).mean() / 8
                kl = (pn * (pn.clamp_min(1e-30).log() - pa.clamp_min(1e-30).log())).sum(-1).mean()
                route[Lj][name] = dict(top8_overlap=float(ov_), router_kl=float(kl))
            del rec
        del lj; torch.cuda.empty_cache()
        print(f"L{Lj} done ({time.time() - t0:.0f}s)", flush=True)
    norm = src.get("norm.weight").float().to(dev); head = src.get("output.weight").to(dev)
    M.PARTS = set()
    head_f = head.float() if ("head" in FP) else None
    hd_of = lambda n: (head_f if (head_f is not None and not n.startswith("x_bf16")) else head)
    pairs = [("native", n) for n in arms if n != "native"]
    if "x_bf16nat.Lnat" in arms:
        pairs += [("x_bf16nat.Lnat", n) for n in arms if n.startswith("x_bf16") and n != "x_bf16nat.Lnat"]
    pk = lambda r, n: n if r == "native" else f"{n}|ref={r}"
    kl_tok = {pk(r, n): [] for r, n in pairs}
    tokkl = {n: [] for n in kl_tok}
    nll = {n: [] for n in arms}
    for w in range(W):
        t = torch.arange(SEQ, device=dev); nxt = (t + 1).clamp(max=SEQ - 1)
        ok = (t + 1 < SEQ) & (segt[w, t] == segt[w, nxt]) & (segt[w, t] >= 0)
        hn = {}
        for name in arms:
            hd = hd_of(name)
            hn[name] = M.rms_norm(H[name][w], norm).to(hd.dtype)
        ks = {n: 0.0 for n in kl_tok}; ns = {n: 0.0 for n in arms}
        for c in range(0, SEQ, 512):
            o = ok[c:c + 512]; tg = tokt[w, nxt[c:c + 512]][:, None]
            lp = {}
            for name in arms:
                hd = hd_of(name)
                lp[name] = torch.log_softmax(torch.mm(hn[name][c:c + 512], hd.T, out_dtype=torch.float32) if hd.dtype != torch.float32
                                             else torch.mm(hn[name][c:c + 512], hd.T), -1)
                ns[name] += float(-lp[name].gather(1, tg)[o].sum())
            for r, n in pairs:
                kv_ = (lp[r].exp() * (lp[r] - lp[n])).sum(-1)
                key = pk(r, n)
                ks[key] += float(kv_[o].sum())
                if a.tokstats:
                    ii = torch.arange(c, c + 512, device=dev)[o].float()
                    tokkl[key].append(torch.stack([kv_[o], post[w, c:c + 512][o].float(), torch.full_like(ii, float(w)), ii,
                                                   tokt[w, c:c + 512][o].float(), tokt[w, nxt[c:c + 512]][o].float(),
                                                   lp[r].argmax(-1)[o].float(), lp[n].argmax(-1)[o].float()], 1).cpu())
            del lp
        n_ok = int(ok.sum())
        for key in kl_tok:
            kl_tok[key].append((ks[key], n_ok))
        for name in arms:
            nll[name].append(ns[name] / max(n_ok, 1))
    res = dict(layer=L, n_windows=W, n_tokens=sum(n for _, n in next(iter(kl_tok.values()))), route=route,
               nll={n: float(np.mean(v)) for n, v in nll.items()}, kl={}, paired={}, local=local, curve=curve)
    win_kl = {n: np.array([s / max(c, 1) for s, c in v]) for n, v in kl_tok.items()}
    for n, v in kl_tok.items():
        res["kl"][n] = dict(mean=sum(s for s, _ in v) / sum(c for _, c in v), win_mean=float(win_kl[n].mean()),
                            se=float(win_kl[n].std(ddof=1) / np.sqrt(W)))
    names = list(win_kl)
    for x in names:
        for y in names:
            if x < y and x.split(".")[1] == y.split(".")[1]:
                d = win_kl[y] - win_kl[x]
                res["paired"][f"{y} - {x}"] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(W)),
                                                   frac_improved=float((d < 0).mean()))
    for n in win_kl:
        res["kl"][n]["per_window"] = [float(x) for x in win_kl[n]]
    if werr:
        res["werr"] = {n: dict(up_mean=float(np.mean([v[0] for v in d.values()])), down_mean=float(np.mean([v[1] for v in d.values()])),
                               up_max=float(np.max([v[0] for v in d.values()])), down_max=float(np.max([v[1] for v in d.values()])),
                               per_expert=d) for n, d in werr.items()}
    if a.tokstats:
        res["tok"] = {}
        for n, v in tokkl.items():
            t_ = torch.cat(v); k_ = t_[:, 0].double(); ps = t_[:, 1]; tot = max(float(k_.sum()), 1e-30); srt = k_.sort(descending=True).values
            res["tok"][n] = dict(share_top01pct=float(srt[:max(1, len(srt) // 1000)].sum()) / tot,
                                 share_top1pct=float(srt[:max(1, len(srt) // 100)].sum()) / tot,
                                 max=float(srt[0]), median=float(k_.median()),
                                 by_pos={f"{lo}-{hi}": dict(n=int(((ps >= lo) & (ps < hi)).sum()),
                                                            kl=float(k_[(ps >= lo) & (ps < hi)].mean()) if ((ps >= lo) & (ps < hi)).any() else None)
                                         for lo, hi in ((0, 1), (1, 4), (4, 64), (64, 512), (512, 1 << 30))},
                                 top=[dict(kl=float(r_[0]), pos=int(r_[1]), win=int(wins[int(r_[2])]), win_idx=int(r_[2]), row=int(r_[3]),
                                           tok=int(r_[4]), next=int(r_[5]), ref_argmax=int(r_[6]), arm_argmax=int(r_[7]))
                                      for r_ in t_[k_.argsort(descending=True)[:40]].tolist()])
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(dict(kl=res["kl"], paired=res["paired"], nll=res["nll"]), indent=1), flush=True)


if __name__ == "__main__":
    main()
