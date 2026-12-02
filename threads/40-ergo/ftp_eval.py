"""T40 full-depth single-layer gate (T35 nq35_ftp style): native layers before L (exact: the capture's val-row MLP input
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
    segt = torch.from_numpy(np.ascontiguousarray(seg[wins])).to(dev); post = torch.from_numpy(np.ascontiguousarray(pos_[wins])).to(dev)
    tokt = torch.from_numpy(np.ascontiguousarray(tok[wins])).to(dev).long()
    lay = M.Layer(src, L, dev)
    arms = {"native": None}
    for spec in a.arms.split(","):
        name, d = spec.split("=")
        for lv in map(int, a.levels.split(",")):
            arms[f"{name}.L{lv}"] = (d, lv)
    # layer L FFN per arm (native routing: same x -> same routes)
    ids, p = M.route(lay, x0)
    H = {}
    t0 = time.time()
    for name, spec in arms.items():
        if spec is None:
            lay.override = None
        else:
            d, lv = spec

            def ov(e, d=d, lv=lv):
                art = torch.load(f"{d}/L{L}/experts/E{e}.pt", weights_only=False, map_location="cpu")
                Wu, Wd = nqe.decode_expert(art, lv)
                return Wu.to(torch.bfloat16), Wd.to(torch.bfloat16)
            lay.override = ov
        hs = []
        for i in range(0, W, 8):
            hb = h0[i:i + 8].reshape(-1, M.HID)
            z, _, _ = M.moe(lay, x0[i * SEQ:(i + 8) * SEQ], ids[i * SEQ:(i + 8) * SEQ], p[i * SEQ:(i + 8) * SEQ])
            hs.append(M.residual_gate(M.rms_norm(z.float(), lay.post_ffn_norm), hb, lay.ffn_gate).view(-1, SEQ, M.HID))
        H[name] = torch.cat(hs)
        print(f"layer {L} arm {name} done ({time.time() - t0:.0f}s)", flush=True)
    lay.override = None
    del lay, h0, x0; torch.cuda.empty_cache()
    probe = sorted({L + 1, L + 2, L + 4, L + 8, 63} & set(range(L + 1, 64)))
    route = {}
    for Lj in range(L + 1, 64):
        lj = M.Layer(src, Lj, dev)
        rec = {}
        for name in arms:
            hn = []
            for i in range(0, W, 8):
                hb = M.attention_block(lj, H[name][i:i + 8], post[i:i + 8], segt[i:i + 8])
                if Lj in probe:
                    x = M.rms_norm(hb.reshape(-1, M.HID), lj.ffn_norm).to(torch.bfloat16)
                    sc = torch.mm(x, lj.router, out_dtype=torch.float32).sigmoid()
                    top = (sc + lj.router_bias).topk(8, -1).indices
                    rec.setdefault(name, []).append((sc / sc.sum(-1, keepdim=True), top))
                out, _, _, _, _ = M.ffn_block(lj, hb.reshape(-1, M.HID))
                hn.append(out.view(-1, SEQ, M.HID))
            H[name] = torch.cat(hn)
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
    kl_tok = {n: [] for n in arms if n != "native"}
    nll = {n: [] for n in arms}
    for w in range(W):
        t = torch.arange(SEQ, device=dev); nxt = (t + 1).clamp(max=SEQ - 1)
        ok = (t + 1 < SEQ) & (segt[w, t] == segt[w, nxt]) & (segt[w, t] >= 0)
        hn = {name: M.rms_norm(H[name][w], norm).to(torch.bfloat16) for name in arms}
        ks = {n: 0.0 for n in kl_tok}; ns = {n: 0.0 for n in arms}
        for c in range(0, SEQ, 512):
            o = ok[c:c + 512]; tg = tokt[w, nxt[c:c + 512]][:, None]
            ln = torch.log_softmax(torch.mm(hn["native"][c:c + 512], head.T, out_dtype=torch.float32), -1)
            ns["native"] += float(-ln.gather(1, tg)[o].sum())
            for name in kl_tok:
                la = torch.log_softmax(torch.mm(hn[name][c:c + 512], head.T, out_dtype=torch.float32), -1)
                ks[name] += float(((ln.exp() * (ln - la)).sum(-1))[o].sum())
                ns[name] += float(-la.gather(1, tg)[o].sum())
                del la
            del ln
        n_ok = int(ok.sum())
        for name in kl_tok:
            kl_tok[name].append((ks[name], n_ok))
        for name in arms:
            nll[name].append(ns[name] / max(n_ok, 1))
    res = dict(layer=L, n_windows=W, n_tokens=sum(n for _, n in next(iter(kl_tok.values()))), route=route,
               nll={n: float(np.mean(v)) for n, v in nll.items()}, kl={}, paired={})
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
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(dict(kl=res["kl"], paired=res["paired"], nll=res["nll"]), indent=1), flush=True)


if __name__ == "__main__":
    main()
