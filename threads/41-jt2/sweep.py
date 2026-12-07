"""jt2 selection-policy sweep on precomputed predictor scores (per 16-token block, holdout) with sim.py.

Arm spec (comma-free, ';'-separated list via --arms):  key=val/key=val...
  src = jt | orc | ema | mix | static | file:<dir>  (file = scores dir like pred/jt/scores, rows.json aligned to blk16 holdout)
  G = refresh interval tokens (default 16); slots (53); res = reserve (3); cap (3); hm (0.5); nfix (0); tau (0); grace (0)
  hl = EMA half-life in tokens (64); mix = weight of the predictor share (0.75); J/dec = oracle lookahead blocks / decay
  stale = 1: predictor scores at G < 16 use the last complete 16-token block (servable); scoring at G-token alignments
          needs scores computed there (src=file with G-aligned rows: rows_G.json).
  python sweep.py --arms "src=jt/cap=3;src=jt/cap=6" --out res.json
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim

JT = "/data/Jarrel/ergo-nq/pred/jt/scores"
DEF = dict(src="jt", G=16, slots=53, res=3, cap=3, hm=0.5, nfix=0, tau=0.0, grace=0, hl=64.0, mix=0.75, J=4, dec=0.7, pnorm=1)


def parse(s):
    a = dict(DEF); a["name"] = s
    for kv in s.split("/"):
        k, v = kv.split("=", 1)
        a[k] = v if k == "src" else (type(DEF[k])(float(v)) if k in DEF and not isinstance(DEF[k], str) else v)
    return a


def ema_scores(x, chain, pos, G, hl):
    """EMA of per-block x with half-life hl tokens, value at the end of each block (causal)"""
    a = 0.5 ** (G / hl); e = torch.zeros_like(x)
    for p in range(int(pos.max()) + 1):
        ix = torch.nonzero(pos == p)[:, 0]
        prev = e[ix - 1] if p else torch.zeros_like(x[ix])
        e[ix] = a * prev + (1 - a) * x[ix]
    return e


def share(x):
    return x / x.sum(1, keepdim=True).clamp_min(1e-30)


_C = {}


def load_scores(path, L, d16):
    k = (path, L)
    if k not in _C:
        rows = json.load(open(f"{path}/rows.json"))["rows"]
        S = torch.from_numpy(np.load(f"{path}/L{L}.npy")).float()
        assert S.shape[0] == d16["cnt"].shape[0], (S.shape, d16["cnt"].shape)
        _C[k] = S
    return _C[k]


def pred_at(Sp, d16, d):
    """predictor scores Sp (one row per 16-block of d16) mapped to G-blocks of d: the last complete 16-block at each block end"""
    G = d["G"]
    if G == 16:
        return Sp
    key16 = {(int(c), int(p)): i for i, (c, p) in enumerate(zip(d16["chain"], d16["pos"]))}
    out = torch.zeros(d["cnt"].shape[0], sim.NE); have = torch.zeros(d["cnt"].shape[0], dtype=torch.bool)
    for i, (c, p) in enumerate(zip(d["chain"].tolist(), d["pos"].tolist())):
        end = (p + 1) * G; b16 = end // 16 - 1
        j = key16.get((c, b16))
        if j is not None:
            out[i] = Sp[j]; have[i] = True
    return out, have


def run_layer(args):
    L, arms = args
    torch.set_num_threads(1)
    prior, salprior = sim.prior_sal(L)
    D = {}
    res = {}
    for a in arms:
        G = a["G"]
        if G not in D:
            D[G] = sim.blocks(L, G)
        if 16 not in D:
            D[16] = sim.blocks(L, 16)
        d, d16 = D[G], D[16]
        H = a["slots"] - a["res"]
        pe = 1e-6 * torch.exp(prior)[None]
        src = a["src"]
        if src in ("jt", "mix") or src.startswith("file:"):
            path = JT if src in ("jt", "mix") else src[5:].split("|")[0]
            if a.get("pf") and src in ("jt", "mix"):
                path = a["pf"]
            Sp = load_scores(path, L, d16)
            if G != 16:
                Sp, have = pred_at(Sp, d16, d)
            else:
                have = torch.ones(Sp.shape[0], dtype=torch.bool)
        if src == "jt" or src.startswith("file:"):
            S = Sp + pe
        elif src == "mix":
            e = ema_scores(d["salf"], d["chain"], d["pos"], G, a["hl"])
            S = a["mix"] * share(Sp) * have[:, None] + (1 - a["mix"] * have[:, None].float()) * share(e) + pe
        elif src == "ema":
            S = share(ema_scores(d["salf"], d["chain"], d["pos"], G, a["hl"])) + pe
        elif src == "emacnt":
            S = share(ema_scores(d["cnt"], d["chain"], d["pos"], G, a["hl"])) + pe
        elif src == "orc":
            x = d["salf"] / d["salf"].sum(1).mean() * 16; acc = torch.zeros_like(x); ch = d["chain"]
            for j in range(1, a["J"] + 1):
                ok = torch.zeros(len(ch), dtype=torch.bool); ok[:-j] = ch[j:] == ch[:-j]
                acc[:-j] += torch.where(ok[:-j, None], x[j:], torch.zeros_like(x[j:])) * a["dec"] ** (j - 1)
            S = acc + pe
        elif src.startswith("fileG:"):              # G-aligned scores (jtscore.py / tokjt.py), rows = sim.blocks(L, G)
            Sg = torch.from_numpy(np.load(f"/data/Jarrel/ergo-nq/pred/jt2/{src[6:]}/L{L}.npy")).float()
            assert Sg.shape[0] == d["cnt"].shape[0], (Sg.shape, d["cnt"].shape)
            if a.get("b"):                          # ensemble: (1 - wb) share(A) + wb share(B), B = another G-aligned dir
                Sb = torch.from_numpy(np.load(f"/data/Jarrel/ergo-nq/pred/jt2/{a['b']}/L{L}.npy")).float(); wb = float(a["wb"])
                Sg = (1 - wb) * share(Sg) + wb * share(Sb)
            if a.get("emix"):
                e = ema_scores(d["salf"], d["chain"], d["pos"], G, a["hl"]); m = float(a["emix"])
                S = m * share(Sg) + (1 - m) * share(e) + pe
            else:
                S = Sg + pe
        elif src == "static":
            S = pe.expand(d["cnt"].shape[0], -1).clone()
        else:
            raise ValueError(src)
        fixed = None
        static = torch.zeros(sim.NE, dtype=torch.bool); static[torch.topk(prior, H).indices] = True
        if a["nfix"]:
            fixed = torch.zeros(sim.NE, dtype=torch.bool); fixed[torch.topk(salprior, a["nfix"]).indices] = True
            rest = torch.where(fixed, torch.full_like(prior, -1e9), prior)
            static = fixed.clone(); static[torch.topk(rest, H - a["nfix"]).indices] = True
        R, ups = sim.replay(S, d["chain"], d["pos"], static, H, a["hm"], a["cap"], fixed, a["tau"], a["grace"], d["cnt"])
        res[a["name"]] = sim.metrics(d, R, ups)
    return L, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=16); ap.add_argument("--layers", default="1-63")
    a = ap.parse_args()
    arms = [parse(s) for s in a.arms.split(";") if s]
    lo, hi = map(int, a.layers.split("-"))
    t0 = time.time()
    with Pool(a.procs) as p:
        res = p.map(run_layer, [(L, arms) for L in range(lo, hi + 1)], chunksize=1)
    out = {}
    for arm in arms:
        s = sim.summarize([r[arm["name"]] for _, r in res]); out[arm["name"]] = s
        print(f"{arm['name']:60s} psal48 {s['first']['psal']:6.2f} cnt48 {s['first']['cnt']:6.2f} lsal48 {s['first']['lsal']:6.2f} | "
              f"psal_all {s['all']['psal']:6.2f} | sw/L/tok {s['swt_first']:.4f} (all {s['swt_all']:.4f})", flush=True)
    old = json.load(open(a.out)) if os.path.exists(a.out) else {}
    old.update(out); json.dump(old, open(a.out, "w"), indent=1)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
