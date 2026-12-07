"""jt2: decode RAM-tier hit rate for the JT2 policy (refresh every G tokens, refresh-aligned jT) at a fixed tier size.
Promotions = sim.replay plans (nhot, hm, cap, grace) on jtscore G-aligned score dirs. A promotion hits if its expert is in the
layer's tier set (rows per layer = quota). Rankings: prior fill (routing prior ranks [tnhot:], live default), the shipped
tier_decode_jt.json, and JT2 promotion counts on the fit splits (uniform quota, or quota per layer proportional to the
layer's fit promotions, same total). Emits the ranking JSON (+ "_quota") for ERGO_TIER_FILL=decode / ERGO_TIER_QUOTA=decode.
  python tiersim2.py --fit jtL_G4_s0:0,jtL_G4_s1:1 --eval jtL_G4:2 --hm 2,1 --rows 48 --emit /data/Jarrel/ergo-nq/pred/jt2/tier_decode_jt2.json
"""
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim

ap = argparse.ArgumentParser(); ap.add_argument("--fit", required=True); ap.add_argument("--eval", required=True)
ap.add_argument("--hm", default="2,1"); ap.add_argument("--G", type=int, default=4); ap.add_argument("--nhot", type=int, default=55)
ap.add_argument("--cap", type=int, default=12); ap.add_argument("--grace", type=int, default=16); ap.add_argument("--rows", type=int, default=48)
ap.add_argument("--tnhot", type=int, default=44); ap.add_argument("--emit", default=""); ap.add_argument("--emit_hm", type=float, default=2.0)
ap.add_argument("--ntok", type=int, default=2048)
a = ap.parse_args()
NE = 256
SHIP = json.load(open("/data/Jarrel/ergo-nq/livegate/pred/tier_decode_jt.json"))


def promos(L, dd, split, hm):
    prior, _ = sim.prior_sal(L); d = sim.blocks(L, a.G, split)
    S = torch.from_numpy(np.load(f"/data/Jarrel/ergo-nq/pred/jt2/{dd}/L{L}.npy")).float() + 1e-6 * torch.exp(prior)[None]
    st = torch.zeros(NE, dtype=torch.bool); st[torch.topk(prior, a.nhot).indices] = True
    R, _ = sim.replay(S, d["chain"], d["pos"], st, a.nhot, hm, a.cap, None, 0.0, a.grace, d["cnt"])
    ok = torch.zeros(len(R), dtype=torch.bool); ok[1:] = (d["chain"][1:] == d["chain"][:-1]) & (d["pos"][1:] * a.G < a.ntok)
    up = (R[1:] & ~R[:-1]) & ok[1:, None]
    return up.sum(0).numpy().astype(np.float64), prior.numpy()


def layer(args):
    L, hm = args
    torch.set_num_threads(1)
    fit = np.zeros(NE)
    for spec in a.fit.split(","):
        dd, sp = spec.split(":"); f, prior = promos(L, dd, int(sp), hm); fit += f
    dd, sp = a.eval.split(":"); ev, prior = promos(L, dd, int(sp), hm)
    return L, fit, ev, prior


for hm in [float(x) for x in a.hm.split(",")]:
    with Pool(12) as P:
        res = P.map(layer, [(L, hm) for L in range(1, 64)])
    fitt = sum(r[1].sum() for r in res); tot_rows = a.rows * 63
    quota = {}
    raw = np.array([r[1].sum() for r in res]); q = raw / raw.sum() * tot_rows
    qi = np.floor(q).astype(int); rem = tot_rows - qi.sum(); qi[np.argsort(-(q - qi))[:rem]] += 1
    out = {}; hits = {k: 0.0 for k in ("prior", "shipped", "jt2_uniform", "jt2_quota")}; tot = 0.0; rank = {}
    for (L, fit, ev, prior), qL in zip(res, qi):
        tot += ev.sum()
        pr_order = np.argsort(-prior, kind="stable")
        sets = {"prior": pr_order[a.tnhot:a.tnhot + a.rows], "shipped": np.asarray(SHIP[str(L)][:a.rows])}
        rk = np.lexsort((-prior, -fit)); rank[L] = rk
        sets["jt2_uniform"] = rk[:a.rows]; sets["jt2_quota"] = rk[:qL]
        for k, st in sets.items():
            hits[k] += ev[st].sum()
    print(f"hm {hm}: holdout promotions {int(tot)} | " + " | ".join(f"{k} {100 * v / tot:.1f}%" for k, v in hits.items())
          + f" | quota per layer {qi.min()}..{qi.max()}", flush=True)
    if a.emit and hm == a.emit_hm:
        out = {str(L): [int(e) for e in rank[L]] for L in rank}; out["_quota"] = {str(L): int(q_) for L, q_ in zip(range(1, 64), qi)}
        out["_info"] = dict(G=a.G, nhot=a.nhot, hm=hm, cap=a.cap, grace=a.grace, rows=a.rows, fit=a.fit)
        json.dump(out, open(a.emit, "w")); print("emitted", a.emit)
