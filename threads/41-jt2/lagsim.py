"""jt2: delivered (not just planned) salience under a single-server promotion streamer, per rank (2026-12-07).
Plans = sim.replay of refresh-aligned jT scores (jtscore --ntok 2048, G 4) on all holdout chains, all 63 layers, nhot 55,
cap 12, PROTECT grace. Refresh b happens at t_b = b * dt (dt = G tokens / tok_s); its plan diff goes to ONE streamer shared by
all layers (one per rank, as ergo_nq.Streamer). Service per promotion: RAM-tier hit h ms, miss m ms (hit rate p); demotion d ms;
a promotion of an expert demoted earlier cannot start before that demotion is applied (next decode step: + step ms).
Modes: fifo = live Streamer (each refresh's diff queued, downs then ups in layer order, superseded items still run);
       coal = coalesce: whenever the streamer is free it syncs toward the LATEST plan (downs first, then ups by score desc, one
       group of 16 at a time), so superseded promotions are never issued.
Metrics (pooled salience, delta_abs, first --ntok tokens): planned = the plan; live-style resident = plan state at the END of
each refresh interval x the interval's salience (what the server log prints); delivered = time-weighted residency.
  python lagsim.py --scores jtL_G4 --hm 1,2 --modes fifo,coal
"""
import argparse, os, sys, heapq
from multiprocessing import Pool
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim

ap = argparse.ArgumentParser(); ap.add_argument("--scores", default="jtL_G4"); ap.add_argument("--G", type=int, default=4)
ap.add_argument("--hm", default="1,2"); ap.add_argument("--modes", default="fifo,coal"); ap.add_argument("--nhot", type=int, default=55)
ap.add_argument("--cap", type=int, default=12); ap.add_argument("--grace", type=int, default=16); ap.add_argument("--ntok", type=int, default=2048)
ap.add_argument("--toks", type=float, default=88.0); ap.add_argument("--step_ms", type=float, default=27.0)
ap.add_argument("--hit", type=float, default=0.25); ap.add_argument("--miss", type=float, default=1.2); ap.add_argument("--p", type=float, default=0.23)
ap.add_argument("--down", type=float, default=0.05); ap.add_argument("--group", type=int, default=16)
ap.add_argument("--coal_order", default="score", help="score | layer (coal mode promotion order)")
a = ap.parse_args()
NL, NE = 63, 256


def plan_layer(args):
    L, hm = args
    torch.set_num_threads(1)
    prior, _ = sim.prior_sal(L); d = sim.blocks(L, a.G)
    S = torch.from_numpy(np.load(f"/data/Jarrel/ergo-nq/pred/jt2/{a.scores}/L{L}.npy")).float() + 1e-6 * torch.exp(prior)[None]
    st = torch.zeros(NE, dtype=torch.bool); st[torch.topk(prior, a.nhot).indices] = True
    R, _ = sim.replay(S, d["chain"], d["pos"], st, a.nhot, hm, a.cap, None, 0.0, a.grace, d["cnt"])
    return R.numpy(), S.numpy().astype(np.float16), d["sala"].numpy().astype(np.float32), d["chain"].numpy(), d["pos"].numpy()


def run_chain(R, S, sal, mode, rng):
    """R [nb, NL, NE] plan serving each block; returns (planned, live-style, delivered) hot salience sums and total"""
    nb = R.shape[0]; dt = a.G / a.toks * 1000.0
    res = R[0].copy()                               # landed state (block 0 = static set, loaded at boot)
    land = np.zeros((NL, NE))                       # landing time of the current residency (for time weighting)
    demoted_at = np.full((NL, NE), -1e9)
    t_free = 0.0; queue = []                        # fifo items: (t_arrive, downs, ups)
    planned = live = deliv = tot = 0.0
    cur_plan = R[0]
    for b in range(1, nb):
        t0 = b * dt                                 # plan for block b known at t0 (end of block b-1)
        diff_up = R[b] & ~R[b - 1]; diff_dn = R[b - 1] & ~R[b]
        if mode in ("fifo", "fifoskip", "fifoskipup"):
            ups = list(zip(*np.nonzero(diff_up))); dns = list(zip(*np.nonzero(diff_dn)))
            queue.append((t0, dns, ups))
        cur_plan = R[b]
        t1 = t0 + dt                                # block b is served during [t0, t1)
        # advance the streamer until t1, recording landings
        events = []                                 # (time, l, e, +1 promote / -1 demote)
        if mode in ("fifo", "fifoskip", "fifoskipup"):
            while queue and max(t_free, queue[0][0]) < t1:
                ta, dns, ups = queue.pop(0); t = max(t_free, ta)
                for l, e in dns:
                    if mode == "fifoskip" and cur_plan[l, e]:
                        continue                    # planned again since: keep
                    if res[l, e]:
                        t += a.down; res[l, e] = False; demoted_at[l, e] = t; events.append((t, l, e, -1))
                for l, e in ups:
                    if res[l, e] or (mode in ("fifoskip", "fifoskipup") and not cur_plan[l, e]):
                        continue                    # superseded: not planned any more
                    t = max(t, demoted_at[l, e] + a.step_ms)
                    t += a.hit if rng.random() < a.p else a.miss
                    res[l, e] = True; land[l, e] = t; events.append((t, l, e, 1))
                t_free = t                          # an item runs to completion (may run past t1: residency lands late)
        else:
            t = max(t_free, t0)
            while t < t1:
                dn = res & ~cur_plan; up = cur_plan & ~res
                if not dn.any() and not up.any():
                    break
                for l, e in zip(*np.nonzero(dn)):
                    t += a.down; res[l, e] = False; demoted_at[l, e] = t; events.append((t, l, e, -1))
                li, ei = np.nonzero(up)
                if len(li):
                    o = (np.argsort(-S[b - 1][li, ei].astype(np.float32)) if a.coal_order == "score" else np.arange(len(li)))[:a.group]
                    for j in o:
                        l, e = li[j], ei[j]
                        t = max(t, demoted_at[l, e] + a.step_ms)
                        t += a.hit if rng.random() < a.p else a.miss
                        res[l, e] = True; land[l, e] = t; events.append((t, l, e, 1))
            t_free = max(t, t_free)
        # salience of block b under: plan / end-of-interval residency / time-weighted residency
        sb = sal[b]; tot += sb.sum(); planned += (sb * R[b]).sum(); live += (sb * res).sum()
        frac = res.astype(np.float64)               # residency at t1, corrected for in-interval changes
        for (te, l, e, s_) in events:
            if t0 <= te < t1:
                f = (t1 - te) / dt
                frac[l, e] = f if s_ > 0 else 1.0 - f
            elif te >= t1:                          # changes landing after the interval: state during block = previous
                frac[l, e] = 0.0 if s_ > 0 else 1.0
        deliv += (sb * frac).sum()
        for (te, l, e, s_) in events:               # only events up to t1 define the state used next block
            pass
    return planned, live, deliv, tot


for hm in [float(x) for x in a.hm.split(",")]:
    with Pool(12) as P:
        out = P.map(plan_layer, [(L, hm) for L in range(1, 64)])
    R = np.stack([o[0] for o in out], 1); S = np.stack([o[1] for o in out], 1); sal = np.stack([o[2] for o in out], 1)
    chain, pos = out[0][3], out[0][4]
    for mode in a.modes.split(","):
        rng = np.random.default_rng(0); acc = np.zeros(4); swaps = 0; ntok = 0
        for c in np.unique(chain):
            ix = np.nonzero((chain == c) & (pos * a.G < a.ntok))[0]
            if len(ix) < 2:
                continue
            r = run_chain(R[ix], S[ix], sal[ix], mode, rng); acc += r
            swaps += (R[ix][1:] & ~R[ix][:-1]).sum(); ntok += len(ix) * a.G
        print(f"hm {hm} {mode}: planned {100 * acc[0] / acc[3]:.2f}  live-style resident {100 * acc[1] / acc[3]:.2f}  "
              f"delivered (time-weighted) {100 * acc[2] / acc[3]:.2f}  | planned swaps {swaps / NL / ntok:.3f}/layer/token", flush=True)
