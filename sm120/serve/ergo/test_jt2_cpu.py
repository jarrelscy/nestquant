"""CPU test of ERGO_JT2 (no GPU, no server), against the offline jt2 evaluation (threads/41-jt2: jtscore.py G 4 scores, sim.replay).
A. JT2Predictor fed 4-token steps (rows = tokens) of holdout chains == jtscore.py refresh-aligned jT scores (G 4).
B. Same with random 1-4 token steps (refresh windows cut steps: interpolated) -> deviation report.
C. Runtime JT2 path (_jt2_landed -> _book -> _jt2_launch -> _jt2_apply -> _select; nhot 53, hm 2, no cap, no bucket) makes the
   SAME hot-set decisions as sim.replay (H 53, hm 2, cap 0) on the offline G-4 scores; coverage on the first 768 tokens.
D. ERGO_PROTECT=16 + bucket 0.25 on the JT2 path: no exception, swaps/layer/token <= bucket rate (+ burst), no protected demotion.
E. Cost per refresh on this CPU: host input build, jT forward (CPU; GPU ~1 ms per bench_pred), _select.
  NQ_HOME=<tree> python test_jt2_cpu.py [--chains 4]
"""
import argparse, importlib.util, json, os, sys, time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--ck", default="/data/Jarrel/ergo-nq/pred/jt/jt_sal.pt")
ap.add_argument("--chains", type=int, default=4); ap.add_argument("--off", default="/data/Jarrel/ergo-nq/pred/jt2/jt_G4")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))


def load(env):
    for k in ("ERGO_JT2", "ERGO_JT2_RATE", "ERGO_PROTECT"):
        os.environ.pop(k, None)
    os.environ.update(ERGO_SALP="1", ERGO_KNOBS="/nonexistent-knobs", **env); os.environ.pop("ERGO_ROUTELOG", None)
    spec = importlib.util.spec_from_file_location("en" + str(len(env)) + str(sorted(env.items())), f"{HERE}/ergo_nq.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


E = load(dict(ERGO_JT2="1", ERGO_JT2_RATE="0"))
NL, NE, L0 = E.NL, E.NE, E.L0
sys.path.insert(0, os.path.join(E.NQ_HOME, "threads", "41-jt2"))
import sim
z = sim.meta()
ids = np.load(f"{sim.TOK}/ids.npy", mmap_mode="r"); p2 = np.load(f"{sim.TOK}/p2.npy", mmap_mode="r")
Zs = np.load("/data/Jarrel/ergo-nq/pred/jt/streams.npz"); PF = Zs["pf"]
ck = torch.load(a.ck, map_location="cpu", weights_only=False)
cpu = torch.device("cpu")
rows_all = np.nonzero((z["split"] == 2) & (z["gen"] == 1))[0]
chains = [c for c in np.unique(z["chain"][rows_all]) if (z["chain"][rows_all] == c).sum() >= 400][:a.chains]
d4 = sim.blocks(1, 4); keys = {(int(c), int(p)): i for i, (c, p) in enumerate(zip(d4["chain"], d4["pos"]))}
OFF = np.stack([np.load(f"{a.off}/L{L}.npy") for L in range(L0, L0 + NL)], 1)      # [nb4, NL, NE]


def step_stats(r0, r1):
    """routes of decoded rows r0..r1-1 -> counts, sum p^2 [NL, NE]"""
    I = np.asarray(ids[r0:r1]).astype(np.int64); Q = np.asarray(p2[r0:r1]).astype(np.float32)
    cn = np.zeros((NL, NE)); q = np.zeros((NL, NE), np.float32)
    for l in range(NL):
        np.add.at(cn[l], I[:, l].ravel(), 1.0); np.add.at(q[l], I[:, l].ravel(), Q[:, l].ravel())
    return cn, q


ok = True
# ---------- A / B ----------
for mode in ("A", "B"):
    worst = 0.0; agree = []; rng = np.random.default_rng(0)
    for c in chains:
        dr = rows_all[z["chain"][rows_all] == c]; n = min(len(dr), 768)
        P = E.JT2Predictor(ck, cpu); P.reset(); P.pf = torch.from_numpy(PF[c]).float(); P.want_pf = False
        t = 0
        while t < n:
            st = 4 if mode == "A" else int(rng.integers(1, 5))
            st = min(st, n - t)
            cn, q = step_stats(dr[t], dr[t] + st); P.push(q, st, st); t += st
            if t % 4 == 0 and t < 768 and (c, t // 4 - 1) in keys:
                S = P.refresh_dev().numpy(); O = OFF[keys[(c, t // 4 - 1)]]
                if O.sum() == 0:
                    continue
                worst = max(worst, float((np.abs(S - O) / np.maximum(np.abs(O), 1e-4)).max()))
                agree.append(np.mean([len(set(np.argsort(-S[l])[:53]) & set(np.argsort(-O[l])[:53])) / 53 for l in range(NL)]))
    print(f"{mode}. JT2Predictor vs offline jtscore G4 ({len(chains)} chains, {len(agree)} refreshes): max rel {worst:.2e}, "
          f"mean top-53 overlap {100 * np.mean(agree):.2f}%")
    if mode == "A":
        ok &= worst < 1e-3


# ---------- C / D ----------
class X:
    stats = {"bytes": 0, "read_t": 0.0}
    def submit(s, ups, downs, pace=True): pass


class Lay:
    def __init__(s): s.slot = {}


def runtime(M, nhot, hm, cap):
    r = M.Runtime.__new__(M.Runtime)
    r.nhot, r.hm, r.hl, r.mode, r.swaps, r.nblk, r.hit = nhot, hm, 4.0, "float", 0, 0, np.zeros(3)
    r.X = X(); r.lay = {L: Lay() for L in range(L0, L0 + NL)}; r.rank = 0
    r.swap_cap = cap; r.ema = torch.zeros(NL, NE)
    if M._PROTECT is not None:
        r.pprom = np.zeros((NL, NE), bool); r.pused = np.zeros((NL, NE), bool); r.page = np.zeros((NL, NE), np.int64); r.pwasted = r.pproms = 0
    r.net = M.make_predictor(a.ck, None, None, cpu); assert isinstance(r.net, M.JT2Predictor)
    r._jt2_init(); return r


prior = torch.stack([sim.prior_sal(L)[0] for L in range(L0, L0 + NL)])
for c in chains:
    dr = rows_all[z["chain"][rows_all] == c]; n = min(len(dr), 768)
    r = runtime(E, 53, 2.0, 256)
    r.hot = np.zeros((NL, NE), bool)
    for l in range(NL):
        r.hot[l, torch.topk(prior[l], 53).indices.numpy()] = True
    static = r.hot.copy()
    r.net.reset(); r.net.pf = torch.from_numpy(PF[c]).float(); r.net.want_pf = False; r._jt2_reset()
    sets = []
    for t in range(0, n - 3, 4):
        for l in range(NL):
            r.lay[L0 + l].slot = {int(e): 0 for e in np.nonzero(r.hot[l])[0]}
        cn, q = step_stats(dr[t], dr[t] + 4); r._jt2_landed(cn, q, 4.0, 4.0); sets.append(r.hot.copy())
    # offline: sim.replay on the jtscore G4 scores of this chain (layer by layer)
    nb = len(sets); same = []
    for l in range(NL):
        bi = [keys[(int(c), b)] for b in range(nb)]
        S = torch.from_numpy(OFF[bi, l]).float() + 1e-6 * torch.exp(prior[l])[None]
        R, _ = sim.replay(S, torch.zeros(nb, dtype=torch.long), torch.arange(nb), torch.from_numpy(static[l]), 53, 2.0, 0)
        for b in range(nb - 1):
            same.append(np.array_equal(R[b + 1].numpy(), sets[b][l]))
    fr = float(np.mean(same))
    print(f"C. chain {c}: {nb} refreshes x {NL} layers, Runtime JT2 sets == sim.replay {100 * fr:.2f}% | {r.swaps} swaps "
          f"= {r.swaps / NL / n:.3f}/layer/token")
    ok &= fr > 0.99

E2 = load(dict(ERGO_JT2="1", ERGO_JT2_RATE="0.25", ERGO_PROTECT="16"))
viol = 0
for c in chains[:2]:
    dr = rows_all[z["chain"][rows_all] == c]; n = min(len(dr), 768)
    r = runtime(E2, 53, 2.0, 12)
    sel0 = r._select; r._viol = 0

    def sel(S, cap=None, r=r, sel0=sel0):                            # protected set as _select sees it (after _book)
        prot = r._protected().copy(); before = r.hot.copy(); sel0(S, cap=cap); r._viol += int((before & ~r.hot & prot).sum())
    r._select = sel
    r.hot = np.zeros((NL, NE), bool)
    for l in range(NL):
        r.hot[l, torch.topk(prior[l], 53).indices.numpy()] = True
    seed = torch.from_numpy(PF[c] * 16.0).float()
    r._end(seed, dec=False, p2=seed * 0.3)                           # prefill seed path (reset + pf + seed selection)
    rng = np.random.default_rng(1); t = 0
    while t < n:
        st = int(min(rng.integers(1, 4), n - t)); rows = 4.0
        for l in range(NL):
            r.lay[L0 + l].slot = {int(e): 0 for e in np.nonzero(r.hot[l])[0]}
        cn, q = step_stats(dr[t], dr[t] + st); r._jt2_landed(cn * rows / st, q * rows / st, rows, st); t += st
        assert (r.hot.sum(1) == 53).all()
    viol = r._viol
    rate = r.swaps / NL / n
    print(f"D. chain {c} PROTECT 16 + bucket 0.25 + cap 12, rows 4/step: swaps {rate:.3f}/layer/token (bucket 0.25, burst 16), "
          f"protected demotions {viol}, wasted {r.pwasted}/{r.pproms}, refreshes {int(r._j2stat[0])}")
    ok &= viol == 0 and rate <= 0.25 + 16 / n + 1e-9

# ---------- E ----------
P = r.net
t0 = time.perf_counter(); [P.inputs() for _ in range(20)]; ti = (time.perf_counter() - t0) / 20
f, cc, rp = P.inputs()
t0 = time.perf_counter(); [P.refresh_dev(f, cc, rp) for _ in range(5)]; tf = (time.perf_counter() - t0) / 5
S = P.refresh_dev(f, cc, rp)
t0 = time.perf_counter(); [r._select(S, cap=12) for _ in range(20)]; tsel = (time.perf_counter() - t0) / 20
t0 = time.perf_counter(); [P.push(np.zeros((NL, NE), np.float32), 4, 2.4) for _ in range(200)]; tp = (time.perf_counter() - t0) / 200
print(f"E. per refresh on this CPU ({torch.get_num_threads()} threads): host inputs {1e3 * ti:.2f} ms, jT forward CPU "
      f"{1e3 * tf:.1f} ms (GPU: ~0.9-1.0 ms inline, bench_pred), _select cap 12 {1e3 * tsel:.2f} ms; per step: ring push "
      f"{1e3 * tp:.3f} ms; ring {P.P.nbytes / 2**20:.0f} MiB host / rank")

# ---------- F. flags off: the default path (ERGO_SALP + jT + PROTECT 4, cap 12) == the production tree, block by block ----------
REFP = "/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/ergo_nq.py"
def loadp(path, tag):
    for k_ in ("ERGO_JT2", "ERGO_JT2_RATE"):
        os.environ.pop(k_, None)
    os.environ.update(ERGO_SALP="1", ERGO_PROTECT="4", ERGO_KNOBS="/nonexistent-knobs")
    sp = importlib.util.spec_from_file_location(tag, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
NEW, REF = loadp(f"{HERE}/ergo_nq.py", "en_new_off"), loadp(REFP, "en_ref_off")
assert not NEW._JT2
BLK = "/data/Jarrel/ergo-nq/pred/salpred/blk"
zb = {L: np.load(f"{BLK}/L{L}.npz") for L in range(L0, L0 + NL)}
pr_ = np.stack([zb[L]["cnt"][zb[L]["split"] == 0].sum(0).astype(np.float64) for L in range(L0, L0 + NL)])
def rt(M):
    r = M.Runtime.__new__(M.Runtime)
    r.nhot, r.hm, r.hl, r.mode, r.swaps, r.nblk, r.hit, r.rank = 50, 0.5, 4.0, "float", 0, 0, np.zeros(3), 0
    r.X = X(); r.lay = {L: Lay() for L in range(L0, L0 + NL)}
    r.pr = torch.tensor(pr_ / pr_.sum(1, keepdims=True), dtype=torch.float32); r.ema = torch.zeros(NL, NE)
    top = np.argsort(-pr_, 1)[:, :50]; r.hot = np.zeros((NL, NE), bool); r.hot[np.arange(NL)[:, None], top] = True
    r.pprom = np.zeros_like(r.hot); r.pused = np.zeros_like(r.hot); r.page = np.zeros(r.hot.shape, np.int64); r.pwasted = r.pproms = 0
    r.swap_cap = 12; r.net = M.make_predictor(a.ck, pr_, None, cpu); return r
rn, rr = rt(NEW), rt(REF)
assert type(rn.net).__name__ == "JTPredictor"
same = True; nb_ = 0
for ch in np.unique(zb[L0]["chain"][zb[L0]["split"] == 2])[:2]:
    ix = np.nonzero(zb[L0]["chain"] == ch)[0][:80]
    seed = torch.from_numpy(np.stack([zb[L]["cnt"][ix[0]] for L in range(L0, L0 + NL)]).astype(np.float32))
    for r in (rn, rr):
        r._end(seed.clone(), dec=False, p2=seed * 0.3)
    for b in ix:
        c = torch.from_numpy(np.stack([zb[L]["cnt"][b] for L in range(L0, L0 + NL)]).astype(np.float32))
        q = torch.from_numpy(np.stack([zb[L]["p2"][b] for L in range(L0, L0 + NL)]).astype(np.float32))
        for r in (rn, rr):
            for l in range(NL):
                r.lay[L0 + l].slot = {int(e): 0 for e in np.nonzero(r.hot[l])[0]}
            r._end(c.clone(), dec=True, p2=q.clone())
        same &= np.array_equal(rn.hot, rr.hot) and rn.swaps == rr.swaps and np.array_equal(rn.hit, rr.hit); nb_ += 1
print(f"F. flags off: new tree == production tree (b7947ae) over {nb_} blocks (hot sets, swaps, hit stats): {same}; "
      f"no JT2 state created: {not hasattr(rn, '_j2cp')}")
ok &= same and not hasattr(rn, "_j2cp")
print("ALL PASS" if ok else "FAIL")
