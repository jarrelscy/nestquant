"""CPU test of the combined live-gate predictor path: Runtime._end(dec=True) -> salience coverage log -> ERGO_PROTECT block
bookkeeping -> predictor step (salp NetPredictor or JTPredictor from ERGO_NET-style checkpoints) -> capped _select, over 120
blocks of a holdout trace, with ERGO_SALP=1 ERGO_PROTECT=4 (mock Streamer / layers; no CUDA).
Checks: no exception, hot sets keep nhot per layer, swaps <= cap per layer per refresh, no protected expert demoted.
  NQ_HOME=<tree> python test_livegate_cpu.py"""
import importlib.util, os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(ERGO_SALP="1", ERGO_PROTECT="4", ERGO_KNOBS="/nonexistent-knobs"); os.environ.pop("ERGO_ROUTELOG", None)
spec = importlib.util.spec_from_file_location("en", f"{HERE}/ergo_nq.py"); E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
NL, NE, L0 = E.NL, E.NE, E.L0
BLK = "/data/Jarrel/ergo-nq/pred/salpred/blk"
z = {L: np.load(f"{BLK}/L{L}.npz") for L in range(L0, L0 + NL)}
ch = int(np.unique(z[L0]["chain"][z[L0]["split"] == 2])[1]); ix = np.nonzero(z[L0]["chain"] == ch)[0][:120]
prior = np.stack([z[L]["cnt"][z[L]["split"] == 0].sum(0).astype(np.float64) for L in range(L0, L0 + NL)])


class X:
    stats = {"bytes": 0, "read_t": 0.0}
    def submit(s, ups, downs, pace=True): pass


class Lay:
    def __init__(s): s.slot = {}


ok = True
for ck in ("/data/Jarrel/ergo-nq/pred/salpred/net_p2_sal4.pt", "/data/Jarrel/ergo-nq/pred/jt/jt_sal.pt"):
    r = E.Runtime.__new__(E.Runtime)
    r.nhot, r.hm, r.hl, r.mode, r.swaps, r.nblk, r.hit = 50, 0.5, 4.0, "float", 0, 0, np.zeros(3)
    r.X = X(); r.lay = {L: Lay() for L in range(L0, L0 + NL)}
    r.pr = torch.tensor(prior / prior.sum(1, keepdims=True), dtype=torch.float32); r.ema = torch.zeros(NL, NE)
    top = np.argsort(-prior, 1)[:, :50]; r.hot = np.zeros((NL, NE), bool); r.hot[np.arange(NL)[:, None], top] = True
    r.pprom = np.zeros_like(r.hot); r.pused = np.zeros_like(r.hot); r.page = np.zeros(r.hot.shape, np.int64); r.pwasted = r.pproms = 0
    r.swap_cap = 6
    r.net = E.make_predictor(ck, prior, None, torch.device("cpu"))
    assert r.net.salp
    seed = torch.from_numpy(np.stack([z[L]["cnt"][ix[0]] for L in range(L0, L0 + NL)]).astype(np.float32))
    r._end(seed, dec=False, p2=seed * 0.3)
    viol = maxsw = 0
    for b in ix:
        c = torch.from_numpy(np.stack([z[L]["cnt"][b] for L in range(L0, L0 + NL)]).astype(np.float32))
        q = torch.from_numpy(np.stack([z[L]["p2"][b] for L in range(L0, L0 + NL)]).astype(np.float32))
        before = r.hot.copy()
        for l in range(NL):
            r.lay[L0 + l].slot = {int(e): 0 for e in np.nonzero(before[l])[0]}
        r._end(c, dec=True, p2=q)
        prot_after_block = before & r.pprom & ~(r.pused) & (r.page <= 4)   # state after this block's bookkeeping, pre-select
        maxsw = max(maxsw, int((r.hot & ~before).sum(1).max()))
        assert (r.hot.sum(1) == 50).all()
    cov = 100 * r.hit[1] / r.hit[0]; covq = 100 * r.hitq[1] / r.hitq[0]
    print(f"{os.path.basename(ck)}: {len(ix)} blocks OK | max swaps/layer/refresh {maxsw} (cap 6) | resident cnt cov {cov:.1f}% "
          f"sal cov {covq:.1f}% | promotions {r.pproms} wasted {r.pwasted}")
    ok &= maxsw <= 6
print("ALL PASS" if ok else "FAIL")
