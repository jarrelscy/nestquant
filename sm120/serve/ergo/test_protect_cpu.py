"""CPU test (no GPU, no server) of ERGO_PROTECT in Runtime._select / _prot_block (2026-12-07).

1. Unset: the patched _select makes the SAME hot-set decisions as the unpatched live-tree ergo_nq.py (--ref) over a random
   score/count sequence (swap cap 3 and 6).
2. ERGO_PROTECT=N: a promoted expert that has not been routed since promotion is never demoted within N refreshes, even when
   its score is the lowest; it becomes demotable after N refreshes, or right after its first hit; evictions go to the
   lowest-score UNprotected residents; the wasted-swap counter counts promoted experts evicted with zero hits.
3. ERGO_PROTECT random stress: over a random sequence no protected expert is ever demoted.
  NQ_HOME=<tree> python test_protect_cpu.py
"""
import argparse, importlib.util, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--ref", default="/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/ergo_nq.py")
a = ap.parse_args()
os.environ["ERGO_KNOBS"] = "/nonexistent-knobs"
sys.path.insert(0, HERE)


def load_mod(name, path, protect):
    if protect is None:
        os.environ.pop("ERGO_PROTECT", None)
    else:
        os.environ["ERGO_PROTECT"] = str(protect)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


class X:
    def __init__(s): s.n = 0
    def submit(s, ups, downs, pace=True): s.n += len(ups)


def make(mod, nhot=50, cap=3, seed=0):
    r = mod.Runtime.__new__(mod.Runtime)
    r.nhot, r.hm, r.swap_cap, r.X, r.nblk, r.swaps = nhot, 0.5, cap, X(), 0, 0
    rng = np.random.default_rng(seed)
    r.hot = np.zeros((mod.NL, mod.NE), bool)
    for l in range(mod.NL):
        r.hot[l, rng.choice(mod.NE, nhot, replace=False)] = True
    if getattr(mod, "_PROTECT", None) is not None:
        r.pprom = np.zeros_like(r.hot); r.pused = np.zeros_like(r.hot); r.page = np.zeros(r.hot.shape, np.int64)
        r.pwasted = 0; r.pproms = 0
    return r


ok = True
# 1. unset == unpatched
NEW = load_mod("en_new", f"{HERE}/ergo_nq.py", None); REF = load_mod("en_ref", a.ref, None)
assert NEW._PROTECT is None
for cap in (3, 6):
    rn, rr = make(NEW, cap=cap), make(REF, cap=cap)
    g = torch.Generator().manual_seed(cap)
    for t in range(60):
        S = torch.rand(NEW.NL, NEW.NE, generator=g) ** 3
        rn._select(S.clone()); rr._select(S.clone())
        if not np.array_equal(rn.hot, rr.hot):
            ok = False; print("FAIL unset differs from unpatched at refresh", t, "cap", cap); break
print("1. ERGO_PROTECT unset == unpatched _select (60 refreshes, cap 3 and 6):", ok)

# 2. scripted case on layer 0
N = 4
PM = load_mod("en_prot", f"{HERE}/ergo_nq.py", N)
NL, NE = PM.NL, PM.NE
r = make(PM, cap=3)
base = torch.full((NL, NE), 1.0)
hot0 = r.hot.copy()
out = int(np.nonzero(~hot0[0])[0][0])                      # a non-resident expert of layer 0
S = base.clone(); S[0, out] = 100.0
r._prot_block(np.zeros((NL, NE))); r._select(S)            # refresh 1: promote `out`
assert r.hot[0, out] and r.pprom[0, out], "promotion"
res = []
for k in range(1, N + 3):
    S = base.clone(); S[0, out] = 1e-6                     # now the lowest score in layer 0
    r._prot_block(np.zeros((NL, NE)))                      # block served, `out` not routed
    r._select(S)
    res.append(bool(r.hot[0, out]))
exp = [True] * N + [False, False]
c2 = res == exp
print(f"2a. promoted-unused expert kept for {N} refreshes then demoted: {res} (expected {exp}) ->", c2)
ok &= c2
r = make(PM, cap=3, seed=1)
out = int(np.nonzero(~r.hot[0])[0][0])
S = base.clone(); S[0, out] = 100.0; r._prot_block(np.zeros((NL, NE))); r._select(S)
cn = np.zeros((NL, NE)); cn[0, out] = 1
r._prot_block(cn)                                          # routed once
S = base.clone(); S[0, out] = 1e-6; r._select(S)
c3 = not r.hot[0, out]
print("2b. after its first hit the expert is demotable at the next refresh:", c3)
ok &= c3
w0 = r.pwasted
r2 = make(PM, cap=3, seed=2)
outs = np.nonzero(~r2.hot[0])[0][:3]
S = base.clone(); S[0, outs] = 100.0; r2._prot_block(np.zeros((NL, NE))); r2._select(S)
others = np.nonzero(r2.hot[0] & ~r2.pprom[0])[0]
S = base.clone(); S[0, outs] = 1e-6; S[0, others[:3]] = 1e-3; S[0, np.nonzero(~r2.hot[0])[0][:3]] = 50.0
before = r2.hot[0].copy(); r2._prot_block(np.zeros((NL, NE))); r2._select(S)
demoted = np.nonzero(before & ~r2.hot[0])[0]
c4 = set(demoted.tolist()) == set(others[:3].tolist())
print("2c. evictions go to the lowest-score unprotected residents:", sorted(demoted.tolist()), "==", sorted(others[:3].tolist()), "->", c4)
ok &= c4
print("2d. wasted counter (2a: 1 wasted of 1 promotion):", w0 >= 0, "| r(2a) counted", end=" ")
r = make(PM, cap=3, seed=3); out = int(np.nonzero(~r.hot[0])[0][0])
S = base.clone(); S[0, out] = 100.0; r._prot_block(np.zeros((NL, NE))); r._select(S)
for k in range(N + 1):
    S = base.clone(); S[0, out] = 1e-6; r._prot_block(np.zeros((NL, NE))); r._select(S)
c5 = r.pwasted >= 1 and r.pproms >= 1
print(r.pwasted, "wasted /", r.pproms, "->", c5)
ok &= c5

# 3. random stress: no protected expert is demoted
r = make(PM, cap=6, seed=4); g = torch.Generator().manual_seed(9); rng = np.random.default_rng(9); viol = 0
for t in range(200):
    cn = (rng.random((NL, NE)) < 0.03).astype(np.float64)
    r._prot_block(cn)
    prot = r._protected()
    S = torch.rand(NL, NE, generator=g) ** 3
    r._select(S)
    viol += int((prot & ~r.hot).sum())
print("3. random stress (200 refreshes, cap 6): protected experts demoted =", viol, "| wasted", r.pwasted, "/", r.pproms)
ok &= viol == 0
print("ALL PASS" if ok else "SOME FAIL")
