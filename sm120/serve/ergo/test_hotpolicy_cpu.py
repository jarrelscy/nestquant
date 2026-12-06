"""CPU tests of the hot-set policy knobs in ergo_nq.Runtime (no GPU, no vLLM, mock streamer):
  ERGO_FIXED / ERGO_FIXED_FILE  fixed pool never swapped out, floating set ranks non-fixed experts only, F = 0 identical
  ERGO_NHOT_FILE                per-layer hot-slot counts (offsets around the uniform nhot), totals kept
    python test_hotpolicy_cpu.py"""
import os, sys, json, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
os.environ["ERGO_KNOBS"] = tempfile.mkdtemp()          # no knob files: defaults
sys.path.insert(0, HERE)
import numpy as np, torch
import ergo_nq as EN

NL, NE = EN.NL, EN.NE


def mk_rt(nhot, env, seed=0):
    for k in ("ERGO_FIXED", "ERGO_FIXED_FILE", "ERGO_NHOT_FILE"):
        os.environ.pop(k, None)
    os.environ.update(env)
    rt = EN.Runtime(); rt.nhot = nhot; rt.swap_cap = 3; rt.hm = 0.5; rt.rank = 0
    X = types.SimpleNamespace(subs=[]); X.submit = lambda u, d: X.subs.append((u, d)); rt.X = X
    g = np.random.default_rng(seed)
    pr = g.random((NL, NE)) + 1e-3
    rt.pr = torch.tensor(pr / pr.sum(1, keepdims=True), dtype=torch.float32)
    rt.init_hot(pr)
    return rt, pr, g


def run(rt, g, n=40, topup_at=None):
    hist = []
    for b in range(n):
        if b == topup_at:
            rt.topup = True
        S = torch.from_numpy(g.random((NL, NE))).float() + 1e-3
        rt._select(S); hist.append(rt.hot.copy())
    return hist


def test_fixed_off_identical():
    """ERGO_FIXED unset / 0: same hot sets and submissions as the original selection code"""
    a, pr, ga = mk_rt(53, {})
    b, _, gb = mk_rt(53, {"ERGO_FIXED": "0"})
    top = np.argsort(-pr, 1)[:, :53]; ref = np.zeros((NL, NE), bool); ref[np.arange(NL)[:, None], top] = True
    assert (a.hot == ref).all() and (b.hot == ref).all()
    ha, hb = run(a, ga, topup_at=5), run(b, gb, topup_at=5)
    assert all((x == y).all() for x, y in zip(ha, hb)) and a.X.subs == b.X.subs and a.nfix == b.nfix == 0
    # against the unpatched selection code of the base branch (git show ergo-nq:...), same inputs
    import subprocess, importlib.util
    try:
        src = subprocess.run(["git", "-C", HERE, "show", "ergo-nq:sm120/serve/ergo/ergo_nq.py"], capture_output=True,
                             text=True, check=True).stdout
    except Exception:
        print("fixed off: base branch not available, skipped the unpatched comparison"); return
    p = os.path.join(tempfile.mkdtemp(), "ergo_nq_base.py"); open(p, "w").write(src)
    spec = importlib.util.spec_from_file_location("ergo_nq_base", p); B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    c = B.Runtime(); c.nhot = 53; c.swap_cap = 3; c.hm = 0.5; c.rank = 0; c.pr = a.pr
    X = types.SimpleNamespace(subs=[]); X.submit = lambda u, d: X.subs.append((u, d)); c.X = X
    c.hot = ref.copy()
    hc = run(c, _rng_after_init(0), topup_at=5)
    assert all((x == y).all() for x, y in zip(ha, hc)) and a.X.subs == c.X.subs
    print("fixed off: identical to the unpatched ergo-nq selection OK")


def _rng_after_init(seed):
    g = np.random.default_rng(seed); g.random((NL, NE)); return g


def test_fixed_pool(F=11):
    g = np.random.default_rng(1)
    ids = {str(L): [int(e) for e in g.permutation(NE)[:26]] for L in range(EN.L0, EN.L0 + NL)}
    f = os.path.join(tempfile.mkdtemp(), "fixed.json"); json.dump({"layers": ids}, open(f, "w"))
    rt, pr, g2 = mk_rt(53, {"ERGO_FIXED": str(F), "ERGO_FIXED_FILE": f})
    fx = np.zeros((NL, NE), bool)
    for l in range(NL):
        fx[l, ids[str(EN.L0 + l)][:F]] = True
    assert (rt.fixed == fx).all() and rt.nfix == F
    assert (rt.hot & fx).sum() == F * NL and (rt.hot.sum(1) == 53).all()
    # initial floating = top (53 - F) prior among the non-fixed
    for l in range(NL):
        fl = np.nonzero(rt.hot[l] & ~fx[l])[0]
        assert set(fl) == set(np.argsort(-np.where(fx[l], -np.inf, pr[l]), kind="stable")[:53 - F])
    hist = run(rt, g2, topup_at=7)
    for h in hist:
        assert (h & fx).sum() == F * NL, "fixed expert swapped out"
        assert (h.sum(1) == 53).all(), "hot set size changed"
    downs = [d for _, ds in rt.X.subs for d in ds]
    assert not any(fx[L - EN.L0, e] for L, e in downs) and len(downs) > 0
    # fixed are slot-borrow victims last; fixed scores of zero (never routed) still keep them
    assert float(rt.score[torch.from_numpy(fx)].min()) >= 1e29
    rt._select(torch.where(torch.from_numpy(fx), torch.zeros(NL, NE), torch.rand(NL, NE) + 1e-3))
    assert (rt.hot & fx).sum() == F * NL
    # swap cap respected (3 per layer per refresh)
    prev = rt.hot.copy(); rt._select(torch.rand(NL, NE) + 1e-3)
    assert ((rt.hot & ~prev).sum(1) <= 3).all()
    # grow(): nhot up -> top-up fills floating to nhot, fixed kept
    rt.nhot = 60; rt._select(torch.rand(NL, NE) + 1e-3)
    assert (rt.hot.sum(1) == 60).all() and (rt.hot & fx).sum() == F * NL
    print(f"fixed pool F={F}: OK ({len(downs)} demotions, none fixed)")


def test_fixed_bad():
    f = os.path.join(tempfile.mkdtemp(), "fixed.json")
    json.dump({str(L): [1, 2] for L in range(EN.L0, EN.L0 + NL)}, open(f, "w"))
    for env in ({"ERGO_FIXED": "3", "ERGO_FIXED_FILE": f}, {"ERGO_FIXED": "53", "ERGO_FIXED_FILE": f},
                {"ERGO_FIXED": "2", "ERGO_FIXED_FILE": f + ".missing"}):
        try:
            mk_rt(53, env)
        except (ValueError, FileNotFoundError):
            continue
        raise AssertionError(f"accepted {env}")
    print("fixed bad files rejected OK")


def test_nhot(F=0):
    """ERGO_NHOT_FILE: per-layer counts as offsets around nhot; totals kept; counts kept through swaps / top-up / grow"""
    g = np.random.default_rng(2)
    sl = {str(L): (62 if L <= 21 else 48) for L in range(EN.L0, EN.L0 + NL)}      # 21*62 + 42*48 = 3318 = 52.67 avg
    sl["63"] += 53 * NL - sum(sl.values())                                             # exact total 53 * 63
    d = tempfile.mkdtemp(); f = os.path.join(d, "nh.json"); json.dump({"ref": 53, "layers": sl}, open(f, "w"))
    env = {"ERGO_NHOT_FILE": f}
    if F:
        ids = {str(L): [int(e) for e in g.permutation(NE)[:F]] for L in range(EN.L0, EN.L0 + NL)}
        ff = os.path.join(d, "fixed.json"); json.dump({"layers": ids}, open(ff, "w"))
        env.update(ERGO_FIXED=str(F), ERGO_FIXED_FILE=ff)
    rt, pr, g2 = mk_rt(53, env)
    want = np.array([sl[str(L)] for L in range(EN.L0, EN.L0 + NL)])
    assert (rt.nh == want).all() and (rt.hot.sum(1) == want).all() and rt.hot.sum() == 53 * NL
    for l in (0, 30, 62):                           # initial = top nh_L - F by prior among non-fixed
        fl = np.nonzero(rt.hot[l] & ~rt.fixed[l])[0]
        assert set(fl) == set(np.argsort(-np.where(rt.fixed[l], -np.inf, pr[l]), kind="stable")[:want[l] - F])
    for h in run(rt, g2, n=30, topup_at=9):
        assert (h.sum(1) == want).all() and (h & rt.fixed).sum() == F * NL
    rt.nhot = 44; rt.nh = np.clip(44 + rt.nh_off, 8, NE)   # boot at 44 ... grow() to 53 (what grow() does)
    rt._select(torch.rand(NL, NE) + 1e-3); assert (rt.hot.sum(1) == want - 9).all()
    rt.nhot = 53; rt.nh = np.clip(53 + rt.nh_off, 8, NE); rt.topup = True
    rt._select(torch.rand(NL, NE) + 1e-3); assert (rt.hot.sum(1) == want).all()
    print(f"per-layer nhot (F={F}): OK, L1 {want[0]} L63 {want[-1]} total {want.sum()}")


if __name__ == "__main__":
    test_fixed_off_identical()
    test_fixed_pool()
    test_fixed_pool(5)
    test_fixed_bad()
    test_nhot()
    test_nhot(F=8)
    print("ALL OK")
