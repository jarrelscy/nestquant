"""CPU tests (no GPU, no vLLM) of the decode RAM-tier / O_DIRECT promotion paths (ergo_nq.Streamer, ERGO_DEC_RAMTIER,
ERGO_DEC_DIO, ERGO_DEC_SETS) against synthetic shard files with unaligned up.p4 / down.p4 ranges.

CUDA is mocked (streams/events no-ops, pin_memory = identity) and Layer.fill_slot is replaced by a byte copy of the GPU
staging buffer into the slot: the real fill_slot is a pure function of those bytes (same repack kernel, same inv), so
identical staging bytes <=> identical slot records. Checks:
  1. flags off: Streamer.run fills slots == read_raw (the pre-change path, unchanged)
  2. ERGO_DEC_RAMTIER=1: tier hits (no read) + misses (fallback read) -> slots byte-identical to (1); hit/miss counts
  3. lazy tier fill in flight (tpend) is never served to decode; published once the ring _load returns
  4. ERGO_DEC_DIO=1 (+ tier, + ERGO_DEC_SETS=2): O_DIRECT misses (python or native batch) -> byte-identical
  5. flags on without an LMPF loader -> unchanged path   6. ERGO_STRIPE stripe-record misses -> byte-identical
  7. ERGO_TIER_LAZY_HOLD: ring loads claim no tier rows until prefill_tier finished (deadline if it never starts)
  8. ERGO_TIER_NHOT boot / grown (waits for Runtime.grow) / int; ERGO_TIER_FILL=decode (tier_decode.json ranking,
     malformed -> prior); filled rows byte-correct and served to decode
  python test_dec_ramtier_cpu.py [--native]   (--native: also build/use lmpf_fast's native pread_batch)"""
import os, sys, types, tempfile, threading, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
sys.path.insert(0, HERE)
import numpy as np, torch

# ---- CUDA mocks (must precede Streamer construction) ----
torch.Tensor.pin_memory = lambda self, *a, **k: self


class _Ev:
    def record(self, *a): pass
    def synchronize(self): pass
    def query(self): return True


class _St:
    cuda_stream = 0
    def synchronize(self): pass


torch.cuda.Stream = lambda *a, **k: _St()
torch.cuda.Event = lambda *a, **k: _Ev()
torch.cuda.stream = lambda *a, **k: contextlib.nullcontext()
torch.cuda.set_device = lambda *a, **k: None

import ergo_nq as EN, lmpf_fast as LF

AL = LF.AL


def _rows_cpu(n, row):                           # = lmpf_fast._pinned_rows without cudaHostRegister
    t = torch.empty(n * row + AL, dtype=torch.uint8)
    o = (-t.data_ptr()) % AL
    return t, [t[o + i * row:o + (i + 1) * row] for i in range(n)]


LF._pinned_rows = _rows_cpu
EN.Layer.fill_slot = staticmethod(lambda raw, slot, inv: slot[:EN.RAW_B].copy_(raw))

NEX = 6                                          # experts per synthetic layer
LS = (1, 2)


def mk_files(d):
    """per layer one 'shard': random bytes, experts' up.p4 / down.p4 at unaligned offsets -> {L: mock Layer}"""
    g = np.random.default_rng(0); lay = {}
    for L in LS:
        path = f"{d}/L{L}.bin"; off = 8 + 4 * int(g.integers(1, 1000)); p4 = {}
        for e in range(NEX):
            u = off; off += EN.RAW_UP + 4 * int(g.integers(0, 3000))
            dn = off; off += EN.RAW_DN + 4 * int(g.integers(0, 3000))
            p4[e] = [(u, EN.RAW_UP), (dn, EN.RAW_DN)]
        off += 3 * AL
        with open(path, "wb") as f:
            f.write(g.integers(0, 256, off, dtype=np.uint8).tobytes())
        ly = types.SimpleNamespace(L=L, f=types.SimpleNamespace(path=path, fd=os.open(path, os.O_RDONLY)), p4src=p4,
                                   inv=None, slot={})
        ly.read_raw = types.MethodType(EN.Layer.read_raw, ly)
        ly.rows = lambda level, ptr=None, e=None: torch.zeros(1, EN.TBL_W, dtype=torch.int64)
        ly.rows2 = torch.zeros(EN.NE, EN.TBL_W, dtype=torch.int64)
        ly.MB = types.SimpleNamespace(done=lambda e: True, post=lambda *a: None, pins=[])
        lay[L] = ly
    return lay


def mk_lmpf(rt, nio, tier_rows):
    """an lmpf_fast.LMPFFast with only the loader state the tier / O_DIRECT helpers use (no ring, no GPU)"""
    C = LF.make(EN)
    lm = object.__new__(C)
    lm.rt = rt; lm.dio = True; lm.stripe = ""; lm.fds = {}; lm.sidx = {}; lm.sw = None; lm.nio = nio
    lm.tmap, lm.tq, lm.tpend = {}, {}, set(); lm.tlock = threading.Lock(); lm.tql = None; lm.tnext = 0
    lm.tquota = tier_rows; lm.thold_until = 0.0; lm.tpre = None
    lm._town, lm.tier = _rows_cpu(tier_rows * len(LS), lm_row())
    lm.stats = dict(tier_hit=0, tier_fill=0, tier_miss=0, read_s=0.0, bytes=0)
    return lm


def lm_row():
    ups = (EN.RAW_UP + 2 * AL - 1) // AL * AL; dns = (EN.RAW_DN + 2 * AL - 1) // AL * AL
    return ups + dns


class PyNio:
    """pread_batch with the native function's semantics (python), for hosts without the extension build"""
    def pread_batch(self, fd, off, ln, dst, nth):
        import ctypes
        bad = 0
        for f, o, n, p in zip(fd, off, ln, dst):
            buf = (ctypes.c_char * n).from_address(p); mv = memoryview(buf).cast("B"); k = 0
            while k < n:
                r = os.preadv(f, [mv[k:]], o + k)
                if r == 0:
                    break
                k += r
        return bad


def mk_stripes(d, lay):
    """stripe_nvme.py layout on 2 fake drives: record = [UPS | DNS] aligned spans copied verbatim, idx json per drive"""
    import json
    ROW = lm_row(); UPS = (EN.RAW_UP + 2 * AL - 1) // AL * AL; root = f"{d}/stripes"
    for L, ly in lay.items():
        src = open(ly.f.path, "rb").read(); recs = {0: [], 1: []}; mp = {}
        for e in range(NEX):
            rec = bytearray(ROW)
            for (o, n), base in zip(ly.p4src[e], (0, UPS)):
                a = o - o % AL; m = (o + n - a + AL - 1) // AL * AL
                chunk = src[a:a + m]; rec[base:base + len(chunk)] = chunk
            dv = (e + L) % 2; mp[str(e)] = [dv, len(recs[dv])]; recs[dv].append(bytes(rec))
        for dv in (0, 1):
            p = f"{root}/s{dv}/layers/L{L}"; os.makedirs(p, exist_ok=True)
            open(f"{p}/tp0.stripe", "wb").write(b"".join(recs[dv]))
            json.dump(dict(row=ROW, ups=UPS, map=mp, w={"0": 1.0, "1": 1.0}), open(f"{p}/tp0.idx.json", "w"))
    return root


def mk_rt(lay, nslot=40):
    rt = types.SimpleNamespace(lay=lay, dev=torch.device("cpu"), rank=0, held=False, lmpf=None)
    rt.pool = EN.SlotPool(nslot, rt.dev)
    return rt


def slots_of(rt):
    return {(L, e): rt.pool.slot(i)[:EN.RAW_B].clone() for L, ly in rt.lay.items() for e, i in ly.slot.items()}


def run_streamer(rt, ups, env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        X = EN.Streamer(rt, nbuf=4)
        X.run(ups, [])
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return X


def reset(rt):
    for ly in rt.lay.values():
        for e, i in list(ly.slot.items()):
            rt.pool.free.append(i)
        ly.slot.clear()
    for c in rt.pool.chunks:
        c.fill_(0xAB)


def main():
    native = "--native" in sys.argv
    d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp"))
    lay = mk_files(d)
    ref = {}
    for L, ly in lay.items():
        for e in range(NEX):
            b = np.zeros(EN.RAW_B, np.uint8); ly.read_raw(e, b); ref[L, e] = torch.from_numpy(b)
    ups = [(L, e) for L in LS for e in range(NEX)]          # 12 promotions, nbuf 4 -> 3 groups
    rt = mk_rt(lay)

    # 1. flags off (baseline = pre-change behaviour): slots == read_raw
    X = run_streamer(rt, ups, {"ERGO_DEC_RAMTIER": "0", "ERGO_DEC_DIO": "0"})
    base = slots_of(rt)
    assert len(base) == len(ups) and all(torch.equal(base[k], ref[k]) for k in base), "flags off != read_raw"
    assert "tier_hit" not in X.stats and X.stats["ups"] == len(ups)
    print("1 flags off: slots == read_raw, stats keys unchanged  OK")

    nios = [("py", PyNio())]
    if native:
        os.environ.setdefault("ERGO_BUILD", d + "/build")
        m = LF._io(); assert m is not None, "native io build failed"; nios.append(("native", m))
    for nn, nio in nios:
        # 2. RAM tier: fill experts 0..2 of L1 and 1,4 of L2 by the prefill_tier rule (read, then publish), rest miss
        lm = mk_lmpf(rt, nio, tier_rows=4); rt.lmpf = lm
        for L, e in ((1, 0), (1, 1), (1, 2), (2, 1), (2, 4)):
            i = lm.tnext; lm.tnext += 1; lm.tq[L] = lm.tq.get(L, 0) + 1
            lm.read_rows(lay[L], L, [(e, lm.tier[i])]); lm.tmap[L, e] = i
        # tier row layout = ring layout: payload segments == read_raw
        for (L, e), i in lm.tmap.items():
            got = torch.cat([v for v, _ in lm.segs(lay[L], e, lm.tier[i])])
            assert torch.equal(got, ref[L, e]), ("tier row segs", L, e)
        reset(rt)
        X = run_streamer(rt, ups, {"ERGO_DEC_RAMTIER": "1", "ERGO_DEC_DIO": "0"})
        got = slots_of(rt)
        assert all(torch.equal(got[k], base[k]) for k in base), "tier slots != flags-off slots"
        assert X.stats["tier_hit"] == 5 and X.stats["tier_miss"] == 7, X.stats
        print(f"2 [{nn}] ERGO_DEC_RAMTIER=1: 5 hits + 7 misses, slots byte-identical  OK")

        # a hit really is served from the tier row: corrupt the row of (1, 0) -> its slot changes, others don't
        i10 = lm.tmap[1, 0]; keep = lm.tier[i10].clone(); lm.tier[i10].fill_(7)
        reset(rt); run_streamer(rt, [(1, 0), (1, 3)], {"ERGO_DEC_RAMTIER": "1"})
        g2 = slots_of(rt)
        assert not torch.equal(g2[1, 0], base[1, 0]) and torch.equal(g2[1, 3], base[1, 3])
        lm.tier[i10].copy_(keep)
        print(f"  [{nn}] hit path reads the tier row (corrupted row -> different slot), miss path reads the file  OK")

        # 3. lazy ring fill in flight: assigned by _src (tpend) -> decode misses it; published when _load returns
        row, need = lm._src(2, 5)
        assert row is not None and need and (2, 5) in lm.tpend and lm.tier_row(2, 5) is None
        seen = {}

        def inner(h, L, ex):
            seen["during"] = lm.tier_row(2, 5)            # decode lookup while the ring read is pending
            lm.read_rows(lay[L], L, [(5, row)])
            return "ev"
        lm._load_inner = inner
        assert lm._load(0, 2, [5]) == "ev" and seen["during"] is None and (2, 5) not in lm.tpend
        assert torch.equal(torch.cat([v for v, _ in lm.segs(lay[2], 5, lm.tier_row(2, 5))]), ref[2, 5])
        del lm._load_inner
        reset(rt)
        X = run_streamer(rt, ups, {"ERGO_DEC_RAMTIER": "1"})
        assert all(torch.equal(slots_of(rt)[k], base[k]) for k in base) and X.stats["tier_hit"] == 6, X.stats
        # a failed ring load leaves its lazy rows unpublished (decode keeps missing them, never serves partial rows)
        row2, _ = lm._src(2, 3)

        def boom(h, L, ex):
            raise IOError("read error")
        lm._load_inner = boom
        try:
            lm._load(0, 2, [3])
        except IOError:
            pass
        del lm._load_inner
        assert lm.tier_row(2, 3) is None and (2, 3) in lm.tpend
        print(f"3 [{nn}] lazy fill pending -> not served; published after _load; failed load stays unpublished  OK")

        # 4. O_DIRECT misses (+ tier), one and two staging sets
        for env in ({"ERGO_DEC_RAMTIER": "0", "ERGO_DEC_DIO": "1"}, {"ERGO_DEC_RAMTIER": "1", "ERGO_DEC_DIO": "1"},
                    {"ERGO_DEC_RAMTIER": "1", "ERGO_DEC_DIO": "1", "ERGO_DEC_SETS": "2"},
                    {"ERGO_DEC_RAMTIER": "0", "ERGO_DEC_DIO": "0", "ERGO_DEC_SETS": "2"}):
            reset(rt); X = run_streamer(rt, ups, env)
            assert all(torch.equal(slots_of(rt)[k], base[k]) for k in base), ("dio slots", env)
            if env["ERGO_DEC_DIO"] == "1":
                assert X.dio is lm and all(h.data_ptr() % AL == 0 for h in X.hb)
                assert any(f is not None for f in lm.fds.values()), "O_DIRECT not used (filesystem without O_DIRECT?)"
            print(f"4 [{nn}] {env}: slots byte-identical  OK")
        # 6. ERGO_STRIPE: O_DIRECT misses read one ROW stripe record (stripe_nvme.py layout) per expert
        sdir = mk_stripes(d, lay)
        lm.stripe = sdir + "/s{d}"; lm.sidx = {}; lm.sw = None; os.environ["ERGO_STRIPE_D0"] = "0"
        for env in ({"ERGO_DEC_RAMTIER": "0", "ERGO_DEC_DIO": "1"}, {"ERGO_DEC_RAMTIER": "1", "ERGO_DEC_DIO": "1", "ERGO_DEC_SETS": "2"}):
            reset(rt); X = run_streamer(rt, ups, env)
            assert all(torch.equal(slots_of(rt)[k], base[k]) for k in base), ("stripe slots", env)
            assert any(k.endswith(".stripe") and f is not None for k, f in lm.fds.items())
            print(f"6 [{nn}] stripe records {env}: slots byte-identical  OK")
        lm.stripe = ""
        # 9. ERGO_DEC_PIPE (merged multi-layer O_DIRECT batch on a reader thread, next group prefetched) and ERGO_SWAP_SYNC
        calls = []
        orig = lm.read_rows_multi

        def counted(items, orig=orig):
            calls.append(sorted({it[1] for it in items})); return orig(items)
        lm.read_rows_multi = counted
        EN._DEC_PIPE = True
        try:
            for env in ({"ERGO_DEC_RAMTIER": "0", "ERGO_DEC_DIO": "1", "ERGO_DEC_SETS": "2"},
                        {"ERGO_DEC_RAMTIER": "1", "ERGO_DEC_DIO": "1", "ERGO_DEC_SETS": "2"},
                        {"ERGO_DEC_RAMTIER": "0", "ERGO_DEC_DIO": "1", "ERGO_DEC_SETS": "3"}):
                calls.clear(); reset(rt); X = run_streamer(rt, ups, env)
                assert all(torch.equal(slots_of(rt)[k], base[k]) for k in base), ("pipe slots", env)
                assert calls and any(len(c) > 1 for c in calls), ("no multi-layer batch", calls)
                print(f"9 [{nn}] ERGO_DEC_PIPE {env}: slots byte-identical, {len(calls)} merged batches "
                      f"(layers per batch {[len(c) for c in calls]})  OK")
            # SYNC: superseded promotions (no longer planned) are skipped; order = score desc
            EN._SWAP_SYNC = True
            rt.hot = np.zeros((EN.NL, EN.NE), bool); rt.score = torch.zeros(EN.NL, EN.NE)
            keep = [(L, e) for L, e in ups if (L + e) % 2 == 0]
            for L, e in keep:
                rt.hot[L - EN.L0, e] = True; rt.score[L - EN.L0, e] = float(10 * L + e)
            reset(rt); X = run_streamer(rt, ups, {"ERGO_DEC_RAMTIER": "1", "ERGO_DEC_DIO": "1", "ERGO_DEC_SETS": "2"})
            got = {(L, e) for L, ly in rt.lay.items() for e in ly.slot}
            assert got == set(keep) and X.stats.get("skipped", 0) == len(ups) - len(keep), (got, X.stats)
            assert all(torch.equal(slots_of(rt)[k], base[k]) for k in keep)
            for L, e in keep[:3]:                       # sync_lists: demote unplanned residents, promote planned by score
                rt.hot[L - EN.L0, e] = False
            u, dn = X.sync_lists()
            assert sorted(dn) == sorted(keep[:3]) and u == []
            rt.hot[keep[0][0] - EN.L0, keep[0][1]] = True; rt.lay[keep[0][0]].slot.pop(keep[0][1])
            X2 = types.SimpleNamespace(rt=rt); u, dn = EN.Streamer.sync_lists(X2)
            assert u == [keep[0]], u
            rt.held = True; assert EN.Streamer.sync_lists(X2) == ([], []); rt.held = False
            print(f"9 [{nn}] ERGO_SWAP_SYNC: {len(ups) - len(keep)} superseded promotions skipped, sync_lists demotes / "
                  f"promotes by plan, held -> no-op  OK")
            EN._SWAP_SYNC = False; EN._SWAP_SKIP = True
            for pipe in (False, True):              # SKIP: FIFO order, superseded ups and re-planned downs skipped
                EN._DEC_PIPE = pipe
                rt.hot = np.zeros((EN.NL, EN.NE), bool)
                for L, e in keep:
                    rt.hot[L - EN.L0, e] = True
                reset(rt); X = run_streamer(rt, ups, {"ERGO_DEC_RAMTIER": "1", "ERGO_DEC_DIO": "1", "ERGO_DEC_SETS": "2"})
                got = {(L, e) for L, ly in rt.lay.items() for e in ly.slot}
                assert got == set(keep) and all(torch.equal(slots_of(rt)[k], base[k]) for k in keep), (pipe, got)
                X.run([], keep[:2])                 # demotions always run (2026-12-08: a skipped demotion leaked a slot)
                assert {(L, e) for L, ly in rt.lay.items() for e in ly.slot} == set(keep[2:])
            print(f"9 [{nn}] ERGO_SWAP_SKIP (run and run_pipe): superseded promotions skipped, demotions always run  OK")
        finally:
            EN._DEC_PIPE = False; EN._SWAP_SYNC = False; EN._SWAP_SKIP = False; lm.read_rows_multi = orig
            for a_ in ("hot", "score"):
                if hasattr(rt, a_):
                    delattr(rt, a_)
        rt.lmpf = None

    # flag on but no loader (ERGO_LMPF=0): plain fallback
    reset(rt); X = run_streamer(rt, ups, {"ERGO_DEC_RAMTIER": "1", "ERGO_DEC_DIO": "1"})
    assert X.lm is None and X.dio is None and all(torch.equal(slots_of(rt)[k], base[k]) for k in base)
    print("5 flags on without an LMPF loader: unchanged path  OK")
    test_fill(d, lay, ref, nios[-1][1])
    import shutil; shutil.rmtree(d, ignore_errors=True)
    print("ALL OK")


def with_env(env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    def undo():
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return undo


def fresh(lay, nio, hold):
    rt = mk_rt(lay)
    pr = torch.zeros(EN.NL, EN.NE); pr[:, :NEX] = torch.arange(NEX, 0, -1).float() + 10   # prior rank = expert id
    rt.pr = pr; rt.nhot = 2
    lm = mk_lmpf(rt, nio, tier_rows=2); rt.lmpf = lm
    if hold:
        import time
        lm.thold_until = time.time() + 100
    return rt, lm


def check_rows(lm, lay, ref):
    for (L, e), i in lm.tmap.items():
        row = lm.tier_row(L, e)
        assert row is not None and torch.equal(torch.cat([v for v, _ in lm.segs(lay[L], e, row)]), ref[L, e]), (L, e)


def test_fill(d, lay, ref, nio):
    import time, json
    # 7. lazy hold: before prefill_tier no ring fill claims rows; hits of filled rows still served
    rt, lm = fresh(lay, nio, hold=True)
    assert lm._src(1, 4) == (None, True) and not lm.tmap and lm.stats["tier_fill"] == 0
    undo = with_env({"ERGO_TIER_NHOT": "boot", "ERGO_TIER_FILL": "prior"})
    lm.prefill_tier(1, floor_gb=0.0, mbps=1e6); lm.tpre.join(); undo()
    assert not lm._held() and sorted(lm.tmap) == [(1, 1), (1, 2), (2, 1), (2, 2)], sorted(lm.tmap)   # prior ranks [1:3]
    check_rows(lm, lay, ref)
    assert lm._src(1, 1)[1] is False                     # hit
    rt2, lm2 = fresh(lay, nio, hold=False)               # default (no hold): lazy fill claims the row at once
    row, need = lm2._src(1, 4); assert row is not None and need and (1, 4) in lm2.tpend
    rt3, lm3 = fresh(lay, nio, hold=True); lm3.thold_until = time.time() - 1   # never started + deadline passed
    row, need = lm3._src(1, 4); assert row is not None and need and not lm3._held()
    print("7 ERGO_TIER_LAZY_HOLD: no lazy rows before prefill_tier, released after it / at the deadline  OK")

    # 8a. ERGO_TIER_NHOT=grown: the fill waits for Runtime.grow (hold kept past its deadline meanwhile)
    rt, lm = fresh(lay, nio, hold=True); lm.thold_until = time.time() - 1
    undo = with_env({"ERGO_TIER_NHOT": "grown", "ERGO_TIER_FILL": "prior"})
    lm.prefill_tier(0, floor_gb=0.0, mbps=1e6); time.sleep(0.3)
    assert lm.tpre.is_alive() and not lm.tmap and lm._src(1, 5) == (None, True), "should wait for grow + hold"
    rt.nhot = 3; rt.grown = True; lm.tpre.join(); undo()
    assert sorted(lm.tmap) == [(1, 3), (1, 4), (2, 3), (2, 4)] and not lm._held(), sorted(lm.tmap)   # grown nhot 3
    check_rows(lm, lay, ref)
    rt, lm = fresh(lay, nio, hold=False)
    undo = with_env({"ERGO_TIER_NHOT": "4"}); lm.prefill_tier(0, floor_gb=0.0, mbps=1e6); lm.tpre.join(); undo()
    assert sorted(lm.tmap) == [(1, 4), (1, 5), (2, 4), (2, 5)], sorted(lm.tmap)
    print("8 ERGO_TIER_NHOT grown (waits for grow, hold kept) / integer  OK")

    # 8b. ERGO_TIER_FILL=decode: ranking file order, nhot ignored; malformed -> prior fill
    perm = {str(L): [5, 0, 3] + [e for e in range(EN.NE) if e not in (5, 0, 3)] for L in range(EN.L0, EN.L0 + EN.NL)}
    perm["2"] = [3, 1] + [e for e in range(EN.NE) if e not in (3, 1)]
    fp = f"{d}/tier_decode.json"; json.dump(dict(perm, _meta={}), open(fp, "w"))
    rt, lm = fresh(lay, nio, hold=True)
    undo = with_env({"ERGO_TIER_FILL": "decode", "ERGO_TIER_DECODE": fp, "ERGO_TIER_NHOT": "boot"})
    lm.prefill_tier(2, floor_gb=0.0, mbps=1e6); lm.tpre.join(); undo()
    assert sorted(lm.tmap) == [(1, 0), (1, 5), (2, 1), (2, 3)], sorted(lm.tmap)
    check_rows(lm, lay, ref)
    rt.lay = lay; reset(rt)                              # decode promotions of tier experts come from those rows
    X = run_streamer(rt, [(1, 5), (1, 0), (1, 2), (2, 3)], {"ERGO_DEC_RAMTIER": "1"})
    assert X.stats["tier_hit"] == 3 and X.stats["tier_miss"] == 1
    assert all(torch.equal(v, ref[k]) for k, v in slots_of(rt).items())
    bad = dict(perm); bad["1"] = [0] * EN.NE; json.dump(bad, open(fp, "w"))
    rt, lm = fresh(lay, nio, hold=False)
    undo = with_env({"ERGO_TIER_FILL": "decode", "ERGO_TIER_DECODE": fp})
    lm.prefill_tier(2, floor_gb=0.0, mbps=1e6); lm.tpre.join(); undo()
    assert sorted(lm.tmap) == [(1, 2), (1, 3), (2, 2), (2, 3)], sorted(lm.tmap)
    print("8 ERGO_TIER_FILL=decode: ranking order, slots from the tier byte-identical; malformed -> prior  OK")
    # 8c. ERGO_TIER_QUOTA=decode: per-layer rows from "_quota", same total, largest remainder, capped at NE
    fq = f"{d}/tier_q.json"; json.dump({"_quota": {str(L): (L % 5) + 1 for L in range(1, 64)}}, open(fq, "w"))
    q = LF.decode_quota(EN, 63, 48 * 63, fq)
    assert sum(q.values()) == 48 * 63 and set(q) == set(range(1, 64)) and max(q.values()) <= EN.NE
    assert q[4] > q[5] and abs(q[4] / q[5] - 5.0) < 0.1, q
    json.dump({"1": list(range(256))}, open(fq, "w"))
    try:
        LF.decode_quota(EN, 63, 100, fq); bad = False
    except KeyError:
        bad = True
    assert bad
    print("8 ERGO_TIER_QUOTA=decode: per-layer rows proportional to _quota, total kept; no _quota -> error (uniform)  OK")


if __name__ == "__main__":
    main()
