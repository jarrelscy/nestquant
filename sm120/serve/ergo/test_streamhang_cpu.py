"""CPU reproduction + regression test of the 2026-12-08 04:18Z streamer hang (incidents/20261208-0418-streamer-hang.md).
Mechanism: ERGO_SWAP_SKIP skipped a queued DEMOTION whose expert had been re-planned, while the same item's PROMOTION still ran,
so the item consumed a slot it never freed. Under a queue backlog the surplus exhausts the shared spare slots (ERGO_SPARE 64
for all layers); the next promotion then spins in `while not P.free` forever (nothing pending to reap: the balancing
demotions sit in LATER queue items) -> the streamer never goes idle -> the LMPFW slot borrow waits forever -> the other ranks
block in the borrow all-reduce -> shm broadcast timeout -> EngineDead. Timing-dependent (which items are superseded depends
on each rank's queue lag), hence one rank only.
Cases (synthetic shard files, CUDA mocked; the test_dec_ramtier_cpu harness):
 A. pool exhausted + skipped demotion + promotion, run() and run_pipe(): must return (old code: hangs) and keep slot accounting
 B. a borrow (rt.held) arriving while the streamer waits for a free slot / an unapplied mailbox: the streamer abandons its
    batch within ERGO_STREAM_HELD_ABORT_S and goes idle; the next item resyncs residency to the plan after the hold
 C. Streamer.loop + LMPFW _drain_streamer: a drain against a stuck streamer returns False after ERGO_LMPFW_DRAIN_MAX_S
    (borrow fails -> plain prefill) instead of waiting forever
 D. ERGO_STREAM_FAILSAFE=0: the old waits (no abandon) are restored (checked structurally, no hang run)
  NQ_HOME=<tree> python test_streamhang_cpu.py"""
import os, sys, threading, time, types, tempfile, queue
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.update(ERGO_STREAM_HELD_ABORT_S="0.2", ERGO_STREAM_WAIT_S="2", ERGO_LMPFW_DRAIN_MAX_S="1.5")
import numpy as np, torch
import test_dec_ramtier_cpu as H                      # CUDA mocks + synthetic layers / loader
EN, LF = H.EN, H.LF


def setup(nfree, pipe):
    d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); lay = H.mk_files(d)
    rt = H.mk_rt(lay, nslot=8); lm = H.mk_lmpf(rt, H.PyNio(), tier_rows=0); lm.tier = None; rt.lmpf = lm
    rt.hot = np.zeros((EN.NL, EN.NE), bool)
    for ly in lay.values():
        ly.rows2 = torch.zeros(EN.NE, EN.TBL_W, dtype=torch.int64)
    used = 8 - nfree; k = 0                           # fill the pool: residents (1, 0..)
    for L in H.LS:
        for e in range(H.NEX):
            if k < used:
                rt.lay[L].slot[e] = rt.pool.free.pop(); rt.hot[L - EN.L0, e] = True; k += 1
    old = {k_: os.environ.get(k_) for k_ in ("ERGO_DEC_RAMTIER", "ERGO_DEC_DIO", "ERGO_DEC_SETS")}
    os.environ.update(ERGO_DEC_RAMTIER="0", ERGO_DEC_DIO="1", ERGO_DEC_SETS="2")
    X = EN.Streamer(rt, nbuf=4)
    for k_, v in old.items():
        os.environ.pop(k_) if v is None else os.environ.__setitem__(k_, v)
    EN._DEC_PIPE = pipe
    return rt, X


def timed(fn, limit):
    out = {}; th = threading.Thread(target=lambda: out.setdefault("r", fn()), daemon=True); t0 = time.time(); th.start()
    th.join(limit); return (not th.is_alive()), time.time() - t0


ok = True
EN._SWAP_SKIP = True
for pipe in (False, True):
    # A. free 0; item: down (1,0) [re-planned -> skipped by the OLD skip], up (2,5) planned
    rt, X = setup(0, pipe)
    rt.hot[2 - EN.L0, 5] = True
    done, dt = timed(lambda: X.run([(2, 5)], [(1, 0)]), 6.0)
    res = sum(len(ly.slot) for ly in rt.lay.values())
    a = (done and res == 8 and len(rt.pool.free) + res + len(X.pend) == 8 and 5 in rt.lay[2].slot
         and 0 not in rt.lay[1].slot and X.stats.get("abandoned", 0) == 0)
    print(f"A pipe={pipe}: pool full, skipped-demotion + promotion item returns: {done} in {dt:.2f}s; residents {res}, "
          f"free {len(rt.pool.free)}, abandoned {X.stats.get('abandoned', 0)} -> {a}")
    ok &= a
    # B. a borrow arrives while the streamer waits for a free slot that nothing will free
    rt, X = setup(0, pipe)
    rt.hot[2 - EN.L0, 4] = True; rt.hot[2 - EN.L0, 5] = True
    rt.lay[1].MB = types.SimpleNamespace(done=lambda e: False, post=lambda *a: None, pins=[])   # mailbox never applied
    th = threading.Thread(target=lambda: X.run([(2, 4), (2, 5)], [(1, 1)]), daemon=True); th.start(); time.sleep(0.3)
    rt.held = True; t0 = time.time(); th.join(5.0); b = not th.is_alive(); dt = time.time() - t0
    print(f"B pipe={pipe}: borrow during a stuck wait -> streamer abandons and returns: {b} ({dt:.2f}s after held), "
          f"resync pending {getattr(X, 'resync', None)} -> {b and getattr(X, 'resync', False)}")
    ok &= b and getattr(X, "resync", False)
    rt.held = False
    # E. after the hold, the next item (e.g. the LMPFW refill) resyncs residency to the plan via the loop thread
    rt.lay[1].MB = types.SimpleNamespace(done=lambda e: True, post=lambda *a: None, pins=[])
    rt.hot[1 - EN.L0, 1] = False; rt.hot[2 - EN.L0, 5] = False
    X.submit([], []); t0 = time.time()
    while not X.idle() and time.time() - t0 < 5:
        time.sleep(0.01)
    time.sleep(0.05)
    resid = {(L, e) for L, ly in rt.lay.items() for e in ly.slot}
    plan = {(L, e) for L in H.LS for e in range(H.NEX) if rt.hot[L - EN.L0, e]}
    e_ = resid == plan and not X.resync
    print(f"E pipe={pipe}: after the hold, the loop resynced residency to the plan: {e_} ({len(resid)} residents)")
    ok &= e_

# C. drain bound: a streamer that never goes idle -> _drain_streamer returns False after ERGO_LMPFW_DRAIN_MAX_S
import ergo_lmpfw as LW
rt = types.SimpleNamespace(rank=0, dev=torch.device("cpu"), lay={}, held=True,
                           X=types.SimpleNamespace(idle=lambda: False, _reap=lambda: None, pend=[]))
S = LW.LMW.__new__(LW.LMW); S.rt = rt
done, dt = timed(lambda: S._drain_streamer(), 5.0)
c = done and dt < 3.0
print(f"C. _drain_streamer against a stuck streamer returns (False -> borrow fails -> plain prefill): {done} in {dt:.2f}s -> {c}")
ok &= c
# D. failsafe off -> original waits
src = open(f"{HERE}/ergo_nq.py").read()
d_ = "_STREAM_FAILSAFE" in src and 'os.environ.get("ERGO_STREAM_FAILSAFE", "1")' in src
print("D. ERGO_STREAM_FAILSAFE flag present (=0 restores the unbounded waits):", d_); ok &= d_
print("ALL PASS" if ok else "FAIL")
sys.stdout.flush(); os._exit(0 if ok else 1)
