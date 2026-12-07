"""CPU test (no GPU, no server) of ERGO_SWAP_PACE in Streamer.run (2026-12-07).
1. Boot load (Runtime.start -> X.run(..., pace=False)) with PACE on and NO engine step / credit: completes (was a deadlock).
2. A paced promotion batch with no engine steps (idle server): completes after ERGO_SWAP_PACE_WAIT_MS per promotion.
3. Paced batch with credits from a simulated engine step loop (on_step: +PACE per step, burst 2*PACE): ~PACE promotions/step.
4. Bulk submits (post-grow topup, slot-borrow refill) carry pace=False through the queue.
  NQ_HOME=<tree> python test_swappace_cpu.py"""
import contextlib, importlib.util, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(ERGO_SWAP_PACE="4", ERGO_SWAP_PACE_WAIT_MS="20", ERGO_KNOBS="/nonexistent")
spec = importlib.util.spec_from_file_location("en", f"{HERE}/ergo_nq.py"); E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
assert E._SWAP_PACE == 4
torch.cuda.stream = lambda st: contextlib.nullcontext()
class Ev:
    def record(s, *a): pass
    def synchronize(s): pass
    def query(s): return True
torch.cuda.Event = lambda *a, **k: Ev()
class St:
    def synchronize(s): pass
E.Layer.fill_slot = staticmethod(lambda raw, slot, inv: None)
class MB:
    def __init__(s): s.pins = []; s.n = 0
    def done(s, e): return True
    def post(s, e, row, st): s.n += 1
class Ly:
    def __init__(s): s.slot = {}; s.MB = MB(); s.inv = None; s.rows2 = torch.zeros(E.NE, E.TBL_W, dtype=torch.int64)
    def rows(s, level, ptr=None, e=None): return torch.zeros(1, E.TBL_W, dtype=torch.int64)
class RT: pass
rt = RT(); rt.lay = {L: Ly() for L in range(E.L0, E.L0 + E.NL)}; rt.held = False
rt.pool = E.SlotPool.__new__(E.SlotPool); rt.pool.dev = torch.device("cpu"); rt.pool.chunks = []; rt.pool.base = []; rt.pool.n = 0; rt.pool.free = []
rt.pool.chunks.append(torch.zeros(E.NL * 60, 8, dtype=torch.uint8)); rt.pool.base.append(0); rt.pool.free = list(range(E.NL * 60)); rt.pool.n = E.NL * 60
X = E.Streamer.__new__(E.Streamer)
X.rt = rt; X.st = St(); X.lm = None; X.dio = None; X.nb = 16; n = 32
X.hb = [torch.zeros(8, dtype=torch.uint8) for _ in range(n)]; X.gb = [torch.zeros(8, dtype=torch.uint8) for _ in range(n)]
X.ev = [None] * n; X.pend = []; X.busy = False; X.stats = dict(ups=0, downs=0, bytes=0, t=0.0, read_t=0.0); X.credit = 0.0; X.prof = []
X.stage = lambda grp, o: None
ok = True

# 1. boot load, no credit
boot = [(L, e) for L in range(E.L0, E.L0 + E.NL) for e in range(44)]
th = threading.Thread(target=X.run, args=(boot, []), kwargs=dict(pace=False)); t0 = time.time(); th.start(); th.join(10)
c1 = not th.is_alive() and X.stats["ups"] == len(boot)
print(f"1. boot load {len(boot)} promotions, PACE 4, no engine step: completed {c1} in {time.time() - t0:.2f}s"); ok &= c1

# 2. paced, idle server
ups = [(E.L0, e) for e in range(100, 105)]; t0 = time.time(); X.run(ups, []); dt = time.time() - t0
c2 = X.stats["ups"] == len(boot) + 5 and 0.08 <= dt <= 1.0
print(f"2. paced 5 promotions, no steps: completed in {dt:.3f}s (5 x 20 ms wait) -> {c2}"); ok &= c2

# 3. paced with engine-step credits (on_step adds PACE per 10 ms step, burst 2*PACE)
stop = [False]; steps = [0]
def ticker():
    while not stop[0]:
        time.sleep(0.01); X.credit = min(X.credit + 4, 8.0); steps[0] += 1
tk = threading.Thread(target=ticker); tk.start()
ups = [(E.L0 + 1, e) for e in range(100, 140)]; s0 = steps[0]; X.run(ups, []); ns = steps[0] - s0
stop[0] = True; tk.join()
c3 = 8 <= ns <= 14
print(f"3. paced 40 promotions with +4 credits per step: {ns} steps (expected ~9-10) -> {c3}"); ok &= c3

# 4. bulk submits carry pace=False through the queue
import queue
X.q = queue.Queue(); X.submit([(1, 2)], [], pace=False); X.submit([(1, 3)], [])
a_, b_ = X.q.get(), X.q.get()
c4 = a_[2] is False and b_[2] is True
print("4. submit(pace=False) / default queued as", a_[2], b_[2], "->", c4); ok &= c4
print("ALL PASS" if ok else "FAIL")
