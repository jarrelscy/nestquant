"""CPU test (no GPU, no server) of ERGO_SWAP_LEAN / ERGO_SWAP_YIELD / ERGO_SWITCH_US (2026-12-07).
1. Layer.row4(ptr, e) == Layer.rows(4, ptr, e)[0] for every expert (fake layer tensors).
2. Mailbox.post_lean == Mailbox.post: identical stage / seq contents over a random promote / demote sequence (pin_memory and
   CUDA streams stubbed on CPU; the apply kernel simulated: applied = seq).
3. GIL model: a 'worker' thread that wakes every 2 ms for a short Python step, against a 'streamer' thread doing groups of 16
   promotions of host work (the measured per-promotion Python: Layer.rows + small tensor ops) between 2 ms 'reads':
   worker wake-up delay p50 / p99 / mean for default, YIELD, SWITCH_US=200, LEAN(+YIELD).
  NQ_HOME=<tree> python test_swaplean_cpu.py"""
import contextlib, importlib.util, os, sys, threading, time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["ERGO_KNOBS"] = "/nonexistent"
spec = importlib.util.spec_from_file_location("en", f"{HERE}/ergo_nq.py"); E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
NE, TBL_W = E.NE, E.TBL_W
ok = True

# 1
ly = E.Layer.__new__(E.Layer)
t = lambda: torch.zeros(NE, 7)
ly.base = [t(), t()]; ly.d4 = [t(), t()]; ly.var = [t(), t()]; ly.sc = {2: t(), 4: t()}
ly.lr = torch.zeros(9); ly.lr4 = torch.zeros(9)
g = torch.Generator().manual_seed(0)
ly.lr_off = torch.randint(0, 1 << 20, (NE,), generator=g); ly.lr4_off = torch.randint(0, 1 << 20, (NE,), generator=g)
ly.ru = torch.randint(0, 40, (NE,), generator=g); ly.rd = torch.randint(0, 40, (NE,), generator=g)
same = all(torch.equal(ly.row4(p, e), ly.rows(4, p, e)[0]) for e in range(NE) for p in (1 << 40, (1 << 40) + 4096 * e))
print("1. row4 == rows(4)[0] for all experts:", same); ok &= same

# 2
torch.Tensor.pin_memory = lambda self: self.clone()
torch.cuda.stream = lambda st: contextlib.nullcontext()
class FL: table = torch.zeros(NE, TBL_W, dtype=torch.int64)
A, B = E.Mailbox(FL()), E.Mailbox(FL())
rng = np.random.default_rng(1); same = True
for it in range(2000):
    e = int(rng.integers(NE)); row = ly.rows(2)[e] if rng.random() < 0.5 else ly.rows(4, int(rng.integers(1 << 40)), e)[0]
    A.post(e, row, None); B.post_lean(e, row.clone(), None)
    for M in (A, B):                                   # apply kernel: consumes the new seq
        M.applied_host[e] = int(M.seq[e]); M.pins.clear()
    same &= torch.equal(A.stage, B.stage) and torch.equal(A.seq, B.seq)
print("2. Mailbox.post_lean == post over 2000 random posts (stage + seq):", same); ok &= same


# 3
def gil_model(yield_, switch_us, lean, dur=4.0):
    sys.setswitchinterval(switch_us * 1e-6)
    stop = [False]; delays = []

    def promo():                                        # host work of one promotion
        if lean:
            ly.row4(1 << 40, 7)
            for _ in range(6): torch.empty(1)           # remaining dispatches (copies, repack launches, event)
        else:
            ly.rows(4, 1 << 40, 7)
            for _ in range(10): torch.empty(1)
            torch.tensor([1], dtype=torch.int32).clone(); ly.rows(2)[7].clone()   # pin_memory staging copies

    def streamer():
        while not stop[0]:
            time.sleep(0.002)                           # reads / H2D wait (GIL released)
            for _ in range(16):
                promo()
                if yield_:
                    time.sleep(0)

    def worker():
        while not stop[0]:
            t0 = time.perf_counter(); time.sleep(0.002)
            delays.append(time.perf_counter() - t0 - 0.002)  # time past the wake-up = waiting for the GIL (+ timer slack)
            sum(range(200))                             # the step's own Python
    th = [threading.Thread(target=streamer), threading.Thread(target=worker)]
    [x.start() for x in th]; time.sleep(dur); stop[0] = True; [x.join() for x in th]
    sys.setswitchinterval(0.005)
    d = np.asarray(delays) * 1e3
    return np.percentile(d, 50), np.percentile(d, 99), d.mean()


torch.set_num_threads(1)
base = None
for name, y, sw, ln in (("idle (no streamer work)", None, 5000, False), ("default", False, 5000, False), ("YIELD", True, 5000, False),
                        ("SWITCH_US=200", False, 200, False), ("LEAN", False, 5000, True), ("LEAN+YIELD", True, 5000, True)):
    if y is None:
        stop = [False]
        d = []
        for _ in range(1000):
            t0 = time.perf_counter(); time.sleep(0.002); d.append(time.perf_counter() - t0 - 0.002)
        d = np.asarray(d) * 1e3; r = (np.percentile(d, 50), np.percentile(d, 99), d.mean())
    else:
        r = gil_model(y, sw, ln)
    print(f"3. {name:24s} worker wake-up delay p50 {r[0]:.3f} ms  p99 {r[1]:.3f} ms  mean {r[2]:.3f} ms")
print("ALL PASS" if ok else "FAIL")
