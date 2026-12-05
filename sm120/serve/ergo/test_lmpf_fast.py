"""1-GPU check: lmpf_fast ring loads (double-buffered, RAM tier fill pass + hit pass) == ergo_nq.LMPF slots, and
load times. CUDA_VISIBLE_DEVICES=0 python test_lmpf_fast.py [--L 33] [--n 96]"""
import argparse, os, sys, time, types
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
sys.path.insert(0, HERE)
import numpy as np, torch
import ergo_nq as EN, lmpf_fast


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--L", type=int, default=33); ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--root", default="/pool/jarrelscy/models/Ergo-NQ-serve"); ap.add_argument("--gb", type=float, default=1.0)
    a = ap.parse_args(); dev = torch.device("cuda:0"); L = a.L
    EN.stack_limit()
    ly = EN.Layer(a.root, L, 0, dev)
    rt = types.SimpleNamespace(lay={L: ly}, dev=dev, hot=np.zeros((EN.NL, EN.NE), bool), pr=torch.rand(EN.NL, EN.NE))
    ex = list(range(a.n))

    def load(lm, tag):
        torch.cuda.synchronize(); t = time.time()
        ev = lm._load(0, L, ex); ev.synchronize()
        print(f"{tag}: {(time.time() - t) * 1e3:.1f} ms for {a.n} x {EN.RAW_B / 1e6:.2f} MB "
              f"({a.n * EN.RAW_B / (time.time() - t) / 1e9:.1f} GB/s) stats {lm.stats}", flush=True)
        return lm.buf[0, :a.n].clone()
    ref = load(EN.LMPF(rt, a.n), "orig LMPF")
    os.environ["ERGO_RING_RAM_GB"] = "0"
    f0 = load(lmpf_fast.make(EN)(rt, a.n), "fast, no tier")
    os.environ["ERGO_RING_RAM_GB"] = str(a.gb * EN.NL)        # quota per layer = gb worth of rows
    lm = lmpf_fast.make(EN)(rt, a.n)
    f1 = load(lm, "fast, tier fill pass")
    f2 = load(lm, "fast, tier hit pass")
    for k, v in (("no tier", f0), ("fill", f1), ("hit", f2)):
        print(f"{k} == orig: {bool(torch.equal(v, ref))}")


if __name__ == "__main__":
    main()
