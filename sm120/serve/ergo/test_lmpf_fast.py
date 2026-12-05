"""1-GPU check of the LMPF ring loaders: slots of lmpf_fast (buffered, O_DIRECT, RAM tier fill + hit) == ergo_nq.LMPF,
and load GB/s. Run one process per rank at once (--rank r, all on one GPU is fine) for the 4-drive aggregate.
  CUDA_VISIBLE_DEVICES=0 python test_lmpf_fast.py --rank 0 --Ls 20,33,47 [--n 96] [--modes orig,buf,dio,tier,gds,gdstier,stripe,gdsstripe]
  gds/gdstier: ERGO_GDS=1 (cuFile; needs ERGO_CUFILE_HOME, CUFILE_ENV_PATH_JSON)"""
import argparse, os, sys, time, types
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
sys.path.insert(0, HERE)
import numpy as np, torch
import ergo_nq as EN, lmpf_fast


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--Ls", default="33"); ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--rank", type=int, default=0); ap.add_argument("--modes", default="orig,buf,dio,tier")
    ap.add_argument("--root", default="/pool/jarrelscy/models/Ergo-NQ-serve"); ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--stripe", default="/nvme{d}/ergonq2")
    ap.add_argument("--dev", type=int, default=0, help="device index (all GPUs visible: GDS_TRIM test)")
    a = ap.parse_args(); dev = torch.device("cuda", a.dev); torch.cuda.set_device(dev); Ls = [int(v) for v in a.Ls.split(",")]
    EN.stack_limit()
    lay = {L: EN.Layer(a.root, L, a.rank, dev) for L in Ls}
    rt = types.SimpleNamespace(rank=a.rank, lay=lay, dev=dev, hot=np.zeros((EN.NL, EN.NE), bool), pr=torch.rand(EN.NL, EN.NE))
    rng = np.random.default_rng(a.rank)
    ex = {L: sorted(rng.choice(EN.NE, a.n, replace=False).tolist()) for L in Ls}
    while time.time() < a.start:                       # sync start across rank processes
        time.sleep(0.01)
    refs = {}

    def run(lm, tag):
        torch.cuda.synchronize(); t = time.time(); outs = {}
        exo = {L: (lm.order(L, ex[L]) if hasattr(lm, "order") else ex[L]) for L in Ls}   # ERGO_STRIPE_ORDER ring order
        torch.cuda.synchronize(); t = time.time()
        for L in Ls:
            exo[L] = list(exo[L]); ev = lm._load(0, L, exo[L]); ev.synchronize(); o = lm.buf[0, :a.n].clone()
            if exo[L] != ex[L]:                        # back to the reference order: slot of expert e
                pos = {e: j for j, e in enumerate(exo[L])}
                o = o[torch.tensor([pos[e] for e in ex[L]], device=o.device)]
            outs[L] = o
        dt = time.time() - t; nb = len(Ls) * a.n * EN.RAW_B
        print(f"rank {a.rank} {tag:10s}: {dt * 1e3:7.1f} ms for {len(Ls)} x {a.n} x {EN.RAW_B / 1e6:.2f} MB = "
              f"{nb / dt / 1e9:5.1f} GB/s | {({k: v for k, v in lm.stats.items() if k.startswith('tier') or k in ('read_s', 'gds_reads')})}",
              flush=True)
        if refs:
            print(f"   {tag} == orig: {all(torch.equal(outs[L], refs[L]) for L in Ls)}", flush=True)
        return outs
    modes = a.modes.split(",")
    if "orig" in modes:
        refs.update(run(EN.LMPF(rt, a.n), "orig"))
    for m, env in (("buf", dict(ERGO_LMPF_DIO="0", ERGO_RING_RAM_GB="0")), ("dio", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0")),
                   ("gds", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="1")),
                   ("stripe", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="0", ERGO_STRIPE=a.stripe)),
                   ("gdsstripe", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="1", ERGO_STRIPE=a.stripe)),
                   ("async", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="0", ERGO_LMPF_ASYNC="1")),
                   ("asyncstripe", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="0", ERGO_LMPF_ASYNC="1", ERGO_STRIPE=a.stripe)),
                   ("gdsasync", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="1", ERGO_LMPF_ASYNC="1")),
                   ("gdsasyncstripe", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="1", ERGO_LMPF_ASYNC="1", ERGO_STRIPE=a.stripe)),
                   ("gdsasyncstripeord", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="1", ERGO_LMPF_ASYNC="1", ERGO_STRIPE=a.stripe, ERGO_STRIPE_ORDER="1")),
                   ("dq", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="0", ERGO_STRIPE=a.stripe, ERGO_STRIPE_ORDER="1", ERGO_LMPF_DQ="1")),
                   ("gdsdq", dict(ERGO_LMPF_DIO="1", ERGO_RING_RAM_GB="0", ERGO_GDS="1", ERGO_STRIPE=a.stripe, ERGO_STRIPE_ORDER="1", ERGO_LMPF_DQ="1"))):
        if m in modes:
            os.environ.update(env); run(lmpf_fast.make(EN)(rt, a.n), m); os.environ["ERGO_STRIPE"] = ""; os.environ["ERGO_LMPF_ASYNC"] = "0"; os.environ["ERGO_STRIPE_ORDER"] = "0"; os.environ["ERGO_LMPF_DQ"] = "0"
    if "tier" in modes:
        os.environ.update(ERGO_LMPF_DIO="1", ERGO_RING_RAM_NL=str(len(Ls)),
                          ERGO_RING_RAM_GB=str(len(Ls) * a.n * (EN.RAW_B + 8192) / 2**30 * 1.01))
        lm = lmpf_fast.make(EN)(rt, a.n)
        run(lm, "tier fill"); run(lm, "tier hit")
    if "gdstier" in modes:                             # tier fill (pread) + misses (cuFile) mixed, then hits
        os.environ.update(ERGO_LMPF_DIO="1", ERGO_GDS="1", ERGO_RING_RAM_NL=str(len(Ls)),
                          ERGO_RING_RAM_GB=str(len(Ls) * a.n * (EN.RAW_B + 8192) / 2**30 * 0.5))
        lm = lmpf_fast.make(EN)(rt, a.n)
        run(lm, "gdstier 1"); run(lm, "gdstier 2")
    os.environ["ERGO_GDS"] = "0"


if __name__ == "__main__":
    main()
