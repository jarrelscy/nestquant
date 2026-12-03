"""GPU test of the serving runtime pieces on one rank (no vLLM): Streamer promote/demote through the Mailbox and the
LMPF ring table, against directly built level-4 rows.

  CUDA_VISIBLE_DEVICES=3 python test_runtime.py [--L 33]
"""
import argparse, os, sys, time, types
HERE = os.path.dirname(os.path.abspath(__file__))
NQ = os.path.abspath(f"{HERE}/../../..")
os.environ.setdefault("NQ_HOME", NQ)
sys.path.insert(0, HERE)
import numpy as np, torch
import ergo_nq as EN


def rel(a, b):
    return float((a - b).float().norm() / b.float().norm().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--L", type=int, default=33)
    ap.add_argument("--root", default="/pool/jarrelscy/models/Ergo-NQ-serve")
    a = ap.parse_args(); dev = torch.device("cuda:0"); L = a.L
    EN.stack_limit()
    ly = EN.Layer(a.root, L, 0, dev); ly.MB = EN.Mailbox(ly); ly.slot = {}
    rt = types.SimpleNamespace(lay={L: ly}, dev=dev, pool=EN.SlotPool(24, dev), hot=None, pr=None, rank=0)
    X = EN.Streamer(rt, nbuf=8)
    W = EN.Work(dev)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(4, EN.H, generator=g).to(dev).half()
    ex = [3, 17, 40, 77, 101, 150, 200, 250]
    ids = torch.tensor([ex] * 4, device=dev)
    y2 = EN.decode(ly.table, W, x, ids).clone()
    # reference level-4 rows built directly
    slots = torch.zeros(len(ex), EN.SLOT_B, dtype=torch.uint8, device=dev); rb = torch.empty(EN.RAW_B, dtype=torch.uint8).pin_memory()
    tab = ly.table.clone()
    for j, e in enumerate(ex):
        ly.read_raw(e, rb.numpy()); EN.Layer.fill_slot(rb.to(dev), slots[j], ly.inv)
        tab[e] = ly.rows(4, slots[j].data_ptr(), e)[0].to(dev)
    y4 = EN.decode(tab, W, x, ids).clone()
    print(f"L4 vs L2 rows differ (sanity): rel {rel(y4, y2):.3f}")
    # streamer promote -> mailbox apply -> decode
    X.submit([(L, e) for e in ex], [])
    t = time.time()
    while not X.idle() or X.q.qsize():
        time.sleep(0.01)
    time.sleep(0.05)
    ly.MB.apply(); torch.cuda.synchronize()
    print(f"promote {len(ex)} experts {time.time() - t:.2f}s; slots in use {len(ly.slot)}; io {X.stats}")
    yS = EN.decode(ly.table, W, x, ids)
    print(f"streamer-promoted vs direct level 4: rel {rel(yS, y4):.2e} (expect 0)")
    # demote half
    X.submit([], [(L, e) for e in ex[:4]])
    while not X.idle() or X.q.qsize():
        ly.MB.apply(); torch.cuda.synchronize(); time.sleep(0.01)
    ly.MB.apply(); torch.cuda.synchronize(); X._reap()
    yD = EN.decode(ly.table, W, x, ids).view(4, 8, EN.H)
    print(f"after demoting 4: demoted rows vs L2 {rel(yD[:, :4], y2.view(4, 8, EN.H)[:, :4]):.2e}, kept rows vs L4 "
          f"{rel(yD[:, 4:], y4.view(4, 8, EN.H)[:, 4:]):.2e}; free slots {len(rt.pool.free)}/24")
    # LMPF ring: prefill rows with ring rows == prefill rows with the direct level-4 table
    rt.hot = np.zeros((EN.NL, EN.NE), bool); rt.pr = torch.zeros(EN.NL, EN.NE)
    rt.pr[L - EN.L0, ex] = torch.arange(len(ex), 0, -1).float()
    lm = EN.LMPF(rt, len(ex))
    rt.hot[L - EN.L0, ex[4:]] = True      # these are 'hot' (resident via the streamer), the ring loads the rest by prior
    T = 64
    xp = torch.randn(T, EN.H, generator=g).to(dev).to(torch.bfloat16)
    idp = torch.stack([torch.tensor(ex)[torch.randperm(8, generator=g)] for _ in range(T)]).to(dev)
    Wa = torch.empty(16, EN.I, EN.H, dtype=torch.float16, device=dev); Wd = torch.empty(16, EN.H, EN.I, dtype=torch.float16, device=dev)
    lv = ly.table[:, 0].cpu().numpy()
    tabR, lvR, h = lm.table(L, ly, idp, lv)
    pR = EN.prefill_rows(ly, lvR, xp, idp, Wa, Wd, table=tabR); lm.release(h)
    lvD = np.full(EN.NE, 2); lvD[ex] = 4
    pD = EN.prefill_rows(ly, lvD, xp, idp, Wa, Wd, table=tab)
    print(f"LMPF ring prefill vs direct level-4 prefill: rel {rel(pR, pD):.2e} (expect 0); ring stats {lm.stats}; "
          f"levels {sorted(set(lvR[ex].tolist()))}")
    print(f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
