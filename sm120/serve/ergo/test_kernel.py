"""GPU unit test of the Ergo serve kernels against the trace decoder's verified expert path (threads/40-ergo/ergo_nqdec).

For one layer and a subset of experts (half of them at level 4 via slots): the 4 TP ranks' per-route partial rows
(decode kernel, T = 1..8, and the prefill path) summed over ranks == the full expert y = down(relu(up x)^2) (pre-norm)
from ergo_nqdec (bf16 u like the reference model -> rel ~3-5e-3 expected; a layout bug gives rel ~1).
Also times the decode call (T = 1, 8 routes) per rank-layer.

  CUDA_VISIBLE_DEVICES=3 python test_kernel.py [--L 33]
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
NQ = os.path.abspath(f"{HERE}/../../..")
os.environ.setdefault("NQ_HOME", NQ)
sys.path.insert(0, HERE); sys.path.insert(0, f"{NQ}/threads/40-ergo")
import numpy as np, torch
import ergo_nq as EN


def rel(a, b):
    return float((a - b).float().norm() / b.float().norm().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=33)
    ap.add_argument("--root", default="/pool/jarrelscy/models/Ergo-NQ-serve")
    a = ap.parse_args()
    dev = "cuda:0"
    torch.manual_seed(0)
    EN.stack_limit()
    sub = [0, 5, 77, 107, 139, 200, 234, 255, 31, 64, 128, 190]
    hot = sub[::2]
    import ergo_nqdec as ND
    t = time.time()
    ref = ND.NQLayer(a.root, a.L, experts=sub, hot=hot, dev=dev)
    print(f"reference layer built {time.time() - t:.0f}s", flush=True)
    gen = torch.Generator().manual_seed(1)
    T = 8
    x = (torch.randn(T, EN.H, generator=gen) * 1.0).to(dev).to(torch.bfloat16)
    ids = torch.stack([torch.tensor(sub)[torch.randperm(len(sub), generator=gen)[:8]] for _ in range(T)]).to(dev)
    # reference rows [T, 8, H]
    yref = torch.zeros(T, 8, EN.H, device=dev)
    for t_ in range(T):
        for k in range(8):
            e = int(ids[t_, k])
            yref[t_, k] = ref.mlp([e], x[t_:t_ + 1].view(1, 1, EN.H)).float().view(EN.H)
    del ref; torch.cuda.empty_cache()
    out = {T_: torch.zeros(T_, 8, EN.H, device=dev) for T_ in (1, 2, 8)}
    outp = torch.zeros(T, 8, EN.H, device=dev)
    W = EN.Work(dev)
    times = []
    Wa = torch.empty(16, EN.I, EN.H, dtype=torch.float16, device=dev); Wd = torch.empty(16, EN.H, EN.I, dtype=torch.float16, device=dev)
    for r in range(EN.TP):
        t = time.time()
        ly = EN.Layer(a.root, a.L, r, dev, experts=sub)
        slots = torch.zeros(len(hot), EN.SLOT_B, dtype=torch.uint8, device=dev)
        rawb = torch.empty(EN.RAW_B, dtype=torch.uint8).pin_memory()
        lv = np.full(EN.NE, 2)
        for j, e in enumerate(hot):
            ly.read_raw(e, rawb.numpy())
            EN.Layer.fill_slot(rawb.to(dev), slots[j], ly.inv)
            ly.table[e] = ly.rows(4, slots[j].data_ptr(), e)[0].to(dev); lv[e] = 4
        torch.cuda.synchronize()
        print(f"rank {r}: layer built {time.time() - t:.1f}s", flush=True)
        xh = x.half()
        for T_ in out:
            out[T_] += EN.decode(ly.table, W, xh[:T_].contiguous(), ids[:T_].contiguous()).view(T_, 8, EN.H)
        outp += EN.prefill_rows(ly, lv, x, ids, Wa, Wd).view(T, 8, EN.H)
        # workspace self-cleaning check
        assert int(W.cnt_all.item()) == 0 and int(W.hmax.abs().sum().item()) == 0 and float(W.acc_d.abs().sum()) == 0
        # timing: T = 1
        x1, i1 = xh[:1].contiguous(), ids[:1].contiguous()
        o1 = torch.empty(8, EN.H, device=dev)
        for _ in range(5):
            EN.decode(ly.table, W, x1, i1, out=o1)
        torch.cuda.synchronize(); e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True); e0.record()
        for _ in range(50):
            EN.decode(ly.table, W, x1, i1, out=o1)
        e1.record(); torch.cuda.synchronize(); times.append(e0.elapsed_time(e1) / 50)
        del ly, slots; torch.cuda.empty_cache()
    for T_, o in out.items():
        print(f"decode T={T_}: rel vs reference {rel(o, yref[:T_]):.4e}  (L4 rows {rel(o[:, :, :][torch.isin(ids[:T_], torch.tensor(hot, device=dev))], yref[:T_][torch.isin(ids[:T_], torch.tensor(hot, device=dev))]):.4e})")
    print(f"prefill path: rel vs reference {rel(outp, yref):.4e}; decode T=8 vs prefill {rel(out[8], outp):.4e}")
    per = [rel(out[8][t_, k], yref[t_, k]) for t_ in range(T) for k in range(8)]
    print(f"per-route rel: max {max(per):.4e} median {np.median(per):.4e}")
    print(f"decode T=1 (8 routes) per rank-layer: {np.mean(times) * 1000:.1f} us (ranks {['%.0f' % (t * 1000) for t in times]}); "
          f"GPU shared with an encode worker; peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
