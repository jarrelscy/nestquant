"""Verify-step MoE cost for DSpark draft lengths: decode-kernel time per rank-layer vs T (= k+1 tokens of one
request), on REAL consecutive-token routing windows from the NQ decode traces, 60 hot experts at level 4 (by window
frequency, ~ the live hot share). T > BMAX (8) runs as 8-token slices like ergo_nq.moe. One GPU, ~2 GiB.

  CUDA_VISIBLE_DEVICES=3 python bench_verify.py [--L 33] [--nwin 200]

Prints us/rank-layer per T and the ratio vs T=1; x63 layers ~ the verify step's MoE kernel time (the route-row
collective and attention are on top: measure those in the served A/B). Traces: 6143 x 63 x 8 routing ids per seq.
"""
import argparse, glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
sys.path.insert(0, HERE)
import numpy as np, torch
import ergo_nq as EN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=33)
    ap.add_argument("--root", default="/pool/jarrelscy/models/Ergo-NQ-serve")
    ap.add_argument("--traces", default="/data/Jarrel/ergo-nq/decode/runs/nq_full/seq")
    ap.add_argument("--nwin", type=int, default=200)
    ap.add_argument("--nhot", type=int, default=60)
    a = ap.parse_args()
    dev = "cuda:0"; EN.stack_limit(); rng = np.random.default_rng(0)
    Ts = [1, 2, 3, 4, 5, 8, 9]
    wins = {T: [] for T in Ts}
    fs = sorted(glob.glob(f"{a.traces}/*.npz")); rng.shuffle(fs)
    freq = np.zeros(EN.NE)
    for f in fs[:40]:
        d = np.load(f); li = int(np.nonzero(d["layers"] == a.L)[0][0]); n = int(d["n_prompt"])
        ids = d["ids"][n:, li].astype(np.int64)
        np.add.at(freq, ids.reshape(-1), 1)
        for T in Ts:
            for s in rng.integers(0, len(ids) - T, a.nwin // 40 + 1):
                wins[T].append(ids[s:s + T])
    hot = np.argsort(-freq)[:a.nhot]
    ly = EN.Layer(a.root, a.L, 0, dev)
    slots = torch.zeros(len(hot), EN.SLOT_B, dtype=torch.uint8, device=dev)
    rb = torch.empty(EN.RAW_B, dtype=torch.uint8).pin_memory()
    for j, e in enumerate(hot):
        ly.read_raw(int(e), rb.numpy()); EN.Layer.fill_slot(rb.to(dev), slots[j], ly.inv)
        ly.table[int(e)] = ly.rows(4, slots[j].data_ptr(), int(e))[0].to(dev)
    W = EN.Work(dev)
    hs = np.isin(np.concatenate([w.reshape(-1) for w in wins[1]]), hot).mean()
    print(f"L{a.L}: {a.nhot} hot at L4 -> {100 * hs:.1f}% of sampled routes at L4", flush=True)
    for T in (1, 4, 8):
        ws = [torch.as_tensor(w, device=dev) for w in wins[T][:a.nwin]]
        x = torch.randn(T, EN.H, device=dev).half(); o = torch.empty(T * EN.TOPK, EN.H, device=dev)
        res = []
        for cg in ([1, 8, 8], [1, 8, 4], [1, 4, 8], [1, 2, 8], [2, 8, 4], [1, 8, 16], [1, 8, 8, 1], [1, 4, 8, 2], [1, 8, 4, 2]):
            for cd in ([1, 8, 2], [1, 4, 2], [1, 8, 1], [2, 8, 1], [1, 4, 4], [1, 8, 2, 1], [1, 4, 2, 2], [1, 2, 2]):
                EN.CFG_GU[T], EN.CFG_DN[T] = cg, cd
                try:
                    for ids in ws[:3]:
                        EN.decode(ly.table, W, x, ids, out=o)
                    torch.cuda.synchronize(); e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True); e0.record()
                    for ids in ws:
                        EN.decode(ly.table, W, x, ids, out=o)
                    e1.record(); torch.cuda.synchronize()
                    res.append((e0.elapsed_time(e1) / len(ws) * 1000, cg, cd))
                except Exception as ex:
                    pass
        res.sort(key=lambda r: r[0])
        print(f"T={T}: best", [(round(u, 1), cg, cd) for u, cg, cd in res[:5]], "default",
              [round(u, 1) for u, cg, cd in res if cg == [1, 8, 8] and cd == [1, 8, 2]], flush=True)

if __name__ == "__main__":
    main()
