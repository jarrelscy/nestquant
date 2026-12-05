"""[mk_bench_moe.py = bench_verify.py + decode-megakernel variants: MKMODE=orig|runs|runs16, MKPERS=K1,K2 (0 grid, -P static
persistent P%, -(1000+P) row-block-major), CFGDN/CFGGU=cpw,sb,nst overrides, TS=1,8,9,16; every non-orig variant is checked
against the original kernel on 20 windows per T]
Verify-step MoE cost for DSpark draft lengths: decode-kernel time per rank-layer vs T (= k+1 tokens of one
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
    Ts = [int(t) for t in os.environ.get("TS", "1,8").split(",")]
    Ts = Ts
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
    if os.environ.get("CFGDN"):
        for t in range(1, 9): EN.CFG_DN[t] = [int(v) for v in os.environ["CFGDN"].split(",")]
    if os.environ.get("CFGGU"):
        for t in range(1, 9): EN.CFG_GU[t] = [int(v) for v in os.environ["CFGGU"].split(",")]
    hs = np.isin(np.concatenate([w.reshape(-1) for w in wins[1]]), hot).mean()
    print(f"L{a.L}: {a.nhot} hot at L4 -> {100 * hs:.1f}% of sampled routes at L4", flush=True)
    base = None
    for T in Ts:
        ws = [torch.as_tensor(w, device=dev) for w in wins[T][:a.nwin]]
        x = torch.randn(T, EN.H, device=dev).half()
        o = torch.empty(T * EN.TOPK, EN.H, device=dev)

        MODE = os.environ.get("MKMODE", "orig"); PERS = tuple(int(v) for v in os.environ.get("MKPERS", "0,0").split(","))
        import mk_decode as MK

        def run(ids):
            if MODE == "runs16":
                MK.decode2(EN, ly.table, W, x, ids, o, pers=PERS); return
            for i in range(0, T, EN.BMAX):
                j = min(T, i + EN.BMAX)
                if MODE == "orig":
                    EN.decode(ly.table, W, x[i:j].contiguous(), ids[i:j].contiguous(), out=o[EN.TOPK * i:EN.TOPK * j])
                else:
                    MK.decode2(EN, ly.table, W, x[i:j].contiguous(), ids[i:j].contiguous(), o[EN.TOPK * i:EN.TOPK * j], pers=PERS)
        if MODE != "orig":
            o_new = torch.empty_like(o); o_ref = torch.empty_like(o)
            for ids in ws[:20]:
                run(ids); o_new.copy_(o)
                for i in range(0, T, EN.BMAX):
                    j = min(T, i + EN.BMAX)
                    EN.decode(ly.table, W, x[i:j].contiguous(), ids[i:j].contiguous(), out=o_ref[EN.TOPK * i:EN.TOPK * j])
                err = ((o_new - o_ref).abs().max() / o_ref.abs().max()).item()
                assert err < 1e-4, err
            print(f"  T={T}: {MODE} pers {PERS} matches orig (20 windows, rel <= 1e-4)", flush=True)
        for ids in ws[:5]:
            run(ids)
        torch.cuda.synchronize(); e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True); e0.record()
        for ids in ws:
            run(ids)
        e1.record(); torch.cuda.synchronize()
        us = e0.elapsed_time(e1) / len(ws) * 1000; base = base or us
        dist = np.mean([len(np.unique(w)) for w in wins[T][:a.nwin]])
        print(f"T={T}: {us:7.1f} us/rank-layer  x{us / base:4.2f} vs T=1  ({dist:.1f} distinct experts; "
              f"x63 = {us * 63 / 1000:.1f} ms/step)", flush=True)


if __name__ == "__main__":
    main()
