"""1-GPU microbench + correctness of the prefill MoE paths on real weights (one layer, TP rank 0).

  docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=<g> ... python bench_pf.py --L 33 --T 8192 --l4 96
Routing: T x 8 distinct experts sampled from the layer's prefill prior (serving/prior.json); --l4 most frequent experts
at level 4 (residuals read from the shard like the LMPF ring). Compares gmm / fused against prefill_rows (per-expert
fp32 reference) on the pre-norm route rows, and the normalised weighted sum (this rank's rows as if full rows).
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
NQ = os.path.abspath(f"{HERE}/../../..")
os.environ.setdefault("NQ_HOME", NQ)
sys.path.insert(0, HERE)
import numpy as np, torch
import ergo_nq as EN
import pf_fused as PF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=33); ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--l4", type=int, default=96); ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--root", default="/pool/jarrelscy/models/Ergo-NQ-serve")
    ap.add_argument("--ref", type=int, default=1, help="run the per-expert fp32 reference (slow)")
    ap.add_argument("--impls", default="gmm,fused"); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rmax", type=int, default=0, help="window-scale segment groups (wmoe), e.g. 16384")
    ap.add_argument("--gemm", default="triton", help="triton | cublas (pf_fused expert GEMMs)")
    ap.add_argument("--sweep", default="", help="fused tile sweep: 'UP:BM,BK,W,S;...|DN:...' -> times each")
    a = ap.parse_args(); dev = torch.device("cuda:0"); L, T = a.L, a.T
    os.environ["ERGO_PFF_GEMM"] = a.gemm
    EN.stack_limit()
    t0 = time.time()
    ly = EN.Layer(a.root, L, 0, dev)
    print(f"layer {L} loaded {time.time() - t0:.1f}s", flush=True)
    prior = np.asarray(json.load(open(f"{a.root}/serving/prior.json"))[str(L)], np.float64) + 1.0
    p = torch.tensor(prior / prior.sum())
    g = torch.Generator().manual_seed(0)
    ids = torch.multinomial(p.expand(T, -1).contiguous(), EN.TOPK, replacement=False, generator=g).to(dev)
    x = (torch.randn(T, EN.H, generator=g) * 1.0).to(torch.bfloat16).to(dev)
    # level-4 experts (most frequent)
    ex4 = np.argsort(-prior)[:a.l4].tolist()
    table = ly.table.clone(); lv = np.full(EN.NE, 2, np.int64)
    if ex4:
        slots = torch.zeros(len(ex4), EN.SLOT_B, dtype=torch.uint8, device=dev)
        rb = torch.empty(EN.RAW_B, dtype=torch.uint8).pin_memory()
        for j, e in enumerate(ex4):
            ly.read_raw(e, rb.numpy()); EN.Layer.fill_slot(rb.to(dev), slots[j], ly.inv)
            table[e] = ly.rows(4, slots[j].data_ptr(), e)[0].to(dev); lv[e] = 4
    torch.cuda.synchronize()
    print(f"l4 {len(ex4)} experts ready {time.time() - t0:.1f}s; routes/expert max {int(torch.bincount(ids.reshape(-1)).max())}", flush=True)
    EN.RT.pfx = {}
    Wa = torch.empty(a.G, EN.I, EN.H, dtype=torch.float16, device=dev)
    Wd = torch.empty(a.G, EN.H, EN.I, dtype=torch.float16, device=dev)
    lrp = ly.lrpad.to(dev)
    lrq = PF.lrpad_dev(ly, torch.full_like(lrp, 7.0), EN.H, EN.I); torch.cuda.synchronize()
    print(f"lrpad_dev == lrpad: {bool(torch.equal(lrq, lrp))}", flush=True)
    N = T * EN.TOPK
    outs = {}

    def mk_sink(out):
        def sink(ri, y):
            out[ri] = y.to(torch.bfloat16).float()   # = the server (bf16 route-row buffers)
        return sink

    def run(impl, out, prof=None):
        sink = mk_sink(out) if out is not None else (lambda ri, y: None)
        if impl == "gmm":
            EN.prefill_rows_gmm(ly, lv, x, ids, Wa, Wd, sink, table=table)
        elif impl == "fused":
            PF.prefill_rows_fused(EN, ly, lv, x, ids, Wa, Wd, sink, table=table, lrp=lrp, prof=prof, rmax=a.rmax or None)
        elif impl == "ref":
            EN.prefill_rows(ly, lv, x, ids, Wa, Wd, G=a.G, sink=sink, table=table)

    impls = a.impls.split(",") + (["ref"] if a.ref else [])
    for impl in impls:
        out = torch.zeros(N, EN.H, dtype=torch.float32, device=dev)
        run(impl, out); torch.cuda.synchronize()
        outs[impl] = out
        if impl == "ref":
            continue
        ts = []
        for _ in range(a.reps):
            torch.cuda.synchronize(); t = time.time(); run(impl, None); torch.cuda.synchronize(); ts.append(time.time() - t)
        fl = 2 * 2 * N * EN.H * EN.I
        print(f"{impl:6s} T={T}: {min(ts) * 1e3:7.1f} ms (min of {a.reps}; {fl / min(ts) / 1e12:.1f} TFLOPS eff over the "
              f"layer's {fl / 1e12:.2f} TFLOP)", flush=True)
        torch.cuda.synchronize(); b0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        run(impl, None); torch.cuda.synchronize()
        print(f"   {impl} transient peak (rows path only, excl. moe() buffers): "
              f"{(torch.cuda.max_memory_allocated() - b0) / 2**30:.2f} GiB", flush=True)
        if impl == "fused":
            prof = {}
            torch.cuda.synchronize(); run(impl, None, prof); torch.cuda.synchronize()
            print("   fused split (ms): " + ", ".join(f"{k} {sum(s.elapsed_time(e) for s, e in v):.1f}" for k, v in prof.items()))
    if a.sweep:
        for part in a.sweep.split("|"):
            which, cfgs = part.split(":")
            for cf in cfgs.split(";"):
                v = [int(t) for t in cf.split(",")]
                ev = "ERGO_PFF_UP" if which == "UP" else "ERGO_PFF_DN"; oldenv = os.environ.get(ev)
                os.environ[ev] = cf                 # prefill_rows_fused re-reads the tile config per call
                old = (PF.Cfg.UP_BM, PF.Cfg.UP_BK, PF.Cfg.UP_W, PF.Cfg.UP_S) if which == "UP" else (PF.Cfg.DN_BM, PF.Cfg.DN_BK, PF.Cfg.DN_W, PF.Cfg.DN_S)
                if which == "UP":
                    PF.Cfg.UP_BM, PF.Cfg.UP_BK, PF.Cfg.UP_W, PF.Cfg.UP_S = v
                else:
                    PF.Cfg.DN_BM, PF.Cfg.DN_BK, PF.Cfg.DN_W, PF.Cfg.DN_S = v
                try:
                    run("fused", None); prof = {}
                    torch.cuda.synchronize(); t = time.time(); run("fused", None, prof); torch.cuda.synchronize()
                    print(f"sweep {which} {cf}: {(time.time() - t) * 1e3:.1f} ms; " + ", ".join(f"{k} {sum(s.elapsed_time(e) for s, e in vv):.1f}" for k, vv in prof.items()), flush=True)
                except Exception as ex:
                    print(f"sweep {which} {cf}: FAIL {str(ex)[:120]}", flush=True)
                if oldenv is None:
                    os.environ.pop(ev, None)
                else:
                    os.environ[ev] = oldenv
    # pf_decode alone
    cnt = torch.bincount(ids.reshape(-1), minlength=EN.NE).cpu().tolist(); exl = [e for e in range(EN.NE) if cnt[e]]
    torch.cuda.synchronize(); t = time.time()
    for g0 in range(0, len(exl), a.G):
        EN.ext().pf_decode(table, torch.tensor(exl[g0:g0 + a.G], dtype=torch.int32, device=dev), Wa, Wd, EN.H, EN.I, 1)
    torch.cuda.synchronize(); print(f"pf_decode alone: {(time.time() - t) * 1e3:.1f} ms for {len(exl)} experts", flush=True)
    # correctness
    ref = outs.get("ref")
    w = torch.rand(T, EN.TOPK, generator=g).to(dev); w = w / w.sum(1, keepdim=True)

    def fin(o):
        o = o.view(T, EN.TOPK, EN.H)
        return ((o * torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).float() * w[..., None]).sum(1)
    base = ref if ref is not None else outs["gmm"]
    fb = fin(base)
    for k, o in outs.items():
        if o is base:
            continue
        d = (o - base).abs()
        fo = fin(o)
        print(f"{k} vs {'ref' if ref is not None else 'gmm'}: rows max abs {d.max():.3e} rel {float((o - base).norm() / base.norm()):.3e} | "
              f"normed out max abs {(fo - fb).abs().max():.3e} rel {float((fo - fb).norm() / fb.norm()):.3e} "
              f"(out rms {float(fb.square().mean().sqrt()):.3f})", flush=True)
    print(f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
