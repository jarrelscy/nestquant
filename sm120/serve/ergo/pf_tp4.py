"""TP4 harness for the prefill MoE layer visit, end to end (ring loads + RAM tier + fused compute + RS + finalize), no
vLLM engine: 4 processes, vLLM TP group, real layers L0..L0+K (rank r loads tp{r}), routing sampled from the prior.
Times every visit with CUDA events at the ergo_nq _tick points (ERGO_PF_EVT=1, no syncs) plus host wall time.

  python pf_tp4.py --L0 31 --K 8 --T 8192 --passes 3      (env: ERGO_PF_IMPL, ERGO_RING_RAM_GB, ERGO_LMPF, ...)
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
os.environ.setdefault("ERGO_NQ", "/pool/jarrelscy/models/Ergo-NQ-serve")
os.environ.setdefault("ERGO_PF_IMPL", "fused"); os.environ["ERGO_PF_EVT"] = "1"
sys.path.insert(0, HERE)


def worker(r, a):
    import numpy as np, torch
    torch.cuda.set_device(r); dev = torch.device("cuda", r)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(4, r, "tcp://127.0.0.1:29531", r, "nccl")
        initialize_model_parallel(4)
    Ls = list(range(a.L0, a.L0 + a.K + 1))
    os.environ.setdefault("ERGO_RING_RAM_NL", str(len(Ls)))
    import ergo_nq as EN
    import vllm.models.ergo.model as M
    RT = EN.RT
    nhot = int(os.environ.get("ERGO_NHOT", "48"))
    with torch.device("cpu"):
        EN.stack_limit(); RT.dev = dev; RT.rank = r; RT.nhot = nhot
        RT.cnt = torch.zeros(EN.NL, EN.NE, dtype=torch.float32, device=dev)
        RT.pfx = dict(Wa=None, Wd=None)
        pr = np.asarray([json.load(open(os.environ["ERGO_NQ"] + "/serving/prior.json"))[str(L)] for L in range(EN.L0, EN.L0 + EN.NL)], np.float64)
        RT.pr = torch.tensor(pr / pr.sum(1, keepdims=True), dtype=torch.float32)
        RT.hot = np.zeros((EN.NL, EN.NE), bool); RT.hot[np.arange(EN.NL)[:, None], np.argsort(-pr, 1)[:, :nhot]] = True
        for L in Ls:
            ly = EN.Layer(os.environ["ERGO_NQ"], L, r, dev); ly.MB = EN.Mailbox(ly); ly.slot = {}; RT.lay[L] = ly
        RT.lmpf = None; RT.lmpf_min = 2048
        if os.environ.get("ERGO_LMPF", "1") == "1":
            RT.lmpf = (__import__("lmpf_fast").make(EN) if os.environ.get("ERGO_LMPF_IMPL", "fast") == "fast" else EN.LMPF)(
                RT, min(EN.NE - nhot, int(os.environ.get("ERGO_LMPF_RING", "96"))))
    T, H = a.T, EN.H
    g = torch.Generator().manual_seed(1)
    routes = {}
    for L in Ls:
        p = torch.tensor(pr[L - EN.L0] + 1.0); p = (p / p.sum()).expand(T, -1).contiguous()
        ids = torch.multinomial(p, EN.TOPK, generator=g).to(dev)
        w = torch.rand(T, EN.TOPK, generator=g).to(dev); routes[L] = (w / w.sum(1, keepdim=True), ids)
    cur = [None]
    M.ergo_route = lambda logits, rb, k, sc: routes[cur[0]]
    x = torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)
    shared = torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)
    gate = torch.zeros(EN.NE, H, dtype=torch.bfloat16, device=dev); rb = torch.zeros(EN.NE, device=dev)
    ns = torch.ones(EN.NE, H, dtype=torch.float32, device=dev)
    if os.environ.get("TP4_SHN", "0") == "1":                    # exercise the shared-norm fold (scale 1, eps 1e-6)
        for L in Ls:
            EN._SHN[L] = (torch.ones(H, device=dev), 1e-6)
    if a.check:                                                    # fold vs all-reduce: boundary output equality
        cur[0] = Ls[0]
        with torch.inference_mode():
            os.environ["ERGO_PF_SHARED_FOLD"] = "0"; r0 = EN.moe(Ls[0], x, gate, rb, ns, shared, EN.TOPK, 1.0, 1e-6).clone()
            EN._SHN[Ls[0]] = (torch.ones(H, device=dev), 1e-6)
            os.environ["ERGO_PF_SHARED_FOLD"] = "1"; r1 = EN.moe(Ls[0], x, gate, rb, ns, shared, EN.TOPK, 1.0, 1e-6).clone()
        sh = r0[1]; sn = (sh / torch.sqrt(sh.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).float()
        b0 = (r0[0].to(torch.bfloat16).float() + sn).to(torch.bfloat16).float(); b1 = r1[0].to(torch.bfloat16).float()
        if r == 0:
            print(f"fold check: shared out zero {bool((r1[1] == 0).all())}, boundary branch max abs diff "
                  f"{float((b1 - b0).abs().max()):.3e} rel {float((b1 - b0).norm() / b0.norm()):.3e}", flush=True)
        return
    torch.cuda.synchronize(); torch.distributed.barrier()
    if a.rsbench:
        from vllm.distributed import get_tp_group
        pg = get_tp_group().device_group; Hc = H // 4
        for rows in (8192, 16384, 32768):
            inp = torch.randn(4, rows, Hc, device=dev).to(torch.bfloat16); out = torch.empty(rows, Hc, dtype=torch.bfloat16, device=dev)
            for it in range(2):
                torch.distributed.barrier(); torch.cuda.synchronize(); t = time.time()
                ws = [torch.distributed.reduce_scatter_tensor(out, inp, group=pg, async_op=True) for _ in range(8)]
                [w_.wait() for w_ in ws]; torch.cuda.synchronize(); dt = time.time() - t
            if r == 0:
                nb = inp.numel() * 2 * 8
                print(f"RS alone {rows} rows x8: {dt * 1e3:.1f} ms, algbw {nb / dt / 1e9:.1f} GB/s busbw {nb * 0.75 / dt / 1e9:.1f}", flush=True)
            # with concurrent compute (big GEMM loop on the default stream)
            A = torch.randn(8192, 8192, device=dev, dtype=torch.float16)
            torch.distributed.barrier(); torch.cuda.synchronize(); t = time.time()
            ws = [torch.distributed.reduce_scatter_tensor(out, inp, group=pg, async_op=True) for _ in range(8)]
            for _ in range(20):
                A = (A @ A).clamp_(-1, 1)
            [w_.wait() for w_ in ws]; torch.cuda.synchronize(); dt2 = time.time() - t
            torch.cuda.synchronize(); t = time.time()
            for _ in range(20):
                A = (A @ A).clamp_(-1, 1)
            torch.cuda.synchronize(); dt3 = time.time() - t
            if r == 0:
                print(f"   + 20 GEMMs 8192^3 concurrently: {dt2 * 1e3:.1f} ms (GEMMs alone {dt3 * 1e3:.1f} ms, "
                      f"{20 * 2 * 8192**3 / dt3 / 1e12:.0f} TFLOPS)", flush=True)
        # H2D (96 x 5.57 MB rows from registered pinned memory) alone and concurrent with the 8 RS of an 8K visit
        import lmpf_fast
        own, rows = lmpf_fast._pinned_rows(96, EN.RAW_B)
        gbuf = torch.empty(96, EN.RAW_B, dtype=torch.uint8, device=dev); st = torch.cuda.Stream()
        inp = torch.randn(4, 8192, Hc, device=dev).to(torch.bfloat16); out = torch.empty(8192, Hc, dtype=torch.bfloat16, device=dev)
        for mode in ("h2d", "h2d+rs", "rs"):
            for it in range(2):
                torch.distributed.barrier(); torch.cuda.synchronize(); t = time.time()
                if "rs" in mode:
                    ws = [torch.distributed.reduce_scatter_tensor(out, inp, group=pg, async_op=True) for _ in range(8)]
                if "h2d" in mode:
                    with torch.cuda.stream(st):
                        for j in range(96):
                            gbuf[j].copy_(rows[j], non_blocking=True)
                    ev_h = torch.cuda.Event(enable_timing=False); ev_h.record(st)
                th = None
                if "h2d" in mode:
                    ev_h.synchronize(); th = time.time() - t
                if "rs" in mode:
                    [w_.wait() for w_ in ws]
                torch.cuda.synchronize(); dt = time.time() - t
            if r == 0:
                print(f"{mode:7s}: total {dt * 1e3:.1f} ms" + (f", H2D 535 MB done at {th * 1e3:.1f} ms ({535 / th / 1e3:.1f} GB/s)" if th else ""), flush=True)
        return
    for ps in range(a.passes):
        EN._EVT.clear(); w0 = dict(RT.lmpf.stats) if RT.lmpf else {}
        torch.distributed.barrier(); torch.cuda.synchronize(); t0 = time.time()
        for L in Ls[:-1]:
            cur[0] = L
            with torch.inference_mode():
                EN.moe(L, x, gate, rb, ns, shared, EN.TOPK, 1.0, 1e-6)
        torch.cuda.synchronize(); dt = time.time() - t0
        # per-bucket GPU time between consecutive ticks (same naming as the PROF buckets)
        acc = {}; ev = EN._EVT
        for (n0, e0, h0), (n1, e1, h1) in zip(ev, ev[1:]):
            if n1 == "start":
                continue
            acc[n1] = acc.get(n1, 0.0) + e0.elapsed_time(e1)
        st = {k: (RT.lmpf.stats[k] - w0.get(k, 0)) for k in ("wait", "tier_hit", "tier_miss", "tier_fill", "read_s", "t_free", "t_evsync", "t_launch", "t_total")} if RT.lmpf else {}
        if r == 0:
            nv = len(Ls) - 1
            print(f"pass {ps}: {dt / nv * 1e3:6.1f} ms/visit wall ({T / (dt / nv) / 63:,.0f} tok/s if 63 such layers) | GPU ms/visit: "
                  + ", ".join(f"{k} {v / nv:.1f}" for k, v in sorted(acc.items()))
                  + f" | ring wait {st.get('wait', 0) / nv * 1e3:.1f} ms/visit, read {st.get('read_s', 0) / nv * 1e3:.1f} ms/visit, "
                  f"tier hit {st.get('tier_hit', 0)} miss {st.get('tier_miss', 0)} fill {st.get('tier_fill', 0)} | loader ms/visit: "
                  + ", ".join(f"{k} {st.get(k, 0) / nv * 1e3:.1f}" for k in ("t_free", "t_evsync", "t_launch", "t_total")), flush=True)
    torch.distributed.barrier()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--L0", type=int, default=31); ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--T", type=int, default=8192); ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--rsbench", type=int, default=0); ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(a,), nprocs=4, join=True)
