"""TP4 harness for the windowed LMPF worker pieces (no vLLM engine): 4 processes, vLLM TP group, real layers
L0..L0+NLAY-1 (rank r loads tp{r}), routing sampled from the prior, a MoE-only chain x_{L+1,k} = bf16(moe(L, x_{L,k})).
  reference: sub-chunk-outer order, every expert at level 4 through a directly built table (hot set resident through
             the Streamer + the rest filled straight from the raw residuals)
  window:    slot borrow (collective, victims + relocation) -> ergo_lmpfw visit hook (ring = RT.lmpf rebased onto the
             borrowed span, every non-resident expert, prefetch of L+1 during L) layer-outer / sub-chunk-inner ->
             give_back -> streamer refill
Checks: window == reference per (L, k) (bit-exact expected: same kernels, same records), L4 share 1.0, decode on the
hot set identical before the borrow and after the refill, pool consistency. Prints ms/visit.

  docker run ... python test_lmpfw_tp4.py --L0 31 --NLAY 4 --K 3 --T 8192
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
os.environ.setdefault("ERGO_NQ", "/pool/jarrelscy/models/Ergo-NQ-serve")
os.environ.setdefault("ERGO_PF_IMPL", "fused")
sys.path.insert(0, HERE)


def worker(r, a):
    import numpy as np, torch
    torch.cuda.set_device(r); dev = torch.device("cuda", r)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(4, r, "tcp://127.0.0.1:29533", r, "nccl")
        initialize_model_parallel(4)
    Ls = list(range(a.L0, a.L0 + a.NLAY))
    os.environ.setdefault("ERGO_RING_RAM_NL", str(len(Ls)))
    import ergo_nq as EN, ergo_lmpfw as LW
    import vllm.models.ergo.model as M
    RT = EN.RT; nhot = a.nhot
    with torch.device("cpu"):
        EN.stack_limit(); RT.dev = dev; RT.rank = r; RT.nhot = nhot
        RT.cnt = torch.zeros(EN.NL, EN.NE, dtype=torch.float32, device=dev)
        RT.pfx = dict(Wa=None, Wd=None); RT.W = EN.Work(dev)
        pr = np.asarray([json.load(open(os.environ["ERGO_NQ"] + "/serving/prior.json"))[str(L)] for L in range(EN.L0, EN.L0 + EN.NL)], np.float64)
        RT.pr = torch.tensor(pr / pr.sum(1, keepdims=True), dtype=torch.float32)
        RT.hot = np.zeros((EN.NL, EN.NE), bool)
        for L in Ls:
            RT.hot[L - EN.L0, np.argsort(-pr[L - EN.L0])[:nhot]] = True
        RT.score = torch.from_numpy(pr).float()
        RT.pool = EN.SlotPool(nhot * len(Ls) + a.spare, dev)
        for L in Ls:
            ly = EN.Layer(os.environ["ERGO_NQ"], L, r, dev); ly.MB = EN.Mailbox(ly); ly.slot = {}; RT.lay[L] = ly
        RT.lmpf = __import__("lmpf_fast").make(EN)(RT, 96); RT.lmpf_min = 2048
        RT.X = EN.Streamer(RT)
    RT.X.run([(L, int(e)) for L in Ls for e in np.nonzero(RT.hot[L - EN.L0])[0]], [])
    for L in Ls:
        RT.lay[L].MB.apply()
    torch.cuda.synchronize(); RT.X._reap()
    T, H, K = a.T, EN.H, a.K
    g = torch.Generator().manual_seed(7)
    routes = {}
    for L in Ls:
        p = torch.tensor(pr[L - EN.L0] + 1.0); p = (p / p.sum()).expand(T, -1).contiguous()
        for k in range(K):
            ids = torch.multinomial(p, EN.TOPK, generator=g).to(dev)
            w = torch.rand(T, EN.TOPK, generator=g).to(dev); routes[L, k] = (w / w.sum(1, keepdim=True), ids)
    cur = [None]
    M.ergo_route = lambda logits, rb, kk, sc: routes[cur[0]]
    xs = [torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev) for _ in range(K)]
    shared = torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)
    gate = torch.zeros(EN.NE, H, dtype=torch.bfloat16, device=dev); rb = torch.zeros(EN.NE, device=dev)
    ns = torch.ones(EN.NE, H, dtype=torch.float32, device=dev)
    # decode probe on the hot set (before)
    hx = torch.randn(4, H, generator=g).to(dev).half()
    hid = {L: torch.tensor(np.nonzero(RT.hot[L - EN.L0])[0][:8], device=dev)[None].expand(4, 8).contiguous() for L in Ls}
    dec0 = {L: EN.decode(RT.lay[L].table, RT.W, hx, hid[L]).clone() for L in Ls}

    def rel(x, y):
        return float((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-30))
    # ---- reference: all level 4 through direct tables, sub-chunk-outer ----
    ref = {}
    ftab = {}; keep = []
    rbuf = torch.empty(EN.RAW_B, dtype=torch.uint8).pin_memory()
    for L in Ls:
        ly = RT.lay[L]; tab = ly.table.clone(); ex = [e for e in range(EN.NE) if e not in ly.slot]
        sl = torch.empty(len(ex), EN.SLOT_B, dtype=torch.uint8, device=dev); keep.append(sl)
        for j, e in enumerate(ex):
            ly.read_raw(e, rbuf.numpy()); EN.Layer.fill_slot(rbuf.to(dev), sl[j], ly.inv)
            tab[e] = ly.rows(4, sl[j].data_ptr(), e)[0].to(dev)
        ftab[L] = tab
    orig_tab = {L: RT.lay[L].table for L in Ls}
    RT.lmpf_min = 1 << 30                       # reference: no per-chunk ring (it would prefetch layers not loaded)
    with torch.inference_mode():
        for k in range(K):
            x = xs[k]
            for L in Ls:
                cur[0] = (L, k); RT.lay[L].table = ftab[L]
                o = EN.moe(L, x, gate, rb, ns, shared, EN.TOPK, 1.0, 1e-6)
                ref[L, k] = o[0].clone(); x = o[0].to(torch.bfloat16)
    for L in Ls:
        RT.lay[L].table = orig_tab[L]
    del ftab, keep; torch.cuda.synchronize(); torch.cuda.empty_cache()
    # ---- window ----
    lm = LW.LMW(RT, EN); lm.H = H; lm.dtype = torch.bfloat16; lm.auxi = {}; lm.ptok = LW.per_tok(H, 0); lm.mnbt = T
    lm.Bw = int(LW.BORROW_MAX * RT.pool.chunks[0].shape[0]); lm.acc = torch.zeros((), dtype=torch.int64, device=dev)
    EN.LMW[0] = lm
    torch.distributed.barrier()
    free0 = len(RT.pool.free)
    t = time.time()
    ok = lm.ensure(T * K if a.arena else 0, "req0")
    tb = time.time() - t
    assert ok, "borrow refused"
    if a.arena:
        lm.bind(T * K)
    nres = sum(len(RT.lay[L].slot) for L in Ls)
    out = {}
    torch.cuda.synchronize(); torch.distributed.barrier(); t0 = time.time()
    with torch.inference_mode():
        lm.begin(dict(last=True))
        xk = list(xs)
        for L in Ls:
            for k in range(K):
                cur[0] = (L, k)
                o = EN.moe(L, xk[k], gate, rb, ns, shared, EN.TOPK, 1.0, 1e-6)
                out[L, k] = o[0].clone(); xk[k] = o[0].to(torch.bfloat16)
        lm.end()
    torch.cuda.synchronize(); dt = time.time() - t0
    share = int(lm.acc.item()) / max(lm.tot, 1)
    worst = max(rel(out[key], ref[key]) for key in ref)
    exact = all(torch.equal(out[key], ref[key]) for key in ref)
    lm.give_back()
    t = time.time()
    while not RT.X.idle() or RT.X.q.qsize():
        for L in Ls:
            RT.lay[L].MB.apply()
        torch.cuda.synchronize(); time.sleep(0.01)
    for L in Ls:
        RT.lay[L].MB.apply()
    torch.cuda.synchronize(); RT.X._reap(); tr = time.time() - t
    dec1 = {L: EN.decode(RT.lay[L].table, RT.W, hx, hid[L]) for L in Ls}
    decR = {L: EN.decode(RT.lay[L].table, RT.W, hx, hid[L]).clone() for L in Ls}      # repeat floor (atomics order)
    dok = "rel %.1e (repeat floor %.1e)" % (max(rel(dec1[L], dec0[L]) for L in Ls), max(rel(decR[L], dec1[L]) for L in Ls))
    res_ok = all(set(RT.lay[L].slot) == set(np.nonzero(RT.hot[L - EN.L0])[0].tolist()) for L in Ls)
    st = dict(RT.lmpf.stats)
    print(f"rank {r}: borrow {lm.n['borrows']} ({tb * 1e3:.0f} ms, {lm.bwi if lm.bwi else ''}) residents during window "
          f"{nres}/{nhot * len(Ls)} | window {dt / len(Ls) * 1e3:.1f} ms/visit ({K} x {T} tokens; "
          f"{K * T / (dt / len(Ls)) / 63:,.0f} tok/s if 63 such layers) ring wait {lm.st['wait']:.2f}s sync {lm.st['sync']} | "
          f"L4 share {share:.4f} | window vs reference: exact {exact} worst rel {worst:.2e} | refill {tr:.2f}s, "
          f"hot set restored {res_ok}, decode after refill vs before {dok}, free {len(RT.pool.free)} (before {free0}) | tier hit "
          f"{st.get('tier_hit')} miss {st.get('tier_miss')}", flush=True)
    torch.distributed.barrier()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--L0", type=int, default=31); ap.add_argument("--NLAY", type=int, default=4)
    ap.add_argument("--K", type=int, default=3); ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--nhot", type=int, default=48); ap.add_argument("--spare", type=int, default=600)
    ap.add_argument("--arena", type=int, default=1)
    a = ap.parse_args()
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(a,), nprocs=4, join=True)
