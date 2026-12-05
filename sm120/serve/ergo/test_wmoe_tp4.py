"""TP4 harness: window-level MoE (one ergo_nq.moe call over K sub-chunks, each expert group decoded once) vs the
per-sub-chunk calls, on real layers (routing from the prior, shared fold on). Checks the boundary output (routed + folded
shared, bf16) per token and times both.  docker ... python test_wmoe_tp4.py --L0 31 --NLAY 4 --K 8 --T 8192"""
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
    from vllm.distributed import init_distributed_environment, initialize_model_parallel, get_tp_group
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(4, r, "tcp://127.0.0.1:29537", r, "nccl")
        initialize_model_parallel(4)
    Ls = list(range(a.L0, a.L0 + a.NLAY))
    import ergo_nq as EN, ergo_lmpfw as LW
    import vllm.models.ergo.model as M
    RT = EN.RT
    with torch.device("cpu"):
        EN.stack_limit(); RT.dev = dev; RT.rank = r; RT.nhot = 0
        RT.cnt = torch.zeros(EN.NL, EN.NE, dtype=torch.float32, device=dev)
        RT.pfx = dict(Wa=None, Wd=None); RT.W = EN.Work(dev)
        pr = np.asarray([json.load(open(os.environ["ERGO_NQ"] + "/serving/prior.json"))[str(L)] for L in range(EN.L0, EN.L0 + EN.NL)], np.float64)
        for L in Ls:
            ly = EN.Layer(os.environ["ERGO_NQ"], L, r, dev); ly.MB = EN.Mailbox(ly); ly.slot = {}; RT.lay[L] = ly
        RT.lmpf = None; RT.lmpf_min = 1 << 30
    H, T, K = EN.H, a.T, a.K; W = T * K; tp = 4; Hc = H // tp; pg = get_tp_group().device_group
    g = torch.Generator().manual_seed(11)
    routes = {}
    for L in Ls:
        p = torch.tensor(pr[L - EN.L0] + 1.0); p = (p / p.sum()).expand(W, -1).contiguous()
        ids = torch.multinomial(p, EN.TOPK, generator=g).to(dev)
        w = torch.rand(W, EN.TOPK, generator=g).to(dev); routes[L] = (w / w.sum(1, keepdim=True), ids)
    cur = [None]

    def route(logits, rb, kk, sc):
        L, o, n = cur[0]; w, ids = routes[L]; return w[o:o + n], ids[o:o + n]
    M.ergo_route = route
    X = torch.randn(W, H, generator=g).to(torch.bfloat16).to(dev)
    SH = torch.randn(W, H, generator=g).to(torch.bfloat16).to(dev) * 0.1          # shared partials (per rank: same)
    gate = torch.zeros(EN.NE, H, dtype=torch.bfloat16, device=dev); rbias = torch.zeros(EN.NE, device=dev)
    ns = torch.ones(EN.NE, H, dtype=torch.float32, device=dev)
    for L in Ls:
        EN._SHN[L] = (torch.ones(H, device=dev), 1e-6)
    offs = [(k * T, T) for k in range(K)]

    def per_chunk():
        out = {}
        for L in Ls:
            for o, n in offs:
                cur[0] = (L, o, n)
                res = EN.moe(L, X[o:o + n], gate, rbias, ns, SH[o:o + n], EN.TOPK, 1.0, 1e-6)
                out[L, o] = res[0].to(torch.bfloat16).clone()
        return out
    t_ = LW.wmoe_bytes(H, rmax=a.rmax); reg = torch.empty(W * (t_[0] - Hc * 2) + t_[1], dtype=torch.uint8, device=dev)
    shc = torch.empty(W, Hc, dtype=torch.bfloat16, device=dev); hb = torch.empty(W, H, dtype=torch.bfloat16, device=dev)
    lm = LW.LMW(RT, EN)

    def window():
        out = {}
        for L in Ls:
            works = []; keep = []
            for o, n in offs:
                inp = SH[o:o + n].view(n, tp, Hc).transpose(0, 1).contiguous()
                works.append(torch.distributed.reduce_scatter_tensor(shc[o:o + n], inp, group=pg, async_op=True)); keep.append(inp)
            hb.copy_(X); cur[0] = (L, 0, W)
            EN._WIN[0] = dict(offs=offs, out=hb, sh_cols=shc, sh_works=works, rmax=a.rmax); EN._CARVE[0] = lm.carver(reg)
            try:
                EN.moe(L, hb, gate, rbias, ns, hb, EN.TOPK, 1.0, 1e-6)
            finally:
                EN._WIN[0] = None; EN._CARVE[0] = None
            for o, n in offs:
                out[L, o] = hb[o:o + n].clone()
        return out
    with torch.inference_mode():
        for it in range(a.passes):
            torch.distributed.barrier(); torch.cuda.synchronize(); t0 = time.time(); A = per_chunk(); torch.cuda.synchronize(); ta = time.time() - t0
            torch.distributed.barrier(); torch.cuda.synchronize(); t0 = time.time(); B = window(); torch.cuda.synchronize(); tb = time.time() - t0
            rel = max(float((A[k].float() - B[k].float()).norm() / A[k].float().norm()) for k in A)
            ex = sum(int(torch.equal(A[k], B[k])) for k in A)
            if r == 0:
                nv = len(Ls)
                print(f"pass {it}: per-sub-chunk {ta / nv * 1e3:.0f} ms/layer ({ta / nv / K * 1e3:.1f} ms per 8K), window "
                      f"{tb / nv * 1e3:.0f} ms/layer ({tb / nv / K * 1e3:.1f} ms per 8K) | equal {ex}/{len(A)} worst rel {rel:.2e} "
                      f"| carve miss {lm.n.get('carve_miss', 0)} peak alloc {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    torch.distributed.barrier()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--L0", type=int, default=31); ap.add_argument("--NLAY", type=int, default=3)
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--rmax", type=int, default=16384); ap.add_argument("--passes", type=int, default=2)
    a = ap.parse_args()
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(a,), nprocs=4, join=True)
