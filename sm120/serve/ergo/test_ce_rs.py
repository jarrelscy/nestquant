"""4-GPU check of the copy-engine reduce-scatter (ce_rs.py) vs NCCL reduce_scatter_tensor: equality (<= 1 bf16 ulp
of the sum) and timing alone / overlapped with a GEMM stream that saturates the SMs (the window-MoE situation).
  NCCL_P2P_LEVEL=SYS python test_ce_rs.py [--n 8192 --iters 16]"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def worker(r, a):
    import torch, torch.distributed as dist
    torch.cuda.set_device(r); dev = torch.device("cuda", r)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29561")
    dist.init_process_group("nccl", rank=r, world_size=4, device_id=dev)
    cpu = dist.new_group(backend="gloo")
    import ce_rs
    tp, n, hc = 4, a.n, 2048

    def ago(o):
        out = [None] * tp; dist.all_gather_object(out, o, group=cpu); return out
    ce = ce_rs.CERS(r, tp, dev, n, hc, 2, ago)
    g = torch.Generator(device=dev).manual_seed(r)
    inp = (torch.randn(tp, n, hc, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    ref = torch.empty(n, hc, dtype=torch.bfloat16, device=dev); out = torch.empty_like(ref)
    dist.reduce_scatter_tensor(ref, inp); torch.cuda.synchronize()
    # exact reference: fp32 sum in rank order of everyone's chunk r
    allc = [torch.empty_like(inp) for _ in range(tp)]; dist.all_gather(allc, inp)
    exact = sum(allc[q][r].float() for q in range(tp)).to(torch.bfloat16)
    for it in range(3):
        ce.send(it % 2, inp, n); ce.finish(it % 2, inp, n, out); torch.cuda.synchronize()
    d_ce = (out.float() - exact.float()).abs().max().item(); d_nc = (ref.float() - exact.float()).abs().max().item()
    A = torch.randn(16384, 8192, device=dev, dtype=torch.float16); B = torch.randn(8192, 1024, device=dev, dtype=torch.float16)

    def gemms(k):
        for _ in range(k):
            torch.mm(A, B)

    def timeit(f):
        dist.barrier(); torch.cuda.synchronize(); t = time.time(); f(); torch.cuda.synchronize(); return (time.time() - t) * 1e3
    K = a.iters
    tg = timeit(lambda: gemms(K))
    tn = timeit(lambda: [dist.reduce_scatter_tensor(ref, inp) for _ in range(K)])

    def ce_only():
        for i in range(K):
            ce.send(i % 2, inp, n); ce.finish(i % 2, inp, n, out)
    tc = timeit(ce_only)
    side = torch.cuda.Stream(dev)

    def gem_nccl():
        ws = []
        for i in range(K):
            torch.mm(A, B)
            ws.append(dist.reduce_scatter_tensor(ref, inp, async_op=True))
            if i >= 1:
                ws[i - 1].wait()
        ws[-1].wait()

    def gem_ce():
        for i in range(K):
            torch.mm(A, B)
            ce.send(i % 2, inp, n)
            if i >= 1:
                ce.finish((i - 1) % 2, inp, n, out)
        ce.finish((K - 1) % 2, inp, n, out)
    tgn = timeit(gem_nccl); tgc = timeit(gem_ce)
    if r == 0:
        mb = tp * n * hc * 2 / 2**20
        print(f"n={n} rows ({mb:.0f} MiB in per rank per RS) x {K}: max|ce - exact| {d_ce:.3e}  max|nccl - exact| {d_nc:.3e} "
              f"timeouts {int(ce.timeouts.item())}", flush=True)
        print(f"GEMMs alone {tg:.1f} ms | NCCL RS alone {tn:.1f} | CE RS alone {tc:.1f} | GEMM+NCCL {tgn:.1f} | GEMM+CE {tgc:.1f}",
              flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=8192); ap.add_argument("--iters", type=int, default=16)
    a = ap.parse_args()
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(a,), nprocs=4, join=True)
