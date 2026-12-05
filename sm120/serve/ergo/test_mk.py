"""4-GPU test + bench of mk_decode (fused P2P MoE finalize, one-shot bf16 AR) vs the current NCCL path.

  NCCL_P2P_LEVEL=SYS python test_mk.py [--Ts 1,2,4,8,9,16] [--iters 200]

Reference = ergo_nq's ERGO_SPEC_RS finalize: reduce-scatter fp32 [(8+1)T, H] -> row ss all-reduce -> per-route
RMSNorm*scale bf16 -> fp32 weighted sum -> all-gather. Checks: outputs bitwise equal on all ranks; max abs / ulp diff vs
reference; timings with CUDA graphs (10 calls per graph replay).
"""
import argparse, os, sys, time
import torch, torch.distributed as dist, torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
H, TP, NE = 8192, 4, 256


def ref_fin(rows, shared, ids, w, scale, eps, pg):
    T = shared.shape[0]; Hc = H // TP; r = dist.get_rank(pg); c0 = r * Hc
    buf = torch.cat([rows, shared.float()], 0)
    ya = torch.empty(buf.shape[0], Hc, device=buf.device)
    dist.reduce_scatter_tensor(ya, buf.view(-1, TP, Hc).transpose(0, 1).contiguous(), group=pg)
    y = ya[:8 * T]
    ss = y.square().sum(-1); dist.all_reduce(ss, group=pg)
    rstd = torch.rsqrt(ss / H + eps)[:, None]
    nr = (y * rstd * scale[:, c0:c0 + Hc][ids.reshape(-1)]).to(torch.bfloat16).view(T, 8, -1)
    part = torch.einsum("tkh,tk->th", nr.float(), w.float()).to(torch.bfloat16)
    st = torch.stack([part.float(), ya[8 * T:]])
    g = torch.empty(TP, 2, T, Hc, device=buf.device)
    dist.all_gather_into_tensor(g, st, group=pg)
    return g.permute(1, 2, 0, 3).reshape(2, T, H)


def gtime(fn, iters, n_in=10):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n_in):
            fn()
    torch.cuda.synchronize(); dist.barrier()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize(); dist.barrier()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters // n_in):
        g.replay()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (iters // n_in * n_in)


def work(rank, a):
    torch.cuda.set_device(rank); dev = torch.device("cuda", rank)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29533")
    dist.init_process_group("nccl", rank=rank, world_size=TP, device_id=dev)
    pg = dist.new_group(backend="nccl"); cg = dist.new_group(backend="gloo")
    import mk_decode as MK

    def ago(o):
        r = [None] * TP; dist.all_gather_object(r, o, group=cg); return r
    C = MK.Comm(rank, dev, ago, H)
    eps = 1e-5
    g0 = torch.Generator(device=dev).manual_seed(1234)
    scale = (torch.rand(NE, H, device=dev, generator=g0) + 0.5)
    res = []
    for T in [int(t) for t in a.Ts.split(",")]:
        gr = torch.Generator(device=dev).manual_seed(100 + rank)
        rows = torch.randn(8 * T, H, device=dev, generator=gr) * (torch.rand(8 * T, 1, device=dev, generator=gr) * 3)
        shared = torch.randn(T, H, device=dev, generator=gr).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(NE, device=dev, generator=g0)[:8] for _ in range(T)])
        w = torch.rand(T, 8, device=dev, generator=g0); w = w / w.sum(1, keepdim=True) * 2.5
        ref = ref_fin(rows, shared, ids, w, scale, eps, pg)
        line = [f"T={T:2d}"]
        for NP in ([int(x) for x in a.NPs.split(",")] if a.NPs else []):
            for w16, ps, ag in ([(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)] if T <= 4 else [(0, 1, 0), (1, 1, 0)]):
                out = C.fin(rows, shared, ids, w, scale, eps, G=NP, wire16=w16, psync=ps, agf=ag)
                torch.cuda.synchronize()
                allo = [torch.empty_like(out) for _ in range(TP)]; dist.all_gather(allo, out, group=pg)
                same = all(torch.equal(allo[0], o) for o in allo)
                d0 = (out[0] - ref[0]).abs(); d1 = (out[1] - ref[1]).abs()
                ulp0 = (d0 / ref[0].abs().clamp_min(1e-30) * 256).max().item()   # bf16 ulp ~ 2^-8 relative
                frac0 = (out[0] != ref[0]).float().mean().item()
                ok = same and (w16 or (ulp0 <= 2.01 and d1.max().item() <= 1e-4 * ref[1].abs().max().item()))
                # stress: 50 back-to-back calls must keep reproducing the same bits
                for _ in range(50):
                    o2 = C.fin(rows, shared, ids, w, scale, eps, G=NP, wire16=w16, psync=ps, agf=ag)
                torch.cuda.synchronize()
                stable = torch.equal(o2, out)
                tus = gtime(lambda: C.fin(rows, shared, ids, w, scale, eps, out=out, G=NP, wire16=w16, psync=ps, agf=ag), a.iters)
                line.append(f"G{NP}{'b' if w16 else 'f'}{'' if ps else 'n'}{'A' if ag else ''} {tus:6.1f}us{'' if ok and stable else ' FAIL'}"
                            f"{'' if w16 else f' (diff frac {frac0:.4f} max {ulp0:.2f}ulp)'}")
        tref = gtime(lambda: ref_fin(rows, shared, ids, w, scale, eps, pg), a.iters)
        x = torch.randn(T, H, device=dev, generator=gr).to(torch.bfloat16)
        ra = x.clone(); dist.all_reduce(ra, group=pg)
        oa = C.ar(x); torch.cuda.synchronize()
        alla = [torch.empty_like(oa) for _ in range(TP)]; dist.all_gather(alla, oa, group=pg)
        sa = all(torch.equal(alla[0], o) for o in alla)
        da = ((oa.float() - ra.float()).abs() / ra.float().abs().clamp_min(1e-3)).max().item()
        tnc = gtime(lambda: dist.all_reduce(x, group=pg), a.iters)
        tar = {f'{nb}m{md}': gtime(lambda: C.ar(x, out=oa, nb=nb, mode=md), a.iters) for nb in (8, 16, 32) for md in (0, 8)}
        # fused attention boundary: AR(wo partials) + residual_norm
        resid = torch.randn(T, H, device=dev, generator=g0) * 3
        pw, bc, rc, nw = [torch.rand(H, device=dev, generator=g0) + 0.5 for _ in range(4)]
        xb = ra.float()
        bb = torch.nn.functional.rms_norm(xb, (H,), pw, eps); r_ref = bc * bb + rc * resid
        n_ref = torch.nn.functional.rms_norm(r_ref, (H,), nw, eps).to(torch.bfloat16)
        ro, ni = C.arrn(x, resid, pw, bc, rc, nw, eps); torch.cuda.synchronize()
        allr = [torch.empty_like(ni) for _ in range(TP)]; dist.all_gather(allr, ni, group=pg)
        srn = all(torch.equal(allr[0], o) for o in allr)
        dn = ((ni.float() - n_ref.float()).abs() / n_ref.float().abs().clamp_min(1e-2)).max().item()
        trn = {G: gtime(lambda: C.arrn(x, resid, pw, bc, rc, nw, eps, G=G), a.iters) for G in (8, 16, 32)}
        line.append("| arrn " + " ".join(f"G{k}:{v:5.1f}" for k, v in trn.items()) + f" (same {srn}, next rel {dn:.4f})")
        line.append(f"| nccl-fin {tref:6.1f}us | AR bf16 nccl {tnc:5.1f}us mk " +
                    " ".join(f"nb{k}:{v:5.1f}" for k, v in tar.items()) + f" (same {sa}, rel {da:.3f})")
        res.append("  ".join(line))
    if rank == 0:
        print("\n".join(res), flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ts", default="1,2,4,8,9,16")
    ap.add_argument("--NPs", default="8,16,32,64")
    ap.add_argument("--iters", type=int, default=200)
    a = ap.parse_args()
    os.environ.setdefault("NCCL_P2P_LEVEL", "SYS")
    mp.spawn(work, args=(a,), nprocs=TP)
