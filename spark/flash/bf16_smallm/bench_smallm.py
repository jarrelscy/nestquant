"""Microbenchmark: current torch path vs small-M kernels vs memory floor, per decode shape.

usage: python bench_smallm.py [--sweep] [--M 1,6]
"""
import sys, os, argparse, itertools, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smallm

BW = 222 * 2**30  # bytes/s
_DMA = None
# name, kind, shape. nk: (N, K); kn: (B, K, N, wdtype)
SHAPES = [
    ('mla.o_proj', 'nk', (4096, 16384)),
    ('mla.q_b', 'nk', (16384, 1536)),
    ('mla.fused_qkv_a', 'nk', (2048, 4096)),
    ('idx.wq_b', 'nk', (4096, 1536)),
    ('idx.wk_weights', 'nk', (160, 4096)),
    ('idx.kpool_gate', 'nk', (128, 4096)),
    ('idx.weights_fp32', 'nk32', (32, 4096)),
    ('moe.gate', 'nk', (288, 4096)),
    ('kda.bfg_a', 'nk', (320, 4096)),
    ('kda.f_b/g_b', 'nk', (8192, 128)),
    ('mla.bmm_uk', 'kn', (64, 256, 512, torch.bfloat16)),
    ('mla.bmm_uv', 'kn', (64, 512, 256, torch.bfloat16)),
    ('drf.fc', 'nk', (4096, 20480)),
    ('drf.qkv', 'nk', (6144, 4096)),
    ('drf.o_proj', 'nk', (4096, 4096)),
    ('drf.gate_up', 'nk', (24576, 4096)),
    ('drf.down', 'nk', (4096, 12288)),
    ('drf.kproj', 'nk', (1024, 4096)),
]


def timeit(fn, iters=40, flush=None):
    """Back-to-back calls (launches pipelined, weights cycle through copies > L2); us per call."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    res = []
    for rep in range(5):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            if _DMA is not None:
                _DMA()
            fn()
        b.record(); torch.cuda.synchronize()
        res.append(a.elapsed_time(b) * 1e3 / iters)
    return sorted(res)[len(res) // 2]


def make(kind, shape, M, dev, copies):
    """Returns (ref, new, nbytes); each call cycles to the next of `copies` weight copies so
    consecutive calls stream from DRAM (as consecutive layers do in the model)."""
    g = torch.Generator(device=dev).manual_seed(0)
    i = [0]
    def nxt():
        i[0] = (i[0] + 1) % copies
        return i[0]
    if kind in ('nk', 'nk32'):
        N, K = shape
        ws = [(torch.randn(N, K, device=dev, generator=g) * 0.02).bfloat16() for _ in range(copies)]
        x = torch.randn(M, K, device=dev, generator=g).bfloat16()
        if kind == 'nk':
            ref = lambda: torch.nn.functional.linear(x, ws[nxt()])
            new = lambda cfg=None: smallm.nk(x, ws[nxt()], cfg=cfg)
        else:
            wts = [w.t().contiguous().float() for w in ws]
            xf = x.float()
            ref = lambda: torch.mm(xf, wts[nxt()])
            new = lambda cfg=None: smallm.nk(x, ws[nxt()], out_fp32=True, cfg=cfg)
        nbytes = N * K * (2 if kind == 'nk' else 4)
    else:
        B, K, N, dt = shape
        ws = [(torch.randn(B, K, N, device=dev, generator=g) * 0.02).to(dt) for _ in range(copies)]
        x = torch.randn(M, B, K, device=dev, generator=g).to(dt).transpose(0, 1)  # (B, M, K) strided like mqa_q_nope
        out = torch.empty(B, M, N, device=dev, dtype=dt)
        ref = lambda: torch.bmm(x, ws[nxt()], out=out)
        new = lambda cfg=None: smallm.kn_out(x, ws[nxt()], out, cfg=cfg)
        nbytes = B * K * N * ws[0].element_size()
    return ref, new, nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--M', default='1,6,8')
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('--contend', type=int, default=0, help='CPU memcpy threads hammering host DRAM')
    ap.add_argument('--dma', type=int, default=0, help='side-stream H2D copy engine traffic: N copies of 64 MB queued per call')
    a = ap.parse_args()
    dev = torch.device('cuda')
    flush = None
    if a.contend:
        import threading, numpy as np
        def hog():
            src = np.ones(1 << 28, np.uint8); dst = np.empty_like(src)
            while True: np.copyto(dst, src)
        for _ in range(a.contend): threading.Thread(target=hog, daemon=True).start()
    smallm.ext()
    if a.dma:
        # emulate expert streaming: a side stream keeps the copy engine busy with pinned H2D copies
        hsrc = torch.empty(64 << 20, dtype=torch.uint8).pin_memory()
        ddst = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
        side = torch.cuda.Stream()
        def dma():
            with torch.cuda.stream(side):
                for _ in range(a.dma):
                    ddst.copy_(hsrc, non_blocking=True)
        global _DMA
        _DMA = dma
    print('%-18s %2s %9s %9s %9s %9s %6s  %s' % ('op', 'M', 'floor_us', 'torch_us', 'new_us', 'best_us', 'x', 'best_cfg'))
    for name, kind, shape in SHAPES:
        if a.only and a.only not in name:
            continue
        for M in [int(v) for v in a.M.split(',')]:
            wb = shape[0] * shape[1] * (shape[2] if kind == 'kn' else 1) * 2
            ref, new, nbytes = make(kind, shape, M, dev, min(64, max(4, (1 << 30) // wb)))  # >= 1 GB of copies
            floor = nbytes / BW * 1e6
            t_ref = timeit(ref, flush=flush)
            t_new = timeit(new, flush=flush)
            best, bcfg = t_new, None
            if a.sweep:
                if kind in ('nk', 'nk32'):
                    cands = itertools.product([1, 2, 4], [1, 2, 3, 4, 6, 8, 12, 16])
                else:
                    cands = itertools.product([8, 16, 32, 64], [1, 2, 4, 8, 16])
                for cfg in cands:
                    try:
                        t = timeit(lambda: new(cfg), iters=20, flush=flush)
                    except Exception as e:
                        continue
                    if t < best:
                        best, bcfg = t, cfg
            print('%-18s %2d %9.1f %9.1f %9.1f %9.1f %6.2f  %s' % (name, M, floor, t_ref, t_new, best, t_ref / best, bcfg), flush=True)


if __name__ == '__main__':
    main()
