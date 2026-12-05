"""1-GPU emulation of the TP4 prefill finalize: route rows of all 4 ranks (real weights, fused path) ->
  exact : out = sum_k w_k bf16(rmsnorm(sum_r y_r) * s)            (fp32 sum of the bf16 partial rows = ERGO_PF_COMM=rs)
  norm8 : norms from fp8 column chunks with the senders' rounding error subtracted, out = sum_r sum_k w_k/rms_k s y_r
and both vs an fp32 reference (no bf16 rounding of the normed rows). s = 1 (cancels in the comparison).
  CUDA_VISIBLE_DEVICES=0 python test_norm8.py --L 33 --T 2048"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
sys.path.insert(0, HERE)
import numpy as np, torch
import ergo_nq as EN, pf_fused as PF


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--L", type=int, default=33); ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--root", default="/pool/jarrelscy/models/Ergo-NQ-serve")
    a = ap.parse_args(); dev = torch.device("cuda:0"); T, H, TOPK, tp = a.T, EN.H, EN.TOPK, 4
    EN.stack_limit(); EN.RT.pfx = {}
    prior = np.asarray(json.load(open(f"{a.root}/serving/prior.json"))[str(a.L)], np.float64) + 1.0
    g = torch.Generator().manual_seed(0)
    ids = torch.multinomial(torch.tensor(prior / prior.sum()).expand(T, -1).contiguous(), TOPK, generator=g).to(dev)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)
    w = torch.rand(T, TOPK, generator=g).to(dev); w = w / w.sum(1, keepdim=True)
    Wa = torch.empty(8, EN.I, H, dtype=torch.float16, device=dev); Wd = torch.empty(8, H, EN.I, dtype=torch.float16, device=dev)
    ys = []
    for r in range(tp):
        ly = EN.Layer(a.root, a.L, r, dev)
        lrp = PF.lrpad_dev(ly, torch.empty(EN.NE, 4, 3 * H + 3 * EN.I, dtype=torch.half, device=dev), H, EN.I)
        out = torch.empty(T * TOPK, H, dtype=torch.bfloat16, device=dev)

        def sink(ri, y):
            out[ri] = y.to(torch.bfloat16)
        PF.prefill_rows_fused(EN, ly, ly.table[:, 0].cpu().numpy(), x, ids, Wa, Wd, sink, lrp=lrp)
        ys.append(out); del ly; torch.cuda.empty_cache()
        print(f"rank {r} rows done", flush=True)
    eps = 1e-6; wf = w.reshape(-1)
    yt = sum(y.float() for y in ys)                                            # [8T, H] exact sum of bf16 partials
    rms = torch.rsqrt(yt.square().mean(-1) + eps)
    ref = ((yt * rms[:, None]) * wf[:, None]).view(T, TOPK, H).sum(1)          # fp32, no rounding
    exact = ((yt * rms[:, None]).to(torch.bfloat16).float() * wf[:, None]).view(T, TOPK, H).sum(1)
    # norm8
    Hc = H // tp; ss = torch.zeros_like(rms); bias = torch.zeros_like(rms); yh = torch.zeros(T * TOPK, tp, Hc, device=dev)
    for y in ys:
        v = y.float().view(-1, tp, Hc)
        sc = torch.exp2(torch.floor(torch.log2(v.abs().amax(-1).clamp_min(1e-30)))) / 128
        q = (v / sc[..., None]).to(torch.float8_e4m3fn).float() * sc[..., None]
        bias += (q - v).square().sum((1, 2)); yh += q
    nsq = (yh.square().sum((1, 2)) - bias).clamp_min(0)
    c = wf * torch.rsqrt(nsq / H + eps)
    n8 = sum((y.float() * c[:, None]).view(T, TOPK, H).sum(1) for y in ys)
    nsq_raw = yh.square().sum((1, 2))
    rel = lambda o: float((o - ref).norm() / ref.norm())
    print(f"norm rel err rms: norm8 {float(((nsq / H + eps).sqrt() * rms - 1).square().mean().sqrt()):.2e} "
          f"(no bias corr {float(((nsq_raw / H + eps).sqrt() * rms - 1).square().mean().sqrt()):.2e})")
    print(f"out vs fp32 ref: exact(rs) rel {rel(exact):.3e} max {float((exact - ref).abs().max()):.3e} | "
          f"norm8 rel {rel(n8):.3e} max {float((n8 - ref).abs().max()):.3e} | norm8 vs rs rel "
          f"{float((n8 - exact).norm() / exact.norm()):.3e}")


if __name__ == "__main__":
    main()
