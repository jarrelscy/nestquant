"""KLD vs native on the held-out calibration val windows (the capture's own reference): every segment of the 64 val
windows is sent as its own prompt (token ids; the capture used segment-local attention with positions restarting per
segment), prompt_logprobs = K (server needs --max-logprobs >= K). Prompt entry i (i >= 1) = the NQ distribution after
tokens < i = reference row (window, seg_start + i - 1). Estimator = kl_report.py (top-64 native mass + tail;
NQ-missing tokens bounded by the NQ K-th log-prob; miss mass reported). Also the NQ NLL of the real next token vs the
native NLL (val_nll.f32).

  python kld_eval.py [--k 64] [--windows 64] [--out kld.json]
"""
import argparse, json, math, sys, time
import numpy as np
from common import post

CAP = "/pool/jarrelscy/ergo-nq-cap/final"; COR = "/data/Jarrel/ergo-nq/corpus"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=64); ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    tok = np.load(f"{COR}/tokens.npy", mmap_mode="r"); seg = np.load(f"{COR}/seg.npy", mmap_mode="r")
    split = np.load(f"{COR}/split.npy"); val = np.nonzero(split == 1)[0]; halves = np.array_split(val, 2)
    ref = {}
    for r in (0, 1):
        n = len(halves[r]) * 2048
        ref[r] = (np.fromfile(f"{CAP}/r{r}.val_top.idx.i32", np.int32).reshape(n, 64),
                  np.fromfile(f"{CAP}/r{r}.val_top.lp.f32", np.float32).reshape(n, 64),
                  np.fromfile(f"{CAP}/r{r}.val_nll.f32", np.float32))
    kl, miss, nll_q, nll_n, nseg = [], [], [], [], 0
    t0 = time.time()
    for wi, w in enumerate(val[:a.windows]):
        r = 0 if w in halves[0] else 1; base = int(np.nonzero(halves[r] == w)[0][0]) * 2048
        ridx, rlp, rnll = ref[r]
        s = np.asarray(seg[w]); edges = [0] + [i for i in range(1, 2048) if s[i] != s[i - 1]] + [2048]
        for a0, b0 in zip(edges[:-1], edges[1:]):
            if s[a0] < 0 or b0 - a0 < 2:
                continue
            ids = [int(x) for x in tok[w, a0:b0]]
            out = post("/v1/completions", {"model": "local", "prompt": ids, "max_tokens": 1, "temperature": 0.0,
                                           "prompt_logprobs": a.k})
            pl = out["choices"][0]["prompt_logprobs"]
            for i in range(1, len(ids)):
                d = pl[i]; q = {int(t): v["logprob"] for t, v in d.items()}
                row = base + a0 + i - 1
                p_idx, p_lp = ridx[row], rlp[row].astype(np.float64)
                p = np.exp(p_lp); qmin = min(q.values())
                ql = np.array([q.get(int(t), qmin) for t in p_idx]); hit = np.array([int(t) in q for t in p_idx])
                pt = max(1 - p.sum(), 1e-12); qt = max(1 - np.exp(ql).sum(), 1e-12)
                kl.append(float((p * (p_lp - ql)).sum() + pt * math.log(pt / qt))); miss.append(float(p[~hit].sum()))
                nll_q.append(-q[ids[i]] if ids[i] in q else -d[str(ids[i])]["logprob"] if str(ids[i]) in d else float("nan"))
                nll_n.append(float(rnll[row]))
            nseg += 1
        print(f"window {wi + 1}/{a.windows}: {len(kl)} positions, KL {np.mean(kl):.5f}, miss {np.mean(miss):.4f}, "
              f"NLL nq {np.nanmean(nll_q):.4f} native {np.nanmean(nll_n):.4f} ({time.time() - t0:.0f}s)", flush=True)
    res = dict(positions=len(kl), segments=nseg, kl_mean=float(np.mean(kl)),
               kl_se=float(np.std(kl) / math.sqrt(len(kl))), miss_mean=float(np.mean(miss)),
               nll_nq=float(np.nanmean(nll_q)), nll_native=float(np.nanmean(nll_n)), k=a.k)
    print(json.dumps(res))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
