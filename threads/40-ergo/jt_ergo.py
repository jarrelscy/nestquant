"""jT (threads/36-tfpred TFPred, reused unchanged: model.py, data.Blocks, tweedie) ported to Ergo (63 MoE layers x 256).

Streams = the decode traces' chains (salpred/blk = decode_v1 blocks + p2): one request per chain, 16-token blocks.
  history input (use_sal): Ergo servable salience per block = sum p^2 * c_e (c_e = delta_full; Ergo's expert outputs are
    RMS-normalised, so jF's xn = |x|^2 of the MoE input does not scale an expert's contribution: the per-route weight that
    matters is p^2, the KL-relevant one p^2 / rho^2, rho = post-ffn RMS, not available live), pre-divided per layer by
    the train mean (jT's `scale`);
  target: TRUE salience sp * c_e (sum p^2 / rho^2 * c_e) / same scale, in jT's windows WIN after the refresh;
  pf: the request's prefill routing counts / prompt length (cap rows of the prompt); ans = 0 (no think/answer state).
Score for selection = predicted salience in the next 64 tokens (windows [0,16) + [16,64)).
  python jt_ergo.py fit   --out /data/Jarrel/ergo-nq/pred/jt/jt_sal.pt [--steps 8000]
  python jt_ergo.py score --ck jt_sal.pt --out /data/Jarrel/ergo-nq/pred/jt/scores     (holdout split-2 blocks, per layer)
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

TF = "/data/Jarrel/ergo-nq/nq-predkl/threads/36-tfpred"
sys.path.insert(0, TF)
import data as D
import model as M

M.NL = 63
BLK = "/data/Jarrel/ergo-nq/pred/salpred/blk"
TAB = "/data/Jarrel/ergo-nq/pred/delta_full.json"
TFD = "/data/Jarrel/ergo-nq/decode/tf/nq_full"; CAP = "/pool/jarrelscy/ergo-nq-tfcap"
CACHE = "/data/Jarrel/ergo-nq/pred/jt/streams.npz"
LL = list(range(1, 64))


def prefill_frac():
    """[n_chain, 63, 256] f32: prompt-token routing counts / prompt length per chain (cap rows outside the decoded mask)."""
    S = json.load(open(f"{TFD}/summary.json"))["seq"]
    gen = np.load(f"{TFD}/gen.npy", mmap_mode="r"); seg = np.load(f"{TFD}/seg.npy", mmap_mode="r")
    segs = [json.loads(l) for l in open(f"{TFD}/segs.jsonl")]
    ranks = []; r = 0
    while os.path.exists(f"{CAP}/rows.r{r}.json"):
        ranks.append(json.load(open(f"{CAP}/rows.r{r}.json"))); r += 1
    pf = np.zeros((len(segs), 63, 256), np.float32); npr = np.zeros(len(segs))
    plan = []
    for r, rk in enumerate(ranks):
        wins = np.asarray(rk["windows"]); g = np.asarray(gen[wins]).reshape(-1).astype(bool); sg = np.asarray(seg[wins]).reshape(-1)
        rows = np.nonzero(~g & (sg >= 0))[0]                       # prompt rows (seg -1 = unused)
        plan.append((rows, sg[rows]))
    for li, L in enumerate(LL):
        for r, rk in enumerate(ranks):
            T = rk["T"]
            ids = np.fromfile(f"{CAP}/L{L}/r{r}.ids.u8", np.uint8).reshape(T, 8)
            rows, sgr = plan[r]
            pf[:, li] += np.bincount(np.repeat(sgr.astype(np.int64), 8) * 256 + ids[rows].reshape(-1),
                                     minlength=len(segs) * 256).reshape(len(segs), 256)
            if li == 0:
                npr += np.bincount(sgr, minlength=len(segs))
    return pf / np.maximum(npr, 1)[:, None, None], npr


def build_streams():
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    tab = json.load(open(TAB))
    z1 = np.load(f"{BLK}/L1.npz")
    nb = len(z1["chain"])
    cnt = np.zeros((nb, 63, 256), np.uint8); si = np.zeros((nb, 63, 256), np.float16); st = np.zeros((nb, 63, 256), np.float16)
    sc_in, sc_t = np.zeros(63), np.zeros(63)
    tr = z1["split"] == 0
    for li, L in enumerate(LL):
        z = np.load(f"{BLK}/L{L}.npz"); ce = np.asarray(tab[str(L)], np.float32)
        a = z["p2"] * ce[None]; b = z["sp"] * ce[None]
        c = z["cnt"].astype(np.float32)
        sc_in[li] = a[tr].sum() / c[tr].sum(); sc_t[li] = b[tr].sum() / c[tr].sum()    # jT scale: per routed hit
        cnt[:, li] = z["cnt"]; si[:, li] = (a / sc_in[li]).astype(np.float16); st[:, li] = (b / sc_t[li]).astype(np.float16)
    pf, npr = prefill_frac()
    out = dict(cnt=cnt, sin=si, st=st, chain=z1["chain"], pos=z1["pos"], split=z1["split"], pf=pf, npr=npr, sc_in=sc_in, sc_t=sc_t)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True); np.savez(CACHE, **out)
    return out


def chains(Z, split):
    out = []
    for c in np.unique(Z["chain"][Z["split"] == split]):
        ix = np.nonzero(Z["chain"] == c)[0]
        out.append((int(c), ix, dict(cnt=Z["cnt"][ix], sal=Z["sin"][ix], ans=np.zeros(len(ix), np.uint8),
                                     rq=np.zeros(len(ix), np.int32), rpos=Z["pos"][ix].astype(np.int32),
                                     pf=Z["pf"][c][None], pfn=Z["npr"][c:c + 1])))
    return out


def make_blocks(cs, Z, dev):
    B = D.Blocks([d for _, _, d in cs], dev, use_sal=True, cdev=dev)
    B.tsal = torch.from_numpy(np.concatenate([Z["st"][ix] for _, ix, _ in cs])).to(dev)
    return B


def targets(B, b, wins=D.WIN):
    """data.Blocks.targets on the TRUE salience (B.tsal) instead of the input channel."""
    b = b.to(B.dev); nwb = wins[-1] // D.G
    fi = b[:, None] + 1 + torch.arange(nwb, device=B.dev)[None]
    fm = (fi < B.hi[b][:, None]).to(B.cdev)
    fv = B._g(B.tsal, fi.clamp(max=B.nb - 1)).float() * fm[:, :, None, None]
    cs = torch.cat([torch.zeros_like(fv[:, :1]), fv.cumsum(1)], 1)
    e = [w // D.G for w in wins]
    y = torch.stack([cs[:, e[i + 1]] - cs[:, e[i]] for i in range(len(e) - 1)], -1)
    m = torch.stack([fm[:, e[i + 1] - 1] for i in range(len(e) - 1)], -1)
    return y, m


def fwd(net, B, b, dev):
    x = B.inputs(b)
    x.pop("tok", None); x.pop("tokm", None); x.pop("hp", None)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        return net(**x)


def fit(a):
    dev = torch.device("cuda:0"); torch.manual_seed(0)
    Z = build_streams()
    Btr = make_blocks(chains(Z, 0), Z, dev); Bva = make_blocks(chains(Z, 1), Z, dev)
    print("blocks train", Btr.nb, "val", Bva.nb, flush=True)
    net = M.TFPred(d=a.d, nblk=a.nblk, content=False).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(i, a.steps) / a.steps)))
    wlen = torch.tensor(np.diff(D.WIN), dtype=torch.float32, device=dev)
    gen = torch.Generator().manual_seed(0); vidx = torch.randint(0, Bva.nb, (512,), generator=torch.Generator().manual_seed(1))
    best, t0 = 1e9, time.time()
    for it in range(a.steps + 1):
        if it % 500 == 0:
            net.eval(); L = n = 0
            with torch.no_grad():
                for i in range(0, len(vidx), a.bs):
                    b = vidx[i:i + a.bs]; y, m = targets(Bva, b); L += M.tweedie(fwd(net, Bva, b, dev), y, m, wlen).item(); n += 1
            net.train(); v = L / n
            print(f"it {it} val {v:.5f} ({time.time() - t0:.0f}s)", flush=True)
            if v < best:
                best = v; torch.save(dict(state=net.state_dict(), cfg=net.cfg, args=vars(a), win=D.WIN, NL=63,
                                          sc_in=Z["sc_in"].tolist(), sc_t=Z["sc_t"].tolist(), table=TAB), a.out)
        if it == a.steps:
            break
        b = Btr.sample_index(a.bs, gen); y, m = targets(Btr, b)
        loss = M.tweedie(fwd(net, Btr, b, dev), y, m, wlen)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    print("done best", best)


@torch.no_grad()
def score(a):
    dev = torch.device("cuda:0")
    Z = build_streams(); ck = torch.load(a.ck, map_location="cpu", weights_only=False)
    net = M.TFPred(**{k: v for k, v in ck["cfg"].items() if k in ("d", "nh", "nblk", "W", "content", "P")}).to(dev).eval()
    net.load_state_dict(ck["state"])
    cs = chains(Z, a.split); B = make_blocks(cs, Z, dev)
    S = torch.zeros(B.nb, 63, 256)
    wl = torch.tensor(np.diff(D.WIN), dtype=torch.float32)
    for i in range(0, B.nb, a.bs):
        b = torch.arange(i, min(B.nb, i + a.bs))
        lr = fwd(net, B, b, dev).float().cpu()                    # log rate per token [b, NL, NE, W]
        S[i:i + len(b)] = (lr[..., 0].exp() * wl[0] + lr[..., 1].exp() * wl[1])   # expected salience in the next 64 tokens
    os.makedirs(a.out, exist_ok=True)
    order = np.concatenate([ix for _, ix, _ in cs])               # blk row of every B row (holdout chains, ascending)
    assert np.all(np.diff(order) > 0)
    for li, L in enumerate(LL):
        np.save(f"{a.out}/L{L}.npy", S[:, li].numpy())
    json.dump(dict(rows=order.tolist(), ck=a.ck), open(f"{a.out}/rows.json", "w"))
    print("scored", B.nb, "holdout blocks ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "score", "build"]); ap.add_argument("--out", default=""); ap.add_argument("--ck", default="")
    ap.add_argument("--split", type=int, default=2); ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--d", type=int, default=64); ap.add_argument("--nblk", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    {"fit": fit, "score": score, "build": lambda a: build_streams()}[a.cmd](a)
