"""CPU test: ergo_nq.JTPredictor (live jT, ERGO_SALP stats) == offline jt_ergo.py (36-tfpred data.Blocks + TFPred) on
holdout chains of the decode traces. Online feed: the prefill seed block = pf * 16, then per decode block (cnt, sum p^2).
  NQ_HOME=<tree> python test_jt_cpu.py --ck /data/Jarrel/ergo-nq/pred/jt/jt_sal.pt"""
import argparse, importlib.util, os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--ck", default="/data/Jarrel/ergo-nq/pred/jt/jt_sal.pt")
ap.add_argument("--chains", type=int, default=3); ap.add_argument("--nb", type=int, default=48)
a = ap.parse_args()
os.environ["ERGO_SALP"] = "1"
spec = importlib.util.spec_from_file_location("en", f"{HERE}/ergo_nq.py"); E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
sys.path.insert(0, os.path.join(E.NQ_HOME, "threads", "40-ergo"))
import jt_ergo as J
Z = np.load(J.CACHE)
Z = {k: Z[k] for k in ("cnt", "sin", "st", "chain", "pos", "split", "pf", "npr", "sc_in")}
ck = torch.load(a.ck, map_location="cpu", weights_only=False)
dev = torch.device("cpu")
net = J.M.TFPred(**{k: v for k, v in ck["cfg"].items() if k in ("d", "nh", "nblk", "W", "content", "P")}).eval(); net.load_state_dict(ck["state"])
wl = np.diff(ck["win"]).astype(np.float32)
ce = np.asarray([ck["ce"][str(L)] for L in range(1, 64)], np.float32); sc = np.asarray(ck["sc_in"], np.float32)
ok, worst = True, 0.0
for c in np.unique(Z["chain"][Z["split"] == 2])[:a.chains]:
    cs = [x for x in J.chains(Z, 2) if x[0] == c]
    B = J.make_blocks(cs, Z, dev)
    nb = min(B.nb, a.nb)
    with torch.no_grad():
        lr = J.fwd(net, B, torch.arange(nb), dev).float()
    off = lr[..., 0].exp() * float(wl[0]) + lr[..., 1].exp() * float(wl[1])
    P = E.JTPredictor(ck, dev)
    P.step(torch.from_numpy(Z["pf"][c] * 16.0))                     # prefill seed
    ix = cs[0][1]
    on = []
    for b in range(nb):
        p2 = Z["sin"][ix[b]].astype(np.float32) * sc[:, None] / ce
        on.append(P.step(torch.from_numpy(Z["cnt"][ix[b]].astype(np.float32)), torch.from_numpy(p2)))
    on = torch.stack(on)
    rel = float(((on - off).abs() / off.abs().clamp(min=1e-4)).max())
    agree = float((torch.topk(on, 50, -1).indices.sort(-1).values == torch.topk(off, 50, -1).indices.sort(-1).values).all(-1).float().mean())
    print(f"chain {c} ({nb} blocks): online vs offline max rel {rel:.2e}, identical top-50 sets {100 * agree:.1f}% of (block, layer)")
    worst = max(worst, rel)
print("ALL PASS" if worst < 1e-2 else "FAIL")
