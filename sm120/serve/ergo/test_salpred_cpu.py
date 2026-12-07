"""CPU test (no GPU, no server) of the ERGO_SALP serving change (salpred, 2026-12-07).

1. Default off is unchanged: with ERGO_SALP unset, the patched NetPredictor (net_cnt.pt) gives BIT-IDENTICAL scores to the
   unpatched ergo_nq.py of the live tree (--ref) over a holdout chain, and the patched module has _SALP False.
2. _add_p2 == reference sum p^2 per expert with padding / junk rows weighted 0 (the count weights).
3. The online salience net (ERGO_SALP=1, checkpoint feat p2): NetPredictor fed (cnt, p2) block by block reproduces the
   offline salpred_train.py features -> Net scores on the same chain (decode_v1 / salpred blocks), up to fp16 features.

  NQ_HOME=<tree> python test_salpred_cpu.py --net /data/Jarrel/ergo-nq/pred/salpred/net_p2_sal4.pt
"""
import argparse, importlib.util, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--net", required=True)
ap.add_argument("--cnt-net", default="/data/Jarrel/ergo-nq/pred/decode_v1/net_cnt.pt")
ap.add_argument("--ref", default="/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/ergo_nq.py")
ap.add_argument("--blk", default="/data/Jarrel/ergo-nq/pred/salpred/blk")
ap.add_argument("--chains", type=int, default=3)
a = ap.parse_args()
sys.path.insert(0, HERE)
TH = os.path.join(os.environ.get("NQ_HOME", "/nq"), "threads", "40-ergo")
sys.path.insert(0, TH)


def load_mod(name, path, salp):
    if salp:
        os.environ["ERGO_SALP"] = "1"
    else:
        os.environ.pop("ERGO_SALP", None)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


NEW = load_mod("ergo_nq_new", f"{HERE}/ergo_nq.py", False)
REF = load_mod("ergo_nq_ref", a.ref, False)
NL, NE, L0 = NEW.NL, NEW.NE, NEW.L0
assert NEW._SALP is False
blk = {L: np.load(f"{a.blk}/L{L}.npz") for L in range(L0, L0 + NL)}
z1 = blk[L0]
hold = sorted(set(z1["chain"][z1["split"] == 2].tolist()))[:a.chains]
prior = np.stack([blk[L]["cnt"][blk[L]["split"] == 0].sum(0).astype(np.float64) for L in range(L0, L0 + NL)])
ok = True

# 1. default off: bit-identical to the unpatched module
for ch in hold:
    ix = np.nonzero(z1["chain"] == ch)[0]
    pn = NEW.NetPredictor(a.cnt_net, prior, None, torch.device("cpu"))
    pr = REF.NetPredictor(a.cnt_net, prior, None, torch.device("cpu"))
    assert pn.salp is False
    for b in ix[:40]:
        c = torch.tensor(np.stack([blk[L]["cnt"][b] for L in range(L0, L0 + NL)]), dtype=torch.float32)
        sn, sr = pn.step(c), pr.step(c)
        if not torch.equal(sn, sr):
            ok = False; print("FAIL default-off differs at chain", ch, "block", b)
            break
print("1. default off == unpatched NetPredictor (bit-identical):", ok)

# 2. _add_p2
SAL = load_mod("ergo_nq_salp", f"{HERE}/ergo_nq.py", True)
assert SAL._SALP is True
T = 12
SAL.RT.p2 = torch.zeros(NL, NE)
ids = torch.stack([torch.randperm(NE)[:8] for _ in range(T)])
w = torch.rand(T, 8) * 2
w[3, 2] = float("nan")
bad = torch.zeros(T, dtype=torch.bool); bad[5] = True
SAL._add_p2(L0 + 4, ids, w, bad, T)
ref = torch.zeros(NE)
for t in range(T):
    if t == 5:
        continue
    for k in range(8):
        v = w[t, k]
        ref[ids[t, k]] += 0.0 if torch.isnan(v) else float(v) ** 2
e2 = float((SAL.RT.p2[4] - ref).abs().max())
print("2. _add_p2 vs reference: max abs err", e2, "| other layers untouched:", float(SAL.RT.p2[torch.arange(NL) != 4].abs().sum()) == 0.0)
ok &= e2 < 1e-5

# 3. online salience net == offline features + Net
import pred_train as P
import salpred_train as SP
ck = torch.load(a.net, map_location="cpu")
assert ck["feat"] == "p2" and "ce" in ck, "checkpoint needs feat p2 + ce (salpred_train.py add_ce)"
SP.BLK = a.blk
tab = json.load(open(ck["table"]))
net = P.Net(ck["args"]["d"], ck["args"]["nl"]).eval(); net.load_state_dict(ck["state"])
worst = 0.0
for ch in hold:
    ix = np.nonzero(z1["chain"] == ch)[0][:40]
    pn = SAL.NetPredictor(a.net, prior, None, torch.device("cpu"))
    assert pn.salp
    on = []
    for b in ix:
        c = torch.tensor(np.stack([blk[L]["cnt"][b] for L in range(L0, L0 + NL)]), dtype=torch.float32)
        q = torch.tensor(np.stack([blk[L]["p2"][b] for L in range(L0, L0 + NL)]), dtype=torch.float32)
        on.append(pn.step(c, q))
    on = torch.stack(on)                                   # [nb, NL, NE]
    for L in (L0, L0 + 20, L0 + NL - 1):
        d = SP.load(L, "cpu", "p2", tab)
        sub = {k: d[k][torch.from_numpy(ix)] for k in ("cnt", "sal", "chain", "pos", "win")}
        sub["prior"] = torch.log(torch.tensor(prior[L - L0], dtype=torch.float32) / float(prior[L - L0].sum()) * NE + 1e-3)
        X, _, _ = P.features(sub)
        with torch.no_grad():
            off = net(X, torch.full((X.shape[0],), L, dtype=torch.long)).float().exp()
        rel = float(((on[:, L - L0] - off).abs() / off.abs().clamp(min=1e-3)).max())
        top_on = torch.topk(on[:, L - L0], 50, 1).indices.sort(1).values
        top_off = torch.topk(off, 50, 1).indices.sort(1).values
        agree = float((top_on == top_off).all(1).float().mean())
        worst = max(worst, rel)
        print(f"3. chain {ch} L{L}: online vs offline score max rel {rel:.2e}, identical top-50 sets in {100 * agree:.0f}% of blocks")
ok &= worst < 2e-2
print("ALL PASS" if ok else "SOME FAIL")
