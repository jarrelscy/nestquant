"""tier_sim.py with jT scores (jt_ergo.py score --split 0/1/2 -> SCOREDIR{_s0,_s1,}/L{L}.npy) instead of net_cnt.
Original: Decode RAM-tier hit-rate estimate: replay the net_cnt hot-set predictor (pred_train.replay_sets semantics, H = slots -
reserve, swap cap) on the held-out decode blocks, record which experts get PROMOTED, and score tier fill rules.
CPU only.  python tier_sim.py [--layers 1-63] [--H 50] [--caps 3,6] [--rows 100]
  --emit PATH: also replay the training split 0 and write the decode tier ranking for ERGO_TIER_FILL=decode
  (lmpf_fast.tier_candidates): {L: 256 expert ids by promotions over splits 0+1+2 at cap --emit_cap, prior tie-break}.
  Its cross-validated hit rate = ranking fit on split 0 only, scored on the held-out splits 1 and 2 (printed)."""
import argparse, json, sys, time
import numpy as np, torch
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/threads/40-ergo")
import pred_train as P

ap = argparse.ArgumentParser()
ap.add_argument("--layers", default="1-63"); ap.add_argument("--H", type=int, default=50)
ap.add_argument("--caps", default="3,6"); ap.add_argument("--rows", default="50,100,150,200")
ap.add_argument("--hm", type=float, default=0.5); ap.add_argument("--out", default="tier_sim.json")
ap.add_argument("--emit", default=""); ap.add_argument("--emit_cap", type=int, default=6)
ap.add_argument("--scores", default="/data/Jarrel/ergo-nq/pred/jt/scores")
a = ap.parse_args()
torch.set_num_threads(12)
P.BLK = "/data/Jarrel/ergo-nq/pred/decode_v1/blk"
ck = torch.load("/data/Jarrel/ergo-nq/pred/decode_v1/net_cnt.pt", map_location="cpu")
net = P.Net(ck["args"]["d"], ck["args"]["nl"]).eval(); net.load_state_dict(ck["state"])
prior_dec = json.load(open("/pool/jarrelscy/models/Ergo-NQ-serve/serving/prior_decode.json"))
NE = 256; lo, hi = map(int, a.layers.split("-"))
caps = [int(c) for c in a.caps.split(",")]; rows = [int(r) for r in a.rows.split(",")]
res = {}


def replay(S, chain, pos, prior, H, hm, cap):
    """= pred_train.replay_sets with SWAP_CAP=cap; also returns promotions per expert and residency per expert"""
    nb = S.shape[0]
    static = torch.zeros(NE, dtype=torch.bool); static[torch.topk(prior, H).indices] = True
    R = torch.zeros(nb, NE, dtype=torch.bool); R[pos == 0] = static
    promo = torch.zeros(NE); nref = 0
    for p in range(int(pos.max())):
        ix = torch.nonzero(pos == p)[:, 0]; nxt = ix + 1; ok = nxt < nb; ix, nxt = ix[ok], nxt[ok]
        ok = chain[nxt] == chain[ix]; ix, nxt = ix[ok], nxt[ok]
        if not len(ix):
            continue
        sc = S[ix] * torch.where(R[ix], 1.0 + hm, 1.0); Ri = R[ix]
        ci, cidx = torch.topk(torch.where(Ri, torch.full_like(sc, -1e30), sc), cap, dim=1)
        wo, widx = torch.topk(torch.where(Ri, -sc, torch.full_like(sc, -1e30)), cap, dim=1)
        ok_ = ci > -wo
        newR = Ri.clone(); rr = torch.arange(len(ix))[:, None].expand_as(cidx)
        newR[rr[ok_], cidx[ok_]] = True; newR[rr[ok_], widx[ok_]] = False
        promo += (newR & ~Ri).sum(0).float(); nref += len(ix)
        R[nxt] = newR
    return R, promo, nref


t0 = time.time()
for L in range(lo, hi + 1):
    d = P.load_layer(L, "cpu", None, "cnt")
    X, _, _ = P.features(d)
    pd = np.array(prior_dec[str(L)], np.float64); prank = np.argsort(-pd)
    out = {}
    for sp in ((0, 1, 2) if a.emit else (1, 2)):
        idx = torch.nonzero(d["split"] == sp)[:, 0]
        sd = a.scores + ({0: "_s0", 1: "_s1", 2: ""}[sp])
        assert np.array_equal(np.asarray(json.load(open(f"{sd}/rows.json"))["rows"]), idx.numpy()), (sd, L)
        S = torch.from_numpy(np.load(f"{sd}/L{L}.npy")).float() + 1e-6 * torch.exp(d["prior"])[None]
        for cap in caps:
            R, promo, nref = replay(S, d["chain"][idx], d["pos"][idx], d["prior"], a.H, a.hm, cap)
            c = d["cnt"][idx]
            out[f"{sp}/{cap}"] = dict(promo=promo.tolist(), nref=nref, res=R.float().mean(0).tolist(),
                                      cov=float((c * R).sum() / c.sum()))
    res[L] = dict(out=out, prank=prank.tolist())
    print(f"L{L} {time.time() - t0:.0f}s " + " ".join(f"{k}: sw/ref {sum(v['promo']) / max(v['nref'], 1):.2f} cov {v['cov']:.3f}"
                                                    for k, v in out.items()), flush=True)

json.dump(res, open(a.out, "w"))


# ---------- tier policies ----------
def evalp(cap, nrow):
    """per policy: decode hit (promotions served from tier) and prefill value (share of non-resident experts in tier),
    decode-aware rules fit on one split, scored on the other"""
    acc = {}
    for L, r in res.items():
        pr = r["prank"]
        for sp, ot in ((1, 2), (2, 1)):
            ev = r["out"][f"{sp}/{cap}"]; fit = r["out"][f"{ot}/{cap}"]
            pm = np.array(ev["promo"]); nonres = 1 - np.array(ev["res"])
            pf = np.array(fit["promo"]); rf = np.array(fit["res"])
            id_order = [e for e in range(NE) if e not in set(pr[:8])]
            pol = {
                "prior[8:8+n] (prod prefill_tier, boot nhot 8)": pr[8:8 + nrow],
                "prior[50:50+n] (prefill_tier at grown nhot)": pr[50:50 + nrow],
                "prodlike 48 lazy(id order)+prior[8:]": None,
                "decode-aware: top promo (other split)": list(np.argsort(-(pf + 1e-6 * (NE - np.argsort(pr)))))[:nrow],
                "split: top promo half + least-resident half": None,
            }
            lz = id_order[:min(48, nrow)]; rest = [e for e in pr[8:] if e not in set(lz)]
            pol["prodlike 48 lazy(id order)+prior[8:]"] = (lz + rest)[:nrow]
            hp = [int(e) for e in np.argsort(-pf)[:nrow // 2]]
            lr_ = [int(e) for e in np.argsort(rf) if e not in set(hp)]   # least resident = best prefill value
            pol["split: top promo half + least-resident half"] = (hp + lr_)[:nrow]
            for off in range(30, 80, 10):
                pol[f"prior[{off}:{off}+n]"] = pr[off:off + nrow]
            orc = list(np.argsort(-pm))[:nrow]
            pol["oracle (same split promo)"] = orc
            for k, t in pol.items():
                t = list(t)
                h = pm[t].sum() / max(pm.sum(), 1e-9); v = nonres[t].sum() / nonres.sum()
                a_ = acc.setdefault(k, [0.0, 0.0, 0.0, 0])
                a_[0] += pm[t].sum(); a_[1] += pm.sum(); a_[2] += v; a_[3] += 1
    return {k: (v[0] / v[1], v[2] / v[3]) for k, v in acc.items()}


summ = {}
for cap in caps:
    sw = np.mean([sum(r["out"][f"{s}/{cap}"]["promo"]) / r["out"][f"{s}/{cap}"]["nref"] for r in res.values() for s in (1, 2)])
    cv = np.mean([r["out"][f"{s}/{cap}"]["cov"] for r in res.values() for s in (1, 2)])
    print(f"\n=== H {a.H} cap {cap}: {sw:.2f} promotions/layer/refresh, resident coverage {100 * cv:.1f}%")
    for nrow in rows:
        e = evalp(cap, nrow); summ[f"{cap}/{nrow}"] = e
        print(f"  tier rows/layer {nrow} ({nrow * 63 * 5578752 / 1e9:.1f} GB/rank):")
        for k, (h, v) in e.items():
            print(f"    {k:52s} decode hit {100 * h:5.1f}%   prefill ring share {100 * v:5.1f}%")
json.dump(summ, open(a.out.replace(".json", "_summary.json"), "w"), indent=1)

if a.emit:
    cap = a.emit_cap
    rank = {}
    for L, r in res.items():                       # ranking over all splits (shipped file)
        pr = np.array(r["prank"]); prpos = np.empty(NE); prpos[pr] = np.arange(NE)
        pm = sum(np.array(r["out"][f"{sp}/{cap}"]["promo"]) for sp in (0, 1, 2))
        rank[str(L)] = [int(e) for e in np.lexsort((prpos, -pm))]
    print(f"\n=== emit cap {cap}: cross-validated (rank fit on split 0, scored on held-out splits 1+2)")
    for nrow in rows:
        h = [0.0, 0.0]; hp = [0.0, 0.0]; v = []
        for L, r in res.items():
            pr = np.array(r["prank"]); prpos = np.empty(NE); prpos[pr] = np.arange(NE)
            p0 = np.array(r["out"][f"0/{cap}"]["promo"]); top = np.lexsort((prpos, -p0))[:nrow]
            for sp in (1, 2):
                pm = np.array(r["out"][f"{sp}/{cap}"]["promo"]); nonres = 1 - np.array(r["out"][f"{sp}/{cap}"]["res"])
                h[0] += pm[top].sum(); h[1] += pm.sum(); hp[0] += pm[pr[8:8 + nrow]].sum(); hp[1] += pm.sum()
                v.append(nonres[top].sum() / nonres.sum())
        print(f"  rows/layer {nrow}: decode-aware (split-0 fit) hit {100 * h[0] / h[1]:.1f}%  vs prior[8:8+n] "
              f"{100 * hp[0] / hp[1]:.1f}%  | prefill ring share {100 * np.mean(v):.1f}%")
    json.dump(dict(rank, _meta=dict(source="threads/40-ergo/tier_sim.py --emit", H=a.H, cap=cap, hm=a.hm,
                                    blk=P.BLK, net="jT /data/Jarrel/ergo-nq/pred/jt/jt_sal.pt (scores " + a.scores + ")",
                                    rule="experts by decode promotions (splits 0+1+2), routing-prior tie-break")),
              open(a.emit, "w"))
    print("wrote", a.emit)
