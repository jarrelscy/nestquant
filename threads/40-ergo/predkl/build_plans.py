"""predkl (2026-12-07): per-(layer, sequence, 16-token block) L4 hot sets for the decode-KL predictor arms.

Protocol = pred/decode_v1/eval_slots.json / pred_fixed.py (holdout split 2 chains of decode_v1/blk = the 56 holdout seqs of
runs/nq_full; chain c = segment c): H = slots - 3 floating, <= 3 swaps per refresh, 16-token refresh, hysteresis hm 0.5,
chain starts from the static set (top-H train routing share). The replay runs over the WHOLE holdout chain (causal, so the
first 48 blocks are identical to a 768-token replay); plans keep the first --nblk blocks.

Arms (scorer at the end of block b -> set serving b+1):
  net_cnt     decode_v1 net_cnt.pt (features with target cnt, as eval_slots)          (production)
  net_sal     pred/net_sal.pt (features with its own delta.json table, target sal)     (pred_alloc.py NETS)
  orc_cnt     oracle: score = ACTUAL native routing count of block b+1, hm 0, same swap cap
  orc_sal     oracle: score = actual benefit salience sp * c_e (delta_full) of block b+1, hm 0, same swap cap
  orc_x@J/dec/hm  oracle variant: score = sum_{j=1..J} dec^(j-1) x[b+j] (actual future labels), hysteresis hm
  orc_cnt_nocap  top-H by actual count of each block, no swap cap (coverage only, upper bound)
Coverage on the planned positions (native labels): cnt = hot % of activated, sal = layer-mean sp*c_e share (delta_full),
psal = pooled over layers with absolute c (delta_abs) - the fixed-pool report's metrics.

  python build_plans.py --out /data/Jarrel/ergo-nq/decode/predkl/plans --arms net_cnt:53,net_sal:53,orc_cnt:53,orc_sal:53,net_cnt:72
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pred_train as P

BLK = os.environ.get("PLAN_BLK", "/data/Jarrel/ergo-nq/pred/decode_v1/blk")
TF = os.environ.get("PLAN_TF", "/data/Jarrel/ergo-nq/decode/tf/nq_full")
TRAIN_BLK = os.environ.get("PLAN_TRAIN_BLK", "")   # prior / mL from this blk dir (when PLAN_BLK has no train split)
NETS = {"net_cnt": ("/data/Jarrel/ergo-nq/pred/decode_v1/net_cnt.pt", None, "cnt"),
        "net_sal": ("/data/Jarrel/ergo-nq/pred/net_sal.pt", "/data/Jarrel/ergo-nq/pred/delta.json", "sal")}
TAB_FULL = "/data/Jarrel/ergo-nq/pred/delta_full.json"
TAB_ABS = "/data/Jarrel/ergo-nq/pred/delta_abs.json"


def replay(S, chain, pos, prior, H, hm, cap, cnt=None, grace=0):
    """= pred_fixed.replay with no fixed pool (= pred_train.replay_sets with SWAP_CAP = cap); cap 0 = top-H per block.
    cnt [nb, 256] actual hits of each block (native labels) -> wasted-swap stats; grace > 0 (needs cap): an expert promoted
    by a swap is not demoted until it has been routed at least once since promotion, or for at most `grace` refreshes
    (evictions then go to the lowest-score unprotected residents). Returns R, mean swaps/refresh, (wasted, promotions):
    wasted = promoted experts evicted with zero hits since promotion."""
    nb = S.shape[0]
    static = torch.zeros(P.NE, dtype=torch.bool); static[torch.topk(prior, H).indices] = True
    R = torch.zeros(nb, P.NE, dtype=torch.bool); R[pos == 0] = static
    prom = torch.zeros(nb, P.NE, dtype=torch.bool); used = torch.zeros_like(prom)       # state at the START of each block
    age = torch.zeros(nb, P.NE, dtype=torch.int16)
    swaps = nref = wasted = proms = 0
    for p in range(int(pos.max())):
        ix = torch.nonzero(pos == p)[:, 0]
        nxt = ix + 1
        ok = nxt < nb; ix, nxt = ix[ok], nxt[ok]
        ok = chain[nxt] == chain[ix]; ix, nxt = ix[ok], nxt[ok]
        if not len(ix):
            continue
        sc = S[ix] * torch.where(R[ix], 1.0 + hm, 1.0)
        Ri = R[ix]
        ui = used[ix] | ((cnt[ix] > 0) & Ri) if cnt is not None else used[ix]          # hits during block ix
        ai = age[ix] + 1
        if cap:
            prot = (Ri & prom[ix] & ~ui & (ai <= grace)) if grace else torch.zeros_like(Ri)
            ci, cidx = torch.topk(torch.where(Ri, torch.full_like(sc, -1e30), sc), cap, dim=1)
            wo, widx = torch.topk(torch.where(Ri & ~prot, -sc, torch.full_like(sc, -1e30)), cap, dim=1)
            ok_ = (ci > -wo) & (wo > -1e29)
            newR = Ri.clone()
            rr = torch.arange(len(ix))[:, None].expand_as(cidx)
            newR[rr[ok_], cidx[ok_]] = True; newR[rr[ok_], widx[ok_]] = False
        else:
            newR = torch.zeros_like(Ri); newR.scatter_(1, torch.topk(sc, H, dim=1).indices, True)
        up = newR & ~Ri; down = Ri & ~newR
        wasted += int((down & prom[ix] & ~ui).sum()); proms += int(up.sum())
        swaps += int(up.sum()); nref += len(ix)
        R[nxt] = newR
        prom[nxt] = (prom[ix] & newR & ~up) | up
        used[nxt] = ui & newR & ~up
        age[nxt] = torch.where(up, torch.zeros_like(ai), ai)
    return R, swaps / max(nref, 1), (wasted, proms)


def fname(arm):
    """plan file name: "name~kind:slots:cap[:gN]" -> name_slots_cap[_gN]; else the arm with : / @ replaced"""
    if "~" in arm:
        n, rest = arm.split("~", 1)
        return "_".join([n] + rest.split(":")[1:])
    return arm.replace(':', '_').replace('/', '-').replace('@', '+')


def net_scores(path, X, L):
    ck = torch.load(path, map_location="cpu")
    net = P.Net(ck["args"]["d"], ck["args"]["nl"]).eval(); net.load_state_dict(ck["state"])
    with torch.no_grad():
        return torch.cat([net(X[i:i + 512], torch.full((min(512, X.shape[0] - i),), L, dtype=torch.long)).float().exp()
                          for i in range(0, X.shape[0], 512)])


def run_layer(args):
    L, a = args
    torch.set_num_threads(1)
    P.BLK = BLK
    z = np.load(f"{BLK}/L{L}.npz")
    sp = torch.from_numpy(z["sp"]).float()
    cfull = torch.tensor(json.load(open(TAB_FULL))[str(L)], dtype=torch.float32)
    cabs = torch.tensor(json.load(open(TAB_ABS))[str(L)], dtype=torch.float32)
    d0 = P.load_layer(L, "cpu", None, "cnt")
    if TRAIN_BLK:                                    # blocks of foreign text (all split 2): training prior + mL
        P.BLK = TRAIN_BLK; dt = P.load_layer(L, "cpu", None, "cnt"); P.BLK = BLK
        d0["prior"], d0["mL"] = dt["prior"], dt["mL"]; d0["sal"] = d0["cnt"] / dt["mL"]
    idx = torch.nonzero(d0["split"] == 2)[:, 0]
    chain, pos, prior = d0["chain"][idx], d0["pos"][idx], d0["prior"]
    cnt = d0["cnt"][idx]; salf = sp[idx] * cfull[None]; sala = sp[idx] * cabs[None]

    def ahead(x, J, dec):
        """sum_{j=1..J} dec^(j-1) x[b+j] within the chain (the future J blocks' actual labels)."""
        acc = torch.zeros_like(x)
        for j in range(1, J + 1):
            ok = torch.zeros(len(idx), dtype=torch.bool); ok[:-j] = chain[j:] == chain[:-j]
            acc[:-j] += torch.where(ok[:-j, None], x[j:], torch.zeros_like(x[j:])) * dec ** (j - 1)
        return acc
    pe = 1e-6 * torch.exp(prior)[None]
    keep = pos < a.nblk
    out, plans = {}, {}
    for arm in a.arms:
        name_, kind = (arm.split("~", 1) + [None])[:2] if "~" in arm else (None, None)
        parts = (kind if kind else arm).split(":"); kind, ns = parts[0], int(parts[1]); H = ns - a.reserve
        cap = int(parts[2]) if len(parts) > 2 else a.reserve          # optional swap cap per refresh (default = reserve)
        grace = int(parts[3][1:]) if len(parts) > 3 else 0           # optional ":gN" = protect promoted-unused for N refreshes
        J, dec, ohm = 1, 1.0, 0.0                       # oracle options: orc_cnt@J/dec/hm
        if "@" in kind:
            kind, o = kind.split("@"); J, dec, ohm = int(o.split("/")[0]), float(o.split("/")[1]), float(o.split("/")[2])
        if kind in NETS:
            path, table, target = NETS[kind]
            d = P.load_layer(L, "cpu", json.load(open(table)) if table else None, target)
            if TRAIN_BLK:
                P.BLK = TRAIN_BLK; dt = P.load_layer(L, "cpu", json.load(open(table)) if table else None, target); P.BLK = BLK
                raw = d["cnt"] if target == "cnt" else torch.from_numpy(np.load(f"{BLK}/L{L}.npz")["sp"]).float() * \
                    P.weights_e(L, "cpu", json.load(open(table)) if table else None)[None]
                d["sal"] = raw / dt["mL"]; d["prior"], d["mL"] = dt["prior"], dt["mL"]
            sub = {k: d[k][idx] for k in ("cnt", "sal", "chain", "pos", "win")}; sub["prior"] = d["prior"]
            X, _, _ = P.features(sub)
            R, sw, ws = replay(net_scores(path, X, L), chain, pos, prior, H, a.hm, cap, cnt, grace)
        elif kind.startswith("file"):                    # precomputed holdout scores <dir>/L{L}.npy (jt_ergo.py score)
            dd = kind.split("=", 1)[1]; hm_ = float(dd.split("|")[1]) if "|" in dd else a.hm; dd = dd.split("|")[0]
            rows = json.load(open(f"{dd}/rows.json"))["rows"]
            assert np.array_equal(np.asarray(rows), idx.numpy())
            Sf = torch.from_numpy(np.load(f"{dd}/L{L}.npy")).float() + pe
            R, sw, ws = replay(Sf, chain, pos, prior, H, hm_, cap, cnt, grace)
        elif kind.startswith("salp"):                    # salpred_train.py net (servable sum-p^2 features)
            import salpred_train as SP
            ck = torch.load(kind.split("=", 1)[1], map_location="cpu")
            d = SP.load(L, "cpu", ck["feat"], json.load(open(ck["table"])))
            sub = {k: d[k][idx] for k in ("cnt", "sal", "chain", "pos", "win")}; sub["prior"] = d["prior"]
            X, _, _ = P.features(sub)
            net = P.Net(ck["args"]["d"], ck["args"]["nl"]).eval(); net.load_state_dict(ck["state"])
            with torch.no_grad():
                Sn = torch.cat([net(X[i:i + 512], torch.full((min(512, X.shape[0] - i),), L, dtype=torch.long)).float().exp()
                                for i in range(0, X.shape[0], 512)])
            R, sw, ws = replay(Sn, chain, pos, prior, H, a.hm, cap, cnt, grace)
        elif kind == "orc_cnt":
            R, sw, ws = replay(ahead(cnt, J, dec) + pe, chain, pos, prior, H, ohm, cap, cnt, grace)
        elif kind == "orc_sal":
            R, sw, ws = replay(ahead(salf / salf.sum(1).mean() * 16, J, dec) + pe, chain, pos, prior, H, ohm, cap, cnt, grace)
        elif kind == "orc_cnt_nocap":
            R, sw, ws = replay(ahead(cnt, 1, 1.0) + pe, chain, pos, prior, H, 0.0, 0, cnt)
        else:
            raise ValueError(kind)
        r = {}
        for tag, m in (("all", torch.ones_like(keep)), ("first", keep)):
            c_, f_, s_, R_ = cnt[m], salf[m], sala[m], R[m]
            r[tag] = dict(cnt=float((c_ * R_).sum() / c_.sum()), sal=float((f_ * R_).sum() / f_.sum()),
                          hot_abs=float((s_ * R_).sum()), tot_abs=float(s_.sum()))
        r["swaps"] = sw; r["wasted"] = ws[0]; r["proms"] = ws[1]
        out[arm] = r
        plans[arm] = (chain[keep].numpy(), pos[keep].numpy(), R[keep].numpy())
    return L, out, plans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="net_cnt:53,net_sal:53,orc_cnt:53,orc_sal:53,orc_cnt_nocap:53,net_cnt:72")
    ap.add_argument("--nblk", type=int, default=48)
    ap.add_argument("--reserve", type=int, default=3); ap.add_argument("--hm", type=float, default=0.5)
    ap.add_argument("--layers", default="1-63"); ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    a.arms = a.arms.split(",")
    os.makedirs(a.out, exist_ok=True)
    segs = [json.loads(l) for l in open(f"{TF}/segs.jsonl")]
    lo, hi = map(int, a.layers.split("-"))
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(run_layer, [(L, a) for L in range(lo, hi + 1)], chunksize=1)
    hold = sorted({int(c) for _, _, pl in res for c in pl[a.arms[0]][0]})
    qis = [segs[c]["qi"] for c in hold]; ci = {c: i for i, c in enumerate(hold)}
    summ = {}
    for arm in a.arms:
        hot = np.zeros((64, len(hold), a.nblk, 256), bool)                # layer 0 dense: unused
        for L, _, pl in res:
            ch, ps, R = pl[arm]
            hot[L, [ci[int(c)] for c in ch], ps.astype(np.int64)] = R
        np.savez(f"{a.out}/{fname(arm)}.npz", hot=np.packbits(hot, axis=-1), qi=np.asarray(qis), nblk=a.nblk)
        s = {}
        for tag in ("all", "first"):
            s[tag] = dict(cnt=float(np.mean([o[arm][tag]["cnt"] for _, o, _ in res])),
                          sal=float(np.mean([o[arm][tag]["sal"] for _, o, _ in res])),
                          psal=float(sum(o[arm][tag]["hot_abs"] for _, o, _ in res) / sum(o[arm][tag]["tot_abs"] for _, o, _ in res)))
        s["swaps"] = float(np.mean([o[arm]["swaps"] for _, o, _ in res]))
        s["wasted_frac"] = float(sum(o[arm]["wasted"] for _, o, _ in res) / max(1, sum(o[arm]["proms"] for _, o, _ in res)))
        summ[arm] = s
        print(f"{(arm.split('~')[0] + ':' + ':'.join(arm.split(':')[1:]) if '~' in arm else arm):18s} whole chains: cnt {100 * s['all']['cnt']:.2f} sal {100 * s['all']['sal']:.2f} psal {100 * s['all']['psal']:.2f}"
              f" | first {a.nblk} blk: cnt {100 * s['first']['cnt']:.2f} sal {100 * s['first']['sal']:.2f} psal {100 * s['first']['psal']:.2f}"
              f" | sw {s['swaps']:.2f} wasted {100 * s['wasted_frac']:.1f}%", flush=True)
    json.dump(dict(setup=vars(a), summary=summ, per_layer={str(L): o for L, o, _ in res}), open(f"{a.out}/coverage.json", "w"), indent=1)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
