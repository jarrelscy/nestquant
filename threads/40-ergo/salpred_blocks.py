"""salpred (2026-12-07): pred_blocks_tr.py + servable salience inputs per block: p2 = sum p^2 and p1 = sum p (routing
weights incl. the routed scale, as the serving router returns them), next to cnt / sp (= sum p^2 / rho^2).

Original: T40 predictor blocks from the local decode traces (pred_blocks.py format, so pred_train.py runs on them unchanged).

    python pred_blocks_tr.py --tf /data/Jarrel/ergo-nq/decode/tf/nq_full --cap /pool/jarrelscy/ergo-nq-tfcap \
        --out /data/Jarrel/ergo-nq/pred/decode_v1/blk

Labels = NATIVE teacher-forced routing (cap_fwd --routing-only on the decoded text), DECODED positions only (tf gen.npy;
prompt tokens are not labels and not blocks). One chain per trace (= one request), 16-token blocks from the first
decoded token. Per MoE layer OUT/L{L}.npz: cnt [nb, 256] u8, sp [nb, 256] f32 (sum p^2 / rho^2), chain, pos (block
index in the chain), win (2048-token window of the decoded stream: oracle_window unit), split:
  0 = train sources (predictor training), 1 = train sources, every 10th trace (early stopping only),
  2 = holdout datasets (whole-dataset holdout: validation / reporting only).
"""
import argparse, json, os

import numpy as np

G, NE = int(os.environ.get("BLK_G", "16")), 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True)
    ap.add_argument("--cap", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="1-63")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(f"{a.tf}/summary.json"))["seq"]
    gen = np.load(f"{a.tf}/gen.npy", mmap_mode="r"); seg = np.load(f"{a.tf}/seg.npy", mmap_mode="r")
    segs = {s["seg"]: s for s in map(json.loads, open(f"{a.tf}/segs.jsonl"))}
    ranks = []
    r = 0
    while os.path.exists(f"{a.cap}/rows.r{r}.json"):
        ranks.append(json.load(open(f"{a.cap}/rows.r{r}.json"))); r += 1
    # per rank: decoded rows (rank-local row index), their segment, and in-segment decoded index
    plan = []
    for r, rk in enumerate(ranks):
        wins = np.asarray(rk["windows"])
        g = np.asarray(gen[wins]).reshape(-1).astype(bool)
        sg = np.asarray(seg[wins]).reshape(-1)
        rows = np.nonzero(g)[0]
        plan.append((rows, sg[rows]))
    lo, _, hi = a.layers.partition("-")
    for L in range(int(lo), int(hi or lo) + 1):
        f = f"{a.out}/L{L}.npz"
        if os.path.exists(f):
            continue
        ids_all, w_all, seg_all, p2_all, p1_all = [], [], [], [], []
        for r, rk in enumerate(ranks):
            T = rk["T"]
            ids = np.fromfile(f"{a.cap}/L{L}/r{r}.ids.u8", np.uint8).reshape(T, 8)
            p = np.fromfile(f"{a.cap}/L{L}/r{r}.p.f32", np.float32).reshape(T, 8)
            rho = np.fromfile(f"{a.cap}/L{L}/r{r}.rho.f32", np.float32)
            rows, sgr = plan[r]
            ids_all.append(ids[rows].astype(np.int64))
            w_all.append((p[rows].astype(np.float64) ** 2) / np.maximum(rho[rows].astype(np.float64), 1e-12)[:, None] ** 2)
            p2_all.append(p[rows].astype(np.float64) ** 2); p1_all.append(p[rows].astype(np.float64))
            seg_all.append(sgr)
        ids = np.concatenate(ids_all); w = np.concatenate(w_all); sgv = np.concatenate(seg_all)
        p2 = np.concatenate(p2_all); p1 = np.concatenate(p1_all)
        o = np.argsort(sgv, kind="stable")                         # rows are in position order within a segment
        ids, w, sgv, p2, p1 = ids[o], w[o], sgv[o], p2[o], p1[o]
        start = np.ones(len(sgv), bool); start[1:] = sgv[1:] != sgv[:-1]
        cid = np.cumsum(start) - 1
        k = np.arange(len(sgv)) - np.nonzero(start)[0][cid]        # decoded index within the trace
        bstart = start | (k % G == 0)
        bid = np.cumsum(bstart) - 1
        nb = int(bid[-1]) + 1
        flat = (np.repeat(bid, 8) * NE + ids.reshape(-1))
        cnt = np.bincount(flat, minlength=nb * NE).reshape(nb, NE)
        sp = np.bincount(flat, weights=w.reshape(-1), minlength=nb * NE).reshape(nb, NE).astype(np.float32)
        sp2 = np.bincount(flat, weights=p2.reshape(-1), minlength=nb * NE).reshape(nb, NE).astype(np.float32)
        sp1 = np.bincount(flat, weights=p1.reshape(-1), minlength=nb * NE).reshape(nb, NE).astype(np.float32)
        first = np.nonzero(bstart)[0]
        bseg = sgv[first]; bpos = (k[first] // G).astype(np.int16)
        bwin = (cid[first].astype(np.int64) * 1000 + k[first] // 2048).astype(np.int64)
        split = np.asarray([2 if segs[int(s_)]["split"] == "holdout" else (1 if int(s_) % 10 == 3 else 0) for s_ in bseg], np.uint8)
        np.savez(f + ".part.npz", cnt=np.minimum(cnt, 255).astype(np.uint8), sp=sp, p2=sp2, p1=sp1, chain=cid[first].astype(np.int32),
                 pos=bpos, win=bwin, split=split)
        os.replace(f + ".part.npz", f)
        print(f"L{L}: {nb} blocks, {int(cid[-1]) + 1} chains, split counts {np.bincount(split, minlength=3).tolist()}", flush=True)


if __name__ == "__main__":
    main()
