"""T40 predictor step 1: per-layer 16-token block tables from the native capture routing (CPU).

    python pred_blocks.py 1-63 [--cap /pool/jarrelscy/ergo-nq-cap] [--out /data/Jarrel/ergo-nq/pred/blk]

Per MoE layer, OUT/L{L}.npz:
  cnt  [nb, 256] u8   routed-slot hits of each expert in the block
  sp   [nb, 256] f32  sum over those slots of p^2 / rho^2 (p = final router weight incl. 2.828, rho = rms of the token's
                      MLP output).  x mean(gout_e^2) = the route's layer-visible output energy (Ergo normalises every
                      expert output, so |x|^2 does not enter, unlike ink2's w^2 |x|^2); x delta_e (delta table) = the
                      L4-vs-L2 benefit.  Both per-expert factors are applied at training / eval time.
  chain [nb] i32      chain = one contiguous document piece of a window (state resets at chain start, like a request)
  pos  [nb] i16       block index in its chain;  win [nb] i32 corpus window id
  split [nb] u8       0 predictor train (fit windows, window % 8 != 3), 1 predictor val (fit, window % 8 == 3),
                      2 corpus val windows (held out from calibration and from the predictor)
"""
import argparse, json, os
import numpy as np

G, NE, SEQ = 16, 256, 2048


def layer(L, cap, corpus, out):
    f = f"{out}/L{L}.npz"
    if os.path.exists(f):
        return
    seg = np.load(f"{corpus}/seg.npy", mmap_mode="r")
    parts = []
    chain_off = 0
    for r in range(2):
        rk = json.load(open(f"{cap}/rows.r{r}.json"))
        wins = np.array(rk["windows"]); nf = rk["n_fit_windows"]; T = rk["T"]
        ids = np.fromfile(f"{cap}/L{L}/r{r}.ids.u8", np.uint8).reshape(T, 8).astype(np.int64)
        p = np.fromfile(f"{cap}/L{L}/r{r}.p.f32", np.float32).reshape(T, 8)
        rho = np.fromfile(f"{cap}/L{L}/r{r}.rho.f32", np.float32)
        sg = np.asarray(seg[wins]).reshape(-1)
        wrow = np.repeat(wins, SEQ)
        isval = np.repeat(np.arange(len(wins)) >= nf, SEQ)
        ok = sg >= 0
        # chain = run of equal (window, seg); start flags
        key = wrow.astype(np.int64) * 1_000_000 + sg
        start = np.ones(T, bool); start[1:] = key[1:] != key[:-1]
        cid = np.cumsum(start) - 1
        cstart = np.nonzero(start)[0]
        posrow = np.arange(T) - cstart[cid]
        blk_in_chain = posrow // G
        # global block id: chains are contiguous, blocks contiguous within chain
        bstart = start | (posrow % G == 0)
        bid = np.cumsum(bstart) - 1
        nb = int(bid[-1]) + 1
        okr = np.repeat(ok, 8)
        flat = (np.repeat(bid, 8) * NE + ids.reshape(-1))[okr]
        cnt = np.bincount(flat, minlength=nb * NE).reshape(nb, NE)
        w = (p.astype(np.float64) ** 2 / np.maximum(rho.astype(np.float64), 1e-12)[:, None] ** 2).reshape(-1)[okr]
        sp = np.bincount(flat, weights=w, minlength=nb * NE).reshape(nb, NE).astype(np.float32)
        first = np.nonzero(bstart)[0]
        bchain = cid[first] + chain_off; bpos = blk_in_chain[first]; bwin = wrow[first]
        bsplit = np.where(isval[first], 2, np.where(bwin % 8 == 3, 1, 0)).astype(np.uint8)
        keep = ok[first]                                           # drop pad-only blocks
        parts.append((np.minimum(cnt, 255).astype(np.uint8)[keep], sp[keep], bchain[keep].astype(np.int32),
                      bpos[keep].astype(np.int16), bwin[keep].astype(np.int32), bsplit[keep]))
        chain_off += int(cid[-1]) + 1
    cat = lambda i: np.concatenate([x[i] for x in parts])
    np.savez(f + ".part.npz", cnt=cat(0), sp=cat(1), chain=cat(2), pos=cat(3), win=cat(4), split=cat(5))
    os.replace(f + ".part.npz", f)
    print(f"L{L}: {len(cat(2))} blocks, {int(cat(2).max()) + 1} chains", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layers")
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--corpus", default="/data/Jarrel/ergo-nq/corpus")
    ap.add_argument("--out", default="/data/Jarrel/ergo-nq/pred/blk")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lo, _, hi = a.layers.partition("-")
    for L in range(int(lo), int(hi or lo) + 1):
        layer(L, a.cap, a.corpus, a.out)


if __name__ == "__main__":
    main()
