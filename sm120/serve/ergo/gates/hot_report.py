"""Hot share of ACTIVATED experts (decode) from the serve's routing log (ERGO_ROUTELOG=<prefix>, rank 0):
per 16-token block counts [63, 256] (f16) + resident mask (packed bits). Reports, on the same blocks:
  live    = activated expert slots whose expert was resident at level 4 when the block ran (what was served)
  static  = top-NHOT by the routing prior (serving/prior.json)
  oracle  = per-W-token window top-NHOT by the window's own counts (knows the window in advance; W default 2048)

  python hot_report.py PREFIX.r0.bin --nhot 70 [--window 2048]
"""
import argparse, json
import numpy as np

NL, NE = 63, 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("--nhot", type=int, required=True); ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--prior", default="/pool/jarrelscy/models/Ergo-NQ-serve/serving/prior_decode.json")
    ap.add_argument("--from_block", type=int, default=0); ap.add_argument("--to_block", type=int, default=-1)
    a = ap.parse_args()
    rec = NL * NE * 2 + NL * (NE // 8)
    raw = np.fromfile(a.log, np.uint8); nb = len(raw) // rec; raw = raw[:nb * rec].reshape(nb, rec)
    raw = raw[a.from_block:(a.to_block if a.to_block >= 0 else nb)]; nb = len(raw)
    cnt = raw[:, :NL * NE * 2].copy().view(np.float16).reshape(nb, NL, NE).astype(np.float64)
    res = np.unpackbits(raw[:, NL * NE * 2:].reshape(nb, NL, NE // 8), axis=2).astype(bool)
    pr = json.load(open(a.prior)); P = np.array([pr[str(L)] for L in range(1, 64)], np.float64)
    static = np.zeros((NL, NE), bool); static[np.arange(NL)[:, None], np.argsort(-P, 1)[:, :a.nhot]] = True
    bw = max(1, a.window // 16); orc = 0.0
    for b0 in range(0, nb, bw):
        c = cnt[b0:b0 + bw].sum(0); top = np.sort(c, 1)[:, -a.nhot:].sum(); orc += top
    tot = cnt.sum()
    out = dict(blocks=nb, tokens=nb * 16, nhot=a.nhot, live=float((cnt * res).sum() / tot),
               static=float((cnt * static).sum() / tot), oracle_window=float(orc / tot), window=a.window)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
