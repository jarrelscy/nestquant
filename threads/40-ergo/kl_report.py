"""T40 decode quality: KL(native || NQ) of the next-token distribution on model-decoded positions.

    python kl_report.py --tf /data/Jarrel/ergo-nq/decode/tf/nq_full --cap /pool/jarrelscy/ergo-nq-tfcap [--out kl.json]

NQ side: the decode's own sampling distributions (runs/*/seq/{qi}.npz top_idx/top_lp: top-64 log-probs, untempered).
Native side: cap_fwd.py --gen-top on the same tokens (final/r*.gen_top.*): native teacher-forced top-64 at the same
positions (the position before each decoded token). Same context tokens on both sides.
Per position, top-64 + tail-mass estimate (ink2 README style):
  KL ~ sum_{i in native top-64} p_i (log p_i - log q_i) + p_tail log(p_tail / q_tail)
  q_i = NQ log-prob if i is in the NQ top-64, else the NQ 64th log-prob (an upper bound on q_i, so the term is a lower
  bound); p_tail = 1 - sum p_i, q_tail = 1 - sum q_i (same token set). Also reported: miss = native top-64 mass on
  tokens outside the NQ top-64 (how much the bound matters), and the native NLL of the decoded token.
Means over decoded positions, overall and per split / category / source.
"""
import argparse, collections, glob, json, os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True)
    ap.add_argument("--cap", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    S = json.load(open(f"{a.tf}/summary.json"))["seq"]
    rows, idx, lps = [], [], []
    for f in sorted(glob.glob(f"{a.cap}/final/r*.gen_top.row.i64")):
        b = f[:-len(".row.i64")]
        r = np.fromfile(f, np.int64)
        rows.append(r); idx.append(np.fromfile(b + ".idx.i32", np.int32).reshape(len(r), 64))
        lps.append(np.fromfile(b + ".lp.f32", np.float32).reshape(len(r), 64))
    rows = np.concatenate(rows); idx = np.concatenate(idx); lps = np.concatenate(lps)
    pos = {int(x): i for i, x in enumerate(rows)}
    acc = collections.defaultdict(lambda: np.zeros(5))           # key -> [n, kl, miss, nll, n_nll]
    nmiss_rows = 0
    for line in open(f"{a.tf}/segs.jsonl"):
        s = json.loads(line)
        z = np.load(f"{s['run']}/seq/{s['qi']}.npz")
        if "top_idx" not in z:
            continue
        toks = z["tokens"]; n_gen = len(toks) - s["n_prompt"]
        base = s["window"] * S + s["offset"] + s["n_prompt"] - 1
        ii = [pos.get(base + j, -1) for j in range(n_gen)]
        ok = np.asarray(ii) >= 0
        nmiss_rows += int((~ok).sum())
        if not ok.any():
            continue
        sel = np.asarray(ii)[ok]
        ni, nl = idx[sel], lps[sel].astype(np.float64)                 # native [n, 64]
        qi, ql = z["top_idx"][ok], z["top_lp"][ok].astype(np.float64)    # NQ [n, 64]
        m = ni[:, :, None] == qi[:, None, :]                            # [n, 64, 64]
        found = m.any(-1)
        lq = np.where(found, (m * ql[:, None, :]).sum(-1), ql.min(-1, keepdims=True))
        p = np.exp(nl); q = np.exp(lq)
        pt = np.clip(1 - p.sum(-1), 1e-12, None); qt = np.clip(1 - q.sum(-1), 1e-12, None)
        kl = (p * (nl - lq)).sum(-1) + pt * np.log(pt / qt)
        miss = (p * ~found).sum(-1)
        tgt = toks[s["n_prompt"]:][ok]
        hit = ni == tgt[:, None]
        nll = np.where(hit.any(-1), -(nl * hit).sum(-1), np.nan)        # native NLL of the decoded token (if in top-64)
        for key in ("all", f"split/{s['split']}", f"cat/{s['category']}", f"src/{s['source']}"):
            acc[key] += [len(kl), kl.sum(), miss.sum(), np.nansum(nll), np.isfinite(nll).sum()]
    res = {k: dict(n=int(v[0]), kl=v[1] / v[0], miss_mass=v[2] / v[0], native_nll=v[3] / max(v[4], 1)) for k, v in sorted(acc.items())}
    res["_unmatched_positions"] = nmiss_rows
    for k, v in res.items():
        print(k, v if not isinstance(v, dict) else f"n {v['n']:>9}  KL {v['kl']:.5f}  miss {v['miss_mass']:.4f}  "
                                                    f"native NLL {v['native_nll']:.4f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
