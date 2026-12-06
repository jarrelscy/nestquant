"""T40 hot-set policy report: pred_fixed.py (fixed pool arms) + pred_alloc.py (per-layer allocation arms) on one scale.
Pooled sal = sum_L hot benefit / sum_L all benefit (benefit = sp * c_abs, holdout split 2); for the fixed-pool arms it is
the per-layer sal share (c_e normalised per layer: share is scale-free inside a layer) weighted by the layer's holdout
benefit total. cnt = mean over layers of hot % of activated (= pooled: 8 routes per token in every layer).
KL estimate (an ESTIMATE, not a measurement): live-server points of 2026-12-06, same decoded tokens: 100% 4-bit -> 0.068,
original decode ~84% -> 0.110 => slope k = 0.042 / 16 = 0.002625 per point of share left at 1.5 bit.
  KL_cnt = 0.068 + k * (100 - cnt%);  KL_sal = 0.068 + k * (100 - pooled sal%)  (assumes sal ~ cnt at the 84% point)
    python pred_policy_report.py --ab AB.json --alloc ALLOC.json"""
import argparse, json
import numpy as np

K, KL4 = 0.042 / 16, 0.068


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ab", default="/data/Jarrel/ergo-nq/pred/fixedpool/ab_53_58.json")
    ap.add_argument("--alloc", default="/data/Jarrel/ergo-nq/pred/fixedpool/alloc_53_58.json")
    ap.add_argument("--json", default="/data/Jarrel/ergo-nq/pred/fixedpool/report.json")
    a = ap.parse_args()
    ab, al = json.load(open(a.ab)), json.load(open(a.alloc))
    cur = al["curves"]; Ls = sorted(cur, key=int)
    T = np.array([cur[L]["net_cnt/ho"]["tot_sal"] for L in Ls]); w = T / T.sum()
    rows = {}
    for ns, per in ab["per_layer"].items():
        for arm in per[Ls[0]]:
            if arm in ("static", "oracle_win") or arm.startswith("ema4_cnt"):
                continue
            sal = np.array([per[L][arm]["sal"] for L in Ls]); cnt = np.array([per[L][arm]["cnt"] for L in Ls])
            rows[(ns, "fixed:" + arm)] = dict(cnt=cnt.mean(), sal=float((sal * w).sum()), mean_layer_sal=sal.mean(),
                                              l18_cnt=cnt[:8].tolist(), l18_sal=sal[:8].tolist(),
                                              swaps=float(np.mean([per[L][arm]["swaps"] for L in Ls])))
    for ns, res in al["results"].items():
        for arm, r in res.items():
            rows[(ns, "alloc:" + arm)] = dict(cnt=r["pooled_cnt"], sal=r["pooled_sal"], mean_layer_sal=r["mean_layer_sal"],
                                              l18_cnt=[r["per_layer_cnt"][L] for L in Ls[:8]],
                                              l18_sal=[r["per_layer_sal"][L] for L in Ls[:8]], swaps=r["swaps"],
                                              H=[r["alloc"][L] for L in Ls])
    out = []
    for (ns, arm), r in sorted(rows.items()):
        r.update(kl_cnt=KL4 + K * 100 * (1 - r["cnt"]), kl_sal=KL4 + K * 100 * (1 - r["sal"]))
        out.append(dict(slots=int(ns), arm=arm, **r))
        print(f"{ns} {arm:34s} cnt {100 * r['cnt']:.2f}  pooled sal {100 * r['sal']:.2f}  layer-mean sal {100 * r['mean_layer_sal']:.2f}"
              f"  sw {r['swaps']:.2f}  KLest cnt {r['kl_cnt']:.4f} sal {r['kl_sal']:.4f}  L1-8 sal "
              + " ".join(f"{100 * x:.0f}" for x in r["l18_sal"]))
    print("layer benefit weight (holdout, % of pooled): " + " ".join(f"L{L} {100 * x:.1f}" for L, x in zip(Ls, w)))
    json.dump(dict(rows=out, layer_weight={L: float(x) for L, x in zip(Ls, w)}), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
