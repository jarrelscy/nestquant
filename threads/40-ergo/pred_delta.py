"""T40 predictor delta table: per (layer, expert) static weight c_e = mean(gout_e^2) * delta_e, where
delta_e = sum_proj (proxy_rot[2] - proxy_rot[4]) = the encoder-metric relative squared error removed by going L2 -> L4
(from the finalized manifests' per_expert proj proxies; layers not finalized yet: delta_e = 1).
So per-route benefit = p^2 / rho^2 * c_e ~ layer-visible error energy removed by holding the expert at L4.
    python pred_delta.py [--out /data/Jarrel/ergo-nq/pred/delta.json]"""
import argparse, json, os
import torch
import ergo_src as S
from enc_layer import gout_of
ap = argparse.ArgumentParser()
ap.add_argument("--nq", default="/pool/jarrelscy/models/Ergo-NestQuant-1.5-4bit")
ap.add_argument("--out", default="/data/Jarrel/ergo-nq/pred/delta.json")
a = ap.parse_args()
src = S.Source()
tab, info = {}, {}
for L in range(1, 64):
    g2 = gout_of(src, L).square().mean(1)                     # [256]
    m = f"{a.nq}/layers/L{L}/manifest.json"
    if os.path.exists(m):
        pe = json.load(open(m))["per_expert"]
        d = torch.tensor([sum(pe[str(E)]["proj"][p]["proxy_rot"]["2"] - pe[str(E)]["proj"][p]["proxy_rot"]["4"]
                              for p in ("up", "down")) for E in range(256)])
        info[L] = dict(src="manifest", delta_med=float(d.median()), delta_max_over_med=float(d.max() / d.median()))
    else:
        d = torch.ones(256); info[L] = dict(src="none (delta = 1)")
    c = g2 * d
    tab[str(L)] = (c / c.mean()).tolist()
json.dump(tab, open(a.out, "w"))
json.dump(info, open(a.out.replace(".json", "_info.json"), "w"), indent=1)
print(sum(v["src"] == "manifest" for v in info.values()), "layers with encode deltas;",
      {L: v for L, v in info.items() if v["src"] == "manifest"})
