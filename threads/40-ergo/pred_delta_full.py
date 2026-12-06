"""T40 predictor delta table for all 63 encoded layers (pred_delta.py, which ran when 3 layers had manifests).
c_e = mean(gout_e^2) * delta_e, delta_e = sum_proj (proxy_rot[2] - proxy_rot[4]) from the final manifests.
Writes --out (per layer c / mean c, pred_delta.py format) and --abs (absolute c, for cross-layer pooled salience).
Reads only small tensors (expert_output_norm.scale, post_ffn_norm, post_ffn_residual.scale) + manifests.
    python pred_delta_full.py [--out pred/delta_full.json --abs pred/delta_abs.json]"""
import argparse, json
import torch
import ergo_src as S
from enc_layer import gout_of
ap = argparse.ArgumentParser()
ap.add_argument("--nq", default="/pool/jarrelscy/models/Ergo-NestQuant-1.5-4bit")
ap.add_argument("--out", default="/data/Jarrel/ergo-nq/pred/delta_full.json")
ap.add_argument("--abs", default="/data/Jarrel/ergo-nq/pred/delta_abs.json")
a = ap.parse_args()
src = S.Source()
tab, tabs = {}, {}
for L in range(1, 64):
    g2 = gout_of(src, L).double().square().mean(1)
    pe = json.load(open(f"{a.nq}/layers/L{L}/manifest.json"))["per_expert"]
    d = torch.tensor([sum(pe[str(E)]["proj"][p]["proxy_rot"]["2"] - pe[str(E)]["proj"][p]["proxy_rot"]["4"]
                          for p in ("up", "down")) for E in range(256)], dtype=torch.float64)
    c = g2 * d
    tab[str(L)] = (c / c.mean()).tolist(); tabs[str(L)] = c.tolist()
    print(f"L{L}: mean g2 {float(g2.mean()):.4g} mean delta {float(d.mean()):.4g} mean c {float(c.mean()):.4g}", flush=True)
json.dump(tab, open(a.out, "w")); json.dump(tabs, open(a.abs, "w"))
