"""Check ergo_src.dequant_mxfp4 against range-fetched Amazon-FMR/Ergo-bf16 experts (L1 E0/E100)."""
import sys, torch, numpy as np
import ergo_src as S
src = S.Source()
R = "/data/Jarrel/ergo-nq/bf16ref"
for E in (0, 100):
    Wu, Wd = src.expert(1, E)
    for n, W, shp in (("up", Wu, (8192, 4096)), ("down", Wd, (4096, 8192))):
        ref = torch.from_numpy(np.fromfile(f"{R}/L1_E{E}_{n}.bf16", np.int16)).view(torch.bfloat16).view(*shp).float().T.cuda()
        rel = float((W - ref).norm() / ref.norm()); cos = float((W * ref).sum() / W.norm() / ref.norm())
        print(f"L1 E{E} {n}: shape {tuple(W.shape)} rel {rel:.4f} cos {cos:.5f} rms {float(W.square().mean().sqrt()):.4g} ref_rms {float(ref.square().mean().sqrt()):.4g}")
