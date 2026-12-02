"""Smoke: encode one Ergo expert with H = I (no calibration), check decode + timing."""
import os, sys, time, torch
import nqe
NE, D = nqe.NE, nqe.D
import ergo_src as S
L, E, cfg = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "b15"
bk, rk = nqe.CONFIGS[cfg]; NE.BASE_K = bk
torch.backends.cuda.matmul.allow_tf32 = False
src = S.Source()
Ws = src.expert(L, E)
HG = {"H": [torch.eye(8192, device="cuda"), torch.eye(4096, device="cuda")], "G": [None, None]}
t = time.time()
art, dense = NE.encode_expert(Ws, HG, res_K=rk, lr=None)
dt = time.time() - t
dec = {lv: nqe.decode_expert(art, lv) for lv in (2, 4)}
for i, pn in enumerate(nqe.PROJ):
    W = Ws[i]
    for lv in (2, 4):
        Q = dec[lv][i]
        print(f"{pn} L{lv}: rel {float((Q-W).norm()/W.norm()):.4f} cos {float((Q*W).sum()/Q.norm()/W.norm()):.5f} "
              f"bits {art['meta']['info'][pn]['bits'][lv]:.4f} same_as_enc {torch.equal(Q.cpu(), dense[lv][i])} "
              f"nsh {art[pn]['meta']['nsh']} shards {len(art[pn]['base']['shards'])}")
print(f"encode {dt:.1f}s  rate {art['meta']['rate']:.4f}  peak GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
