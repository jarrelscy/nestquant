"""T40 Ergo encode worker: experts [a, b) of layer L -> WORK/L{L}/experts/E{E}.pt (nq_encode artifact {up, down, meta}).

    python enc_layer.py --layer L --experts a:b --work W [--cfg b15] [--recipe full] [--cap /pool/jarrelscy/ergo-nq-cap]

Per expert: teacher = MXFP4-dequantised [out, in] fp32 (ergo_src), H/G = ergo_stats.ErgoStats.HG (recipe), encode =
nq_encode.encode_expert via nqe (pattern base cfg[0], residual cfg[1], low-rank plane PROD, sign variants, lam 0.3,
single joint pass, inner 0), round-trip decode check inside encode_expert (bit-exact assert).  Atomic save; existing
experts are skipped (resume)."""
import argparse, os, sys, time, json
import torch
import nqe
NE = nqe.NE
import ergo_src as S
import ergo_stats as ST


def gout_of(src, L):
    s = src.norm_scale(L)
    pf = src.get(f"layers.{L}.post_ffn_norm.weight").float()
    g = torch.sigmoid(src.get(f"layers.{L}.post_ffn_residual.scale").float())
    return (s * (pf * g)[None]).abs()                  # [256, 8192]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--experts", default="0:256")
    ap.add_argument("--expert-list", help="comma list instead of --experts a:b")
    ap.add_argument("--work", required=True)
    ap.add_argument("--cfg", default="b15", choices=list(nqe.CONFIGS))
    ap.add_argument("--recipe", default="full", choices=["full", "full1s", "glm"])
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--mem-frac", type=float, default=0.24)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.backends.cuda.matmul.allow_tf32 = False
    base_K, res_K = nqe.CONFIGS[a.cfg]
    NE.BASE_K = base_K
    L = a.layer
    src = S.Source()
    st = ST.ErgoStats(a.cap)
    G = gout_of(src, L)
    ed = f"{a.work}/L{L}/experts"; os.makedirs(ed, exist_ok=True)
    e0, e1 = map(int, a.experts.split(":"))
    for E in ([int(e) for e in a.expert_list.split(",")] if a.expert_list else range(e0, e1)):
        path = f"{ed}/E{E}.pt"
        if os.path.exists(path):
            continue
        t0 = time.time()
        Wu, Wd = src.expert(L, E)
        HG = st.HG(L, E, Wu, Wd, G[E], recipe=a.recipe)
        t1 = time.time()
        art, _ = NE.encode_expert([Wu, Wd], HG, res_K=res_K, lr=NE.PROD["lr"])
        t2 = time.time()
        art["meta"].update(layer=L, expert=E, cfg=a.cfg, base_K=base_K, recipe=a.recipe, nsh=nqe.NSH,
                           hg_meta=HG["meta"], t_stats=round(t1 - t0, 2), t_encode=round(t2 - t1, 2),
                           source="Amazon-FMR/Ergo MXFP4 (dequantised)", stats=a.cap)
        torch.save(art, path + ".tmp"); os.replace(path + ".tmp", path)
        print(f"[L{L} E{E}] stats {t1-t0:.1f}s enc {t2-t1:.1f}s n_routed {HG['meta']['n_routed']} "
              f"bits { {p: round(art['meta']['info'][p]['bits'][4], 4) for p in nqe.PROJ} } "
              f"lr {art['meta']['lr_rank']}", flush=True)
        del art, HG, Wu, Wd; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
