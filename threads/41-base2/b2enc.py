"""T41 base2 encode worker: one arm, experts of layer L -> WORK/<arm>/L{L}/experts/E{E}.pt (campaign artifact format,
so ftp_eval.py / pilot_eval.py / fin_layer.py read an arm dir exactly like the campaign's WORK).

    python b2enc.py --arm P --layer 33 --experts 0:256 --work /pool/jarrelscy/ergo-nq-base2 [--fisher ROOT]
    python b2enc.py --arm P --layer 33 --experts 0:4 --work /tmp/x --dry-run        # CPU: resolve + print, no GPU

Per expert = enc_layer.py's loop with the arm's knobs (b2lib): stats (campaign ErgoStats or FisherStats), plane hook
(low-rank / ocol-as-one-hot plane, r <= 4), lam, base_var, inner; same seed, same cfg b15 residual, same bit-exact
decode assert inside nq_encode.encode_expert.  Atomic save; existing experts are skipped (resume).
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b2lib as B


def parse_experts(a):
    if a.expert_list:
        return [int(e) for e in a.expert_list.split(",")]
    e0, e1 = map(int, a.experts.split(":"))
    return list(range(e0, e1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--experts", default="0:256")
    ap.add_argument("--expert-list")
    ap.add_argument("--work", required=True, help="arm root; experts go to WORK/<arm>/L{L}/experts")
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--fisher", default="/pool/jarrelscy/ergo-nq-base2/fisher", help="fisher_cap.py output (stats=fisher arms)")
    ap.add_argument("--mem-frac", type=float, default=0.24)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    L = a.layer
    cfg = B.layer_cfg(B.arm_cfg(a.arm), L)
    Es = parse_experts(a)
    ed = f"{a.work}/{a.arm}/L{L}/experts"
    todo = [E for E in Es if not os.path.exists(f"{ed}/E{E}.pt")]
    if a.dry_run:
        need = [f"{a.cap}/rows.r0.json", f"{a.cap}/L{L}/r0.x.bf16"]
        if cfg["stats"] == "fisher":
            need += [f"{a.fisher}/meta.json", f"{a.fisher}/L{L}/gdiag.f64", f"{a.fisher}/L{L}/r0.fw.f32"]
        print(json.dumps(dict(arm=cfg, layer=L, out=ed, n_experts=len(Es), todo=len(todo),
                              inputs={p: os.path.exists(p) for p in need},
                              est_gpu_h=round(len(todo) * 38.7 / 3600, 2)), indent=1))
        return
    if cfg["name"] == "base":
        sys.exit("arm 'base' is the campaign itself (WORK=/pool/jarrelscy/ergo-nq-work); nothing to encode")
    import torch
    import nqe                                       # sets the SM120 build env + installs the nq15 pattern base
    NE = nqe.NE
    B.install_patterns(nqe.D)
    import ergo_src as S
    import ergo_stats as ST
    from enc_layer import gout_of
    torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.backends.cuda.matmul.allow_tf32 = False
    base_K, res_K = nqe.CONFIGS[cfg["cfg"]]
    NE.BASE_K = cfg["base_K"] if cfg["base_K"] else base_K
    src = S.Source()
    if cfg["stats"] == "fisher":
        st = B.make_fisher_stats(ST, a.fisher)(a.cap)
    else:
        st = ST.ErgoStats(a.cap)
    G = gout_of(src, L)
    os.makedirs(ed, exist_ok=True)
    lr = dict(NE.LR, tau=cfg["lr_tau"], rmax=cfg["rmax"])
    for E in todo:
        path = f"{ed}/E{E}.pt"
        if os.path.exists(path):
            continue
        t0 = time.time()
        Wu, Wd = src.expert(L, E)
        HG = st.HG(L, E, Wu, Wd, G[E], recipe=cfg["recipe"])
        t1 = time.time()
        rk = dict(res_K, **({"up": cfg["res_up"]} if cfg["res_up"] else {}), **({"down": cfg["res_dn"]} if cfg["res_dn"] else {}))
        with B.PlaneHook(NE, cfg) as ph, B.ProjBaseHook(NE, cfg):
            art, _ = NE.encode_expert([Wu, Wd], HG, res_K=rk, lr=lr, lam=cfg["lam"], base_var=cfg["base_var"],
                                      inner=cfg["inner"])
        t2 = time.time()
        art["meta"].update(layer=L, expert=E, cfg=cfg["cfg"], base_K={p: art[p]["meta"]["base_K"] for p in nqe.PROJ}, recipe=cfg["recipe"], nsh=nqe.NSH,
                           hg_meta=HG["meta"], t_stats=round(t1 - t0, 2), t_encode=round(t2 - t1, 2),
                           source="Amazon-FMR/Ergo MXFP4 (dequantised)", stats=a.cap,
                           base2=dict(arm=cfg, plane=ph.log, fisher=a.fisher if cfg["stats"] == "fisher" else None))
        torch.save(art, path + ".tmp"); os.replace(path + ".tmp", path)
        print(f"[{a.arm} L{L} E{E}] stats {t1-t0:.1f}s enc {t2-t1:.1f}s n_routed {HG['meta']['n_routed']} "
              f"bits { {p: round(art['meta']['info'][p]['bits'][2], 4) for p in nqe.PROJ} }/"
              f"{ {p: round(art['meta']['info'][p]['bits'][4], 4) for p in nqe.PROJ} } "
              f"proxy2 { {p: round(art['meta']['info'][p]['proxy_rot'][2], 5) for p in nqe.PROJ} } "
              f"plane {[(d.get('channels'), d.get('shares') or d.get('eig')) for d in ph.log]}", flush=True)
        del art, HG, Wu, Wd; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
