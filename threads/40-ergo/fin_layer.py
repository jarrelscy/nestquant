"""T40 Ergo finalize one layer: WORK/L{L}/experts/E{0..255}.pt -> OUT/layers/L{L}/tp{0..3}.safetensors + manifest.json

    python fin_layer.py --layer L --work W --out /pool/jarrelscy/models/Ergo-NestQuant-1.5-4bit [--n-native 4]

Same container as GLM-5.3 / Inkling-2 (threads/25-campaign/nq25_st.py, format nestquant-v1-tp-safetensors): key
E{e}.{proj}.{plane}, dict skeleton in metadata "tree", planes as threads/12 nq_layer.split_expert with NSH = 4 and
proj in (up, down).  Checks (all must pass, else exit != 0 and nothing is moved into OUT):
  1. load_shard(tp s) == the split dicts (keys, order, dtype, shape, raw bytes)
  2. every expert: artifact reassembled from the 4 .safetensors == E{E}.pt (raw bytes; proj meta incl. nsh = 4;
     meta.lr = this expert's low-rank info (r, nnz) is per expert -> manifest per_expert[E].lr_meta, not compared)
  3. 8 seeded experts: decode L2 and L4 from the .safetensors == decode from E{E}.pt
  4. --n-native experts: decode from the .safetensors vs native MXFP4: plain weight cosine >= 0.95 at L4, >= 0.5 at L2
     (H-weighted fits push error into directions relu^2 inputs barely use, so down's plain cosine sits below 0.99)
     (ink2 lesson: unit order/shard geometry bugs decode as noise; this catches them on the shipped bytes).
"""
import argparse, hashlib, json, os, random, shutil, sys, time
import torch
import nqe
NE, D = nqe.NE, nqe.D
import nq_layer as NL
sys.path.insert(0, f"{nqe.REPO}/threads/25-campaign")
import nq25_st as ST25

NSH = nqe.NSH
NL.NSH = NSH
ST25.NSH = NSH
ST25.PROJ = nqe.PROJ
FORMAT = "nestquant-v1"


def split_expert(art):
    return NL.split_expert(art)


def assemble_from_parts(parts, art_meta_src):
    """parts = [ {proj: planes} ] per shard (one expert); proj meta from the artifact/manifest."""
    art = {}
    for pn in nqe.PROJ:
        meta = dict(art_meta_src[pn]["meta"]) if "meta" in art_meta_src.get(pn, {}) else dict(art_meta_src[pn])
        cat = lambda key: [p[pn][key] for p in parts]
        if pn == "down":
            suh2, svh2 = torch.cat(cat("suh2")), parts[0][pn]["svh2"]
            suh4, svh4 = torch.cat(cat("suh4")), parts[0][pn]["svh4"]
        else:
            suh2, svh2 = parts[0][pn]["suh2"], torch.cat(cat("svh2"))
            suh4, svh4 = parts[0][pn]["suh4"], torch.cat(cat("svh4"))
        base = dict(shards=cat("base"), suh=suh2, svh=svh2)
        if "var" in parts[0][pn]:
            base["var"] = cat("var")
        p4 = dict(shards=cat("p4"), word=cat("word"), suh=suh4, svh=svh4)
        if "lrU2" in parts[0][pn]:
            if pn == "down":
                V, U2, U4 = torch.cat(cat("lrV"), 1), parts[0][pn]["lrU2"], parts[0][pn]["lrU4"]
            else:
                V = parts[0][pn]["lrV"]
                U2, U4 = torch.cat(cat("lrU2"), 1), torch.cat(cat("lrU4"), 1)
            base["lr"] = dict(V=V, U2=U2); p4["lr"] = dict(U4=U4)
        art[pn] = dict(base=base, p4=p4, meta=meta)
    return art


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-decode", type=int, default=8)
    ap.add_argument("--n-native", type=int, default=4)
    ap.add_argument("--campaign", default=None, help="campaign.json to embed in the manifest")
    a = ap.parse_args()
    L = a.layer
    t0 = time.time()
    ed = f"{a.work}/L{L}/experts"
    have = sorted(int(f[1:-3]) for f in os.listdir(ed) if f.endswith(".pt") and f.startswith("E"))
    assert have == list(range(256)), f"L{L}: {len(have)} experts"
    stage = f"{a.work}/L{L}/final"
    os.makedirs(stage, exist_ok=True)
    shards = [dict() for _ in range(NSH)]
    per_exp, proj_meta, cfg = {}, None, None
    for E in have:
        art = torch.load(f"{ed}/E{E}.pt", weights_only=False, map_location="cpu")
        for pn in nqe.PROJ:
            assert art[pn]["meta"].get("nsh") == NSH, (E, pn, art[pn]["meta"].get("nsh"))
        for s, part in enumerate(split_expert(art)):
            shards[s][E] = part
        m = art["meta"]
        per_exp[E] = dict(rate=m["rate"], lr_rank=m.get("lr_rank"),
                          lr_meta={p: art[p]["meta"].get("lr") for p in nqe.PROJ}, n_routed=m["hg_meta"]["n_routed"],
                          ess=m["hg_meta"].get("ess"), nu_clipped=m["hg_meta"]["nu"].get("clipped"),
                          proj={p: {k: m["info"][p][k] for k in ("bits", "proxy_rot", "bitexact") if k in m["info"][p]}
                                for p in nqe.PROJ})
        if proj_meta is None:
            proj_meta = {p: dict(art[p]["meta"]) for p in nqe.PROJ}
            cfg = {k: m[k] for k in ("format", "base_var", "lam", "inner", "sigma", "canonical_base", "res_K", "lr") if k in m}
            cfg.update(base_K=m["base_K"], cfg=m["cfg"], recipe=m["recipe"], stats=m["stats"], source=m["source"])
        rates = [m["rate"]]
    files = {}
    bad = []
    exp_bytes = {}
    for pn in nqe.PROJ:
        pr = shards[0][have[0]][pn]
        exp_bytes[pn] = {k: int(v.numel() * v.element_size()) for k, v in pr.items() if torch.is_tensor(v)}
    for s in range(NSH):
        f = f"{stage}/tp{s}.safetensors"
        ST25.save_shard(shards[s], f, L, s)
        bad += [f"tp{s}{x}" for x in ST25.same_tree(shards[s], ST25.load_shard(f))]
        files[f"tp{s}.safetensors"] = dict(sha256=sha(f), bytes=os.path.getsize(f))
        shards[s] = None                                   # host RAM: keep one copy of the layer at a time
    assert not bad, f"L{L} safetensors round trip: {bad[:5]}"
    parts = [ST25.load_shard(f"{stage}/tp{s}.safetensors") for s in range(NSH)]
    bad_art, bad_dec = [], []
    dec = set(random.Random(L).sample(have, a.n_decode))
    for E in have:
        art = torch.load(f"{ed}/E{E}.pt", weights_only=False, map_location="cpu")
        re = assemble_from_parts([p[E] for p in parts], proj_meta)
        strip = lambda t: {pn: dict(t[pn], meta={k: v for k, v in t[pn]["meta"].items() if k != "lr"}) for pn in nqe.PROJ}
        if ST25.same_tree(strip(art), strip(re), ordered=False):      # meta.lr is per expert -> manifest per_expert
            bad_art.append(E)
        if E in dec:
            for lv in (2, 4):
                if not all(torch.equal(x, y) for x, y in zip(nqe.decode_expert(art, lv), nqe.decode_expert(re, lv))):
                    bad_dec.append((E, lv))
    assert not bad_art, f"L{L} artifact from safetensors != E.pt for {bad_art[:8]}"
    assert not bad_dec, f"L{L} decode mismatch {bad_dec}"
    import ergo_src as S
    src = S.Source()
    native = {}
    for E in random.Random(1000 + L).sample(have, a.n_native):
        re = assemble_from_parts([p[E] for p in parts], proj_meta)
        Wn = src.expert(L, E)
        for lv, thr in ((4, 0.95), (2, 0.5)):              # geometry check: a unit-order bug gives cos ~ 0
            for pn, q, w in zip(nqe.PROJ, nqe.decode_expert(re, lv), Wn):
                c = float((q * w).sum() / q.norm() / w.norm())
                native[f"E{E}.L{lv}.{pn}"] = round(c, 5)
                assert c >= thr, f"L{L} E{E} L{lv} {pn}: cosine vs native {c:.4f} < {thr} (shard geometry?)"
    camp = json.load(open(a.campaign)) if a.campaign else None
    man = dict(format=FORMAT, layer=L, n_experts=len(have), experts=have, config=cfg, tp=NSH,
               default_allocation=dict(n=0, level4_experts=None, rule="no fixed always-L4 set; every hot slot floating",
                                       status="pending (predictor not trained yet)"),
               proj_meta=proj_meta, files=files, packed_bytes_per_expert_per_shard_0=exp_bytes,
               container=dict(format=ST25.FORMAT, key="E{e}.{proj}.{plane}",
                              loader="threads/25-campaign/nq25_st.py load_shard; threads/40-ergo/fin_layer.assemble_from_parts"),
               checks=dict(roundtrip="ok", artifact_eq_all="ok", decode_eq=sorted(dec), native_cos=native),
               note=("Ergo routed experts are up-only: proj up [4096 out, 8192 in] sharded on out (shard_axis n), "
                     "down [8192 out, 4096 in] sharded on in (shard_axis k); expert(x) = down(relu(up x)^2), then the "
                     "per-expert RMSNorm (expert_output_norm.scale, NOT quantized, take it from the source repo). "
                     "TP4: up shard s = output channels [1024 s, 1024 s + 1024), down shard s = input channels "
                     "[1024 s, ...). Units (16 out x 128 in) in shard-major (strip, chunk) order with nsh = 4 (proj_meta.nsh). "
                     "TP2 = concatenation of shards (0,1),(2,3) for up; down needs a unit re-order (chunk-minor within "
                     "a strip). Planes and decode as GLM-5.3 nestquant-v1 (threads/12 nq_decode.py + threads/35 nq15 base "
                     "K = proj_meta.base_K)."),
               per_expert=per_exp, campaign=camp, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(man, open(f"{stage}/manifest.json", "w"), indent=1)
    dst = f"{a.out}/layers/L{L}"
    os.makedirs(f"{a.out}/layers", exist_ok=True)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(stage, dst)
    for f, v in files.items():
        assert os.path.getsize(f"{dst}/{f}") == v["bytes"]
    shutil.rmtree(stage)
    print(f"[L{L}] finalized {len(have)} experts -> {dst} ({sum(v['bytes'] for v in files.values()) / 2**30:.2f} GiB, "
          f"native cos {native}) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
