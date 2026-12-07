"""predkl (2026-12-07): tf_engine.py (kliso) with per-(layer, sequence, 16-token block) L4 hot sets from the predictor plans
(build_plans.py). Each stream = one plan file (or "b" = every expert L4). Prompt rows (incl. the last prompt token, which
predicts decoded token 0) are all L4 = production LMPFW prefill; decode row of decoded index k in block k // 16 uses
L4 for the routed experts in that block's hot set, L2 for the rest: routed = E.forward(L4 tables, p * hot)
+ E.forward(L2 tables, p * cold) on the rows with any cold route (sum_k p_k y_k is linear in p; an all-hot row gets
exactly the single-pass B result). Realised coverage (NQ routing) per stream -> OUT_<stream>/session_*.json.
  python tf_pred.py --plans DIR --streams net_cnt_53,net_sal_53 --gen-cap 768 --out /data/Jarrel/ergo-nq/decode/predkl/P

Original tf_engine docstring: Decode KL isolation B / B2 (2026-12-06): teacher-force the SAME decoded traces through the offline decode engine's
per-layer code (ergo_decode.Home.attention with its KV cache / 512 ring + Plan, M.route, shared expert,
ergo_decode.Experts.forward -> ergo_nqdec mlp_fast NQ kernels, residual gates), layer-major: every layer is loaded once
(all 256 residuals resident, so 100% L4 is possible without the RAM tier), all sequences of the shard are run through
it with the run() schedule (prompt in 512-token chunks, 2048 prefill tokens/step, then one decode row per slot per
step), and its outputs feed the next layer. Rows of a layer depend only on that layer's inputs and KV, so this equals
the step-major engine up to batch composition (summation order).
Streams (same loaded layer, separate KV + hidden):  b = every expert at L4;  b2 = L4 only for the experts resident
(gpu or ram tier) in runs/nq_full/tier_plan.json (the decode's last session plan), L2 for the rest.
Output: OUT_<stream>/seq/{qi}.npz (tokens truncated to n_prompt + gen_cap, n_prompt, top_idx, top_lp) = kl_report format.
  python tf_engine.py --shard 0/4 --gen-cap 2048 --streams b,b2 --out /data/Jarrel/ergo-nq/decode/kliso/B
"""
import argparse, json, os, sys, time, threading
import numpy as np
import torch
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/threads/40-ergo")
import ergo_decode as D
import ergo_model as M
import ergo_src as S

bf16, f32, HID = torch.bfloat16, torch.float32, M.HID
RUN = os.environ.get("TFP_RUN", "/data/Jarrel/ergo-nq/decode/runs/nq_full"); TF = os.environ.get("TFP_TF", "/data/Jarrel/ergo-nq/decode/tf/nq_full")
ap = argparse.ArgumentParser()
ap.add_argument("--shard", default="0/1"); ap.add_argument("--gen-cap", type=int, default=2048)
ap.add_argument("--streams", default="b,b2"); ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="0-63"); ap.add_argument("--split", default="holdout")
ap.add_argument("--seq-load", action="store_true"); ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--experts", default="nq", choices=["nq", "native"]); ap.add_argument("--fp8lin", action="store_true")
ap.add_argument("--fp8kv", action="store_true"); ap.add_argument("--ue8m0", type=int, default=1)
ap.add_argument("--chunk", type=int, default=512); ap.add_argument("--budget", type=int, default=2048)
ap.add_argument("--plans", default="/data/Jarrel/ergo-nq/decode/predkl/plans"); ap.add_argument("--qis", default="")
ap.add_argument("--blk", type=int, default=16)
a = ap.parse_args()
si, sn = map(int, a.shard.split("/"))
streams = a.streams.split(",")
torch.backends.cuda.matmul.allow_tf32 = False
if a.threads:
    torch.set_num_threads(a.threads)
dev = torch.device("cuda:0")
layers = D.parse_layers(a.layers)
segs = [json.loads(l) for l in open(f"{TF}/segs.jsonl")]
segs = [s for s in segs if a.split == "all" or s["split"] == a.split]
if a.qis:
    segs = [s for s in segs if str(s["qi"]) in a.qis.split(",")]
segs = sorted(segs, key=lambda s: -(s["n_tok"]))[si::sn]                 # longest first, round-robin shards
seqs = []
for s in segs:
    z = np.load(f"{RUN}/seq/{s['qi']}.npz")
    npr = int(z["n_prompt"]); toks = [int(x) for x in z["tokens"]][:npr + a.gen_cap]
    seqs.append(dict(qi=s["qi"], npr=npr, toks=toks, feed=toks[:-1]))
B = len(seqs)
off = np.concatenate([[0], np.cumsum([len(q["feed"]) for q in seqs])])
NT = int(off[-1])
maxctx = max(len(q["feed"]) for q in seqs) + 1
D.log(f"shard {a.shard}: {B} seqs, {NT} fed tokens, {sum(len(q['toks']) - q['npr'] for q in seqs)} scored positions, maxctx {maxctx}")

# ---- the run() schedule, built once (identical for every layer and stream)
steps = []
cached = [0] * B
while True:
    dsl = [i for i in range(B) if seqs[i]["npr"] <= cached[i] < len(seqs[i]["feed"])]
    chunks, budget, row = [], a.budget, len(dsl)
    rows = [off[i] + cached[i] for i in dsl]
    for i in range(B):
        if cached[i] >= seqs[i]["npr"] or budget <= 0:
            continue
        c = min(a.chunk, budget, seqs[i]["npr"] - cached[i])
        chunks.append((i, row, c, cached[i])); rows += range(off[i] + cached[i], off[i] + cached[i] + c)
        row += c; budget -= c
    if not rows:
        break
    la = np.zeros(B, np.int64)
    for i in dsl:
        la[i] = cached[i] + 1
    steps.append((dsl, [cached[i] for i in dsl], chunks, la, np.asarray(rows, np.int64)))
    for i in dsl:
        cached[i] += 1
    for (i, r0, c, p0) in chunks:
        cached[i] += c
D.log(f"schedule: {len(steps)} steps per layer")

src = S.Source()
emb = src.mmap("tok_embeddings.weight")
allf = np.concatenate([q["feed"] for q in seqs]).astype(np.int64)
e = np.ascontiguousarray(emb[allf])
h0 = (torch.from_numpy(e.view(np.int16)).view(bf16) if e.dtype == np.uint16 else torch.from_numpy(e)).to(dev, f32)
Hs = {st: h0.clone() for st in streams}
del h0, e
HOT = {}                                                 # stream -> [64, B, nblk, 256] bool (None = all L4)
for st in streams:
    if st == "b":
        HOT[st] = None; continue
    z = np.load(f"{a.plans}/{st}.npz")
    qpos = {int(q): j for j, q in enumerate(z["qi"])}
    hb = np.unpackbits(z["hot"], axis=-1)[..., :256].astype(bool)
    HOT[st] = torch.from_numpy(np.ascontiguousarray(hb[:, [qpos[q["qi"]] for q in seqs]])).to(dev)
    assert int(z["nblk"]) * a.blk >= a.gen_cap, (st, int(z["nblk"]), a.gen_cap)
    D.log(f"plan {st}: mean hot/layer/block {hb[1:].sum(-1).mean():.2f}")
npr_t = torch.tensor([q["npr"] for q in seqs], device=dev)


E4 = torch.float8_e4m3fn


def _sc(amax):
    s = amax.clamp(min=1e-12) / 448.0
    return torch.exp2(torch.ceil(torch.log2(s))) if a.ue8m0 else s


def fq_w(w):
    """128x128 block FP8 e4m3 fake-quant (vLLM online fp8_per_block weights), any 2D layout (blocks are symmetric)."""
    o, i = w.shape
    wf = w.float().view(o // 128, 128, i // 128, 128)
    s = _sc(wf.abs().amax((1, 3), keepdim=True))
    return ((wf / s).to(E4).float() * s).view(o, i).to(bf16)


def fq_a(x):
    """dynamic per-token 1x128 group FP8 e4m3 fake-quant of a GEMM input."""
    sh = x.shape
    xf = x.float().view(*sh[:-1], sh[-1] // 128, 128)
    s = _sc(xf.abs().amax(-1, keepdim=True))
    return ((xf / s).to(E4).float() * s).view(sh).to(bf16)


class FQ:
    """weight wrapper: x @ FQ == fq_a(x) @ fq_w(W) (bf16 GEMM, fp32 accumulate)."""
    def __init__(self, w, done=False):
        self.w = w if done else fq_w(w)

    @property
    def T(self):
        return FQ(self.w.T, True)

    def __rmatmul__(self, x):
        return fq_a(x) @ self.w


if a.fp8kv:                                   # FP8 KV on global (full-attention) layers, scale 1.0 (sliding stay BF16)
    import inspect, textwrap
    src_ = textwrap.dedent(inspect.getsource(D.Home.attention))
    old = "k = M.rms_norm(k, lay.k_norm).to(bf16)"
    assert old in src_
    src_ = src_.replace(old, old + "\n    if self.glob:\n        k = k.float().clamp(-448, 448).to(E4).to(bf16); v = v.float().clamp(-448, 448).to(E4).to(bf16)")
    src_ = src_.replace("@torch.no_grad()\n", "")
    ns = dict(D.__dict__); ns["E4"] = E4
    exec(src_, ns)
    D.Home.attention = torch.no_grad()(ns["attention"])


class DenseNative:
    """native MXFP4 experts dequantised once per layer to bf16 (exact), then per-expert GEMMs (no per-step dequant)."""
    def __init__(self, nat):
        pk = nat.packed
        self.Wu = torch.stack([D.S.dequant_fast(pk["up_proj"][e], pk["up_proj_scale"][e]) for e in range(256)])
        self.Wd = torch.stack([D.S.dequant_fast(pk["down_proj"][e], pk["down_proj_scale"][e]) for e in range(256)])
        nat.packed = None
        self.resident, self.packed = True, None

    def mlp(self, group, xs, packed=None):
        return torch.stack([torch.relu(xs[j] @ self.Wu[e].T).square() @ self.Wd[e].T for j, e in enumerate(group)])


def fp8_layer(lay):
    for n in (("up", "down") if lay.dense else ("sh_up", "sh_down")) + ("wqkv", "wo"):
        setattr(lay, n, FQ(getattr(lay, n)))


def load(L):
    hm = D.Home(src, L, dev, B, maxctx)
    kv = {st: (torch.zeros_like(hm.K), torch.zeros_like(hm.V)) for st in streams}
    hm.K = hm.V = None
    if a.fp8lin:
        fp8_layer(hm.lay)
    E = None
    alt = {}
    if L:
        if a.experts == "native":
            E = D.Experts(src, [L], [dev], "native")
            E.prov[(L, 0)] = DenseNative(E.prov[(L, 0)])
            torch.cuda.empty_cache()
            return hm, kv, E, {}
        E = D.Experts(src, [L], [dev], "nq", plan=({L: np.zeros(256, np.int64)}, {L: {x: "gpu" for x in range(256)}}, [0]))
        nql = E.prov[(L, 0)].nql
        alt[4] = (nql.base_tbl.clone(), nql.tier4.copy(), nql.lv0.copy())
        bt, t4, lv0 = nql.base_tbl.clone(), nql.tier4.copy(), nql.lv0.copy()
        for x in range(256):
            bt[x] = nql.ex[x].entry(None); t4[x] = False; lv0[x] = 2
        alt[2] = (bt, t4, lv0)
    return hm, kv, E, alt


l4 = {st: np.zeros(2) for st in streams}                  # decode routes: (hot, all), all layers so far
l4L = {}                                                   # (stream, L) -> (hot, all)
nxt = {}
th = None


def bg(L):
    nxt[L] = load(L)


t_all = time.time()
for li, L in enumerate(layers):
    if th is not None:
        th.join()
    else:
        tl0 = time.time(); bg(L); D.log(f"L{L} loaded in {time.time() - tl0:.1f}s")
    hm, kv, E, alt = nxt.pop(L)
    if li + 1 < len(layers) and not a.seq_load:
        th = threading.Thread(target=bg, args=(layers[li + 1],)); th.start()
    t0 = time.time()
    lay = hm.lay
    for st in streams:
        hm.K, hm.V = kv[st]
        nql = E.prov[(L, 0)].nql if E is not None else None
        hotL = HOT[st][L] if (HOT[st] is not None and E is not None) else None
        acc = np.zeros(2)
        H = Hs[st]
        with torch.no_grad():
            for (dsl, dpos, chunks, la, rows) in steps:
                plan = D.Plan(dsl, dpos, chunks, la, B)
                ri = torch.from_numpy(rows).to(dev)
                h = hm.attention(H[ri], plan)
                x = M.rms_norm(h, lay.ffn_norm).to(bf16)
                if lay.dense:
                    z = M.dense_mlp(lay, x)
                else:
                    ids, p = M.route(lay, x)
                    sh = M.rms_norm(torch.relu(x @ lay.sh_up).square() @ lay.sh_down, lay.sh_norm).to(bf16)
                    nql.base_tbl, nql.tier4, nql.lv0 = alt[4]
                    if hotL is None:
                        routed = E.forward(L, x, ids, p, dev)
                    else:
                        nd = len(dsl)
                        m = torch.ones_like(p, dtype=torch.bool)
                        if nd:
                            si_ = torch.as_tensor(dsl, device=dev)
                            bi = (torch.as_tensor(dpos, device=dev) - npr_t[si_]) // a.blk
                            m[:nd] = hotL[si_, bi].gather(1, ids[:nd])
                            acc += (float(m[:nd].sum()), float(m[:nd].numel()))
                        routed = E.forward(L, x, ids, torch.where(m, p, torch.zeros_like(p)), dev)
                        cold = torch.nonzero(~m.all(1))[:, 0]
                        if len(cold):
                            nql.base_tbl, nql.tier4, nql.lv0 = alt[2]
                            r2 = E.forward(L, x[cold], ids[cold], torch.where(m[cold], torch.zeros_like(p[cold]), p[cold]), dev)
                            routed.index_add_(0, cold, r2)
                    z = routed.to(bf16) + sh
                H[ri] = M.residual_gate(M.rms_norm(z.float(), lay.post_ffn_norm), h, lay.ffn_gate)
        l4[st] += acc; l4L[(st, L)] = acc.tolist()
    torch.cuda.synchronize()
    del hm, kv, E, alt
    torch.cuda.empty_cache()
    D.log(f"L{L} done {time.time() - t0:.1f}s compute (total {time.time() - t_all:.0f}s); L4 share "
          + " ".join(f"{st} {l4[st][0] / max(l4[st][1], 1):.4f}" for st in streams)
          + f"; host avail {D.host_avail_gb():.0f} GB; GPU free {torch.cuda.mem_get_info(dev)[0] / 2**30:.1f} GiB")

norm = src.get("norm.weight").to(dev, f32); head = src.get("output.weight").to(dev)
for st in streams:
    od = f"{a.out}_{st}/seq"; os.makedirs(od, exist_ok=True)
    for i, q in enumerate(seqs):
        r0 = off[i] + q["npr"] - 1; r1 = off[i] + len(q["feed"])             # predictions of the scored tokens
        ti, tl = [], []
        with torch.no_grad():
            for c0 in range(r0, r1, 512):
                hl = Hs[st][c0:min(r1, c0 + 512)]
                lg = torch.mm(M.rms_norm(hl, norm).to(bf16), head.T, out_dtype=f32)
                v, ix = torch.log_softmax(lg, -1).topk(64, -1)
                ti.append(ix.int().cpu().numpy()); tl.append(v.cpu().numpy())
        np.savez(f"{od}/{q['qi']}.npz", tokens=np.asarray(q["toks"], np.int32), n_prompt=q["npr"],
                 top_idx=np.concatenate(ti), top_lp=np.concatenate(tl))
    json.dump(dict(l4_share_decode=float(l4[st][0] / max(l4[st][1], 1)), seqs=B, shard=a.shard, gen_cap=a.gen_cap,
                   per_layer={str(L): l4L.get((st, L)) for L in layers}),
              open(f"{a.out}_{st}/session_{si}.json", "w"))
D.log(f"finished in {time.time() - t_all:.0f}s")
