"""jt2: per-token routing of the CALIBRATION capture (ergo-nq-cap: native teacher-forced routing on corpus/, 2048-token windows)
in tokdata.py format + precomputed q (p^2 share over the 8, f16) and w (p^2/rho^2 * c_full, f16). gen = 0, k = -1, chain = -1.
split: 0 = corpus fit windows, 1 = corpus val windows, 3 = EXCLUDED (agent/swe-agent docs: a holdout dataset of the decode
traces, so never trained on).  seg = 1_000_000 + corpus doc piece id (attention / target boundary).
  python tokdata_cal.py --out /data/Jarrel/ergo-nq/pred/jt2/tokcal
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap"); ap.add_argument("--corpus", default="/data/Jarrel/ergo-nq/corpus")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
toks = np.load(f"{a.corpus}/tokens.npy", mmap_mode="r"); seg = np.load(f"{a.corpus}/seg.npy", mmap_mode="r")
wsplit = np.load(f"{a.corpus}/split.npy"); pdoc = np.load(f"{a.corpus}/piece_doc.npy")
docs = [json.loads(l) for l in open(f"{a.corpus}/docs.jsonl")]
excl = np.asarray([d["cat"] == "agent/swe-agent" for d in docs])
cf = json.load(open("/data/Jarrel/ergo-nq/pred/delta_full.json"))
ranks = []; r = 0
while os.path.exists(f"{a.cap}/rows.r{r}.json"):
    ranks.append(json.load(open(f"{a.cap}/rows.r{r}.json"))); r += 1
W = np.concatenate([np.asarray(rk["windows"]) for rk in ranks])
sg = np.asarray(seg[W]).reshape(-1); tk = np.asarray(toks[W]).reshape(-1)
sp = np.repeat(wsplit[W], toks.shape[1])
ok_seg = sg >= 0
doc = np.where(ok_seg, pdoc[np.maximum(sg, 0)], -1)
split = np.where(sp == 0, 0, 1).astype(np.uint8)
split[(doc >= 0) & excl[np.maximum(doc, 0)]] = 3
split[~ok_seg] = 3
N = len(sg)
np.savez(f"{a.out}/tok.npz", seg=(1000000 + np.where(ok_seg, sg, -999999)).astype(np.int32), k=np.full(N, -1, np.int32),
         gen=np.zeros(N, np.uint8), tok=tk.astype(np.int32), chain=np.full(N, -1, np.int32), split=split, pos=np.zeros(N, np.int32))
ids = np.lib.format.open_memmap(f"{a.out}/ids.npy", "w+", np.uint8, (N, 63, 8))
qq = np.lib.format.open_memmap(f"{a.out}/q.npy", "w+", np.float16, (N, 63, 8))
ww = np.lib.format.open_memmap(f"{a.out}/w.npy", "w+", np.float16, (N, 63, 8))
for li, L in enumerate(range(1, 64)):
    c = np.asarray(cf[str(L)], np.float32)
    o = 0
    for r, rk in enumerate(ranks):
        T = rk["T"]
        I = np.fromfile(f"{a.cap}/L{L}/r{r}.ids.u8", np.uint8).reshape(T, 8)
        p = np.fromfile(f"{a.cap}/L{L}/r{r}.p.f32", np.float32).reshape(T, 8)
        rho = np.fromfile(f"{a.cap}/L{L}/r{r}.rho.f32", np.float32)
        p2 = p * p
        ids[o:o + T, li] = I
        qq[o:o + T, li] = (p2 / np.maximum(p2.sum(1, keepdims=True), 1e-30)).astype(np.float16)
        ww[o:o + T, li] = (p2 / np.maximum(rho, 1e-12)[:, None] ** 2 * c[I.astype(np.int64)]).astype(np.float16)
        o += T
    print("L", L, flush=True)
ids.flush(); qq.flush(); ww.flush()
print("rows", N, "split counts", np.bincount(split, minlength=4).tolist())
