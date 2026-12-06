"""T40 Ergo calibration capture: native (MXFP4) forward, layer by layer, the hidden state of this rank's windows
kept on the GPU in fp32.  One process per GPU (data parallel over windows; rank r of R).

    python cap_fwd.py --rank 0 --nrank 2 [--corpus /data/Jarrel/ergo-nq/corpus] [--out /pool/jarrelscy/ergo-nq-cap]

Per MoE layer L, OUT/L{L}/ (rank r's rows, in rank row order = rank's fit windows then its val windows):
  r{r}.x.bf16   [Tr, 8192]  MoE input x = bf16(pre_feedforward_layernorm(h))       (the encoder's calibration rows)
  r{r}.ids.u8   [Tr, 8]     routed experts;  r{r}.p.f32 [Tr, 8]  router weights (bf16-rounded, x 2.828)
  r{r}.rho.f32  [Tr]        rms of the MLP output z = routed + shared (the post-ffn RMSNorm divides by it)
  r{r}.hval.bf16 [Tv, 8192] the MLP's residual input h for the val rows (layer-output error checks)
  r{r}.done.json            timing, expert load, means
OUT/rows.json: per rank the window ids, Tr, Tv.  OUT/ckpt/r{r}.{h,json}: hidden after layer L (every --ckpt-every).
OUT/final/r{r}.val_nll.f32 [Tv]: next-token NLL on the val rows (position t predicts t+1 within a segment, else NaN);
OUT/final/r{r}.val_top.{idx.i32,lp.f32} [Tv, 64]: top-64 log-probs of the native model (KLD reference).
Resume: restarts from the last checkpoint; layers after it are recomputed (files rewritten).
"""
import argparse, json, os, queue, threading, time

import numpy as np
import torch

import ergo_src as S
import ergo_model as M

SEQ = 2048


def log(msg, r):
    print(f"{time.strftime('%H:%M:%S')} [r{r}] {msg}", flush=True)


class Writer:
    """Background file writer (keeps the GPU loop from blocking on the disk)."""

    def __init__(self):
        self.q = queue.Queue(maxsize=3)
        self.err = None
        self.t = threading.Thread(target=self.run, daemon=True); self.t.start()

    def run(self):
        while True:
            it = self.q.get()
            if it is None:
                return
            f, arr = it
            try:
                f.write(memoryview(arr).cast("B"))
            except Exception as e:      # noqa
                self.err = e
            finally:
                self.q.task_done()

    def put(self, f, t):
        if self.err:
            raise self.err
        self.q.put((f, t.contiguous().cpu().numpy()))

    def flush(self):
        self.q.join()
        if self.err:
            raise self.err


def windows_of_rank(split, r, R):
    fit = np.nonzero(split == 0)[0]; val = np.nonzero(split == 1)[0]
    fr = np.array_split(fit, R)[r]; vr = np.array_split(val, R)[r]
    return np.concatenate([fr, vr]), len(fr), len(vr)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--nrank", type=int, default=2)
    ap.add_argument("--corpus", default="/data/Jarrel/ergo-nq/corpus")
    ap.add_argument("--out", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--chunk", type=int, default=16, help="windows per forward chunk")
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--last", type=int, default=63)
    ap.add_argument("--limit-windows", type=int, default=0, help="debug: only the first N windows of this rank")
    ap.add_argument("--seq", type=int, default=2048, help="window length of the corpus (decode traces: 8192)")
    ap.add_argument("--routing-only", action="store_true", help="write ids/p/rho only (no x / hval rows)")
    ap.add_argument("--gen-top", action="store_true", help="after L63: native top-64 log-probs at every position whose "
                    "next token is model-decoded (corpus gen.npy); final/r{r}.gen_top.{row.i64,idx.i32,lp.f32}")
    ap.add_argument("--wins-file", default="", help="json list of windows (split by rank; all treated as fit, no val final)")
    a = ap.parse_args()
    global SEQ
    SEQ = a.seq
    r = a.rank
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    src = S.Source()
    tokens = np.load(f"{a.corpus}/tokens.npy", mmap_mode="r"); seg = np.load(f"{a.corpus}/seg.npy", mmap_mode="r")
    pos = np.load(f"{a.corpus}/pos.npy", mmap_mode="r"); split = np.load(f"{a.corpus}/split.npy")
    wins, nfit, nval = windows_of_rank(split, r, a.nrank)
    if a.wins_file:
        wins = np.array_split(np.asarray(json.load(open(a.wins_file)), np.int64), a.nrank)[r]; nfit, nval = len(wins), 0
    if a.limit_windows:
        nv = min(nval, max(1, a.limit_windows // 8)); nf = a.limit_windows - nv
        wins = np.concatenate([wins[:nf], wins[nfit:nfit + nv]]); nfit, nval = nf, nv
    W = len(wins); T = W * SEQ; Tv = nval * SEQ
    os.makedirs(f"{a.out}/ckpt", exist_ok=True); os.makedirs(f"{a.out}/final", exist_ok=True)
    rows_p = f"{a.out}/rows.r{r}.json"
    json.dump(dict(rank=r, nrank=a.nrank, windows=wins.tolist(), n_fit_windows=int(nfit), n_val_windows=int(nval),
                   T=T, Tv=Tv, seq=SEQ, corpus=a.corpus), open(rows_p, "w"))
    tok_t = torch.from_numpy(np.ascontiguousarray(tokens[wins])).to(dev)          # [W, S]
    seg_t = torch.from_numpy(np.ascontiguousarray(seg[wins])).to(dev)
    pos_t = torch.from_numpy(np.ascontiguousarray(pos[wins])).to(dev)
    ck = f"{a.out}/ckpt/r{r}"
    H = torch.empty(W, SEQ, M.HID, dtype=torch.float32, device=dev)
    L0 = 0
    if os.path.exists(ck + ".json"):
        cj = json.load(open(ck + ".json"))
        assert cj["T"] == T, (cj, T)
        hm = np.memmap(ck + ".h", dtype=np.float32, mode="r", shape=(W, SEQ, M.HID))
        for i in range(0, W, 16):
            H[i:i + 16] = torch.from_numpy(np.ascontiguousarray(hm[i:i + 16])).to(dev)
        del hm
        L0 = cj["layer"] + 1
        log(f"resumed from checkpoint after layer {cj['layer']}", r)
    else:
        emb = src.mmap("tok_embeddings.weight")
        for i in range(0, W, 16):
            ids = tok_t[i:i + 16].flatten().cpu().numpy()
            H[i:i + 16] = torch.from_numpy(np.ascontiguousarray(emb[ids])).view(-1, SEQ, M.HID).to(dev)
        del emb
        log(f"embedded {W} windows ({T} tokens, {T * M.HID * 4 / 2**30:.1f} GiB hidden)", r)
    wr = Writer()
    for L in range(L0, a.last + 1):
        t0 = time.time()
        lay = M.Layer(src, L, dev)
        tl = time.time() - t0
        d = f"{a.out}/L{L}"; os.makedirs(d, exist_ok=True)
        moe = not lay.dense
        fs = {}
        if moe:
            fs = {k: open(f"{d}/r{r}.{k}", "wb") for k in (("ids.u8", "p.f32", "rho.f32") if a.routing_only else
                                                          ("x.bf16", "ids.u8", "p.f32", "rho.f32", "hval.bf16"))}
        load = torch.zeros(256, dtype=torch.long, device=dev)
        rho_sum = 0.0
        for i in range(0, W, a.chunk):
            j = min(W, i + a.chunk)
            h = M.attention_block(lay, H[i:j], pos_t[i:j], seg_t[i:j])
            hf = h.view(-1, M.HID)
            if moe and j > nfit and "hval.bf16" in fs:                                 # val rows: residual input of the MLP
                v0 = max(i, nfit)
                wr.put(fs["hval.bf16"], h[v0 - i:].reshape(-1, M.HID).to(torch.bfloat16).view(torch.int16))
            out, x, ids, p, rho = M.ffn_block(lay, hf)
            H[i:j] = out.view(j - i, SEQ, M.HID)
            if moe:
                if "x.bf16" in fs:
                    wr.put(fs["x.bf16"], x.view(torch.int16))
                wr.put(fs["ids.u8"], ids.to(torch.uint8))
                wr.put(fs["p.f32"], p); wr.put(fs["rho.f32"], rho)
                load += torch.bincount(ids.flatten(), minlength=256)
            rho_sum += float(rho.sum())
            del h, hf, out, x, ids, p, rho
        wr.flush()
        for f in fs.values():
            f.flush(); os.fsync(f.fileno())
            try:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
            f.close()
        torch.cuda.synchronize()
        lc = load.cpu().numpy()
        st = dict(layer=L, rank=r, T=T, Tv=Tv, s=round(time.time() - t0, 1), s_load=round(tl, 1),
                  rho_mean=rho_sum / T, hmean_abs=sum(float(H[i:i + 16].abs().sum()) for i in range(0, W, 16)) / H.numel()
                  if L % 8 == 7 else None,
                  load_min=int(lc.min()) if moe else None, load_max=int(lc.max()) if moe else None,
                  load=lc.tolist() if moe else None, peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
        json.dump(st, open(f"{d}/r{r}.done.json", "w"))
        log(f"L{L} {st['s']}s (load {tl:.1f}s) rho {st['rho_mean']:.4g} expert rows min/max {st['load_min']}/{st['load_max']} "
            f"peak {st['peak_gib']} GiB", r)
        del lay; torch.cuda.empty_cache()
        if (L + 1) % a.ckpt_every == 0 or L == a.last:
            with open(ck + ".h.tmp", "wb") as f:
                for i in range(0, W, 16):
                    f.write(memoryview(H[i:i + 16].cpu().numpy()).cast("B"))
                f.flush(); os.fsync(f.fileno())
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except Exception:
                    pass
            os.replace(ck + ".h.tmp", ck + ".h")
            json.dump(dict(layer=L, T=T), open(ck + ".json.tmp", "w")); os.replace(ck + ".json.tmp", ck + ".json")
            log(f"checkpoint after L{L}", r)
    if a.gen_top:                            # (smoke tests: truncated model, final norm + head after --last)
        gen_top(src, H, wins, seg_t, a.corpus, a.out, r)
    if a.last == 63 and nval:
        final(src, H, tok_t, seg_t, nfit, nval, a.out, r)


@torch.no_grad()
def gen_top(src, H, wins, seg_t, corpus, out, r, topk=64):
    """Native next-token top-64 log-probs at positions t (window-local) with gen[w, t+1] == 1 in the same segment."""
    gen = np.load(f"{corpus}/gen.npy", mmap_mode="r")
    norm = src.get("norm.weight").float().cuda()
    head = src.get("output.weight").cuda()
    rows, idx, lps = [], [], []
    for i, w in enumerate(wins):
        g = torch.from_numpy(np.ascontiguousarray(gen[w])).cuda().bool()
        t = torch.arange(SEQ - 1, device=g.device)
        ok = g[1:] & (seg_t[i, :-1] == seg_t[i, 1:]) & (seg_t[i, :-1] >= 0)
        tt = t[ok]
        for c in range(0, len(tt), 512):
            tc = tt[c:c + 512]
            if os.environ.get("ERGO_FP32_HEAD") == "1":            # opt-in: fp32 final norm output + fp32 head
                lp = torch.log_softmax(torch.mm(M.rms_norm(H[i, tc], norm), head.T.float()), -1)
            else:
                hn = M.rms_norm(H[i, tc], norm).to(torch.bfloat16)
                lp = torch.log_softmax(torch.mm(hn, head.T, out_dtype=torch.float32), -1)
            v, ix = lp.topk(topk, -1)
            rows.append((int(w) * SEQ + tc).cpu()); idx.append(ix.int().cpu()); lps.append(v.cpu())
    cat = lambda x, dt: (torch.cat(x).numpy() if x else np.zeros((0,) if dt == np.int64 else (0, topk), dt))
    cat(rows, np.int64).astype(np.int64).tofile(f"{out}/final/r{r}.gen_top.row.i64")
    cat(idx, np.int32).astype(np.int32).tofile(f"{out}/final/r{r}.gen_top.idx.i32")
    cat(lps, np.float32).astype(np.float32).tofile(f"{out}/final/r{r}.gen_top.lp.f32")
    log(f"gen_top: {sum(len(x) for x in rows)} decoded positions", r)


@torch.no_grad()
def final(src, H, tok_t, seg_t, nfit, nval, out, r, topk=64):
    """Final norm + lm_head on the val windows: NLL of the next token (same segment) + top-64 log-probs."""
    norm = src.get("norm.weight").float().cuda()
    head = src.get("output.weight").cuda()                       # [V, H] bf16
    nll, tidx, tlp = [], [], []
    for w in range(nfit, nfit + nval):
        hn = M.rms_norm(H[w], norm).to(torch.bfloat16)
        for c in range(0, SEQ, 512):
            lg = torch.mm(hn[c:c + 512], head.T, out_dtype=torch.float32)
            lp = torch.log_softmax(lg, -1)
            v, ix = lp.topk(topk, -1)
            tidx.append(ix.int().cpu()); tlp.append(v.cpu())
            t = torch.arange(c, min(c + 512, SEQ), device=lg.device)
            nxt = torch.clamp(t + 1, max=SEQ - 1)
            ok = (t + 1 < SEQ) & (seg_t[w, t] == seg_t[w, nxt]) & (seg_t[w, t] >= 0)
            v_n = -lp.gather(1, tok_t[w, nxt][:, None])[:, 0]
            nll.append(torch.where(ok, v_n, torch.full_like(v_n, float("nan"))).cpu())
    nll = torch.cat(nll).numpy(); nll.tofile(f"{out}/final/r{r}.val_nll.f32")
    torch.cat(tidx).numpy().tofile(f"{out}/final/r{r}.val_top.idx.i32")
    torch.cat(tlp).numpy().tofile(f"{out}/final/r{r}.val_top.lp.f32")
    m = np.nanmean(nll)
    json.dump(dict(val_nll_mean=float(m), ppl=float(np.exp(m)), n=int(np.isfinite(nll).sum())),
              open(f"{out}/final/r{r}.json", "w"))
    log(f"final: val NLL {m:.4f} ppl {np.exp(m):.3f} over {int(np.isfinite(nll).sum())} tokens", r)


if __name__ == "__main__":
    main()
