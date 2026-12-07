"""Teacher-forced DECODE KLD capture for Ergo (port of GLM-5.3-Flash's nq_spark_kld.py force hook, HF
jarrelscy/GLM-5.3-Flash-NestQuant-1.5-4bit evaluations/spark-decode-sampled-ahead-20261013). Installed only with
ERGO_KLD_HOOK=1 (default off: nothing imported or patched).

While the file ERGO_KLD_FKNOB (default /ergobuild/kld_force) holds "<tag> <tokens.npy>", every TP rank overrides the
target logits in GPUModelRunner.sample so that argmax = teacher token[pos + 1] (logit set to 1e4, rows with pos + 1 < len).
Sampling and DSpark rejection then commit exactly the teacher text: a draft is accepted iff it equals the teacher token,
so verify shapes, acceptance, hot-set refreshes and swaps are those of real decode on that text. Before the override,
TP rank 0 copies the RAW fp32 log_softmax of every logits row (pinned ring) with its position and validity: a row is
valid iff every input of the step up to and including it equals the teacher token at its position (a committed
position, not a rejected draft tail). Exactly one request is allowed. Removing the knob (seen at the next sample call,
e.g. a 1-token follow-up request) writes ERGO_KLD_DIR/<tag>/decode.f32 [len - 1, V] fp32 (row p = prediction of token
p + 1) and decode.json (positions, missing, dup, first_mismatch, steps, rows)."""
import json, logging, os, time
import numpy as np
import torch

log = logging.getLogger("ergo.kld")
OUT = os.environ.get("ERGO_KLD_DIR", "/ergobuild/kld")
FKNOB = os.environ.get("ERGO_KLD_FKNOB", "/ergobuild/kld_force")
RING = int(os.environ.get("ERGO_KLD_RING", "64"))


def _rank():
    try:
        import torch.distributed as dist
        return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    except Exception:
        return 0


class _F:
    cur = None; T = None; c = 0; steps = 0; lp = pos = val = first = mt = None; V = None; file = None


def _fknob():
    try:
        p = open(FKNOB).read().split()
    except OSError:
        return None
    return (p[0], p[1]) if len(p) >= 2 else None


def _fstart(tag, path, dev, V):
    _F.cur = tag; _F.T = torch.from_numpy(np.load(path).astype(np.int64)).to(dev); _F.c = 0; _F.steps = 0
    _F.started = time.perf_counter(); _F.drain_seconds = 0.0; _F.total_rows = 0; _F.mismatch = 0; _F.V = V
    _F.counts = np.zeros(len(_F.T) - 1, dtype=np.int32); _F.lp = None
    if _rank() == 0:
        os.makedirs(f"{OUT}/{tag}", exist_ok=True)
        _F.file = open(f"{OUT}/{tag}/decode.f32", "wb"); _F.file.truncate((len(_F.T) - 1) * V * 4)
    log.info("ergo-kld: forced decode %s (%d teacher tokens, V %d) rank %d", tag, _F.T.shape[0], V, _rank())


def _compact():
    t = time.perf_counter(); torch.cuda.synchronize(); c = _F.c
    if c:
        pos = _F.pos[:c].numpy(); valid = _F.val[:c].numpy()
        _F.mismatch += int(((~_F.mt[:c]) & _F.first[:c] & (_F.pos[:c] < _F.T.shape[0] - 1)).sum())
        for j in np.flatnonzero(valid):
            p = int(pos[j]); _F.counts[p] += 1
            _F.file.seek(p * _F.V * 4); _F.file.write(_F.lp[j].numpy().tobytes())
        _F.total_rows += c
    _F.c = 0; _F.drain_seconds += time.perf_counter() - t


def _fflush():
    if _F.cur is None:
        return
    tag = _F.cur
    if _rank() == 0:
        if _F.lp is not None:
            _compact()
        _F.file.flush(); _F.file.close()
        counts = _F.counts
        rec = dict(tag=tag, positions=int((counts > 0).sum()), expected_positions=len(counts),
                   missing=np.flatnonzero(counts == 0).tolist()[:64], n_missing=int((counts == 0).sum()),
                   dup=int(np.maximum(counts - 1, 0).sum()), first_mismatch=_F.mismatch, steps=_F.steps,
                   rows=_F.total_rows, vocab=_F.V, drain_seconds=_F.drain_seconds,
                   elapsed_seconds=time.perf_counter() - _F.started,
                   format="float32_log_softmax_rows_by_prediction_position (row p predicts token p+1)")
        json.dump(rec, open(f"{OUT}/{tag}/decode.json", "w"), indent=2)
        log.info("ergo-kld: completed %s positions %d/%d dup %d mismatch %d steps %d", tag, rec["positions"],
                 rec["expected_positions"], rec["dup"], rec["first_mismatch"], rec["steps"])
    _F.cur = None


def _force(lg, ib):
    if ib.num_reqs != 1:
        raise RuntimeError("ergo-kld requires exactly one request")
    T = _F.T; Lt = T.shape[0]; li = ib.logits_indices; n = lg.shape[0]
    pos = ib.positions[li].long(); inp = ib.input_ids[li].long()
    inr = (pos + 1) < Lt; cur = T[pos.clamp(0, Lt - 1)]; tgt = T[(pos + 1).clamp(0, Lt - 1)]
    match = (inp == cur) & (pos < Lt); val = torch.cumprod(match.int(), 0).bool() & inr
    if _rank() == 0:
        if _F.lp is None:
            _F.lp = torch.empty(RING, _F.V, dtype=torch.float32, pin_memory=True)
            _F.pos = torch.empty(RING, dtype=torch.int64, pin_memory=True); _F.val = torch.empty(RING, dtype=torch.bool, pin_memory=True)
            _F.first = torch.zeros(RING, dtype=torch.bool, pin_memory=True); _F.mt = torch.empty(RING, dtype=torch.bool, pin_memory=True)
        if _F.c + n > RING:
            _compact()
        if _F.c + n > RING:
            raise RuntimeError("ergo-kld ring capacity exceeded")
        c = _F.c
        _F.lp[c:c + n].copy_(torch.log_softmax(lg.float(), -1), non_blocking=True)
        _F.pos[c:c + n].copy_(pos, non_blocking=True); _F.val[c:c + n].copy_(val, non_blocking=True)
        _F.mt[c:c + n].copy_(match, non_blocking=True)
        _F.first[c:c + n] = False; _F.first[c] = True; _F.c += n
    _F.steps += 1
    g = lg.gather(1, tgt[:, None]).squeeze(1)
    lg.scatter_(1, tgt[:, None], torch.where(inr, torch.full_like(g, 1e4), g)[:, None])


def install_force():
    import vllm.v1.worker.gpu.model_runner as MR
    R = MR.GPUModelRunner
    if getattr(R, "_ergo_kld_force", False):
        return
    orig = R.sample

    def sample(s, hidden_states, input_batch, grammar_output):
        kb = _fknob()
        if kb is None:
            if _F.cur is not None:
                _fflush()
            return orig(s, hidden_states, input_batch, grammar_output)
        m = s.model; had = "compute_logits" in m.__dict__; ocl = m.compute_logits

        def cl(h):
            lg = ocl(h)
            if lg is None:                          # TP ranks without gathered logits: nothing to force / capture
                return lg
            if _F.cur != kb[0]:
                if _F.cur is not None:
                    _fflush()
                _fstart(kb[0], kb[1], lg.device, lg.shape[1])
            _force(lg, input_batch)
            return lg
        m.compute_logits = cl
        try:
            return orig(s, hidden_states, input_batch, grammar_output)
        finally:
            if had:
                m.compute_logits = ocl
            else:
                del m.compute_logits
    R.sample = sample; R._ergo_kld_force = True
    log.info("ergo-kld: forced-decode hook installed (knob %s, out %s)", FKNOB, OUT)
