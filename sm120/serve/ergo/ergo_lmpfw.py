"""ERGO_LMPFW (windowed layer-major prefill, "full" mode: every routed expert of the current layer at level 4), worker
side, every TP rank. Port of nestquant sm120/serve/nq_lmpf.py (worker) + nq_slotborrow.py (origin/main) to the Ergo
runtime (ergo_nq.RT: SlotPool / Streamer / Mailbox / hot-set predictor) and the image's V2 GPUModelRunner (vLLM 7fd7b0f).
The engine side (ergo_lmpf_engine.py) grants windows of w > mnbt tokens and annotates so.ergo_lmpfw =
dict(m, rid, start, n, last, new, end, budget_s, mnbt); every rank sees the same annotation.

Setup (after Worker.compile_or_warm_up_model): checks (V2 runner, no PP / LoRA / DCP / KV connector / sequence parallel /
mm inputs), window size W from the slot-borrow budget (ERGO_LMPFW_BORROW_MAX of the slot pool's first chunk, minus the 2 x
ERGO_LMPFW_RING ring slots, / PER_TOK bytes per token, rounded down to mnbt), patches this rank's runner execute_model and
sample_tokens (instance attributes), writes /dev/shm/ergo_lmpfw_ready_<key>_r<rank>.json (W, C).

Per step (runner.execute_model):
  so.ergo_lmpfw None         prod path; a held borrow of another request is returned first
  K = ceil(n / mnbt) == 1    'op' (m full): borrow the ring (2 x C slots), orig forward with the MoE visit hook on
  K > 1, m full              'exec': prefix (request-state updates), TP vote (any rank's setup failure -> every rank runs
                             plain), slot borrow (collective), embeddings of the K sub-chunks into rbuf (fp32 residual) /
                             hbuf (bf16 normed attention input), then the 64 Ergo blocks eagerly, layer-outer /
                             sub-chunk-inner, block(positions, residual, hidden, next_norm); attention metadata rebuilt
                             before every (layer, sub-chunk) call (META=rebuild: the runner's persistent input buffers are
                             shared). DSpark aux states (inner.aux_hidden_state_layers: input residual of layers
                             1/16/31/46/61, bf16) stashed per sub-chunk. Sub-chunks 0..K-2 sampled inline (prompt logprobs
                             accumulate, DSpark propose writes the draft KV), the last one becomes execute_model_state.
  m plain (K > 1)            sub-chunks in order through the normal model forward (per-chunk LMPF ring path)
MoE visit hook (ergo_nq.moe -> table()): the first call of layer L in a step records the release event of the previous
layer's ring half, waits for L's reads (half L % 2, issued while L-1 ran), builds L's table = live table + level-4 rows of
every non-resident expert in the ring, and issues the reads of L+1 into the other half (after its release event).
Ring loads = ergo_nq.RT.lmpf (lmpf_fast: O_DIRECT native reads + RAM tier + batched H2D/repack) with its buffer swapped
for the borrowed span and its pick replaced by "every non-resident expert".

Slot borrow (collective, every rank in the same step): streamer drained (idle, mailboxes applied, demoted slots
reaped), predictor submissions held (RT.held), leader (rank 0) picks the lowest-score resident experts as victims
(as many as the pool is short of n free slots + ERGO_LMPFW_MARGIN), all-reduce MAX of the mask; victims' rows -> level 2
(direct table writes; the mailbox is idle), slots freed; the n-slot span of chunk 0 with the fewest occupants is cleared
by relocating its occupants (D2D + level-4 row switch) to free slots outside it, then lent (removed from the free list).
Return (after the final window's sample_tokens, or at the next non-LMPF step): loader futures drained + device sync
("ring off closes reads before slots are freed"), span back on the free list, held off, and the hot set refilled layer
by layer through the streamer (ups = predicted hot but not resident; downs = resident but not predicted).

Stats: /dev/shm/ergo_lmpfw_stats_<key>_r<rank>.json after every LMPF step; log line at every request's last step."""
import os, sys, time, json, types, logging, threading, atexit, importlib
import numpy as np
import torch

log = logging.getLogger("vllm.ergonq.lmpfw")
RING = int(os.environ.get("ERGO_LMPFW_RING", "256"))              # ring records per half (256 = any layer fits)
BORROW_MAX = float(os.environ.get("ERGO_LMPFW_BORROW_MAX", "0.5"))  # most of slot-pool chunk 0 one borrow may take
MARGIN = int(os.environ.get("ERGO_LMPFW_MARGIN", "8"))
PAUSE_S = float(os.environ.get("ERGO_LMPFW_PAUSE_S", "30"))
# Bounded borrow drain (2026-12-08 04:18Z incident): if the decode streamer is not idle after ERGO_LMPFW_DRAIN_MAX_S (default 20,
# 0 = unbounded = old behaviour), the borrow fails on every rank (collective vote) and the chunk runs the plain prefill path,
# instead of rank 0 waiting forever while the other ranks block in the borrow all-reduce until the engine times out.
DRAIN_MAX_S = float(os.environ.get("ERGO_LMPFW_DRAIN_MAX_S", "20"))
WIN_MAX = int(os.environ.get("ERGO_LMPFW_WINDOW", "65536"))
OFF = "/dev/shm/ergo_lmpfw_off"
PROF = "/dev/shm/ergo_lmpfw_prof"
PIPE = "/dev/shm/ergo_lmpfw_pipe"           # exists: pipelined exec (sub-chunk i's MoE finalize behind i+1's compute);
                                            # toggle only while idle (changes the collective order)
PIPE_RES = os.environ.get("ERGO_LMPFW_PIPE_RES", "0") == "1"   # boot: reserve the 2 carve sets in window borrows
WMOE = "/dev/shm/ergo_lmpfw_wmoe"           # exists: window-level MoE (decode each expert group once per window per
                                            # layer, all window tokens through it); toggle only while idle
WMOE_ON = os.environ.get("ERGO_LMPFW_WMOE", "0") == "1"        # window MoE on by default (needs WMOE_RES; /dev/shm flag + "_off" overrides)
WMOE_RES = os.environ.get("ERGO_LMPFW_WMOE_RES", "1" if WMOE_ON else "0") == "1"   # boot: reserve its per-token + fixed buffers in borrows
WMOE_RMAX = int(os.environ.get("ERGO_LMPFW_WMOE_RMAX", "16384"))   # route rows per expert group (scratch bound)
CARVE_NBUF = int(os.environ.get("ERGO_LMPFW_CARVE_NBUF", "3"))  # pf_nbuf the carve is sized for (more -> allocator)                                 # exists: per-block CUDA-event timing of exec windows
GROUP_FILTER = os.environ.get("ERGO_LMPFW_GROUPS", "1") == "1"   # per-layer attention metadata only (0 = all groups)
_MIN_TOK0 = int(os.environ.get("ERGO_LMPFW_MIN_TOK", os.environ.get("ERGO_LMPFW_MIN_NEW", os.environ.get("ERGO_LMPF_MIN", "2048"))))
_MT = [None, _MIN_TOK0]


def min_tok():
    """prefill chunks of >= this many new tokens run full 4-bit LMPFW; runtime knob shared with the engine side
    (/dev/shm/ergo_lmpfw_min_new, change only while idle)"""
    try:
        m = os.stat("/dev/shm/ergo_lmpfw_min_new").st_mtime_ns
    except OSError:
        return _MIN_TOK0
    if m != _MT[0]:
        try:
            _MT[1] = int(open("/dev/shm/ergo_lmpfw_min_new").read().split()[0]); _MT[0] = m
        except Exception:
            return _MIN_TOK0
    return _MT[1]


MIN_TOK = _MIN_TOK0                                    # (boot value; use min_tok() at run time)   # prefill chunks hooked


# ---------------- pure helpers (CPU-tested: test_lmpfw_cpu.py) ----------------
def split(n, mnbt):
    """[(offset, tokens)]: full mnbt sub-chunks then the remainder (= prod chunked-prefill boundaries)"""
    out, o = [], 0
    while o < n:
        m = min(mnbt, n - o); out.append((o, m)); o += m
    return out


def per_tok(H, naux, esz=2):
    """window state bytes per token: hbuf (bf16) + rbuf (fp32 residual) + aux stash (bf16)"""
    return H * esz + H * 4 + naux * H * esz


def carve_bytes(mnbt, H, tp=4, nbuf=4, rc=8192, al=256):
    """one pipelined sub-chunk's prefill-branch buffers held from its MoE launch until its deferred finalize: nr
    [mnbt*8, H/tp] bf16, nbuf x (route-row bf16 [rc, H] + RS out [rc, H/tp] + row ids [rc] i64), shared cols [mnbt, H/tp]"""
    Hc = H // tp
    parts = [mnbt * 8 * Hc * 2] + [rc * H * 2, rc * Hc * 2, rc * 8] * nbuf + [mnbt * Hc * 2]
    return sum(-(-b // al) * al for b in parts)


def wmoe_bytes(H, tp=4, nbuf=3, rc=8192, rmax=WMOE_RMAX, ne=256):
    """(per-token, fixed) bytes of a window-level MoE call kept in the borrowed span: per token nr [8, H/tp] bf16 + z
    [NE*4] fp32 + shared cols [H/tp] bf16; fixed: nbuf RS buffer sets + the rmax-row group scratch (+ ybuf)"""
    Hc, I = H // tp, 4096 // tp
    ws_row = H * 2 + 4 + I * 4 + I // 128 * 4 + I // 128 * 16 + I * 2 + 4 + 16 + H * 2
    return 8 * Hc * 2 + ne * 4 * 4 + Hc * 2, nbuf * (rc * H * 2 + rc * Hc * 2 + rc * 8) + rmax * ws_row + 64 * 2**20


def size_window(B, ring, slot_b, ptok, mnbt, wmax=WIN_MAX, extra=0):
    """(W, slots) of the largest window (multiple of mnbt, <= wmax) whose state fits in B - 2 ring slots; W = 0 when not
    even 2 sub-chunks fit (then only single-chunk 'op' steps, ring only)"""
    room = (B - 2 * ring) * slot_b - 4 * 256 * (3 + 8) - extra  # alignment slack of the views, pipeline carve
    W = 0 if room <= 0 else min(wmax, room // ptok // mnbt * mnbt)
    if W < 2 * mnbt:
        W = 0
    return W, need_slots(ring, W, ptok, slot_b, extra)


def need_slots(ring, ntok, ptok, slot_b, extra=0):
    n = 2 * ring
    if ntok:
        n += -(-(ntok * ptok + 4 * 256 * (3 + 8) + extra) // slot_b)
    return n


def leader_victims(res, score, need):
    """[NL, NE] bool: the `need` lowest-score residents (res = resident mask); ties by (layer, expert)"""
    m = np.zeros(res.shape, bool)
    if need <= 0:
        return m
    i, e = np.nonzero(res)
    o = np.lexsort((e, i, score[i, e]))[:need]
    m[i[o], e[o]] = True
    return m


def pick_span(occ, n):
    """start of the n-slot window of occ (1 = occupied) with the fewest occupants"""
    c = np.concatenate([[0], np.cumsum(np.asarray(occ, np.int64))])
    w = c[n:] - c[:len(occ) - n + 1]
    return int(np.argmin(w))


def relocation(occupied, free, a, n):
    """occupied {slot: key} -> [(key, src, dst)] moving every occupant of [a, a+n) to a free slot outside it, or None"""
    mv = sorted((sl, k) for sl, k in occupied.items() if a <= sl < a + n)
    dst = [f for f in sorted(free, reverse=True) if not a <= f < a + n][:len(mv)]
    if len(dst) < len(mv):
        return None
    return [(k, sl, d) for (sl, k), d in zip(mv, dst)]


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize(dev)


def write_json(path, d):
    tmp = f"{path}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as f:
        json.dump(d, f)
    os.replace(tmp, path)


class Prep:
    __slots__ = ("ib", "meta", "slots", "extra")

    def __init__(s, ib, meta, slots, extra):
        s.ib, s.meta, s.slots, s.extra = ib, meta, slots, extra

    @property
    def pos(s):
        return s.extra.get("positions", s.ib.positions)


def _inner(m, depth=0):
    if all(hasattr(m, a) for a in ("layers", "norm", "embed_input_ids")) and hasattr(m, "aux_hidden_state_layers"):
        return m
    if depth > 4:
        return None
    for a in ("model", "language_model", "module", "runnable", "_model"):
        c = getattr(m, a, None)
        if c is not None and c is not m:
            r = _inner(c, depth + 1)
            if r is not None:
                return r
    return None


class LMW:
    def __init__(s, rt, EN):
        s.rt, s.EN = rt, EN
        s.dead = False; s.W = 0; s.C = RING; s.R = None; s.key = None; s.sp = None
        s.active = False; s.curL = None; s.cur = None; s.wrap = False
        s.bwi = None; s.bwrid = None; s.ret_pending = False; s.saved = None; s.carve = None; s.carve_b = 0
        s.wm_tok = s.wm_fix = 0; s.shc = s.wcarve = None
        s.hb = s.rb = None; s.aux = []
        s.n = dict(op=0, exec=0, plain=0, fallback=0, visits=0, hook_err=0, borrows=0, returns=0, cant=0, below=0,
                   unhooked=0)
        s.st = dict(wait=0.0, sync=0, prep_s=0.0)
        s.last = {}; s.refill = {}; s.fail_logged = 0; s._grp = {}
        s.acc = None; s.tot = 0
        s.kvc = None                                    # the runner's ActiveKVConnector when KV_SSD is on (else None)

    # ---------- setup ----------
    def _off(s, why):
        log.warning("Ergo LMPFW rank %d: off (%s)", s.rt.rank, why); s.dead = True

    def setup(s, R):
        rt, EN = s.rt, s.EN
        s.R = R
        if type(R).__module__ != "vllm.v1.worker.gpu.model_runner":
            return s._off(f"runner {type(R).__module__} is not the V2 GPU runner")
        if getattr(R, "use_pp", False) or getattr(R, "pp_handler", None) is not None:
            return s._off("pipeline parallel")
        if getattr(R, "lora_config", None):
            return s._off("LoRA")
        if getattr(R, "dcp_size", 1) > 1 or getattr(R, "pcp_manager", None) is not None:
            return s._off("context parallel")
        if getattr(R, "supports_mm_inputs", False) or getattr(R, "uses_inputs_embeds", False):
            return s._off("multimodal / inputs_embeds")
        if type(R.kv_connector).__name__ != "KVConnector":
            # KV_SSD (ergo_kvssd.ErgoSSDConnector): the windowed steps bind its step metadata (kv_pre) and keep it off
            # during the inline sub-chunk samples (sample_sub); any other connector: no LMPFW
            if not getattr(type(getattr(R.kv_connector, "kv_connector", None)), "ERGO_LMPFW_OK", False):
                return s._off(f"KV connector {type(R.kv_connector).__name__}")
            s.kvc = R.kv_connector
        if getattr(R, "aux_output_connector", None) is not None:
            return s._off("aux output connector")
        if getattr(R, "ubatch_runner", None) is not None:
            return s._off("ubatching")
        inner = _inner(R.model)
        if inner is None:
            return s._off("no Ergo decoder stack")
        if getattr(inner, "sequence_parallel", False):
            return s._off("sequence-parallel residual")
        if getattr(inner, "moe_padding_shard", None) is not None:
            return s._off("MegaMoE padding shard")
        if rt.lmpf is None or rt.pool is None:
            return s._off("no LMPF loader (ERGO_LMPF=0) or slot pool")
        s.inner = inner; s.layers = list(inner.layers); s.nl = len(s.layers)
        s.dtype = getattr(inner, "dtype", torch.bfloat16)
        s.auxL = tuple(getattr(inner, "aux_hidden_state_layers", ()) or ())
        s.use_aux = bool(getattr(R, "use_aux_hidden_state_outputs", False)) and bool(s.auxL)
        s.auxi = {L: i for i, L in enumerate(s.auxL)} if s.use_aux else {}
        s.mnbt = int(R.vllm_config.scheduler_config.max_num_batched_tokens)
        s.H = int(inner.config.hidden_size)
        s.ptok = per_tok(s.H, len(s.auxi))
        n0 = int(rt.pool.chunks[0].shape[0])
        s.B = int(BORROW_MAX * n0)
        if 2 * RING > s.B:
            return s._off(f"slot pool chunk 0 ({n0}) too small for a 2 x {RING} ring")
        s.carve_b = carve_bytes(s.mnbt, s.H, nbuf=CARVE_NBUF) if PIPE_RES else 0   # 2 sets (sub-chunks k % 2) reserved in every window borrow
        s.wm_tok, s.wm_fix = wmoe_bytes(s.H) if WMOE_RES else (0, 0)
        s.ptok += s.wm_tok
        s.W, s.Bw = size_window(s.B, RING, EN.SLOT_B, s.ptok, s.mnbt, extra=2 * s.carve_b + s.wm_fix)
        s.acc = torch.zeros((), dtype=torch.int64, device=rt.dev)
        orig_ex, orig_st = R.execute_model, R.sample_tokens
        lm = s

        @torch.inference_mode()
        def execute_model(scheduler_output, *a, **k):
            return lm.step(orig_ex, scheduler_output, a, k)

        def sample_tokens(*a, **k):
            r = orig_st(*a, **k)
            if lm.ret_pending:
                lm.ret_pending = False
                try:
                    lm.give_back()
                except Exception:
                    log.exception("Ergo LMPFW rank %d: borrow return failed", rt.rank)
            return r
        R.execute_model = execute_model; R.sample_tokens = sample_tokens
        import ergo_lmpf_engine as EG
        try:
            s.key = EG.boot_key(os.getppid())
        except Exception as e:
            log.warning("Ergo LMPFW: no boot key (%s)", e)
        if s.key:
            s.rp = EG.ready_path(s.key, rt.rank); s.sp = f"/dev/shm/ergo_lmpfw_stats_{s.key}_r{rt.rank}.json"
            write_json(s.rp, dict(W=s.W, C=RING, mnbt=s.mnbt, borrow=s.Bw, rank=rt.rank, t=time.time()))
            atexit.register(lambda p=s.rp: os.path.exists(p) and os.remove(p))
        EN.LMW[0] = s
        pin = os.environ.get("ERGO_LMPFW_PIN", "")      # e.g. "8": rank r's process (and its reader threads) on cores
        if pin:                                         # [r*8, r*8+8) -- isolates the ranks' IO threads from each other
            try:
                n = int(pin); cores = set(range(rt.rank * n, rt.rank * n + n)) & set(range(os.cpu_count() or 1))
                if cores:
                    os.sched_setaffinity(0, cores)
                    log.info("Ergo LMPFW rank %d: pinned to cores %s", rt.rank, sorted(cores))
            except Exception:
                log.exception("Ergo LMPFW rank %d: pinning failed", rt.rank)
        if os.environ.get("ERGO_TIER_PREFILL", "1") == "1" and hasattr(rt.lmpf, "prefill_tier"):
            try:                                        # fill the RAM tier now, not during the first prompt
                rt.lmpf.prefill_tier(rt.nhot, float(os.environ.get("ERGO_TIER_PREFILL_FLOOR_GB", "62")),
                                     float(os.environ.get("ERGO_TIER_PREFILL_MBPS", "1500")))
            except Exception:
                log.exception("Ergo LMPFW rank %d: tier prefill not started", rt.rank)
        log.info("Ergo LMPFW rank %d: on, window %d tokens (mnbt %d, %d B/token, aux layers %s), ring 2 x %d, borrow <= %d "
                 "of %d chunk-0 slots (window borrow %d = %.2f GiB), ready %s", rt.rank, s.W, s.mnbt, s.ptok,
                 list(s.auxi), RING, s.B, n0, s.Bw, s.Bw * EN.SLOT_B / 2**30, s.key and s.rp)

    # ---------- collectives ----------
    def _ar(s, v, op="max"):
        v = np.ascontiguousarray(v, dtype=np.int32)
        from vllm.distributed import get_tp_group
        g = get_tp_group()
        if g.world_size <= 1:
            return v
        t = torch.from_numpy(v).to(s.rt.dev)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=g.device_group)
        return t.cpu().numpy()

    def vote(s, ok):
        return not s._ar(np.array([0 if ok else 1]))[0]

    # ---------- slot borrow ----------
    def _drain_streamer(s):
        rt = s.rt; X = rt.X; t = time.time()
        tw = t
        while not X.idle():                             # RT.held stops the streamer after its current batch
            if DRAIN_MAX_S > 0 and time.time() - t > DRAIN_MAX_S:
                log.error("Ergo LMPFW rank %d: streamer not idle after %.0f s: borrow abandoned (plain prefill for this "
                          "chunk)", rt.rank, time.time() - t)
                return False
            if time.time() - tw > PAUSE_S:
                tw = time.time(); log.warning("Ergo LMPFW rank %d: streamer still busy after %.0f s (borrow waits)",
                                              rt.rank, tw - t)
            for ly in rt.lay.values():                  # demotes / waits need the layers' mailboxes applied, which
                ly.MB.apply()                           # otherwise only a forward does (idle server: never)
            _sync(rt.dev); time.sleep(0.002)
        for ly in rt.lay.values():
            ly.MB.apply()
        _sync(rt.dev)
        X._reap()
        return not X.pend

    def ensure(s, ntok, rid):
        """collective: hold a borrow of >= need(ntok) slots for request rid (ring rebased onto it). False on every rank
        when any rank cannot."""
        EN = s.EN; n = need_slots(RING, ntok, s.ptok, EN.SLOT_B, (2 * s.carve_b + s.wm_fix) if ntok else 0)
        redo = s.bwi is None or s.bwi["n"] < n
        v = s._ar(np.array([0, int(redo), n]))
        if not v[1]:
            s.bwrid = rid; return True
        s.give_back()
        info = s.borrow(int(v[2]))
        if info is None:                                # a bug, not a mode: callers still run the hook (live table)
            s.n["cant"] += 1; log.error("Ergo LMPFW rank %d: BUG: slot borrow of %d slots failed", s.rt.rank, int(v[2]))
            return False
        s.bwi = info; s.bwrid = rid; s.n["borrows"] += 1
        s.rebase(info)
        if s.n["borrows"] <= 3 or s.n["borrows"] % 50 == 0:
            log.info("Ergo LMPFW rank %d: slot borrow #%d: %d slots at %d (%d victims, %d moved) in %.1f ms", s.rt.rank,
                     s.n["borrows"], info["n"], info["a"], info["ev"], info["moved"], info["ms"])
        return True

    def borrow(s, n):
        rt, EN = s.rt, s.EN; P = rt.pool; t0 = time.perf_counter(); dev = rt.dev
        rt.held = True
        ok = s._drain_streamer()
        c0 = P.chunks[0]; n0 = int(c0.shape[0]); b0 = P.base[0]
        Ls = sorted(rt.lay)
        res = np.zeros((len(Ls), EN.NE), bool)
        for i, L in enumerate(Ls):
            res[i, list(rt.lay[L].slot)] = True
        need = n - len(P.free) + MARGIN if n > len(P.free) else 0
        v = s._ar(np.array([0 if (ok and n <= n0) else 1, need]))
        if v[0]:
            rt.held = False; return None
        need = int(v[1])
        mask = np.zeros(len(Ls) * EN.NE, np.int32)
        if rt.rank == 0 and need:
            sc = getattr(rt, "score", None)
            sc = (sc.numpy() if sc is not None else rt.pr.numpy())[[L - EN.L0 for L in Ls]].astype(np.float64)
            mask = leader_victims(res, sc, need).reshape(-1).astype(np.int32)
        V = s._ar(mask).reshape(len(Ls), EN.NE).astype(bool)
        ev = 0
        for i, L in enumerate(Ls):                      # victims -> level 2, slots freed
            ly = rt.lay[L]; es = [int(e) for e in np.nonzero(V[i])[0] if int(e) in ly.slot]
            if es:
                ly.table[torch.tensor(es, device=dev)] = ly.rows2[es].to(dev)
                for e in es:
                    P.free.append(ly.slot.pop(e))
                ev += len(es)
        if len(P.free) < n:                             # rank-local extras (resident sets differ: should not happen)
            cand = sorted((sl, L, e) for L in Ls for e, sl in rt.lay[L].slot.items())
            for sl, L, e in cand[:n - len(P.free)]:
                ly = rt.lay[L]; ly.table[e] = ly.rows2[e].to(dev); P.free.append(ly.slot.pop(e)); ev += 1
            log.warning("Ergo LMPFW rank %d: borrow needed rank-local evictions", rt.rank)
        occ = np.zeros(n0, np.int64); owner = {}
        for L in Ls:
            for e, sl in rt.lay[L].slot.items():
                if b0 <= sl < b0 + n0:
                    occ[sl - b0] = 1; owner[sl] = (L, e)
        a = b0 + pick_span(occ, n)
        mv = relocation(owner, P.free, a, n)
        if mv is None:                                  # cannot happen when len(free) >= n
            rt.held = False; raise RuntimeError("slot borrow: no room to relocate")
        for (L, e), src, dst in mv:
            ly = rt.lay[L]
            P.slot(dst).copy_(P.slot(src))
            ly.table[e] = ly.rows(4, P.ptr(dst), e)[0].to(dev)
            ly.slot[e] = dst; P.free.remove(dst)
        span = set(range(a, a + n))
        P.free = [f for f in P.free if f not in span]
        _sync(dev)
        return dict(a=a, n=n, ev=ev, moved=len(mv), ms=(time.perf_counter() - t0) * 1e3)

    def rebase(s, info):
        """loader buffer -> the borrowed span's first 2 x RING slots; window state views after it"""
        rt, EN = s.rt, s.EN; P = rt.pool; lm = rt.lmpf
        s._drain_loader()
        j = info["a"] - P.base[0]
        span = P.chunks[0][j:j + info["n"]]
        if s.saved is None:
            s.saved = (lm.buf, lm.n)
        lm.buf = span[:2 * RING].view(2, RING, EN.SLOT_B); lm.n = RING
        lm.pick = s.wpick
        s.flat = span[2 * RING:].reshape(-1)

    def bind(s, ntok):
        H = s.H; off = [0]; fl = s.flat

        def take(nb, dt, shape):
            o = off[0]; v = fl[o:o + nb].view(dt).view(*shape); off[0] = -(-(o + nb) // 256) * 256; return v
        s.hb = take(ntok * H * 2, s.dtype, (ntok, H))
        s.rb = take(ntok * H * 4, torch.float32, (ntok, H))
        s.aux = [take(ntok * H * 2, s.dtype, (ntok, H)) for _ in s.auxi]
        s.carve = [take(s.carve_b, torch.uint8, (s.carve_b,)) for _ in range(2)] if s.carve_b else None
        if s.wm_tok:                                    # window MoE: shared cols + one bump region (per token + fixed)
            s.shc = take(ntok * (H // 4) * 2, s.dtype, (ntok, H // 4))
            nb = ntok * (s.wm_tok - (H // 4) * 2) + s.wm_fix
            s.wcarve = take(nb, torch.uint8, (nb,))
        else:
            s.shc = s.wcarve = None
        assert off[0] <= fl.numel(), (off[0], fl.numel())

    def _drain_loader(s):
        lm = s.rt.lmpf
        for f in lm.fut:
            if f is not None:
                try:
                    f.result()
                except Exception:
                    log.exception("Ergo LMPFW rank %d: ring load failed (drain)", s.rt.rank)
        lm.st.synchronize(); _sync(s.rt.dev)
        lm.fut = [None, None]; lm.half = [None, None]; lm.free_ev = [None, None]

    def give_back(s):
        if s.bwi is None:
            return
        rt = s.rt; P = rt.pool; lm = rt.lmpf; info = s.bwi
        s._drain_loader()
        if s.saved is not None:
            lm.buf, lm.n = s.saved; s.saved = None
        lm.__dict__.pop("pick", None)
        s.hb = s.rb = None; s.aux = []; s.flat = None; s.carve = None; s.shc = s.wcarve = None
        P.free += list(range(info["a"], info["a"] + info["n"]))
        s.bwi = None; s.bwrid = None; s.n["returns"] += 1
        rt.held = False
        s.resync_due = True                            # refill at the next non-LMPF step (a following prefill borrows
        log.info("Ergo LMPFW rank %d: borrow returned (%d slots)", rt.rank, info["n"])   # without a wasted refill)
        s.publish()

    def resync(s):
        s.resync_due = False
        ups, downs = s.resync_lists()
        if ups or downs:
            s.rt.X.submit(ups, downs, pace=False)   # bulk refill: never paced (ERGO_SWAP_PACE)
        s.refill = dict(t=time.time(), ups=len(ups), downs=len(downs))
        log.info("Ergo LMPFW rank %d: hot-set refill %d ups / %d downs queued", s.rt.rank, len(ups), len(downs))

    def resync_lists(s):
        rt, EN = s.rt, s.EN; ups, downs = [], []
        for L in sorted(rt.lay):
            hot = rt.hot[L - EN.L0]; sl = rt.lay[L].slot
            ups += [(L, int(e)) for e in np.nonzero(hot)[0] if int(e) not in sl]
            downs += [(L, e) for e in sl if not hot[e]]
        return ups, downs

    # ---------- ring (MoE visit hook) ----------
    def wpick(s, L):
        """every non-resident expert of layer L (prior order if more than the ring holds)"""
        EN = s.EN; sl = s.rt.lay[L].slot
        ex = [e for e in range(EN.NE) if e not in sl]
        if len(ex) > RING:
            pr = s.rt.pr[L - EN.L0].numpy(); ex = sorted(ex, key=lambda e: -pr[e])[:RING]
        o = getattr(s.rt.lmpf, "order", None)          # ERGO_STRIPE_ORDER (lmpf_fast): drive-proportional read batches
        return o(L, ex) if o is not None else ex

    def wtable(s, L, ly):
        rt, EN = s.rt, s.EN; lm = rt.lmpf; h = L % 2; dev = rt.dev
        t = time.perf_counter()
        if lm.half[h] is None or lm.half[h][0] != L:
            s.st["sync"] += 1; lm.issue(L)
        ev = lm.fut[h].result()
        s.st["wait"] += time.perf_counter() - t
        torch.cuda.current_stream().wait_event(ev)
        ex = lm.half[h][1]
        tab = ly.table.clone()
        lv = np.full(EN.NE, 2); lv[list(ly.slot)] = 4
        if ex:
            ptrs = lm.buf[h].data_ptr() + torch.arange(len(ex), dtype=torch.int64) * EN.SLOT_B
            tab[torch.tensor(ex, device=dev)] = ly.rows(4, ptrs, ex).to(dev)
            lv[ex] = 4
        nxt = L + 1 if L < EN.L0 + EN.NL - 1 else (EN.L0 if s.wrap else None)
        if nxt is not None and nxt in rt.lay:
            lm.issue(nxt)
        lv4 = torch.from_numpy(lv == 4).to(dev, non_blocking=True)
        lm.stats["visits"] += 1; s.n["visits"] += 1
        return tab, lv, h, lv4

    def table(s, L, ly):
        """ergo_nq.moe hook: (table, host levels) of layer L's current visit, or None (no LMPF step active)"""
        if not s.active or torch.cuda.is_current_stream_capturing():
            return None
        try:
            if L != s.curL:
                if s.cur is not None:
                    s.rt.lmpf.release(s.cur[2])
                s.cur = None
                s.cur = s.wtable(L, ly); s.curL = L
            return s.cur[0], s.cur[1]
        except Exception:
            s.n["hook_err"] += 1
            if s.fail_logged < 5:
                s.fail_logged += 1; log.exception("Ergo LMPFW rank %d: ring hook failed at L%d (live table used)", s.rt.rank, L)
            s.cur = None; s.curL = L
            return None

    def count(s, ids):
        if s.cur is not None:
            s.acc.add_(s.cur[3][ids].sum()); s.tot += ids.numel()

    def begin(s, info):
        s.active = True; s.curL = None; s.cur = None; s.wrap = not info.get("last", True)
        lm = s.rt.lmpf; L0 = s.EN.L0                    # first MoE layer's reads now: under embedding + layer 0 +
        if s.bwi is not None and (lm.half[L0 % 2] is None or lm.half[L0 % 2][0] != L0):   # L1's attention
            try:
                lm.issue(L0); s.st["early"] = s.st.get("early", 0) + 1
            except Exception:
                log.exception("Ergo LMPFW rank %d: early issue of L%d failed", s.rt.rank, L0)

    def end(s):
        if s.cur is not None:
            s.rt.lmpf.release(s.cur[2])
        s.active = False; s.cur = None; s.curL = None

    # ---------- step ----------
    def step(s, orig, so, a, k):
        info = None if k.get("dummy_run", False) else getattr(so, "ergo_lmpfw", None)
        if info is None and not k.get("dummy_run", False) and not s.dead:
            info = s.mixed(so)                          # unannotated batch with a prefill chunk: full 4-bit too
        if s.bwi is not None and (info is None or info.get("rid") != s.bwrid):
            s.give_back()
        if info is None or s.dead:
            if getattr(s, "resync_due", False) and info is None and not k.get("dummy_run", False):
                s.resync()
            return orig(so, *a, **k)
        t0 = time.perf_counter(); n = so.total_num_scheduled_tokens
        offs = split(n, s.mnbt); K = len(offs)
        s.last = dict(m=info["m"], n=n, start=info["start"], K=K)
        a0, t0r = int(s.acc.item()), s.tot
        try:
            if K == 1:                                  # 'op': every annotated / mixed single-chunk step, any mode
                s.ensure(0, info["rid"])
                s.n["op"] += 1; s.begin(info)
                try:
                    return orig(so, *a, **k)
                finally:
                    s.end()
            s.kv_pre(so)
            if info["m"] != "full":
                s.n["plain"] += 1; return s.run_plain(so, info, prefixed=False)
            s.n["exec"] += 1
            return s.run_exec(so, info, offs)
        finally:
            s.last["t_s"] = round(time.perf_counter() - t0, 3)
            da, dt = int(s.acc.item()) - a0, s.tot - t0r
            s.last["share"] = round(da / dt, 4) if dt else None
            if dt and da < dt:                          # a step that ran below level-4 share 1.0 (must never happen)
                s.n["below"] += 1
                log.error("Ergo LMPFW rank %d: step below share 1.0: %s", s.rt.rank, s.last)
            if info.get("last"):
                s.ret_pending = s.bwi is not None
                sh = int(s.acc.item()) / s.tot if s.tot else None
                log.info("Ergo LMPFW rank %d: request %s done: %s | L4 share %s | below-1.0 steps %d, unhooked prefill "
                         "chunks %d | ring wait %.1fs sync %d | %s", s.rt.rank, info["rid"], s.last,
                         None if sh is None else round(sh, 4), s.n["below"], s.n["unhooked"], s.st["wait"],
                         s.st["sync"], s.n)
            s.publish()

    def mixed(s, so):
        """annotation for an unannotated step that prefills a chunk of >= MIN_TOK tokens (several requests, or the engine
        hook off): run it as an 'op' step (ring borrowed, hook on) instead of the live hot-set table"""
        ns = getattr(so, "num_scheduled_tokens", None) or {}
        if not ns or max(ns.values()) < min_tok() or getattr(so, "total_num_scheduled_tokens", 0) > s.mnbt:
            return None
        return dict(m="mixed", rid="__mixed__%d" % s.n["op"], start=-1, n=so.total_num_scheduled_tokens, last=True)

    def unhooked(s, T):
        """ergo_nq.moe: a prefill chunk of >= MIN_TOK tokens ran without the visit hook (counted, must stay 0)"""
        if T >= min_tok() and not s.active:
            s.n["unhooked"] += 1
            if s.n["unhooked"] <= 5 or s.n["unhooked"] % 100 == 0:
                log.error("Ergo LMPFW rank %d: prefill chunk of %d tokens ran without the full ring (%d so far)",
                          s.rt.rank, T, s.n["unhooked"])

    def prefix(s, so):
        R = s.R
        R.draft_tokens_handler.begin_step(so)
        R.update_pp_decode_requests(); R.finish_requests(so); R.free_states(so); R.add_requests(so); R.update_requests(so)
        R.block_tables.apply_staged_writes()

    def layer_groups(s, L):
        """R.attn_groups filtered to the attention group of block L (None = all groups): the eager call of block L
        reads only its own layer's metadata, and the other groups' builders (the 16 FlashInfer global layers' plan,
        the DSpark draft groups) cost host time on every one of the 64 x K calls of a window"""
        if not GROUP_FILTER:
            return None
        g = s._grp.get(L)
        if g is None:
            name = getattr(getattr(getattr(s.layers[L], "attention", None), "attn", None), "layer_name", None)
            if name is None:
                g = s._grp[L] = False
            else:
                g = s._grp[L] = [[a for a in grp if name in getattr(a, "layer_names", ())] for grp in s.R.attn_groups]
                if sum(len(x) for x in g) != 1:
                    log.warning("Ergo LMPFW: layer %d (%s) is in %d attention groups, all groups used", L, name,
                                sum(len(x) for x in g))
                    g = s._grp[L] = False
        return g or None

    def prep(s, so, rid, idx, nc, nk, groups=None):
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
        t = time.perf_counter()
        R = s.R; rs = R.req_states
        rs.num_computed_tokens_np[idx] = nc
        rs.num_computed_prefill_tokens[idx] = min(nc, int(rs.prefill_len.np[idx]))
        rs.num_computed_tokens.gpu[idx:idx + 1].fill_(nc)
        fso = types.SimpleNamespace(total_num_scheduled_tokens=nk, num_scheduled_tokens={rid: nk},
                                    scheduled_spec_decode_tokens={}, has_structured_output_spec_decode=False,
                                    has_structured_output_requests=getattr(so, "has_structured_output_requests", False),
                                    scheduled_encoder_inputs={}, finished_req_ids=set(), scheduled_new_reqs=[])
        brs, _ = R.gather_batch_req_state(fso, False)
        ib = R.prepare_inputs(fso, brs, BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=nk, num_reqs=None), 0)
        bt, sm = R.prepare_attn(ib)
        R.model_state.preprocess_state(ib, bt, R.kv_cache_config, rs.num_computed_tokens.gpu)
        slots = build_slot_mappings_by_layer(sm, R.kv_cache_config)
        t1 = time.perf_counter()
        meta = R.model_state.prepare_attn(ib, CUDAGraphMode.NONE, bt, sm, R.attn_groups if groups is None else groups,
                                          R.kv_cache_config)
        extra = dict(R.model_state.prepare_inputs(ib, rs) or {})
        t2 = time.perf_counter()
        s.st["prep_s"] += t2 - t; s.st["prep_meta_s"] = s.st.get("prep_meta_s", 0.0) + t2 - t1
        s.st["prep_n"] = s.st.get("prep_n", 0) + 1
        return Prep(ib, meta, slots, extra)

    def fctx(s, P, nk):
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import set_forward_context, BatchDescriptor
        return set_forward_context(P.meta, s.R.vllm_config, num_tokens=nk, num_tokens_across_dp=None,
                                   cudagraph_runtime_mode=CUDAGraphMode.NONE, batch_descriptor=BatchDescriptor(num_tokens=nk),
                                   slot_mapping=P.slots, is_padding=P.ib.is_padding)

    def kv_pre(s, so):
        """KV_SSD: a multi-chunk window replaces the runner's forward, which is where the runner hands the step's
        connector metadata to the connector (pre_forward: fenced store flushes, metadata bind). Do that once here; the
        step's async loads start and its stores are queued by the final sample_tokens (post_forward / finalize_step), as
        in a stock step. No connector (the default): nothing."""
        if s.kvc is not None:
            s.kvc.pre_forward(so)

    def sample_sub(s, P, hs, aux, final, so):
        from vllm.v1.worker.gpu.model_runner import ExecuteModelState
        R = s.R
        nst = 0 if getattr(so, "skip_drafts", False) else getattr(so, "num_spec_tokens_to_schedule", 0)
        R.execute_model_state = ExecuteModelState(
            input_batch=P.ib, attn_metadata=P.meta, slot_mappings_by_layer=P.slots, hidden_states=hs,
            aux_hidden_states=aux, dp_sync_state=None, finished_req_ids=so.finished_req_ids if final else set(),
            ec_connector_output=None, cudagraph_stats=None, num_spec_tokens_to_schedule=nst)
        if final:
            return None
        if s.kvc is None:
            R.sample_tokens(None)                      # inline (async output dropped; prompt logprobs accumulate)
            return None
        # KV_SSD: an inline sample would run the connector's post-step work once per sub-chunk (stores queued K times,
        # job completions reported in an output that is dropped): keep the connector off until the final sample
        s.kvc.set_disabled(True)
        try:
            R.sample_tokens(None)
        finally:
            s.kvc.set_disabled(False)
        return None

    def run_plain(s, so, info, prefixed):
        """sub-chunks in order through the normal model forward, each a full-ring visit sequence (hook on, ring
        borrowed): the TP-vote fallback, still every routed expert at level 4"""
        R = s.R
        if not prefixed:
            s.prefix(so)
        rid = info["rid"]; idx = R.req_states.req_id_to_index[rid]; c0 = int(R.req_states.num_computed_tokens_np[idx])
        offs = split(so.total_num_scheduled_tokens, s.mnbt)
        s.ensure(0, rid)
        for k, (o, nk) in enumerate(offs):
            P = s.prep(so, rid, idx, c0 + o, nk)
            s.begin(dict(last=k == len(offs) - 1 and info.get("last", True)))
            try:
                with s.fctx(P, nk):
                    out = R.model(input_ids=P.ib.input_ids, positions=P.pos, intermediate_tensors=None, inputs_embeds=None,
                                  **{x: y for x, y in P.extra.items() if x != "positions"})
            finally:
                s.end()
            hs, aux = (out if isinstance(out, tuple) else (out, None))
            s.sample_sub(P, hs, aux, k == len(offs) - 1, so)
        return None

    def run_exec(s, so, info, offs):
        R = s.R; s.prefix(so)
        rid = info["rid"]; idx = R.req_states.req_id_to_index[rid]; c0 = int(R.req_states.num_computed_tokens_np[idx])
        n = so.total_num_scheduled_tokens
        if c0 != info["start"] and s.fail_logged < 5:
            s.fail_logged += 1; log.warning("Ergo LMPFW: worker start %d != scheduler start %d (%s)", c0, info["start"], rid)
        ok = n <= s.W
        if not s.vote(ok):
            s.n["fallback"] += 1; return s.run_plain(so, info, prefixed=True)
        if not s.ensure(n, rid):
            s.n["fallback"] += 1; return s.run_plain(so, info, prefixed=True)
        s.bind(n)
        return s.layer_run(so, info, rid, idx, c0, offs)

    def layer_run(s, so, info, rid, idx, c0, offs):
        inner = s.inner; hb, rb, aux = s.hb, s.rb, s.aux; nl = s.nl; layers = s.layers
        for k, (o, nk) in enumerate(offs):            # embeddings (vocab-parallel all-reduce: collective)
            P = s.prep(so, rid, idx, c0 + o, nk)
            with s.fctx(P, nk):
                e = inner.embed_input_ids(P.ib.input_ids[:nk])
                rb[o:o + nk].copy_(e)
                hb[o:o + nk].copy_(layers[0].attention_norm(rb[o:o + nk]))
        s.begin(info)
        prof = os.path.exists(PROF)                    # CUDA events per block call (no torch profiler), stats 'prof'
        evs = []; tw = time.perf_counter()
        if prof:
            torch.cuda.synchronize()
        try:
            pipe = os.path.exists(PIPE) and s.carve is not None
            wmoe = (os.path.exists(WMOE) or (WMOE_ON and not os.path.exists(WMOE + "_off"))) and s.wcarve is not None
            s.last["pipe"] = pipe; s.last["wmoe"] = wmoe
            for L in range(nl):
                nn_ = layers[L + 1].attention_norm if L + 1 < nl else inner.norm
                if wmoe and L >= 1 and hasattr(layers[L].feed_forward, "gate_kernel") and \
                        getattr(layers[L].feed_forward, "layer_id", None) in s.EN._SHN:
                    s.wmoe_layer(L, so, rid, idx, c0, offs, nn_)
                    continue
                if pipe and L >= 1 and hasattr(layers[L].feed_forward, "gate_kernel"):
                    s.pipe_layer(L, so, rid, idx, c0, offs, nn_)
                    continue
                ai = s.auxi.get(L)
                gL = s.layer_groups(L)
                for k, (o, nk) in enumerate(offs):
                    P = s.prep(so, rid, idx, c0 + o, nk, groups=gL)
                    with s.fctx(P, nk):
                        if ai is not None:
                            aux[ai][o:o + nk].copy_(rb[o:o + nk])
                        if prof:
                            e0 = torch.cuda.Event(enable_timing=True); e0.record()
                            if getattr(s.EN, "_EVT_ON", False):
                                s.EN._tick("blk")         # buckets pre_moe (attention..router) and post_moe
                        r_, h_ = layers[L](P.pos, rb[o:o + nk], hb[o:o + nk], nn_)
                        if prof and getattr(s.EN, "_EVT_ON", False) and L >= 1:
                            s.EN._tick("blk_end")         # splits post_moe: finalize..block return | copies..next block
                        rb[o:o + nk].copy_(r_); hb[o:o + nk].copy_(h_)
                        del r_, h_
                        if prof:
                            e1 = torch.cuda.Event(enable_timing=True); e1.record(); evs.append((L, e0, e1))
        finally:
            s.end()
        if prof:
            torch.cuda.synchronize(); wall = time.perf_counter() - tw
            gpu = sum(a.elapsed_time(b) for _, a, b in evs) / 1e3
            moe = sum(a.elapsed_time(b) for L, a, b in evs if L >= 1) / 1e3
            pr = s.st.setdefault("prof", dict(wall=0.0, blocks_gpu=0.0, n=0))
            pr["wall"] += wall; pr["blocks_gpu"] += gpu; pr["n"] += len(evs)
            if getattr(s.EN, "_EVT_ON", False) and s.EN._EVT:   # ERGO_PF_EVT=1: MoE tick buckets (pf_tp4 naming)
                acc = {}; hac = {}; ev = s.EN._EVT
                for (n0, e0, h0), (n1, e1, h1) in zip(ev, ev[1:]):
                    nm = "pre_moe" if (n0, n1) == ("blk", "start") else "post_moe" if n1 == "blk" else n1
                    if nm != "start":
                        acc[nm] = acc.get(nm, 0.0) + e0.elapsed_time(e1)
                        hac[nm] = hac.get(nm, 0.0) + (h1 - h0) * 1e3      # host time between the two record() calls
                nv = sum(1 for n, _, _ in ev if n == "start") or 1
                s.EN._EVT.clear()
                log.info("Ergo LMPFW rank %d prof MoE ms per call (%d calls) GPU-event | host: %s", s.rt.rank, nv,
                         ", ".join(f"{k} {v / nv:.1f} | {hac[k] / nv:.1f}" for k, v in sorted(acc.items())))
            log.info("Ergo LMPFW rank %d prof: window %d tok, wall %.2fs, GPU inside block calls %.2fs (%.1f ms per "
                     "8K-token block call), gaps (host: prep %.2fs cumulative) %.2fs", s.rt.rank, sum(n for _, n in offs),
                     wall, gpu, gpu / max(len(evs), 1) * 1e3 * 8192 / max(offs[0][1], 1), s.st["prep_s"], wall - gpu)
        K = len(offs)
        for k, (o, nk) in enumerate(offs):
            P = s.prep(so, rid, idx, c0 + o, nk)
            s.sample_sub(P, hb[o:o + nk], [a[o:o + nk] for a in aux] if aux else None, k == K - 1, so)
        return None

    def carver(s, i):
        """bump allocator over carve set i (or a region tensor; None when it does not fit: caller falls back to the
        allocator)"""
        reg = s.carve[i] if isinstance(i, int) else i; off = [0]

        def take(shape, dtype):
            n = 1
            for d in shape:
                n *= int(d)
            nb = n * torch.empty(0, dtype=dtype).element_size()
            o = off[0]
            if o + nb > reg.numel():
                s.n["carve_miss"] = s.n.get("carve_miss", 0) + 1
                return None
            off[0] = -(-(o + nb) // 256) * 256
            return reg[o:o + nb].view(dtype).view(*shape)
        return take

    def wmoe_layer(s, L, so, rid, idx, c0, offs, nn_):
        """one MoE layer of a window, window-level MoE: A_k = attention + residual_norm + shared expert (its partial
        reduce-scattered into shc, async) for every sub-chunk, the FFN input left in hb; one ergo_nq.moe call over all
        W tokens (each expert group decoded once, all its window rows through the GEMMs, route rows streamed into the
        reduce-scatters, finalize per sub-chunk into hb); B_k = post-FFN residual_norm (shared folded: shared=None)."""
        EN = s.EN; blk = s.layers[L]; ff = blk.feed_forward; hb, rb, aux = s.hb, s.rb, s.aux
        M = sys.modules[type(blk).__module__]; rn = M.residual_norm
        mkar = getattr(M, "_ERGO_MK_AR", False); ai = s.auxi.get(L); gL = s.layer_groups(L)
        from vllm.distributed import get_tp_group
        g = get_tp_group(); tp = g.world_size; pg = g.device_group; H = s.H; Hc = H // tp
        W = offs[-1][0] + offs[-1][1]; works = []; keep = []
        for k, (o, nk) in enumerate(offs):
            P = s.prep(so, rid, idx, c0 + o, nk, groups=gL)
            with s.fctx(P, nk):
                if ai is not None:
                    aux[ai][o:o + nk].copy_(rb[o:o + nk])
                att = blk.attention(P.pos, hb[o:o + nk])
                args = (blk.post_attention_norm.weight, blk.post_attention_residual.branch_coefficient,
                        blk.post_attention_residual.residual_coefficient, blk.ffn_norm.weight)
                if mkar:
                    r1, fin = torch.ops.vllm.ergo_mk_arrn(att, rb[o:o + nk], *args, float(blk.post_attention_norm.eps))
                else:
                    r1, fin = rn(att, rb[o:o + nk], *args, blk.post_attention_norm.eps)
                rb[o:o + nk].copy_(r1); hb[o:o + nk].copy_(fin); del r1, att
                sh = ff._shared_expert(hb[o:o + nk])
                inp = sh.contiguous().view(nk, tp, Hc).transpose(0, 1).contiguous(); del sh
                works.append(torch.distributed.reduce_scatter_tensor(s.shc[o:o + nk], inp, group=pg, async_op=True))
                keep.append(inp)
                shk = s.EN._knob("wmoe_shkeep", int(os.environ.get("ERGO_WMOE_SHKEEP", "2")))   # 0 = unbounded
                if shk > 0 and len(keep) > shk:      # bound the held shared partials (128 MB per 8K sub-chunk)
                    works[len(keep) - shk - 1].wait(); keep[len(keep) - shk - 1] = None
        EN._WIN[0] = dict(offs=offs, out=hb[:W], sh_cols=s.shc[:W], sh_works=works, rmax=WMOE_RMAX)
        EN._CARVE[0] = s.carver(s.wcarve)
        try:
            EN.moe(ff.layer_id, hb[:W], ff.gate_kernel, ff.router_bias, ff.experts.routed_experts.expert_output_norm_scale,
                   hb[:W], ff.top_k, float(ff.routed_scaling_factor), float(ff.eps))
        finally:
            EN._WIN[0] = None; EN._CARVE[0] = None
        del keep
        for k, (o, nk) in enumerate(offs):
            r_, h_ = rn(hb[o:o + nk], rb[o:o + nk], blk.post_ffn_norm.weight, blk.post_ffn_residual.branch_coefficient,
                        blk.post_ffn_residual.residual_coefficient, nn_.weight, blk.post_ffn_norm.eps)
            rb[o:o + nk].copy_(r_); hb[o:o + nk].copy_(h_)

    def pipe_layer(s, L, so, rid, idx, c0, offs, nn_):
        """one MoE layer of a window, pipelined: A_k = attention + residual_norm + shared expert + MoE compute (route
        rows reduce-scattered, finalize deferred), B_k = deferred finalize + post-FFN residual_norm, in the order
        A0 A1 B0 A2 B1 ... B_{K-1}: sub-chunk k's comm tail runs under k+1's compute. Same kernels and the same
        per-rank collective order on every rank (rank-identical, deterministic) as the plain block call."""
        EN = s.EN; blk = s.layers[L]; ff = blk.feed_forward; hb, rb, aux = s.hb, s.rb, s.aux
        M = sys.modules[type(blk).__module__]; rn = M.residual_norm
        mkar = getattr(M, "_ERGO_MK_AR", False); ai = s.auxi.get(L); gL = s.layer_groups(L)
        st = {}

        def A(k):
            o, nk = offs[k]
            P = s.prep(so, rid, idx, c0 + o, nk, groups=gL)
            with s.fctx(P, nk):
                if ai is not None:
                    aux[ai][o:o + nk].copy_(rb[o:o + nk])
                att = blk.attention(P.pos, hb[o:o + nk])
                args = (blk.post_attention_norm.weight, blk.post_attention_residual.branch_coefficient,
                        blk.post_attention_residual.residual_coefficient, blk.ffn_norm.weight)
                if mkar:
                    r1, fin = torch.ops.vllm.ergo_mk_arrn(att, rb[o:o + nk], *args, float(blk.post_attention_norm.eps))
                else:
                    r1, fin = rn(att, rb[o:o + nk], *args, blk.post_attention_norm.eps)
                rb[o:o + nk].copy_(r1); del r1, att
                shared = ff._shared_expert(fin)
                EN._DEF[0] = []; EN._CARVE[0] = s.carver(k % 2) if s.carve is not None else None
                try:
                    ret = EN.moe(ff.layer_id, fin, ff.gate_kernel, ff.router_bias,
                                 ff.experts.routed_experts.expert_output_norm_scale, shared, ff.top_k,
                                 float(ff.routed_scaling_factor), float(ff.eps))
                    tail = EN._DEF[0][0] if EN._DEF[0] else None
                finally:
                    EN._DEF[0] = None; EN._CARVE[0] = None
            st[k] = (ret, tail)

        def B(k):
            o, nk = offs[k]
            ret, tail = st.pop(k)
            res = tail() if tail is not None else ret
            sh = res[1]
            r_, h_ = rn(res[0].to(s.dtype), rb[o:o + nk], blk.post_ffn_norm.weight, blk.post_ffn_residual.branch_coefficient,
                        blk.post_ffn_residual.residual_coefficient, nn_.weight, blk.post_ffn_norm.eps,
                        shared=sh, shared_scale=ff.shared_expert_output_norm.scale)
            rb[o:o + nk].copy_(r_); hb[o:o + nk].copy_(h_)
        pend = []
        for k in range(len(offs)):
            A(k); pend.append(k)
            if len(pend) > 1:
                B(pend.pop(0))
        while pend:
            B(pend.pop(0))

    # ---------- stats ----------
    def publish(s):
        if s.sp is None:
            return
        try:
            P = s.rt.pool
            write_json(s.sp, dict(n=dict(s.n), st=dict(s.st), share4=(int(s.acc.item()) / s.tot if s.tot else None),
                                  routes=s.tot, W=s.W, last=s.last, held=s.bwi is not None, refill=dict(s.refill),
                                  free=len(P.free), ring=dict(s.rt.lmpf.stats), t=time.time()))
        except Exception:
            if s.fail_logged < 5:
                s.fail_logged += 1; log.exception("Ergo LMPFW: stats publish failed")


def install(rt, EN):
    """called from ergo_nq.hook_worker when ERGO_LMPFW=1: set up after Worker.compile_or_warm_up_model"""
    lm = LMW(rt, EN)
    GW = importlib.import_module("vllm.v1.worker.gpu_worker")
    Wk = GW.Worker
    if getattr(Wk, "_ergo_lmpfw", False):
        return lm
    c0 = Wk.compile_or_warm_up_model

    def compile_or_warm_up_model(self, *a, **k):
        r = c0(self, *a, **k)
        try:
            lm.setup(self.model_runner)
        except Exception:
            log.exception("Ergo LMPFW: setup failed, off"); lm.dead = True
        return r
    import functools
    functools.update_wrapper(compile_or_warm_up_model, c0)
    Wk.compile_or_warm_up_model = compile_or_warm_up_model; Wk._ergo_lmpfw = True
    return lm
