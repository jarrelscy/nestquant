"""Ergo KV_SSD: an SSD-only KV-cache tier for the Ergo NQ server (serve_ergo.sh KV_SSD=1; default off).

Prefix KV that leaves the GPU prefix cache (eviction) or the process (restart) is kept as files on a local SSD and loaded
back on a later prefix hit, so a long agent context is not re-prefilled cold after a restart. There is no host-RAM KV tier:
host memory holds only the file index (keys + names, scheduler process) and a few page-sized pinned bounce buffers per IO
thread (~0.5 MiB each).

Built on vLLM's native OffloadingConnector (distributed/kv_transfer/kv_connector/v1/offloading*): the scheduler side of that
connector already does the hybrid bookkeeping this server needs. It looks up full-attention chunks as a prefix and
sliding-window chunks as a window ending at the hit, and it stores SWA blocks only where the GPU prefix cache keeps them
(SlidingWindowManager.reachable_block_mask: 512-token tails at the replay boundaries = prompt end, the resend point, the
shared-prefix junction, and with ERGO_PC_LOOKBACK every 64-aligned point of the prompt's last 256 tokens, because
candidates.py imports the patched kv_cache_coordinator.replay_boundaries). It loads asynchronously (the request waits in
WAITING_FOR_REMOTE_KVS, other requests keep decoding), stores prompt blocks only, and recomputes on any load failure
(kv_load_failure_policy "recompute"). This module adds:

- ErgoSSDConnector: OffloadingConnector that keeps the server's KV layout (no LBHNC request: the decode megakernel and
  LMPFW run on the default LBNHC caches), restores only whole pages its own writer produced (only_restores_canonical_kv),
  and offloads only the groups of the shared device pool (pool 0: the 48 BF16 SWA layers + 16 FP8 global layers). The
  DSpark draft's private pool (--draft-kv-pool) is not offloaded; it bounds a load at the draft's own cached prefix (after a
  restart: the prompt minus the draft window, ~33K tokens, which are recomputed).
- ErgoSSDSpec / SSDManager (scheduler process): the file index. Every chunk (one GPU block of one KV group) is one file per
  TP rank, <root>/<namespace>/r<rank>/<hh>/<blockhash>.g<group>.p<end token>.e<generation>.kv. The namespace hashes
  everything that decides whether bytes can be reused (model, KV dtype, groups/layers/block sizes, page bytes, TP/PP/DCP,
  vLLM version, prefix-hash algorithm and seed, KV_SSD_NS salt). Block hashes are sha256 with vLLM's fixed seed
  (PYTHONHASHSEED unset), so they are stable across restarts. At boot the index is rebuilt from the file names (a key
  counts only if every rank's file exists; leftovers of an interrupted write are removed). Size cap KV_SSD_GB with
  eviction: oldest request epoch first, and inside one epoch the deepest chunk first, so a prefix loses its tail before
  its head (plain LRU would evict a long prompt's head first and make all of it unreachable). The cap also respects a
  free-space reserve. Entries pinned by an in-flight load or store are never evicted. Files are deleted on a background
  thread that ignores every error (the LMCache hybrid disk-eviction crash was an os.remove FileNotFoundError raised inside
  wait_for_save).
- SSDWorker (each TP rank): GPU <-> file through a per-thread pinned bounce buffer (cuMemcpyBatchAsync via
  ops.swap_blocks_batch on a side stream) and O_DIRECT reads/writes (buffered fallback), off the model's stream. A store
  waits on an event recorded on the compute stream when the store is submitted (start of the next engine step, as the stock
  connector defers it), so it reads finished KV; vLLM fences block reuse on pending stores. Each file has a 4 KiB header
  (magic, format, key, page count/bytes, per-rank fingerprint of page sizes/strides/layout + the FP8 per-tensor k/v scales
  of the group's layers, CRC32 of the payload). A missing, truncated, mismatched or corrupt file fails that load job:
  the request recomputes, the file is reported in <ns>/quarantine and the manager drops it. Writes go to a temp name and
  are renamed, so a crash never leaves a half file under a real name.

CPU tests: test_kvssd_cpu.py. Site hook (draft-pool gate): ergo_kvssd_hooks.py."""
import os, re, json, time, zlib, fcntl, heapq, struct, ctypes, hashlib, logging, threading, queue, functools
from concurrent.futures import ThreadPoolExecutor, wait as _fwait

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1 import offloading_connector as _oconn
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import config as _ocfg
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import worker as _owrk
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.v1.kv_offload.base import (
    LoadStoreSpec, LookupResult, OffloadingManager, OffloadingSpec, OffloadingWorker, PrepareStoreOutput,
    RequestOffloadingContext, TransferResult, get_offload_block_hash, get_offload_group_idx, make_offload_key)
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

log = logging.getLogger("vllm.ergonq.kvssd")

FORMAT = 1
MAGIC = b"ERGOKVS1"
HDR = 4096                         # header bytes = O_DIRECT alignment
ALIGN = 4096
_HFMT = "<8sIIQIIIId16sH"          # magic, format, hdr, payload, nrefs, crc, flags, group, epoch, fp, keylen (+ key)
_HSZ = struct.calcsize(_HFMT)
F_CRC = 1
_NAME = re.compile(r"^([0-9a-f]{8,})\.g(\d+)\.p(\d+)\.e([0-9a-f]+)\.kv$")
O_DIRECT = getattr(os, "O_DIRECT", 0)


def _rup(n, a=ALIGN):
    return -(-int(n) // a) * a


class KVSSDError(Exception):
    """a file that cannot be loaded (missing / truncated / mismatched / corrupt): the load job fails = recompute"""


# --------------------------------------------------------------------------------------------------------- file format
def pack_header(key, group, payload, nrefs, crc, flags, epoch, fp):
    if len(key) > HDR - _HSZ:
        raise ValueError("key too long")
    return struct.pack(_HFMT, MAGIC, FORMAT, HDR, payload, nrefs, crc & 0xFFFFFFFF, flags, group, float(epoch),
                       fp[:16].ljust(16, b"\0"), len(key)) + key


def unpack_header(buf):
    if len(buf) < _HSZ:
        raise KVSSDError("short header")
    magic, fmt, hdr, payload, nrefs, crc, flags, group, epoch, fp, klen = struct.unpack_from(_HFMT, buf, 0)
    if magic != MAGIC or fmt != FORMAT or hdr != HDR:
        raise KVSSDError(f"bad magic/format ({magic!r}, {fmt}, {hdr})")
    key = bytes(buf[_HSZ:_HSZ + klen])
    return dict(payload=payload, nrefs=nrefs, crc=crc, flags=flags, group=group, epoch=epoch, fp=fp, key=key)


def rel_name(key, pos, gen):
    """file name of a chunk relative to a rank dir: <hh>/<blockhash hex>.g<group>.p<end token>.e<gen>.kv"""
    h = get_offload_block_hash(key).hex()
    return f"{h[:2]}/{h}.g{get_offload_group_idx(key)}.p{int(pos)}.e{gen}.kv"


def parse_name(fname):
    """(key, pos, gen) of a chunk file name, or None"""
    m = _NAME.match(fname)
    if m is None:
        return None
    return make_offload_key(bytes.fromhex(m.group(1)), int(m.group(2))), int(m.group(3)), m.group(4)


def _open(path, flags, direct):
    if direct and O_DIRECT:
        try:
            return os.open(path, flags | O_DIRECT, 0o644), True
        except OSError as e:          # filesystems without O_DIRECT (tmpfs, overlay): buffered
            if e.errno not in (22, 95):
                raise
    return os.open(path, flags, 0o644), False


def write_file(path, arr, direct):
    """write the whole (4 KiB padded, 4 KiB aligned) buffer; O_DIRECT if the filesystem takes it"""
    fd, _ = _open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, direct)
    try:
        mv = memoryview(arr); off = 0
        while off < len(mv):
            n = os.pwritev(fd, [mv[off:]], off)
            if n <= 0:
                raise OSError("short write")
            off += n
    finally:
        os.close(fd)


def read_file(path, arr, direct):
    """read up to len(arr) bytes into arr (aligned), returns the byte count"""
    try:
        fd, _ = _open(path, os.O_RDONLY, direct)
    except FileNotFoundError:
        raise KVSSDError("missing file")
    try:
        mv = memoryview(arr); off = 0
        while off < len(mv):
            n = os.preadv(fd, [mv[off:]], off)
            if n <= 0:
                break
            off += n
        return off
    finally:
        os.close(fd)


# ------------------------------------------------------------------------------------------------------ device copies
class CpuCopier:
    """host-memory stand-in for the device (CPU tests): plain memmove"""
    def event(self):
        return None

    def wait(self, ev):
        return None

    def copy(self, src, dst, sizes, h2d):
        for s, d, n in zip(src.tolist(), dst.tolist(), sizes.tolist()):
            ctypes.memmove(int(d), int(s), int(n))

    def alloc(self, n):
        return torch.empty(n, dtype=torch.uint8)


class CudaCopier:
    """device <-> pinned host on a per-thread side stream (cuMemcpyBatchAsync), synchronous per file"""
    def __init__(self, device):
        self.device = torch.device(device)
        self.tls = threading.local()
        try:
            from vllm import _custom_ops as ops
            self.batch = ops.swap_blocks_batch
        except Exception:
            self.batch = None
        self._rt = None

    def event(self):
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.device))
        return ev

    def wait(self, ev):
        if ev is not None:
            ev.synchronize()

    def _stream(self):
        s = getattr(self.tls, "s", None)
        if s is None:
            torch.cuda.set_device(self.device)
            s = self.tls.s = torch.cuda.Stream(self.device)
        return s

    def copy(self, src, dst, sizes, h2d):
        if self.batch is not None:
            s = self._stream()
            with torch.cuda.stream(s):
                self.batch(torch.from_numpy(src.astype(np.int64)), torch.from_numpy(dst.astype(np.int64)),
                           torch.from_numpy(sizes.astype(np.int64)), is_src_access_order_any=h2d)
            s.synchronize()
            return
        if self._rt is None:
            from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
            self._rt = CudaRTLibrary()
        torch.cuda.set_device(self.device)
        for s_, d_, n in zip(src.tolist(), dst.tolist(), sizes.tolist()):
            self._rt.cudaMemcpy(ctypes.c_void_p(int(d_)), ctypes.c_void_p(int(s_)), int(n))

    def alloc(self, n):
        return torch.empty(n, dtype=torch.uint8, pin_memory=True)


# ----------------------------------------------------------------------------------------------------------- the specs
class SSDLoadStoreSpec(LoadStoreSpec):
    """(key, relative file name) per chunk, in the scheduler's group-major chunk order; epoch = the request's epoch
    (file mtime, the eviction age after a restart)"""
    def __init__(self, entries, epoch=0.0):
        self.entries = list(entries)
        self.epoch = float(epoch)

    def __repr__(self):
        return f"SSDLoadStoreSpec({len(self.entries)} files)"


# --------------------------------------------------------------------------------------------- manager (scheduler side)
class _Epoch:
    __slots__ = ("t",)

    def __init__(self, t):
        self.t = t


class _Entry:
    __slots__ = ("rel", "nbytes", "epoch", "pos", "pins", "ready", "seq")

    def __init__(s, rel, nbytes, epoch, pos, ready, seq):
        s.rel = rel; s.nbytes = nbytes; s.epoch = epoch; s.pos = pos; s.pins = 0; s.ready = ready; s.seq = seq


class _Janitor:
    """background deletions / mtime touches of chunk files on every rank; never raises (a vanished file is fine)"""
    def __init__(s, ns_dir, world):
        s.ns_dir = ns_dir; s.world = world; s.q = queue.Queue(); s.n_err = 0
        s.t = threading.Thread(target=s._run, name="ergo-kvssd-janitor", daemon=True); s.t.start()

    def paths(s, rel):
        return [os.path.join(s.ns_dir, f"r{r}", rel) for r in range(s.world)]

    def delete(s, rel):
        s.q.put(("rm", rel, None))

    def touch(s, rel, t):
        s.q.put(("touch", rel, t))

    def _run(s):
        while True:
            op, rel, arg = s.q.get()
            try:
                if op == "stop":
                    return
                if op == "barrier":
                    arg.set(); continue
                for p in s.paths(rel):
                    try:
                        if op == "rm":
                            os.unlink(p)
                        else:
                            os.utime(p, (arg, arg))
                    except OSError:
                        pass
            except Exception:
                s.n_err += 1
            finally:
                s.q.task_done()

    def flush(s, timeout=30.0):
        ev = threading.Event(); s.q.put(("barrier", None, ev)); ev.wait(timeout)


class SSDManager(OffloadingManager):
    """file index of the SSD tier (scheduler thread only; the janitor thread never touches the index)"""

    def __init__(s, ns_dir, world, cap_bytes, group_bytes, reserve_bytes=0, keep_on_reset=False, fields=None):
        s.ns_dir = ns_dir; s.world = int(world); s.cap = int(cap_bytes); s.reserve = int(reserve_bytes)
        s.group_bytes = dict(group_bytes)            # kv group id -> file bytes per rank (header + payload, padded)
        s.keep_on_reset = keep_on_reset
        s.index = {}; s.heap = []; s.used = 0; s.seq = 0
        s.locked = 0                                     # bytes of pinned or pending entries (not evictable)
        s.gen0 = f"{time.time_ns():x}"; s.ngen = 0
        s.free_t = 0.0; s.free_b = None; s.q_t = 0.0; s.warned = {}
        s.stats = dict(hits=0, loads=0, stores=0, store_fail=0, evicted=0, quarantined=0, skipped_full=0)
        os.makedirs(os.path.join(ns_dir, "quarantine"), exist_ok=True)
        for r in range(s.world):
            os.makedirs(os.path.join(ns_dir, f"r{r}"), exist_ok=True)
        if fields is not None:
            try:
                p = os.path.join(ns_dir, "config.json")
                if not os.path.exists(p):
                    with open(p + ".tmp", "w") as f:
                        json.dump(fields, f, indent=1, sort_keys=True)
                    os.replace(p + ".tmp", p)
            except OSError:
                pass
        s.jan = _Janitor(ns_dir, s.world)
        # one server per namespace dir: a second one (e.g. :8011 next to :8001 on the same KV_SSD_DIR) would delete
        # the first one's in-flight temp files at its scan and evict its chunks -> it runs with the tier off instead
        s.disabled = False
        s.lockf = open(os.path.join(ns_dir, "lock"), "a+")
        try:
            fcntl.flock(s.lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            s.disabled = True
            log.error("Ergo KV_SSD: %s is in use by another server: SSD tier OFF for this one (no loads, no stores)",
                      ns_dir)
            return
        t = time.time(); n = s._scan()
        s._evict(0)                                      # a smaller cap than last boot
        log.info("Ergo KV_SSD: index %s: %d chunks, %.2f GiB of %.1f GiB cap (scan %.2f s)", ns_dir, n,
                 s.used / 2**30, s.cap / 2**30, time.time() - t)

    # -- helpers
    def _warn(s, what, msg, *a):
        t = time.time()
        if t - s.warned.get(what, 0) > 60:
            s.warned[what] = t; log.warning(msg, *a)

    def _push(s, key, e):
        s.seq += 1; e.seq = s.seq
        heapq.heappush(s.heap, (e.epoch, -e.pos, e.seq, key))
        if len(s.heap) > 4 * len(s.index) + 1024:        # drop stale heap items
            s.heap = [(x.epoch, -x.pos, x.seq, k) for k, x in s.index.items()]
            heapq.heapify(s.heap)

    def _nbytes(s, key):
        nb = s.group_bytes.get(get_offload_group_idx(key))
        if nb is None:
            nb = max(s.group_bytes.values()) if s.group_bytes else HDR
        return nb * s.world

    def _ctx_epoch(s, ctx):
        st = ctx.get_state(_Epoch) if ctx is not None else None
        return st.t if st is not None else time.time()

    @staticmethod
    def _is_locked(e):
        return e.pins > 0 or not e.ready

    def _set(s, e, pins=None, ready=None):
        """change an entry's pins / ready state, keeping s.locked (bytes that eviction cannot free) exact"""
        was = s._is_locked(e)
        if pins is not None:
            e.pins = max(0, pins)
        if ready is not None:
            e.ready = ready
        s.locked += (s._is_locked(e) - was) * e.nbytes

    def _drop(s, key, e):
        if s._is_locked(e):
            s.locked -= e.nbytes
        s.index.pop(key, None); s.used -= e.nbytes; s.jan.delete(e.rel)

    def _scan(s):
        """rebuild the index from the rank dirs: a key counts only when every rank has the same file name; stale
        temp files, incomplete sets and superseded generations are deleted"""
        seen = {}                                        # rel -> [ranks, bytes, mtime]
        for r in range(s.world):
            rd = os.path.join(s.ns_dir, f"r{r}")
            try:
                subs = list(os.scandir(rd))
            except OSError:
                continue
            for sub in subs:
                if not sub.is_dir():
                    continue
                for f in os.scandir(sub.path):
                    if ".tmp" in f.name:
                        try:
                            os.unlink(f.path)
                        except OSError:
                            pass
                        continue
                    if not f.name.endswith(".kv"):
                        continue
                    try:
                        st = f.stat()
                    except OSError:
                        continue
                    v = seen.setdefault(f"{sub.name}/{f.name}", [0, 0, st.st_mtime])
                    v[0] += 1; v[1] += st.st_size; v[2] = min(v[2], st.st_mtime)
        best = {}
        for rel, (nr, nb, mt) in seen.items():
            p = parse_name(rel.split("/", 1)[1])
            if p is None:
                continue
            key, pos, gen = p
            if nr != s.world:
                s.jan.delete(rel); continue
            old = best.get(key)
            if old is not None:
                if old[3] >= gen:
                    s.jan.delete(rel); continue
                s.jan.delete(old[0])
            best[key] = (rel, nb, mt, gen, pos)
        for key, (rel, nb, mt, gen, pos) in best.items():
            e = _Entry(rel, nb, mt, pos, True, 0)
            s.index[key] = e; s.used += nb; s._push(key, e)
        return len(best)

    def _disk_room(s):
        """bytes the disk can still take for us: free space minus the reserve (statvfs, cached 2 s)"""
        t = time.time()
        if s.free_b is None or t - s.free_t > 2.0:
            try:
                st = os.statvfs(s.ns_dir); s.free_b = st.f_bavail * st.f_frsize
            except OSError:
                s.free_b = 0
            s.free_t = t
        return s.free_b - s.reserve

    def _fits(s, need, freed=0):
        return s.used + need <= s.cap and s._disk_room() + freed >= need

    def _evict(s, need):
        """evict (oldest epoch first, deepest chunk first inside an epoch) until `need` more bytes fit the cap and the
        disk's room; pinned (in-flight load) and pending (in-flight store) entries are never evicted. Returns
        (evicted keys, bytes freed); the janitor deletes the files later, so the freed bytes count as room already."""
        out = []; keep = []; freed = 0
        deficit = max(s.used + need - s.cap, need - s._disk_room(), 0)
        while s.heap and freed < deficit:
            ep, npos, seq, key = heapq.heappop(s.heap)
            e = s.index.get(key)
            if e is None or e.seq != seq:
                continue                                 # stale heap item
            if e.pins or not e.ready:
                keep.append((ep, npos, seq, key)); continue
            s._drop(key, e); out.append(key); freed += e.nbytes
        for it in keep:
            heapq.heappush(s.heap, it)
        s.stats["evicted"] += len(out)
        return out, freed

    def touch(s, key, t):
        """a newer request uses this chunk (e.g. through the GPU prefix cache): it ages from t on"""
        e = s.index.get(key)
        if e is not None and e.ready and t > e.epoch:
            e.epoch = t; s._push(key, e); s.jan.touch(e.rel, t)

    # -- OffloadingManager
    def lookup(s, key, req_context):
        if s.disabled:
            return LookupResult.MISS
        e = s.index.get(key)
        return LookupResult.HIT if e is not None and e.ready else LookupResult.MISS

    def prepare_load(s, keys, req_context):
        t = s._ctx_epoch(req_context); ent = []; seen = set()
        for key in keys:
            e = s.index.get(key)
            if e is None:                                # cannot happen inside one step; fail the file, not the engine
                ent.append((key, rel_name(key, 0, "gone"))); continue
            ent.append((key, e.rel))
            if key in seen:
                continue
            seen.add(key); s._set(e, pins=e.pins + 1)
            if t > e.epoch:
                e.epoch = t; s._push(key, e); s.jan.touch(e.rel, t)
        s.stats["loads"] += 1; s.stats["hits"] += len(seen)
        return SSDLoadStoreSpec(ent, t)

    def complete_load(s, keys, req_context):
        for key in set(keys):
            e = s.index.get(key)
            if e is not None and e.pins:
                s._set(e, pins=e.pins - 1)

    def prepare_store(s, keys, req_context, *, trigger):
        t = s._ctx_epoch(req_context)
        new = [] if s.disabled else [k for k in dict.fromkeys(keys) if k not in s.index]
        if not new:
            return PrepareStoreOutput(keys_to_store=[], store_spec=SSDLoadStoreSpec([], t), evicted_keys=[])
        need = sum(s._nbytes(k) for k in new)
        evictable = s.used - s.locked
        if s.locked + need > s.cap or need > s._disk_room() + evictable:
            evicted, freed = [], 0                       # cannot fit even with every unlocked chunk gone: evict nothing
        else:
            evicted, freed = s._evict(need)
        if not s._fits(need, freed):
            # all-or-nothing: a partial store would keep the full-attention chunks of a range without its SWA tail
            s.stats["skipped_full"] += 1
            s._warn("full", "Ergo KV_SSD: no room for %d chunks (%.2f GiB used, cap %.1f GiB, free %.1f GiB): not stored",
                    len(new), s.used / 2**30, s.cap / 2**30, max(0, s._disk_room()) / 2**30)
            return PrepareStoreOutput(keys_to_store=[], store_spec=SSDLoadStoreSpec([], t), evicted_keys=evicted)
        ent = []
        for k in new:
            pos = req_context.get_offload_key_position(k) if req_context is not None else None
            s.ngen += 1
            rel = rel_name(k, pos or 0, f"{s.gen0}{s.ngen:06x}")
            e = _Entry(rel, s._nbytes(k), t, pos or 0, False, 0); e.pins = 1
            s.index[k] = e; s.used += e.nbytes; s.locked += e.nbytes; ent.append((k, rel))
        return PrepareStoreOutput(keys_to_store=new, store_spec=SSDLoadStoreSpec(ent, t), evicted_keys=evicted)

    def complete_store(s, keys, req_context, *, trigger, success=True):
        for k in dict.fromkeys(keys):
            e = s.index.get(k)
            if e is None or e.ready:
                continue
            if success:
                s._set(e, pins=e.pins - 1, ready=True); s._push(k, e); s.stats["stores"] += 1
            else:
                s._drop(k, e); s.stats["store_fail"] += 1

    def on_new_request(s, req_context):
        req_context.set_state(_Epoch(time.time()))
        return RequestOffloadingContext()

    def on_schedule_end(s, context):
        t = time.time()
        if s.disabled or t - s.q_t < 2.0:
            return
        s.q_t = t
        qd = os.path.join(s.ns_dir, "quarantine")
        try:
            names = [f.name for f in os.scandir(qd)]
        except OSError:
            return
        for name in names:
            rel = name.replace("_", "/", 1)
            p = parse_name(rel.split("/", 1)[-1])
            done = True
            if p is not None:
                e = s.index.get(p[0])
                if e is not None and e.rel == rel:
                    if e.pins:
                        done = False
                    else:
                        s._drop(p[0], e); s.stats["quarantined"] += 1
                        log.warning("Ergo KV_SSD: dropped unreadable chunk %s", rel)
            if done:
                try:
                    os.unlink(os.path.join(qd, name))
                except OSError:
                    pass

    def reset_cache(s):
        if s.keep_on_reset or s.disabled:
            return
        for k, e in list(s.index.items()):
            s._drop(k, e)
        s.heap = []; s.used = 0; s.locked = 0
        log.info("Ergo KV_SSD: cache reset, every chunk file deleted")

    def shutdown(s):
        s.jan.flush(5.0); s.jan.q.put(("stop", None, None))
        try:
            s.lockf.close()                              # releases the flock
        except Exception:
            pass


# ------------------------------------------------------------------------------------------------- worker (each rank)
class SSDWorker(OffloadingWorker):
    """GPU <-> file transfers of one TP rank. Stores and loads run on separate thread pools (a store backlog never
    queues a load). submit_* never fail; a failed file fails its job (TransferResult.success False)."""

    def __init__(s, ns_dir, rank, copier, group_fps, threads=8, direct=True, crc=True):
        s.dir = os.path.join(ns_dir, f"r{rank}"); s.qdir = os.path.join(ns_dir, "quarantine")
        s.rank = rank; s.cp = copier; s.fps = group_fps; s.direct = direct; s.crc = crc
        s.tls = threading.local(); s.jobs = {}; s.mk = set(); s.nerr = 0; s.err_t = 0.0
        init = getattr(copier, "thread_init", None)
        s.load_pool = ThreadPoolExecutor(max_workers=max(1, threads), thread_name_prefix="ergo-kvssd-ld",
                                         initializer=init)
        s.store_pool = ThreadPoolExecutor(max_workers=max(1, threads // 2), thread_name_prefix="ergo-kvssd-st",
                                          initializer=init)
        os.makedirs(s.dir, exist_ok=True)

    def _buf(s, n):
        """this thread's aligned bounce buffer of >= n bytes: (numpy view, address)"""
        b = getattr(s.tls, "b", None)
        if b is None or b[1] < n:
            cap = 1 << max(20, (int(n) - 1).bit_length())
            t = s.cp.alloc(cap + ALIGN)
            a = t.numpy(); off = (-a.ctypes.data) % ALIGN
            b = s.tls.b = (t, cap, a[off:off + cap])
        v = b[2]
        return v, v.ctypes.data

    def _files(s, device_ptrs, spec):
        out = []; k = 0
        for g in iter_pointer_groups(device_ptrs, 1):
            for i in range(g.n_chunks):
                if k >= len(spec.entries):
                    raise ValueError(f"{len(spec.entries)} files for more chunks than that")
                idx = g.dev_ptr_offset + np.arange(g.n_data_refs, dtype=np.int64) * g.group_size + i
                key, rel = spec.entries[k]; k += 1
                out.append((key, rel, g.group_idx, device_ptrs.ptrs[idx].astype(np.uint64),
                            device_ptrs.sizes[idx].astype(np.uint64)))
        if k != len(spec.entries):
            raise ValueError(f"{len(spec.entries)} files for {k} chunks")
        return out

    def _store_one(s, ev, epoch, key, rel, gi, ptrs, sizes):
        s.cp.wait(ev)
        plen = int(sizes.sum()); tot = _rup(HDR + plen)
        a, base = s._buf(tot)
        offs = HDR + np.concatenate(([0], np.cumsum(sizes[:-1].astype(np.int64)))).astype(np.uint64)
        s.cp.copy(ptrs, np.uint64(base) + offs, sizes, False)
        a[HDR + plen:tot] = 0
        crc = zlib.crc32(a[HDR:HDR + plen]) if s.crc else 0
        h = pack_header(key, gi, plen, len(sizes), crc, F_CRC if s.crc else 0, epoch, s.fps.get(gi, b""))
        a[:len(h)] = np.frombuffer(h, dtype=np.uint8); a[len(h):HDR] = 0
        path = os.path.join(s.dir, rel); d = os.path.dirname(path)
        if d not in s.mk:
            os.makedirs(d, exist_ok=True); s.mk.add(d)
        tmp = f"{path}.tmp{threading.get_ident():x}"
        try:
            write_file(tmp, a[:tot], s.direct)
            os.utime(tmp, (epoch, epoch))
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return tot

    def _load_one(s, ev, key, rel, gi, ptrs, sizes):
        path = os.path.join(s.dir, rel)
        try:
            plen = int(sizes.sum()); tot = _rup(HDR + plen)
            a, base = s._buf(tot)
            n = read_file(path, a[:tot], s.direct)
            if n < HDR + plen:
                raise KVSSDError(f"truncated ({n} < {HDR + plen} bytes)")
            h = unpack_header(a[:HDR])
            if h["key"] != key or h["group"] != gi:
                raise KVSSDError("key/group mismatch")
            if h["payload"] != plen or h["nrefs"] != len(sizes):
                raise KVSSDError(f"layout mismatch ({h['nrefs']} pages / {h['payload']} B, want {len(sizes)} / {plen})")
            if h["fp"] != s.fps.get(gi, b"")[:16].ljust(16, b"\0"):
                raise KVSSDError("fingerprint mismatch (page layout or FP8 k/v scales changed)")
            if s.crc and h["flags"] & F_CRC and zlib.crc32(a[HDR:HDR + plen]) != h["crc"]:
                raise KVSSDError("CRC mismatch")
            offs = HDR + np.concatenate(([0], np.cumsum(sizes[:-1].astype(np.int64)))).astype(np.uint64)
            s.cp.wait(ev)
            s.cp.copy(np.uint64(base) + offs, ptrs, sizes, True)
            return tot
        except Exception as e:
            s._quarantine(rel, e)
            raise

    def _quarantine(s, rel, e):
        s.nerr += 1
        t = time.time()
        if t - s.err_t > 10:
            s.err_t = t
            log.warning("Ergo KV_SSD rank %d: chunk %s not loadable (%s); the request recomputes (%d so far)", s.rank,
                        rel, e, s.nerr)
        try:
            os.makedirs(s.qdir, exist_ok=True)
            open(os.path.join(s.qdir, rel.replace("/", "_", 1)), "a").close()
        except OSError:
            pass

    def _submit(s, job_id, fn, pool, files, *extra):
        ev = s.cp.event()
        futs = [pool.submit(fn, ev, *extra, *f) for f in files]
        s.jobs[job_id] = (futs, time.perf_counter())
        return True

    def submit_store(s, job_id, device_ptrs, dst_spec):
        try:
            files = s._files(device_ptrs, dst_spec)
        except Exception as e:
            log.error("Ergo KV_SSD rank %d: store job %d not built (%s)", s.rank, job_id, e)
            files = None
        if files is None:
            s.jobs[job_id] = (None, time.perf_counter()); return True
        return s._submit(job_id, s._store_one, s.store_pool, files, dst_spec.epoch)

    def submit_load(s, job_id, src_spec, device_ptrs, expedited=False):
        try:
            files = s._files(device_ptrs, src_spec)
        except Exception as e:
            log.error("Ergo KV_SSD rank %d: load job %d not built (%s)", s.rank, job_id, e)
            files = None
        if files is None:
            s.jobs[job_id] = (None, time.perf_counter()); return True
        return s._submit(job_id, s._load_one, s.load_pool, files)

    def get_finished(s):
        out = []
        for job_id, (futs, t0) in list(s.jobs.items()):
            if futs is not None and not all(f.done() for f in futs):
                continue
            ok = futs is not None; nb = 0
            for f in futs or ():
                if f.exception() is not None:
                    ok = False
                else:
                    nb += int(f.result() or 0)
            out.append(TransferResult(job_id=job_id, success=ok, transfer_size=nb,
                                      transfer_time=time.perf_counter() - t0))
            del s.jobs[job_id]
        return out

    def wait(s, job_ids):
        fs = [f for j in job_ids for f in (s.jobs.get(j, (None, 0))[0] or ())]
        if fs:
            _fwait(fs)

    def shutdown(s):
        try:
            s.wait(set(s.jobs))
        finally:
            s.load_pool.shutdown(wait=True); s.store_pool.shutdown(wait=True)


# ------------------------------------------------------------------------------------------------------------ the spec
_CTX = {}          # vllm_config / kv_cache_config of the connector being built (read by ErgoSSDSpec.__init__)


def group_payload_bytes(config, kv_cache_config):
    """kv group id -> file bytes per rank (header + every layer's page of one block, padded to 4 KiB)"""
    out = {}
    for g in config.groups:
        nb = 0
        if kv_cache_config is not None:
            specs = kv_cache_config.kv_cache_groups[g.group_id].kv_cache_specs
            for name in g.layer_names:
                sp = specs[name]
                nb += int(getattr(sp, "unpadded_page_size_bytes", sp.page_size_bytes))
        out[g.group_id] = _rup(HDR + nb * config.cache.blocks_per_chunk)
    return out


def namespace(config, vllm_config, extra, group_bytes):
    """(dir name, fields): every input that decides whether stored bytes can be reused"""
    try:
        import vllm
        ver = vllm.__version__
    except Exception:
        ver = "?"
    cc = getattr(vllm_config, "cache_config", None)
    p = config.parallel
    fields = dict(
        format=FORMAT, model=config.model.name, kv_dtype=config.model.dtype, vllm=ver,
        hash_algo=getattr(cc, "prefix_caching_hash_algo", "?"), hash_seed=os.environ.get("PYTHONHASHSEED"),
        tokens_per_hash=config.cache.tokens_per_hash, blocks_per_chunk=config.cache.blocks_per_chunk,
        groups=[[g.group_id, g.tokens_per_block, list(g.layer_names), g.sliding_window_size_in_chunks]
                for g in config.groups],
        parallel=[p.tp_size, p.pp_size, p.pcp_size, p.dcp_size, p.world_size],
        salt=str(extra.get("ns_salt", "")))
    d = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(str(config.model.name).rstrip("/")) or "model")
    # informational only (not hashed: the scheduler and every worker must agree on the dir; page layout is checked per
    # file through the rank fingerprint)
    fields = dict(fields, file_bytes_per_rank={str(k): v for k, v in sorted(group_bytes.items())})
    return f"{name}-{d}", fields


def group_fingerprints(spec, kv_caches, vllm_config):
    """per offloaded group (index in the offload config): 16-byte digest of this rank's page sizes / row strides /
    dtypes, the resolved KV layout, and the per-tensor FP8 k/v scales of the group's layers (scales live on the layers,
    not in the pages, so a scale change makes stored FP8 bytes mean something else)"""
    ctx = {}
    try:
        ctx = vllm_config.compilation_config.static_forward_context
    except Exception:
        pass
    layout = str(getattr(getattr(vllm_config, "cache_config", None), "kv_cache_layout", None))
    out = {}
    for gi, refs in enumerate(kv_caches.group_data_refs):
        pages = []
        for r in refs:
            t = kv_caches.tensors[r.tensor_idx].tensor
            pages.append([int(r.page_size_bytes), int(t.stride(0)) if t.dim() else 0, str(t.dtype)])
        scales = []
        names = spec.config.groups[gi].layer_names if gi < len(spec.config.groups) else ()
        for n in names:
            layer = ctx.get(n) if hasattr(ctx, "get") else None
            sc = []
            for a in ("_k_scale", "_v_scale"):
                v = getattr(layer, a, None)
                try:
                    sc.append(round(float(v.item() if hasattr(v, "item") else v), 9) if v is not None else None)
                except Exception:
                    sc.append(None)
            scales.append(sc)
        blob = json.dumps(dict(rank=spec.config.parallel.rank, layout=layout, pages=pages, scales=scales),
                          sort_keys=True).encode()
        out[gi] = hashlib.sha256(blob).digest()[:16]
    return out


class ErgoSSDSpec(OffloadingSpec):
    """kv_connector_extra_config: root (dir, default /kvssd), cap_gb, reserve_gb (free space left on the disk),
    threads (load threads per rank; stores get half), o_direct (1), crc (1), ns_salt, keep_on_reset (0)"""

    def __init__(s, config):
        super().__init__(config)
        ex = s.extra_config
        if s.blocks_per_chunk != 1:
            raise ValueError("Ergo KV_SSD stores one GPU block per file (blocks_per_chunk 1)")
        s.vllm_config = _CTX.get("vllm_config"); kc = _CTX.get("kv_cache_config")
        s.root = str(ex.get("root") or "/kvssd")
        s.cap_bytes = int(float(ex.get("cap_gb", 64)) * 2**30)
        s.reserve_bytes = int(float(ex.get("reserve_gb", 20)) * 2**30)
        s.threads = int(ex.get("threads", 8))
        s.direct = bool(int(ex.get("o_direct", 1)))
        s.crc = bool(int(ex.get("crc", 1)))
        s.keep_on_reset = bool(int(ex.get("keep_on_reset", 0)))
        gb = ex.get("group_bytes")
        s.group_bytes = {int(k): int(v) for k, v in gb.items()} if gb else group_payload_bytes(config, kc)
        s.ns, s.fields = namespace(config, s.vllm_config, ex, s.group_bytes)
        s.ns_dir = os.path.join(s.root, s.ns)

    def get_manager(s):
        return SSDManager(s.ns_dir, s.config.parallel.world_size, s.cap_bytes, s.group_bytes, s.reserve_bytes,
                          s.keep_on_reset, s.fields)

    def get_worker(s, kv_caches):
        for t in kv_caches.tensors:
            if t.tensor.dim() != 2 or t.tensor.stride(1) != 1 or t.tensor.stride(0) < t.page_size_bytes:
                raise ValueError("Ergo KV_SSD needs block-compact KV pages (one contiguous page per block and layer)")
        dev = kv_caches.tensors[0].tensor.device if kv_caches.tensors else torch.device("cpu")
        cp = CudaCopier(dev) if dev.type == "cuda" else CpuCopier()
        fps = group_fingerprints(s, kv_caches, s.vllm_config)
        w = SSDWorker(s.ns_dir, s.config.parallel.rank, cp, fps, s.threads, s.direct, s.crc)
        log.info("Ergo KV_SSD rank %d: worker on %s (%d groups, %d load / %d store threads, O_DIRECT %s, CRC %s)",
                 s.config.parallel.rank, w.dir, len(fps), s.threads, max(1, s.threads // 2), s.direct, s.crc)
        return w


# ------------------------------------------------------------------------------------------------------- the connector
def _pool0(f0):
    def get_offloading_group_ids(kv_cache_config):
        return tuple(g for g in f0(kv_cache_config)
                     if getattr(kv_cache_config.kv_cache_groups[g], "pool_id", 0) == 0)
    get_offloading_group_ids._ergo_kvssd = True
    get_offloading_group_ids._orig = f0
    return get_offloading_group_ids


def patch_group_filter():
    """offload only the shared device pool's groups: the native worker sizes every group by kv_cache_config.num_blocks
    (pool 0), and the DSpark draft's private pool (--draft-kv-pool) holds only per-request tails. A prefix-cacheable
    group that is not offloaded bounds loads (OffloadingConnector._bounding_group_ids), so the draft stays correct."""
    f = _ocfg.get_offloading_group_ids
    if getattr(f, "_ergo_kvssd", False):
        return
    g = _pool0(f)
    for m in (_ocfg, _owrk, _oconn):
        if getattr(m, "get_offloading_group_ids", None) is f:
            m.get_offloading_group_ids = g


def draft_reach(kv_cache_config, bounding_group_ids):
    """Tokens a load must leave for recompute because of the groups this connector does not offload (the DSpark draft's
    private pool), or None when there is no such group or one of them is not a context-KV drafter.

    OffloadingConnector._max_loadable_tokens bounds every load at those groups' own GPU hit. A DFlash/DSpark drafter
    (DFlashSlidingWindowManager) hits at h when its blocks in [L - reach, h) are cached, so with none cached (after a
    restart or a prefix-cache reset) the bound is L - reach rounded down to the hit alignment: the last ~32K tokens are
    recomputed and refill the draft window."""
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
    reach = None
    for g in bounding_group_ids:
        mc = kv_cache_config.kv_cache_groups[g].manager_config
        if not issubclass(mc.manager_cls, DFlashSlidingWindowManager):
            return None
        r = int(mc.manager_cls.sliding_window_reach(mc))
        reach = r if reach is None else max(reach, r)
    return reach


def reach_boundaries(f0, reach):
    """replay_boundaries wrapper: every boundary b also gets b - reach.

    The bug this fixes (2026-12-09 live test: cold 122 s, reset, resend 122.8 s with 32 cached tokens): the draft bound
    caps an SSD hit at ~P - reach, and a hit needs the sliding-window layers' 512-token tail ending exactly there. The
    GPU prefix cache, and hence the store trigger (offloading/store_triggers/candidates.py), keeps SWA tails only at
    replay_boundaries (the resend point / full prompt / LMPF lookback points, all within 256 tokens of P), so no stored
    tail ends at or below the bound; the SWA lookup scans down to the first chunks of the prompt and the hit collapses to
    ~0. With b - reach as a boundary too, the tail at P - reach is kept and stored: a resend of the same prompt hits at
    its bound, and a longer next turn (bound P2 - reach > P - reach) hits at P - reach. Cost: the SWA tails of the shifted
    boundaries overlap like the unshifted ones (~P - reach - 256 .. P - reach): about 24 chunks x 3 SWA groups x 516 KiB
    = ~36 MiB per rank (~145 MB on disk) per prompt."""
    @functools.wraps(f0)
    def replay_boundaries(num_prompt_tokens, num_hash_lookahead_tokens=0, *a, **k):
        b = tuple(f0(num_prompt_tokens, num_hash_lookahead_tokens, *a, **k))
        return b + tuple(x - reach for x in b if x - reach > 0)
    replay_boundaries._ergo_kvssd_reach = reach
    replay_boundaries._orig = f0
    return replay_boundaries


def patch_reach_boundaries(reach, mods=None):
    """install reach_boundaries in kv_cache_coordinator (GPU retention: KVCacheCoordinator.cache_blocks) and in the
    offloading store trigger (candidates.py imported the name). Scheduler process only; idempotent."""
    if not reach:
        return False
    if mods is None:
        from vllm.v1.core import kv_cache_coordinator as kcc
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers import candidates as cand
        mods = (kcc, cand)
    done = False
    for m in mods:
        f = getattr(m, "replay_boundaries", None)
        if f is None:
            continue
        if getattr(f, "_ergo_kvssd_reach", None) is not None:
            done = True; continue
        m.replay_boundaries = reach_boundaries(f, reach); done = True
    return done


class ErgoSSDConnector(OffloadingConnector):
    ERGO_LMPFW_OK = True          # ergo_lmpfw.py: binds this connector's step metadata around its windowed prefill

    def __init__(self, vllm_config, role, kv_cache_config):
        patch_group_filter()
        _CTX.update(vllm_config=vllm_config, kv_cache_config=kv_cache_config)
        try:
            super().__init__(vllm_config, role, kv_cache_config)
        finally:
            _CTX.clear()
        self.draft_reach = None
        if self.connector_scheduler is not None:
            try:
                self.draft_reach = draft_reach(kv_cache_config, self._bounding_group_ids)
                if patch_reach_boundaries(self.draft_reach):
                    log.info("Ergo KV_SSD: groups %s bound loads at P - %d tokens: SWA tails kept and stored there too",
                             list(self._bounding_group_ids), self.draft_reach)
            except Exception:
                log.exception("Ergo KV_SSD: draft-bound replay boundaries not installed (SSD hits stay near 0 with "
                              "DSpark after a restart or reset)")
        log.info("Ergo KV_SSD: connector (%s) on, groups %s", role,
                 list(_ocfg.get_offloading_group_ids(kv_cache_config)))

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        out = super().get_num_new_matched_tokens(request, num_computed_tokens)
        try:
            self._touch_prefix(request, num_computed_tokens)
        except Exception:
            if not getattr(self, "_touch_warned", False):
                self._touch_warned = True
                log.exception("Ergo KV_SSD: prefix touch failed (eviction age only; ignored from here)")
        try:
            n = out[0]
            if n is not None and request.num_tokens >= 4096:
                log.info("Ergo KV_SSD: lookup %s: %d tokens, GPU hit %d, SSD hit %d", request.request_id,
                         request.num_tokens, num_computed_tokens, n)
        except Exception:
            pass
        return out

    def _touch_prefix(self, request, num_computed_tokens):
        """The stock connector tells the manager only about chunks past the GPU prefix hit. A prefix that a newer
        request reuses from the GPU cache would keep its old SSD age and could be evicted before that request's newer
        (deeper) chunks, which then become unreachable. Give the GPU-hit chunks this request's epoch (once per
        request and hit length)."""
        if num_computed_tokens <= 0:
            return
        sch = self.connector_scheduler
        st = sch._req_status.get(request.request_id)
        if st is None:
            return
        seen = getattr(self, "_touched", None)
        if seen is None:
            seen = self._touched = {}
        if seen.get(request.request_id, 0) >= num_computed_tokens:
            return
        if len(seen) > 4096:
            seen.clear()
        seen[request.request_id] = num_computed_tokens
        mgr = sch.manager
        ep = st.req_context.get_state(_Epoch)
        t = ep.t if ep is not None else time.time()
        bh = request.block_hashes
        # SSDManager.lock is a no-op (scheduler thread only), and this runs inside the step region anyway
        for gc in sch.config.kv_group_configs:
            k = gc.hashes_per_chunk; n = num_computed_tokens // gc.tokens_per_chunk
            for h in bh[k - 1:n * k:k]:
                mgr.touch(make_offload_key(h, gc.group_idx), t)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return None               # keep the backend's layout (LBNHC): the megakernel / LMPFW caches stay as they are

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config):
        return True               # whole pages this writer produced for the same layout (namespace + fingerprint)
