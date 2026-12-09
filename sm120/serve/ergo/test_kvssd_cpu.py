"""CPU tests of KV_SSD (ergo_kvssd.py, ergo_kvssd_hooks.py, the ergo_lmpfw.py connector glue). No GPU, no server: the
"device" KV caches are CPU tensors and the copier is memmove; the file tier, index, eviction and the real vLLM interfaces
(OffloadingConfig, CanonicalKVCaches, resolve_device_pointers, offload keys, the factories) are the serving image's.

  A  round trip of both Ergo KV groups (FP8 global, 64-token blocks; BF16 sliding window, 32-token blocks) on 2 ranks,
     byte-identical after a store, a GPU-cache "eviction", a load, and a simulated restart (new manager = index rebuilt
     from the files); FP8 k/v scale change -> fingerprint mismatch -> miss (load fails, quarantined, dropped)
  B  eviction under the cap: oldest request first, deepest chunk first, pinned / pending entries kept, all-or-nothing
     store when nothing fits, files of every rank deleted, externally deleted files do not matter, a touched (GPU-hit)
     prefix ages like the new request, smaller cap at boot evicts at once, free-space reserve
  C  missing / truncated / corrupt / foreign file = load job fails (no exception), quarantined and dropped; an incomplete
     rank set or a temp leftover is never indexed
  D  flags-off parity: no ERGO_KVSSD -> sitecustomize installs nothing; the planner hook only touches ErgoSSDConnector;
     the group filter keeps pool-0 groups; ergo_lmpfw with the no-op connector = unchanged code path
  E  ergo_lmpfw glue: windowed steps bind the connector once and keep it off during inline sub-chunk samples
  F  factories: the serve_ergo.sh kv-transfer-config resolves to ErgoSSDConnector / ErgoSSDSpec (HMA, layout kept)
  G  draft-bounded restore (2026-12-09 live miss): with the DSpark draft bounding loads at P - 32767, the stock SWA tails
     (all near P) give a ~0 hit after a GPU reset; the connector's reach-shifted replay boundaries make it hit there

Run inside the serving image:
  docker run --rm --network none -v <ergo dir>:/t:ro --entrypoint python3 vllm/vllm-openai:amazon-fmr-ergo -I /t/test_kvssd_cpu.py
"""
import os, sys, time, json, types, shutil, tempfile, subprocess, logging
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
logging.basicConfig(level=logging.WARNING)

import numpy as np
import torch
import ergo_kvssd as K
from vllm.v1.kv_offload.base import (CanonicalKVCacheRef, CanonicalKVCaches, CanonicalKVCacheTensor, GPULoadStoreSpec,
                                     LookupResult, ReqContext, StoreTrigger, make_offload_key)
from vllm.v1.kv_offload.config import (OffloadingCacheConfig, OffloadingConfig, OffloadingGroupConfig,
                                       OffloadingModelConfig, OffloadingParallelConfig)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

ON = StoreTrigger.ON_COMPUTE
WORLD = 2
NL = 4                                   # layers per group (Ergo: 16 per group, 3 SWA groups + 1 global)
NB = 24                                  # device blocks per layer
G_FULL, G_SWA = 3, 0                     # kv cache group ids (global FP8 / sliding-window BF16)
PAGE_FULL = 64 * 2 * 128 * 2             # 64 tokens x 2 KV heads/rank x 128 x K,V x 1 B (FP8)   = 32 KiB
PAGE_SWA = 32 * 2 * 128 * 2 * 2          # 32 tokens x 2 KV heads/rank x 128 x K,V x 2 B (BF16)  = 32 KiB


def cfg(rank, extra):
    groups = (OffloadingGroupConfig(tokens_per_block=32, layer_names=tuple(f"swa.{i}" for i in range(NL)),
                                    group_id=G_SWA, sliding_window_size_in_chunks=17),
              OffloadingGroupConfig(tokens_per_block=64, layer_names=tuple(f"glob.{i}" for i in range(NL)),
                                    group_id=G_FULL, sliding_window_size_in_chunks=None))
    return OffloadingConfig(
        groups=groups, worker_kv_bytes_per_block=NL * (PAGE_FULL + PAGE_SWA), enable_kv_cache_events=False,
        extra_config=extra, engine_id="t", model=OffloadingModelConfig(name="/nqart/model", dtype="fp8"),
        cache=OffloadingCacheConfig(tokens_per_hash=32, blocks_per_chunk=1),
        parallel=OffloadingParallelConfig(rank=rank, world_size=WORLD, local_world_size=WORLD, tp_size=WORLD, pp_size=1,
                                          pcp_size=1, dcp_size=1, data_parallel_index=0, data_parallel_size=1,
                                          data_parallel_rank_local=None, is_parallelism_agnostic=False))


def vcfg(kscale=0.5, vscale=0.25):
    ctx = {f"glob.{i}": types.SimpleNamespace(_k_scale=torch.tensor(kscale), _v_scale=torch.tensor(vscale))
           for i in range(NL)}
    ctx.update({f"swa.{i}": types.SimpleNamespace(_k_scale=torch.tensor(1.0), _v_scale=torch.tensor(1.0))
                for i in range(NL)})
    return types.SimpleNamespace(compilation_config=types.SimpleNamespace(static_forward_context=ctx),
                                 cache_config=types.SimpleNamespace(kv_cache_layout="LBNHC",
                                                                    prefix_caching_hash_algo="sha256"))


GB = {G_SWA: K._rup(K.HDR + NL * PAGE_SWA), G_FULL: K._rup(K.HDR + NL * PAGE_FULL)}


def spec(root, rank, cap_gb=1.0, scales=(0.5, 0.25), **kw):
    ex = dict(root=root, cap_gb=cap_gb, reserve_gb=0, threads=4, group_bytes=GB, ns_salt="test")
    ex.update(kw)
    K._CTX.update(vllm_config=vcfg(*scales))
    try:
        return K.ErgoSSDSpec(cfg(rank, ex))
    finally:
        K._CTX.clear()


class Dev:
    """one rank's fake device KV: per layer a (NB, page) byte tensor; FP8 / BF16 dtypes as in the server"""
    def __init__(s, seed):
        g = torch.Generator().manual_seed(seed)
        s.full = [torch.randint(0, 256, (NB, PAGE_FULL), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
                  for _ in range(NL)]
        s.swa = [torch.randint(0, 256, (NB, PAGE_SWA), dtype=torch.uint8, generator=g).view(torch.bfloat16)
                 for _ in range(NL)]
        t = [x.view(torch.int8) for x in s.swa] + [x.view(torch.int8) for x in s.full]
        s.kv = CanonicalKVCaches(
            [CanonicalKVCacheTensor(x, x.shape[1]) for x in t],
            [[CanonicalKVCacheRef(i, PAGE_SWA) for i in range(NL)],
             [CanonicalKVCacheRef(NL + i, PAGE_FULL) for i in range(NL)]])

    def page(s, g, layer, b):
        x = s.swa[layer] if g == G_SWA else s.full[layer]
        return x[b].view(torch.uint8).clone()


def keys_for(tag, n, g):
    import hashlib
    return [make_offload_key(hashlib.sha256(f"{tag}-{i}".encode()).digest(), g) for i in range(n)]


def ctx_for(rid, keys_pos, epoch=None):
    c = ReqContext(req_id=rid)
    for k, p in keys_pos:
        c.set_offload_key_position(k, p)
    if epoch is not None:
        c.set_state(K._Epoch(epoch))
    return c


def run_job(workers, devs, job, swa_blocks, full_blocks, sspec, store):
    """one job on every rank (same spec, each rank its own device), returns per-rank success"""
    out = []
    for w, d in zip(workers, devs):
        g = GPULoadStoreSpec(list(swa_blocks) + list(full_blocks), group_sizes=[len(swa_blocks), len(full_blocks)],
                             block_indices=[0, 0])
        ptrs = resolve_device_pointers(g, d.kv)
        (w.submit_store if store else (lambda j, p, s_: w.submit_load(j, s_, p)))(job, ptrs, sspec)
        w.wait({job})
        res = w.get_finished()
        assert len(res) == 1 and res[0].job_id == job, res
        out.append(res[0].success)
    return out


# ------------------------------------------------------------------------------------------------------------------ A
def test_roundtrip(root):
    sp = [spec(root, r) for r in range(WORLD)]
    mgr = sp[0].get_manager()
    devs = [Dev(1), Dev(2)]
    ws = [sp[r].get_worker(devs[r].kv) for r in range(WORLD)]
    ks = keys_for("swa", 3, G_SWA); kf = keys_for("full", 4, G_FULL)
    pos = [(k, 32 * (i + 1)) for i, k in enumerate(ks)] + [(k, 64 * (i + 1)) for i, k in enumerate(kf)]
    c = ctx_for("A", pos, 1000.0)
    out = mgr.prepare_store(ks + kf, c, trigger=ON)
    assert out.keys_to_store == ks + kf and not out.evicted_keys
    assert all(mgr.lookup(k, c) == LookupResult.MISS for k in ks + kf)       # pending = not loadable
    src_swa, src_full = [5, 9, 2], [1, 7, 3, 11]
    assert run_job(ws, devs, 1, src_swa, src_full, out.store_spec, True) == [True, True]
    mgr.complete_store(ks + kf, c, trigger=ON, success=True)
    assert all(mgr.lookup(k, c) == LookupResult.HIT for k in ks + kf)
    # file sizes = the manager's estimate, mtime = request epoch
    for r in range(WORLD):
        for k in ks + kf:
            p = os.path.join(mgr.ns_dir, f"r{r}", mgr.index[k].rel)
            st = os.stat(p)
            assert st.st_size == GB[K.get_offload_group_idx(k)] and abs(st.st_mtime - 1000.0) < 1, (st.st_size, st.st_mtime)
    # "GPU eviction": load into other blocks, compare every page of every layer on both ranks
    want = [{(g, l, i): d.page(g, l, b) for g, blks in ((G_SWA, src_swa), (G_FULL, src_full))
             for i, b in enumerate(blks) for l in range(NL)} for d in devs]
    dst_swa, dst_full = [20, 21, 22], [12, 13, 14, 15]
    for d in devs:
        for x in d.swa + d.full:
            x.view(torch.uint8)[dst_swa + dst_full] = 0
    c2 = ctx_for("A2", pos, 2000.0)
    ld = mgr.prepare_load(ks + kf, c2)
    assert all(mgr.index[k].pins == 1 for k in ks + kf)
    assert run_job(ws, devs, 2, dst_swa, dst_full, ld, False) == [True, True]
    mgr.complete_load(ks + kf, c2)
    assert all(mgr.index[k].pins == 0 and mgr.index[k].epoch == 2000.0 for k in ks + kf)
    for r, d in enumerate(devs):
        for g, blks in ((G_SWA, dst_swa), (G_FULL, dst_full)):
            for i, b in enumerate(blks):
                for l in range(NL):
                    assert torch.equal(d.page(g, l, b), want[r][(g, l, i)]), (r, g, l, i)
    assert devs[0].full[0].dtype == torch.float8_e4m3fn and devs[0].swa[0].dtype == torch.bfloat16
    mgr.jan.flush()
    # restart: a new manager rebuilds the index from the files; new workers load byte-identical pages
    for w in ws:
        w.shutdown()
    mgr.shutdown()
    sp = [spec(root, r) for r in range(WORLD)]
    mgr = sp[0].get_manager()
    assert sp[0].ns_dir == mgr.ns_dir and len(mgr.index) == 7, len(mgr.index)
    assert mgr.used == 7 * 0 + sum(GB[K.get_offload_group_idx(k)] * WORLD for k in ks + kf)
    assert all(mgr.lookup(k, None) == LookupResult.HIT for k in ks + kf)
    assert abs(mgr.index[kf[0]].epoch - 2000.0) < 1                        # touched by the load (janitor utime)
    assert mgr.index[kf[2]].pos == 192 and mgr.index[ks[1]].pos == 64
    devs2 = [Dev(7), Dev(8)]
    ws = [sp[r].get_worker(devs2[r].kv) for r in range(WORLD)]
    ld = mgr.prepare_load(ks + kf, ctx_for("A3", pos, 3000.0))
    assert run_job(ws, devs2, 3, [0, 1, 2], [3, 4, 5, 6], ld, False) == [True, True]
    for r, d in enumerate(devs2):
        for i, b in enumerate([3, 4, 5, 6]):
            for l in range(NL):
                assert torch.equal(d.page(G_FULL, l, b), want[r][(G_FULL, l, i)])
        for i, b in enumerate([0, 1, 2]):
            for l in range(NL):
                assert torch.equal(d.page(G_SWA, l, b), want[r][(G_SWA, l, i)])
    mgr.complete_load(ks + kf, None)
    for w in ws:
        w.shutdown()
    # FP8 scale change (k_scale 0.5 -> 0.75): same namespace dir, header fingerprint differs -> every load fails, the
    # files are quarantined and dropped from the index; no exception anywhere
    sp3 = [spec(root, r, scales=(0.75, 0.25)) for r in range(WORLD)]
    assert sp3[0].ns_dir == mgr.ns_dir
    ws = [sp3[r].get_worker(devs2[r].kv) for r in range(WORLD)]
    ld = mgr.prepare_load(kf[:1], ctx_for("A4", pos, 4000.0))
    assert run_job(ws, devs2, 4, [], [8], ld, False) == [False, False]
    mgr.complete_load(kf[:1], None)
    mgr.q_t = 0; mgr.on_schedule_end(None)
    assert mgr.lookup(kf[0], None) == LookupResult.MISS and mgr.lookup(kf[1], None) == LookupResult.HIT
    for w in ws:
        w.shutdown()
    mgr.shutdown()
    # a second server on the same dir runs with the tier off and never touches the first one's files
    m1 = spec(root, 0).get_manager()
    n1 = len(m1.index)
    tmpf = os.path.join(m1.ns_dir, "r0", m1.index[kf[1]].rel + ".tmp99")
    open(tmpf, "wb").close()                                   # the first server's in-flight write
    m2 = spec(root, 0).get_manager()
    assert m2.disabled and not m2.index and m2.lookup(kf[1], None) == LookupResult.MISS
    assert m2.prepare_store(keys_for("x", 1, G_FULL), ctx_for("x", [], 1.0), trigger=ON).keys_to_store == []
    m2.reset_cache(); m2.shutdown()
    assert os.path.exists(tmpf) and len(m1.index) == n1 and not m1.disabled
    os.unlink(tmpf); m1.shutdown()
    # the namespace changes with what decides reuse (salt, TP, model) and not with the rank
    assert spec(root, 0, ns_salt="other").ns_dir != mgr.ns_dir and spec(root, 1).ns_dir == mgr.ns_dir
    print("A round trip (FP8 + BF16, 2 ranks, restart, scale change, one server per dir) OK")


# ------------------------------------------------------------------------------------------------------------------ B
def test_eviction(root):
    fb = GB[G_FULL] * WORLD                              # bytes of one full-attention chunk over both ranks
    sp = [spec(root, r, cap_gb=12 * fb / 2**30) for r in range(WORLD)]
    mgr = sp[0].get_manager()
    devs = [Dev(3), Dev(4)]
    ws = [sp[r].get_worker(devs[r].kv) for r in range(WORLD)]

    def store(tag, n, epoch, job):
        ks = keys_for(tag, n, G_FULL)
        c = ctx_for(tag, [(k, 64 * (i + 1)) for i, k in enumerate(ks)], epoch)
        out = mgr.prepare_store(ks, c, trigger=ON)
        if out.keys_to_store:
            assert run_job(ws, devs, job, [], list(range(len(out.keys_to_store))), out.store_spec, True) == [True] * WORLD
            mgr.complete_store(out.keys_to_store, c, trigger=ON, success=True)
        return ks, out

    a, _ = store("a", 8, 100.0, 10)
    rels = {k: mgr.index[k].rel for k in a}
    b, out = store("b", 4, 200.0, 11)
    assert not out.evicted_keys and mgr.used == 12 * fb
    c, out = store("c", 3, 300.0, 12)
    assert out.evicted_keys == [a[7], a[6], a[5]], "oldest request, deepest chunk first"
    assert all(mgr.lookup(k, None) == LookupResult.HIT for k in a[:5] + b + c)
    mgr.jan.flush()
    for k in out.evicted_keys:
        assert not any(os.path.exists(p) for p in mgr.jan.paths(rels[k])), k
    left = [f for r in range(WORLD) for _, _, fs in os.walk(os.path.join(mgr.ns_dir, f"r{r}")) for f in fs]
    assert len(left) == WORLD * 12, len(left)
    # pinned (in-flight load) and touched (GPU-hit prefix of a newer request) chunks survive
    ld = mgr.prepare_load(a[:1], ctx_for("p", [], 50.0))
    mgr.touch(a[1], 400.0)
    os.unlink(os.path.join(mgr.ns_dir, "r1", mgr.index[a[4]].rel))    # externally deleted: eviction must not care
    d, out = store("d", 4, 500.0, 13)
    assert out.evicted_keys == [a[4], a[3], a[2], b[3]], out.evicted_keys
    assert mgr.lookup(a[0], None) == LookupResult.HIT and mgr.lookup(a[1], None) == LookupResult.HIT
    mgr.complete_load(a[:1], None)
    # nothing evictable is big enough: all-or-nothing (no partial range), no exception, nothing evicted
    big = keys_for("big", 13, G_FULL)
    out = mgr.prepare_store(big, ctx_for("big", [], 600.0), trigger=ON)
    assert out.keys_to_store == [] and out.evicted_keys == [] and mgr.stats["skipped_full"] == 1
    # pending stores are never evicted; a failed store drops its entries (and files)
    e1 = keys_for("e", 2, G_FULL)
    out = mgr.prepare_store(e1, ctx_for("e", [], 700.0), trigger=ON)
    assert out.keys_to_store == e1
    out2 = mgr.prepare_store(keys_for("f", 2, G_FULL), ctx_for("f", [], 800.0), trigger=ON)
    assert not set(out2.evicted_keys) & set(e1)
    mgr.complete_store(e1, None, trigger=ON, success=False)
    assert all(mgr.lookup(k, None) == LookupResult.MISS and k not in mgr.index for k in e1)
    mgr.complete_store(e1, None, trigger=ON, success=True)          # late / unknown completions are ignored
    assert mgr.used <= mgr.cap
    assert mgr.locked == sum(e.nbytes for e in mgr.index.values() if e.pins or not e.ready), mgr.locked
    mgr.jan.flush(); mgr.shutdown()
    for w in ws:
        w.shutdown()
    # smaller cap at the next boot: evicted while building the index
    sp = spec(root, 0, cap_gb=5 * fb / 2**30)
    m2 = sp.get_manager()
    assert m2.used <= 5 * fb and len(m2.index) == 5, (m2.used, len(m2.index))
    m2.jan.flush(); m2.shutdown()
    # free-space reserve larger than the disk: nothing is stored, nothing breaks
    sp = spec(root, 0, reserve_gb=1e9)
    m3 = sp.get_manager()
    out = m3.prepare_store(keys_for("g", 1, G_FULL), ctx_for("g", [], 900.0), trigger=ON)
    assert out.keys_to_store == []
    m3.shutdown()
    print("B eviction under the cap (age, depth, pins, pending, touch, all-or-nothing, reserve, reboot) OK")


# ------------------------------------------------------------------------------------------------------------------ C
def test_bad_files(root):
    sp = [spec(root, r) for r in range(WORLD)]
    mgr = sp[0].get_manager()
    devs = [Dev(5), Dev(6)]
    ws = [sp[r].get_worker(devs[r].kv) for r in range(WORLD)]
    kf = keys_for("bad", 5, G_FULL)
    c = ctx_for("bad", [(k, 64 * (i + 1)) for i, k in enumerate(kf)], 100.0)
    out = mgr.prepare_store(kf, c, trigger=ON)
    assert run_job(ws, devs, 20, [], [0, 1, 2, 3, 4], out.store_spec, True) == [True, True]
    mgr.complete_store(kf, c, trigger=ON, success=True)
    p = lambda k, r=0: os.path.join(mgr.ns_dir, f"r{r}", mgr.index[k].rel)
    os.unlink(p(kf[0]))                                              # missing
    with open(p(kf[1]), "r+b") as f:                                 # truncated
        f.truncate(K.HDR + 100)
    with open(p(kf[2]), "r+b") as f:                                 # payload bit flip -> CRC
        f.seek(K.HDR + 12345); x = f.read(1); f.seek(K.HDR + 12345); f.write(bytes([x[0] ^ 1]))
    with open(p(kf[3]), "r+b") as f:                                 # garbage header
        f.write(b"\xff" * 64)
    os.replace(p(kf[4], 1), p(kf[4], 1) + ".x")                      # another chunk's file under this name (rank 1)
    os.link(p(kf[3], 1), p(kf[4], 1))
    for i, k in enumerate(kf):
        ld = mgr.prepare_load([k], ctx_for("l", [], 200.0))
        ok = run_job(ws, devs, 30 + i, [], [10], ld, False)
        assert ok == ([False, True] if i < 4 else [True, False]), (i, ok)
        mgr.complete_load([k], None)
    qn = sorted(os.listdir(os.path.join(mgr.ns_dir, "quarantine")))
    assert len(qn) == 5, qn
    mgr.q_t = 0; mgr.on_schedule_end(None)
    assert all(mgr.lookup(k, None) == LookupResult.MISS for k in kf) and not os.listdir(os.path.join(mgr.ns_dir, "quarantine"))
    # a load job whose spec does not match its blocks fails cleanly
    k2 = keys_for("ok", 1, G_FULL)
    c2 = ctx_for("ok", [(k2[0], 64)], 300.0)
    out = mgr.prepare_store(k2, c2, trigger=ON)
    assert run_job(ws, devs, 40, [], [0], out.store_spec, True) == [True, True]
    mgr.complete_store(k2, c2, trigger=ON, success=True)
    ld = mgr.prepare_load(k2, c2)
    assert run_job(ws, devs, 41, [], [1, 2], ld, False) == [False, False]   # 2 blocks, 1 file: job not built
    mgr.complete_load(k2, c2)
    mgr.jan.flush(); mgr.shutdown()
    for w in ws:
        w.shutdown()
    # boot scan: only complete rank sets count, temp files and incomplete sets are deleted
    rel = K.rel_name(keys_for("half", 1, G_FULL)[0], 64, "0")
    for r in range(WORLD):
        os.makedirs(os.path.dirname(os.path.join(mgr.ns_dir, f"r{r}", rel)), exist_ok=True)
    open(os.path.join(mgr.ns_dir, "r0", rel), "wb").write(b"x" * 4096)              # rank 1 missing
    open(os.path.join(mgr.ns_dir, "r1", rel + ".tmp1f"), "wb").write(b"x" * 4096)   # interrupted write
    m2 = spec(root, 0).get_manager()
    m2.jan.flush()
    assert keys_for("half", 1, G_FULL)[0] not in m2.index and m2.lookup(k2[0], None) == LookupResult.HIT
    assert not os.path.exists(os.path.join(mgr.ns_dir, "r0", rel))
    assert not os.path.exists(os.path.join(mgr.ns_dir, "r1", rel + ".tmp1f"))
    m2.shutdown()
    print("C missing / truncated / corrupt / foreign file = miss, never a crash; scan keeps complete sets only OK")


# ------------------------------------------------------------------------------------------------------------------ D
def test_parity():
    site = os.path.join(HERE, "site")
    probe = ("import sys, importlib; import vllm.v1.core.kv_cache_planning as P; "
             "print(int('ergo_kvssd_hooks' in sys.modules), int(getattr(P._pop_draft_kv_pool_layers, '_ergo_kvssd', False)), "
             "int(any(type(f).__module__ == 'ergo_kvssd_hooks' for f in sys.meta_path)))")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ERGO_")}
    env.update(PYTHONPATH=site, ERGO_NQ_CODE=HERE)
    off = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=300)
    assert off.stdout.split() == ["0", "0", "0"], (off.stdout, off.stderr[-2000:])
    on = subprocess.run([sys.executable, "-c", probe], env=dict(env, ERGO_KVSSD="1"), capture_output=True, text=True,
                        timeout=300)
    assert on.stdout.split() == ["1", "1", "1"], (on.stdout, on.stderr[-2000:])
    # planner hook: our connector passes the NixlConnector-only gate (and meets its consumer check), others do not
    import ergo_kvssd_hooks as H
    import vllm.v1.core.kv_cache_planning as P
    os.environ["ERGO_KVSSD"] = "1"
    H.patch_planning(P)
    from vllm.config.kv_transfer import KVTransferConfig

    def vc(name, loads):
        kt = KVTransferConfig(kv_connector=name, kv_role="kv_both")
        return types.SimpleNamespace(
            kv_transfer_config=kt,
            cache_config=types.SimpleNamespace(draft_kv_pool=True),
            speculative_config=types.SimpleNamespace(method="dspark"),
            scheduler_config=types.SimpleNamespace(disable_hybrid_kv_cache_manager=False, max_num_inflight_kv_loads=loads),
            attention_config=types.SimpleNamespace(hisparse_config=None))
    b = object.__new__(P.DefaultKVCacheConfigBuilder)

    def err(v):
        try:
            P._pop_draft_kv_pool_layers(v, {}, b)
        except Exception as e:
            return f"{type(e).__name__}: {e}"
        return None
    v = vc("ErgoSSDConnector", None)
    e = err(v)
    assert "max-num-inflight-kv-loads" in e and v.kv_transfer_config.kv_connector == "ErgoSSDConnector", e
    e = err(vc("ErgoSSDConnector", 1))
    assert "sliding-window drafter layers" in e, e                     # past both connector checks
    e = err(vc("OffloadingConnector", 1))
    assert e.startswith("NotImplementedError") and "NixlConnector" in e, e
    v = vc(None, None); v.kv_transfer_config = None
    assert "sliding-window drafter layers" in err(v)                   # no connector: stock behaviour
    # group filter: pool-0 groups only, in every module that calls it by name
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import config as C, worker as W
    from vllm.distributed.kv_transfer.kv_connector.v1 import offloading_connector as OC
    K.patch_group_filter(); K.patch_group_filter()
    assert C.get_offloading_group_ids is W.get_offloading_group_ids is OC.get_offloading_group_ids
    kc = types.SimpleNamespace(hisparse_host_num_blocks=None, prefix_cacheable_group_ids=(0, 1, 2, 3, 4),
                               kv_cache_groups=[types.SimpleNamespace(pool_id=p) for p in (0, 0, 0, 0, 1)])
    assert C.get_offloading_group_ids(kc) == (0, 1, 2, 3)
    assert C.get_offloading_group_ids._orig(kc) == (0, 1, 2, 3, 4)
    # ergo_lmpfw with the stock no-op connector: s.kvc stays None, kv_pre is a no-op, inline samples call through
    import ergo_lmpfw as LW
    s = LW.LMW.__new__(LW.LMW); LW.LMW.__init__(s, types.SimpleNamespace(rank=0), types.SimpleNamespace())
    s._off = lambda why: setattr(s, "offwhy", why)
    R = mk_runner(type("KVConnector", (), {})())
    s.setup(R)
    assert s.kvc is None and "decoder stack" in s.offwhy, s.offwhy
    s.kv_pre(None)
    calls = []
    R.sample_tokens = lambda *a: calls.append("sample")
    s.R = R; sample(s, final=False)
    assert calls == ["sample"]
    print("D flags-off parity (site hook, planner gate, group filter, LMPFW no-op connector) OK")


def mk_runner(kvc):
    T = type("GPUModelRunner", (), {}); T.__module__ = "vllm.v1.worker.gpu.model_runner"
    R = T()
    R.kv_connector = kvc; R.model = None
    return R


def sample(s, final):
    import vllm.v1.worker.gpu.model_runner as MR
    P = types.SimpleNamespace(ib=None, meta=None, slots=None)
    so = types.SimpleNamespace(finished_req_ids=set(), num_spec_tokens_to_schedule=0)
    real = MR.ExecuteModelState
    MR.ExecuteModelState = lambda **k: k
    try:
        s.sample_sub(P, None, None, final, so)
    finally:
        MR.ExecuteModelState = real


# ------------------------------------------------------------------------------------------------------------------ E
def test_lmpfw_glue():
    import ergo_lmpfw as LW
    log = []

    class Active:
        def __init__(s):
            s.kv_connector = K.ErgoSSDConnector.__new__(K.ErgoSSDConnector); s.off = False

        def pre_forward(s, so, *a):
            log.append(("pre", so))

        def set_disabled(s, d):
            s.off = d; log.append(("off", d))
    s = LW.LMW.__new__(LW.LMW); LW.LMW.__init__(s, types.SimpleNamespace(rank=0), types.SimpleNamespace())
    act = Active(); R = mk_runner(act)
    s._off = lambda why: setattr(s, "offwhy", why)
    s.setup(R)
    assert s.kvc is act and "decoder stack" in s.offwhy, s.offwhy       # got past the connector check
    s.kv_pre("SO")
    R.sample_tokens = lambda *a: log.append(("sample", act.off))
    s.R = R
    sample(s, final=False); sample(s, final=True)
    assert log == [("pre", "SO"), ("off", True), ("sample", True), ("off", False)], log
    # any other connector still turns LMPFW off
    class Other:
        kv_connector = object()
    s2 = LW.LMW.__new__(LW.LMW); LW.LMW.__init__(s2, types.SimpleNamespace(rank=0), types.SimpleNamespace())
    s2._off = lambda why: setattr(s2, "offwhy", why)
    s2.setup(mk_runner(Other()))
    assert s2.kvc is None and s2.offwhy.startswith("KV connector"), s2.offwhy
    print("E LMPFW windows bind the connector once, inline samples run with it off OK")


# ------------------------------------------------------------------------------------------------------------------ F
def test_factories(root):
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.base import supports_hma
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory
    kx = os.environ.get("KVSSD_KVX")                       # the exact JSON serve_ergo.sh built (host test), if given
    d = json.loads(kx) if kx else dict(
        kv_connector="ErgoSSDConnector", kv_connector_module_path="ergo_kvssd", kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config=dict(spec_name="ErgoSSDSpec", spec_module_path="ergo_kvssd", root="/kvssd", cap_gb=256,
                                       reserve_gb=20, threads=8, o_direct=1, crc=1, ns_salt="Ergo-NQ-serve"))
    kt = KVTransferConfig(**d)
    cls = KVConnectorFactory.get_connector_class(kt)
    assert cls is K.ErgoSSDConnector and supports_hma(cls) and KVConnectorFactory.supports_hma_config(kt)
    assert cls.get_required_kvcache_layout(None) is None and cls.only_restores_canonical_kv(kt)
    assert not cls.requires_piecewise_for_cudagraph(kt.kv_connector_extra_config)
    assert OffloadingSpecFactory.get_spec_cls(kt.kv_connector_extra_config) is K.ErgoSSDSpec
    assert kt.kv_load_failure_policy == "recompute" and kt.is_kv_consumer and kt.is_kv_producer
    # the connector's prefix touch derives the stock offload keys (stride = hashes per chunk)
    sp = spec(root, 0); mgr = sp.get_manager()
    hs = [bytes([i]) * 32 for i in range(8)]
    kf = [make_offload_key(hs[2 * i + 1], G_FULL) for i in range(4)]
    ctx = ctx_for("t", [], 10.0)
    out = mgr.prepare_store(kf, ctx, trigger=ON)
    for k in kf:
        mgr.index[k].ready = True; mgr.index[k].pins = 0
    c = K.ErgoSSDConnector.__new__(K.ErgoSSDConnector)
    st = types.SimpleNamespace(req_context=ctx_for("u", [], 99.0))
    c.connector_scheduler = types.SimpleNamespace(
        _req_status={"u": st}, manager=mgr,
        config=types.SimpleNamespace(kv_group_configs=[types.SimpleNamespace(hashes_per_chunk=2, tokens_per_chunk=64,
                                                                             group_idx=G_FULL)]))
    c._touch_prefix(types.SimpleNamespace(request_id="u", block_hashes=hs), 3 * 64 + 10)
    assert [mgr.index[k].epoch for k in kf] == [99.0, 99.0, 99.0, 10.0]
    mgr.jan.flush(); mgr.shutdown()
    print("F factories (connector / spec / HMA / layout kept / recompute policy), prefix touch keys OK")

# ------------------------------------------------------------------------------------------------------------------ G
def test_draft_bound_restore(root):
    """2026-12-09 live bug: KV_SSD wrote 22 GB but a resend after /reset_prefix_cache recomputed in full (122.8 s vs cold
    122.4 s, 32 cached tokens). Real vLLM pieces of the image: the DSpark draft group (DFlashSlidingWindowManager, window
    32768, private pool, not offloaded) bounds the load (OffloadingConnector._max_loadable_tokens = its GPU hit, which
    with an empty cache is P - reach rounded to the 64-token alignment); the store trigger keeps the 512-token SWA tails
    only at replay_boundaries (candidates._reachable_store_block_mask); the scheduler's lookup
    (OffloadingConnectorScheduler._lookup_complete_chunks) needs a full SWA tail ending at the hit. Stock boundaries
    (+ the Ergo LMPF lookback) are all near P -> hit ~0. With the fix (reach-shifted boundaries installed by the
    connector) the resend hits at the bound, and a longer next turn hits at the previous prompt's bound."""
    import functools
    from vllm.v1.core import kv_cache_coordinator as KCC
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import (DFlashSlidingWindowManager as DFM, FullAttentionManager as FAM,
                                                           SlidingWindowManager as SWM)
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import GroupOffloadConfig, SchedulerOffloadConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers import candidates as CAND
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import OffloadingConnectorScheduler as OCS
    os.environ["ERGO_LMPFW"] = "1"
    import ergo_lmpf_engine as EG
    import hashlib

    P = 227785                                                   # the live test prompt (usage.prompt_tokens)
    BS, ALIGN = 32, 64
    swa_mc, full_mc = SWM.config(sliding_window=512), FAM.config()
    draft_mc = DFM.config(sliding_window=32768, num_speculative_tokens=3)
    kc = types.SimpleNamespace(kv_cache_groups=[types.SimpleNamespace(manager_config=m)
                                                for m in (swa_mc, swa_mc, swa_mc, full_mc, draft_mc)])
    reach = K.draft_reach(kc, (4,))
    assert reach == 32767, reach
    assert K.draft_reach(kc, (3,)) is None and K.draft_reach(kc, ()) is None
    gc_swa = GroupOffloadConfig(group_idx=G_SWA, tokens_per_block=BS, tokens_per_chunk=BS, hashes_per_chunk=1,
                                kv_event_group_spec=None, sliding_window_size_in_chunks=16, block_size=BS,
                                manager_config=swa_mc)
    gc_full = GroupOffloadConfig(group_idx=G_FULL, tokens_per_block=64, tokens_per_chunk=64, hashes_per_chunk=2,
                                 kv_event_group_spec=None, sliding_window_size_in_chunks=None, block_size=64,
                                 manager_config=full_mc)
    oc = SchedulerOffloadConfig(kv_group_configs=(gc_swa, gc_full), blocks_per_chunk=1, tokens_per_hash=BS, num_workers=1,
                                offload_prompt_only=True, supports_partial_tail=False, alignment_tokens=ALIGN,
                                retention_interval=0)

    def block_hashes(n_tokens, tag="p"):
        return [hashlib.sha256(f"{tag}-{i}".encode()).digest() for i in range(n_tokens // BS)]

    def offload_keys(bh):
        return ([make_offload_key(h, G_SWA) for h in bh], [make_offload_key(h, G_FULL) for h in bh[1::2]])

    def draft_bound(bh, n):                                      # = OffloadingConnector._max_loadable_tokens, empty pool
        pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=BS)
        return DFM.find_longest_cache_hit(block_hashes=bh, max_length=n - 1, kv_cache_group_ids=[4], block_pool=pool,
                                          block_size=BS, manager_config=draft_mc, alignment_tokens=ALIGN,
                                          num_request_tokens=n)[1]

    def run(rb, tag):
        """cold prompt P stored -> GPU cache reset -> resend P and a 3000-token longer next turn: SSD hit tokens"""
        mgr = K.SSDManager(os.path.join(root, tag), 1, 2**40, {G_SWA: 4096, G_FULL: 4096})
        bh = block_hashes(P); swa, full = offload_keys(bh)
        mask = CAND._reachable_store_block_mask(oc, gc_swa, 0, len(swa), None, tuple(rb(P, 0)))
        stored = [k for i, k in enumerate(swa) if mask is None or mask[i]] + full
        ctx = ctx_for("cold", [], 1.0)
        mgr.prepare_store(stored, ctx, trigger=ON); mgr.complete_store(stored, ctx, trigger=ON)
        hits = []
        for n in (P, P + 3000):
            bh2 = bh + block_hashes(n - P, "next") if n > P else bh
            swa2, full2 = offload_keys(bh2[:n // BS])
            st = types.SimpleNamespace(config=oc, manager=mgr, _chunks_being_loaded=set(), _mamba_align_size=None,
                                       _events_tracker=types.SimpleNamespace(record_lookup=lambda *a: None),
                                       _full_attention_groups=(1,), _sliding_window_groups=(0,), _lookup_groups=(1, 0))
            st._maximal_prefix_lookup = functools.partial(OCS._maximal_prefix_lookup, st)
            st._sliding_window_lookup = functools.partial(OCS._sliding_window_lookup, st)
            rs = types.SimpleNamespace(num_locally_computed_tokens=0, max_load_tokens=None, req_context=ctx_for("s", []),
                                       req=types.SimpleNamespace(num_tokens=n, block_hashes=bh2, request_id="s"),
                                       group_states=[types.SimpleNamespace(offload_keys=swa2, lookup_hit_end_chunk_idx=0),
                                                     types.SimpleNamespace(offload_keys=full2, lookup_hit_end_chunk_idx=0)])
            bound = draft_bound(bh2, n)
            hits.append((OCS._lookup_complete_chunks(st, rs, bound)[0] or 0, bound))
        mgr.jan.flush(); mgr.shutdown()
        return hits

    want = (P - reach) // ALIGN * ALIGN                          # 195008 (the SWA junction tail the live S run stored)
    prod_rb = EG.lookback_boundaries(KCC.replay_boundaries, 256, 32)     # serve_ergo.sh ERGO_PC_LOOKBACK=256
    (h0, b0), (h1, b1) = run(prod_rb, "stock")
    assert b0 == want, (b0, want)
    assert h0 < 1024 and h1 < 1024, (h0, h1)                     # the bug: bounded at ~195K, no SWA tail there -> ~0
    stock = (h0, h1)
    # the fix: the connector installs reach-shifted boundaries in kv_cache_coordinator and candidates
    mods = (types.SimpleNamespace(replay_boundaries=prod_rb), types.SimpleNamespace(replay_boundaries=prod_rb))
    assert K.patch_reach_boundaries(reach, mods) and K.patch_reach_boundaries(reach, mods)
    rb = mods[1].replay_boundaries
    assert rb._ergo_kvssd_reach == reach and rb._orig is prod_rb                 # idempotent: wrapped once
    assert set(prod_rb(P, 0)) <= set(rb(P, 0)) and (P - reach) in rb(P, 0)
    assert K.patch_reach_boundaries(None, mods) is False
    (h0, b0), (h1, b1) = run(rb, "fixed")
    assert h0 == want, (h0, want)                                # resend: hit at the draft bound, 32.8K recomputed
    assert b1 > want and h1 == want, (h1, b1, want)              # next turn: hit at the previous prompt's bound
    print(f"G draft-bounded SSD restore: stock boundaries hit {stock}, reach-shifted hit {h0} of {P} (resend) / {h1} of "
          f"{P + 3000} (next turn) OK")


if __name__ == "__main__":
    root = tempfile.mkdtemp(prefix="kvssd_test_")
    try:
        test_roundtrip(os.path.join(root, "a"))
        test_eviction(os.path.join(root, "b"))
        test_bad_files(os.path.join(root, "c"))
        test_parity()
        test_lmpfw_glue()
        test_factories(os.path.join(root, "f"))
        test_draft_bound_restore(os.path.join(root, "g"))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("ALL OK")
