"""CPU tests of the windowed LMPF port (no GPU, no vLLM): pure helpers, slot borrow / return against the real
ergo_nq.SlotPool with mock layers, engine KV cap with a mock KV manager.  python test_lmpfw_cpu.py"""
import os, sys, types, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NQ_HOME", os.path.abspath(f"{HERE}/../../.."))
os.environ["ERGO_LMPFW"] = "1"
sys.path.insert(0, HERE)
import numpy as np, torch
import ergo_lmpfw as LW
import ergo_lmpf_engine as EG


def test_helpers():
    assert LW.split(20000, 8192) == [(0, 8192), (8192, 8192), (16384, 3616)]
    assert LW.split(8192, 8192) == [(0, 8192)]
    assert LW.per_tok(8192, 5) == 8192 * 2 + 8192 * 4 + 5 * 8192 * 2 == 131072
    SB = 5570816
    W, n = LW.size_window(1481, 256, SB, 131072, 8192)
    assert W == 40960 and n <= 1481, (W, n)
    assert LW.need_slots(256, 40960, 131072, SB) == n
    W, n = LW.size_window(600, 256, SB, 131072, 8192)
    assert W == 0 and n == 512, (W, n)                   # < 2 sub-chunks fit: op mode only
    W, _ = LW.size_window(4000, 256, SB, 131072, 8192, wmax=65536)
    assert W == 65536
    res = np.array([[1, 1, 0, 1], [1, 0, 1, 1]], bool); sc = np.array([[5, 1, 9, 3], [2, 9, 0.5, 7]])
    v = LW.leader_victims(res, sc, 3)
    assert v.sum() == 3 and v[0, 1] and v[1, 2] and v[1, 0] and not v[0, 2]
    assert LW.leader_victims(res, sc, 0).sum() == 0
    assert LW.pick_span([1, 0, 0, 1, 0, 0, 0, 1], 3) == 4
    mv = LW.relocation({0: "a", 2: "b", 5: "c"}, [1, 3, 6, 7], 0, 3)
    assert sorted(m[0] for m in mv) == ["a", "b"] and all(not 0 <= m[2] < 3 for m in mv)
    assert LW.relocation({0: "a", 1: "b"}, [2], 0, 2) is None
    print("helpers OK")


def mk_rt(NL=3, NE=16, nslot=40, nhot=6, SB=64):
    """real SlotPool + mock layers (table rows: [level, slot ptr, e])"""
    import ergo_nq as EN
    EN.SLOT_B = SB
    EN.NE = NE; EN.NL = NL; EN.L0 = 1
    dev = torch.device("cpu")
    P = EN.SlotPool(nslot, dev); P.grow(4)
    rt = types.SimpleNamespace(lay={}, dev=dev, pool=P, rank=0, held=False)

    class MB:
        def apply(s):
            pass

    class Ly:
        def __init__(s, L):
            s.L = L; s.slot = {}; s.MB = MB()
            s.rows2 = s.rows(2)
            s.table = s.rows2.clone()

        def rows(s, level, slot_ptr=None, e=None):
            es = torch.arange(NE) if e is None else torch.as_tensor(e).reshape(-1)
            r = torch.zeros(len(es), 3, dtype=torch.int64); r[:, 0] = level; r[:, 2] = es
            if level == 4:
                r[:, 1] = slot_ptr
            return r
    g = np.random.default_rng(0)
    hot = np.zeros((NL, NE), bool)
    for l in range(NL):
        L = 1 + l; ly = Ly(L); rt.lay[L] = ly
        for e in g.choice(NE, nhot, replace=False):
            i = P.free.pop(g.integers(len(P.free))); ly.slot[int(e)] = i
            P.slot(i).fill_(L * 32 + int(e)); ly.table[int(e)] = ly.rows(4, P.ptr(i), int(e))[0]; hot[l, e] = True
    rt.hot = hot; rt.pr = torch.rand(NL, NE); rt.score = torch.from_numpy(g.random((NL, NE))).float()
    X = types.SimpleNamespace(pend=[], subs=[]); X.idle = lambda: True; X._reap = lambda: None
    X.submit = lambda u, d, pace=True: X.subs.append((u, d)); rt.X = X
    rt.lmpf = types.SimpleNamespace(buf=torch.zeros(2, 1, SB, dtype=torch.uint8), n=1, fut=[None, None], half=[None, None],
                                    free_ev=[None, None], st=types.SimpleNamespace(synchronize=lambda: None), stats={})
    return rt, EN


def check_consistent(rt, EN, span=()):
    P = rt.pool; used = {}
    for L, ly in rt.lay.items():
        for e, i in ly.slot.items():
            assert i not in used, ("slot shared", i); used[i] = (L, e)
            assert i not in P.free and i not in span, ("resident slot free / lent", i)
            assert int(ly.table[e, 0]) == 4 and int(ly.table[e, 1]) == P.ptr(i), ("row", L, e)
            assert int(P.slot(i)[0]) == (L * 32 + e) % 256, ("content", L, e)
        for e in range(EN.NE):
            if e not in ly.slot:
                assert int(ly.table[e, 0]) == 2
    assert len(set(P.free)) == len(P.free)
    assert not (set(P.free) & set(span))
    assert len(P.free) + len(used) + len(span) == P.n, (len(P.free), len(used), len(span), P.n)


def test_borrow():
    rt, EN = mk_rt()
    lm = LW.LMW(rt, EN); lm._ar = lambda v, op="max": np.asarray(v, np.int32); lm.ptok = 16; lm.H = 2
    lm.dtype = torch.bfloat16; lm.auxi = {}
    LW.RING = 4
    check_consistent(rt, EN)
    free0 = len(rt.pool.free); res0 = {(L, e) for L, ly in rt.lay.items() for e in ly.slot}
    n = 30                                                    # > free (40 + 4 - 18 = 26): victims needed
    info = lm.borrow(n)
    assert info is not None and info["n"] == n
    span = set(range(info["a"], info["a"] + n))
    assert span <= set(range(rt.pool.base[0], rt.pool.base[0] + 40))
    check_consistent(rt, EN, span)
    res1 = {(L, e) for L, ly in rt.lay.items() for e in ly.slot}
    vic = res0 - res1
    assert len(vic) == info["ev"] == n - free0 + LW.MARGIN or len(res1) == 0, (len(vic), info)
    sc = rt.score.numpy()
    assert max(sc[L - 1, e] for L, e in vic) <= min(sc[L - 1, e] for L, e in res1)   # lowest-score victims
    lm.bwi = info; lm.rebase(info)
    assert lm.flat is not None and rt.lmpf.buf.shape == (2, 4, 64)
    assert rt.lmpf.buf.data_ptr() == rt.pool.ptr(info["a"])
    lm.bind(8)
    assert lm.hb.shape == (8, 2) and lm.rb.dtype == torch.float32
    lm.give_back()
    check_consistent(rt, EN)
    assert len(rt.pool.free) == free0 + len(vic)
    assert not rt.X.subs and lm.resync_due                     # refill deferred to the next non-LMPF step
    lm.resync()
    ups, downs = rt.X.subs[-1]
    assert set(ups) == vic and not downs                       # refill = exactly the victims, layer order
    assert [u[0] for u in ups] == sorted(u[0] for u in ups)
    assert rt.held is False and rt.lmpf.n == 1
    # no victims needed: a small borrow
    info = lm.borrow(8)
    assert info["ev"] == 0; check_consistent(rt, EN, set(range(info["a"], info["a"] + 8)))
    print(f"borrow OK (span {n}: {len(vic)} victims, {sum(1 for _ in span)} lent; relocations consistent)")


def test_engine_kvcap():
    class Mgr:
        def __init__(s):
            s.req_to_blocks = {}
    free = [5000, 50]

    class Co:
        def __init__(s):
            s.single_type_managers = [Mgr(), Mgr()]; s.removed = []

        def remove_skipped_blocks(s, rid, n, num_prompt_tokens=None):
            s.removed.append((rid, n))

        def get_num_blocks_to_allocate_by_pool(s, request_id, num_tokens, num_tokens_main_model, total_computed_tokens, **k):
            for m in s.single_type_managers:
                m.req_to_blocks.setdefault(request_id, [])
            new = num_tokens - total_computed_tokens
            return [new // 16 + 2, new // 1024]                 # shared pool / draft pool, blocks per new tokens
    km = types.SimpleNamespace(coordinator=Co(), max_model_len=1 << 20, empty_kv_cache_blocks=types.SimpleNamespace(blocks=()))
    km._fits_free_blocks = lambda need, wm: all(n <= f for n, f in zip(need, free))
    sched = types.SimpleNamespace(kv_cache_manager=km, num_lookahead_tokens=0, max_num_scheduled_tokens=4096)
    st = EG.State.__new__(EG.State); st.mnbt = 4096; st.n = {}; st.warned = 0
    r = types.SimpleNamespace(request_id="a", num_computed_tokens=0, num_prompt_tokens=100000, num_tokens=100000, num_in_flight_tokens=0)
    assert st.kv_cap(sched, r, 32768) == 32768                  # 32768 / 1024 = 32 <= 50
    free[1] = 20
    assert st.kv_cap(sched, r, 32768) == 20480                  # draft pool caps
    assert all("__ergo_lmpfw_probe__" not in m.req_to_blocks for m in km.coordinator.single_type_managers)
    km.coordinator.single_type_managers[0].req_to_blocks["a"] = [1]; r.num_computed_tokens = 32768
    assert st.kv_cap(sched, r, 16384) == 16384 and km.coordinator.removed[-1] == ("a", 32768)
    free[0] = 100
    assert st.kv_cap(sched, r, 16384) == 4096                   # shared pool: <= 4096 -> no window
    km._fits_free_blocks = None
    assert st.kv_cap(sched, r, 16384) == 4096                   # error -> mnbt
    print("engine kv_cap OK")


def test_engine_grant():
    """full mode: a lone 64K prompt gets a W-token window; input budget raised and restored"""
    r = types.SimpleNamespace(request_id="a", num_computed_tokens=0, num_prompt_tokens=65536, num_tokens=65536,
                              has_encoder_inputs=False, lora_request=None, pooling_params=None,
                              status=types.SimpleNamespace(name="WAITING"))

    class Q(list):
        def peek_request(s):
            return s[0]
    sc = types.SimpleNamespace(max_num_batched_tokens=8192)
    sched = types.SimpleNamespace(running=[], waiting=Q([r]), skipped_waiting=None, max_num_scheduled_tokens=8192,
                                  max_num_running_reqs=4, scheduler_config=sc, requests={"a": r},
                                  vllm_config=types.SimpleNamespace(speculative_config=types.SimpleNamespace(max_num_new_slots_for_drafting=8)))
    sched._select_waiting_queue_for_scheduling = lambda: sched.waiting
    st = EG.State.__new__(EG.State); st.mnbt = 8192; st.n = dict(grants=0); st.warned = 0; st.dead = False; st.req = {}
    st.saved = None; st.held = []; st.hold_t = {}; st.nohold = None; st.ready = lambda: 32768; st.kv_cap = lambda sched, r, w: w
    st.pre(sched)
    assert sched.max_num_scheduled_tokens == 32768 and sc.max_num_batched_tokens == 32768 + 8, (sched.max_num_scheduled_tokens, sc.max_num_batched_tokens)
    assert sched.max_num_running_reqs == 1
    st.restore(sched)
    assert sched.max_num_scheduled_tokens == 8192 and sc.max_num_batched_tokens == 8192 and sched.max_num_running_reqs == 4
    print("engine grant OK")


if __name__ == "__main__":
    test_helpers(); test_borrow(); test_engine_kvcap(); test_engine_grant(); print("ALL OK")
