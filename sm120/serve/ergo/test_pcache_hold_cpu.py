"""CPU tests (no GPU, no server) of the two engine-side changes in ergo_lmpf_engine.py:

1. LOOKBACK: SWA prefix-cache retention vs the ~1/3-turn prefix-cache miss. Uses the REAL vLLM classes of the serving
   image (SlidingWindowManager.reachable_block_mask / find_longest_cache_hit, kv_cache_coordinator.replay_boundaries,
   get_reusable_prefix_length) on a simulated conversation: full attention caches every block, SWA (window 512, 32-token
   blocks) caches only the mask's tails, hit alignment 64 (kv lcm block size of the Ergo server), junction pinning as in
   KVCacheManager.get_computed_blocks. Replays the three logged /v1/messages runs (wcorr_D1-3, prompt lengths from usage)
   with the measured divergence t = 24 tokens before each prompt's end, checks that the STOCK policy reproduces every
   logged hit / miss, and that the patched policy hits at floor(d / 64) * 64 on every turn; then a random sweep.
2. HOLD: the scheduler hook against a mock Scheduler.schedule that follows vLLM's running loop (skips a request while
   current_step < next_decode_eligible_step, token budget, admission of waiting requests).

Run inside the serving image:  docker run --rm --network none -v <dir>:/t:ro --entrypoint python3 <image> -I /t/test_pcache_hold_cpu.py
"""
import os, sys, types, random, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["ERGO_LMPFW"] = "1"
sys.path.insert(0, HERE)
import ergo_lmpf_engine as EG

# ------------------------------------------------------------------------------------------------------------- lookback
from vllm.v1.core import kv_cache_coordinator as KC
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager as SWM

BS, ALIGN, WIN = 32, 64, 512
CFG = SWM.config(sliding_window=WIN)
STOCK_RB = KC.replay_boundaries


class Pool:
    """the BlockPool surface find_longest_cache_hit uses"""
    hash_block_size = BS
    null_block = None

    def __init__(s):
        s.swa = set()

    def get_cached_block(s, h, gids):
        return [h] if h in s.swa else None


def hashes(toks):
    out, h = [], 0
    for i in range(len(toks) // BS):
        h = hash((h, tuple(toks[i * BS:(i + 1) * BS])))
        out.append(h)
    return out


def run_conv(P, t, rb, la=0):
    """P[k] = prompt length of turn k; turn k's prompt = H[:P[k] - t] + V_k (t tokens only turn k has: the volatile
    line + template tail). Returns per-turn hit tokens (hybrid: SWA hit capped by the full-attention hit)."""
    H = list(range(10 ** 7, 10 ** 7 + P[-1] + 10))
    full, pool, hits = set(), Pool(), []
    for k, p in enumerate(P):
        toks = H[:p - t] + [-(k * 1000 + j) - 1 for j in range(t)]
        bh = hashes(toks)
        maxlen = p - 1                                              # get_max_cache_hit_length: last token recomputed
        nf = 0
        while nf < len(bh) and bh[nf] in full and (nf + 1) * BS <= maxlen:
            nf += 1
        full_hit = nf * BS // ALIGN * ALIGN
        _, hit = SWM.find_longest_cache_hit(bh, full_hit, [0], pool, BS, CFG, ALIGN)
        junction = full_hit if hit < full_hit else 0                 # num_new_computed + num_uncached
        hits.append(hit)
        mask = SWM.reachable_block_mask(hit // BS, len(bh), ALIGN, BS, CFG, retention_interval=0,
                                        reachable_boundaries=[*rb(p, la), *([junction] if junction else [])])
        for i, keep in enumerate(mask if mask is not None else [True] * (len(bh) - hit // BS)):
            if keep:
                pool.swa.add(bh[hit // BS + i])
        full.update(bh)
    return hits


# wcorr_D1-3 (gates/wcorr_D*.json, 2026-12-05): usage.input_tokens and /metrics hit rate per turn
LOGGED = {
    "D1": ([7091, 8685, 11733, 12588, 15244, 16602], [0.0, 0.811, 0.736, 0.686, 0.823, 0.756]),
    "D2": ([7266, 8871, 11960, 12771, 15322, 16533], [0.0, 0.815, 0.738, 0.932, 0.831, 0.925]),
    "D3": ([7068, 8579, 11590, 12401, 14984, 16226], [0.0, 0.821, 0.607, 0.686, 0.824, 0.761]),
}
T_DIV = 24      # measured with the real tokenizer + chat_template.jinja: "\n\n<total_tokens>N tokens left</total_tokens>"
                # + "<ctrl100>\nAssistant<ctrl0><ctrl1>" end the turn-k prompt; turn k+1 has "<ctrl100>..." right after the text


def test_lookback():
    patched = EG.lookback_boundaries(STOCK_RB, R=256, step=32)
    assert patched(1000, 0)[:2] == STOCK_RB(1000, 0) and patched(1000, 0)[2:] == tuple(range(968, 743, -32))
    assert patched(100, 0)[2:] == (68, 36) and patched(40, 0)[2:] == () and patched(10, 0)[2:] == ()
    nmiss = 0
    for name, (P, rate) in LOGGED.items():
        obs = [round(r * p) for r, p in zip(rate, P)]
        stock = run_conv(P, T_DIV, STOCK_RB)
        for k in range(len(P)):
            assert abs(stock[k] - obs[k]) <= ALIGN, (name, k, stock[k], obs[k])   # hit_rate rounded to 3 decimals
        miss = [k for k in range(1, len(P)) if stock[k] < (P[k - 1] - T_DIV) // ALIGN * ALIGN]
        nmiss += len(miss)
        fixed = run_conv(P, T_DIV, patched)
        want = [0] + [(P[k - 1] - T_DIV) // ALIGN * ALIGN for k in range(1, len(P))]
        assert fixed == want, (name, fixed, want)
        print(f"lookback {name}: logged hit tokens {obs}\n            stock sim {stock} (misses at turns {miss})"
              f"\n            patched   {fixed}")
    assert nmiss == 5, nmiss                                       # 5 of 15 logged turn transitions missed
    # random sweep: any prompt lengths, divergence t in [0, 256], lookahead 0 / 3
    rnd = random.Random(0); n = bad_s = bad_p = 0
    for _ in range(300):
        t = rnd.randint(0, 256); la = rnd.choice([0, 3])
        P = [rnd.randint(1000, 4000)]
        for _ in range(5):
            P.append(P[-1] + rnd.randint(300, 3000))
        want = [0] + [max(0, min(P[k - 1] - t, P[k] - 1)) // ALIGN * ALIGN for k in range(1, len(P))]
        s, f = run_conv(P, t, lambda p, l: STOCK_RB(p, la)), run_conv(P, t, lambda p, l: patched(p, la))
        n += len(P) - 1; bad_s += sum(a < b for a, b in zip(s[1:], want[1:])); bad_p += sum(a < b for a, b in zip(f[1:], want[1:]))
    assert bad_p == 0, bad_p
    print(f"lookback random: {n} turn transitions (t 0-256): stock misses {bad_s} ({bad_s / n:.0%}), patched misses {bad_p}")
    # cost: SWA blocks kept per request (stock vs patched) for a long prompt
    m0 = SWM.reachable_block_mask(0, 4096, ALIGN, BS, CFG, 0, list(STOCK_RB(131072, 0)))
    m1 = SWM.reachable_block_mask(0, 4096, ALIGN, BS, CFG, 0, list(patched(131072, 0)))
    print(f"lookback cost: SWA blocks cached per 128K request {sum(m0)} -> {sum(m1)} (+{sum(m1) - sum(m0)} x 32 tokens)")
    assert sum(m1) - sum(m0) <= 256 // BS + 1


def test_patch_install():
    mod = types.SimpleNamespace(replay_boundaries=STOCK_RB)
    EG.patch_coordinator(mod); f = mod.replay_boundaries
    assert f is not STOCK_RB and f(5000, 0)[:2] == STOCK_RB(5000, 0) and len(f(5000, 0)) == 2 + 8
    EG.patch_coordinator(mod); assert mod.replay_boundaries is f          # idempotent
    print("lookback install OK (8 extra boundaries at the default 256 / 32)")


# ----------------------------------------------------------------------------------------------------------------- hold
def mkreq(rid, prompt, computed, status="RUNNING"):
    return types.SimpleNamespace(request_id=rid, num_computed_tokens=computed, num_prompt_tokens=prompt,
                                 num_tokens=max(prompt, computed + 1), has_encoder_inputs=False, lora_request=None,
                                 pooling_params=None, next_decode_eligible_step=0, num_in_flight_tokens=0,
                                 status=types.SimpleNamespace(name=status))


class Q(list):
    def peek_request(s):
        return s[0]


class MockScheduler:
    """vLLM Scheduler.schedule semantics that matter here: current_step += 1 first; RUNNING loop skips a request while
    current_step < next_decode_eligible_step; decode = 1 token, prefill = min(left, budget); then WAITING admission
    while budget > 0 and len(running) < max_num_running_reqs; asserts as in vLLM."""

    def __init__(s, running, waiting, mnbt=8192):
        s.running, s.waiting, s.skipped_waiting = list(running), Q(waiting), None
        s.max_num_scheduled_tokens = mnbt; s.max_num_running_reqs = 4; s.current_step = 0
        s.scheduler_config = types.SimpleNamespace(max_num_batched_tokens=mnbt)
        s.vllm_config = types.SimpleNamespace(speculative_config=None)
        s.requests = {r.request_id: r for r in running + waiting}

    def _select_waiting_queue_for_scheduling(s):
        return s.waiting

    def schedule(s):
        s.current_step += 1
        budget = s.max_num_scheduled_tokens; nst = {}
        for r in s.running:
            if budget <= 0:
                break
            if s.current_step < r.next_decode_eligible_step:
                continue
            n = min(r.num_prompt_tokens - r.num_computed_tokens, budget) if r.num_computed_tokens < r.num_prompt_tokens else 1
            nst[r.request_id] = n; budget -= n
        while s.waiting and budget > 0 and len(s.running) < s.max_num_running_reqs:
            r = s.waiting.pop(0); r.status.name = "RUNNING"; s.running.append(r)
            n = min(r.num_prompt_tokens - r.num_computed_tokens, budget); nst[r.request_id] = n; budget -= n
        assert sum(nst.values()) <= s.max_num_scheduled_tokens and len(s.running) <= s.max_num_running_reqs
        for rid, n in nst.items():
            s.requests[rid].num_computed_tokens += n
        return types.SimpleNamespace(num_scheduled_tokens=nst, scheduled_spec_decode_tokens={})


def hooked(running, waiting, hold, hold_max=120.0):
    EG.ON = True
    os.environ["ERGO_LMPFW_HOLD"] = str(hold); EG.HOLD = EG.Knob('ERGO_LMPFW_HOLD', '0', '/nonexistent', int)
    EG.MIN_NEW = EG.Knob('ERGO_LMPFW_MIN_NEW', 256, '/nonexistent', int); EG.HOLD_MAX_S = hold_max
    mod = types.SimpleNamespace(Scheduler=type("S", (MockScheduler,), {}))
    EG.patch_scheduler(mod)
    sch = mod.Scheduler(running, waiting)
    EG._ST.clear(); st = EG._state(sch); st.dead = False; st.ready = lambda: 32768; st.kv_cap = lambda sched, r, w: w
    return sch, st


def test_hold():
    # B decoding, A (64K) arrives. Before: no window for A at all (mixed 8K chunks with B's decode).
    B = mkreq("B", 3000, 3100); A = mkreq("A", 65536, 0, "WAITING")
    sch, st = hooked([B], [A], hold=0)
    out = sch.schedule()
    assert out.num_scheduled_tokens == {"B": 1, "A": 8191} and out.ergo_lmpfw is None
    # HOLD=1: A gets the full 32K window alone, B skipped for that call only, its gate restored
    B = mkreq("B", 3000, 3100); A = mkreq("A", 65536, 0, "WAITING")
    sch, st = hooked([B], [A], hold=1)
    out = sch.schedule()
    assert out.num_scheduled_tokens == {"A": 32768}, out.num_scheduled_tokens
    assert out.ergo_lmpfw["m"] == "full" and out.ergo_lmpfw["start"] == 0 and B.next_decode_eligible_step == 0
    assert sch.max_num_scheduled_tokens == 8192 and sch.max_num_running_reqs == 4
    out = sch.schedule()                                           # window 2: A running + prefilling, B still held
    assert out.num_scheduled_tokens == {"A": 32768} and out.ergo_lmpfw["last"] and B.next_decode_eligible_step == 0
    out = sch.schedule()                                           # both decode again
    assert out.num_scheduled_tokens == {"B": 1, "A": 1} and out.ergo_lmpfw is None
    assert st.n["held_steps"] == 2 and st.n["grants"] == 2
    # a short new request C while A prefills between windows: waits (window takes the whole budget)
    B = mkreq("B", 3000, 3100); A = mkreq("A", 131072, 32768); C = mkreq("C", 500, 0, "WAITING")
    sch, st = hooked([B, A], [C], hold=1)
    out = sch.schedule()
    assert out.num_scheduled_tokens == {"A": 32768} and C.status.name == "WAITING"
    # two prefilling requests: no window (as before)
    D = mkreq("D", 20000, 8192)
    sch, st = hooked([A, D], [], hold=1)
    out = sch.schedule(); assert sum(out.num_scheduled_tokens.values()) == 8192 and st.n["grants"] == 0
    # hold cap: B held longer than HOLD_MAX_S -> A finishes mixed, B decodes every step; cap resets after A's prefill
    B = mkreq("B", 3000, 3100); A = mkreq("A", 65536, 0, "WAITING")
    sch, st = hooked([B], [A], hold=1, hold_max=0.0)
    out = sch.schedule(); assert out.num_scheduled_tokens == {"A": 32768}       # first grant starts the timer
    import time; time.sleep(0.01)
    outs = [sch.schedule() for _ in range(5)]
    assert all(o.num_scheduled_tokens.get("B") == 1 for o in outs) and st.nohold == "A" and st.n["hold_expired"] == 1
    assert A.num_computed_tokens >= A.num_prompt_tokens
    print("hold OK (window granted next to a decoding request, decode gate restored, waiting short request held, "
          "two prefills -> no window, hold cap -> mixed to the end of that prefill)")


def test_grant_unchanged():
    """the existing single-request grant path is unchanged with HOLD off"""
    A = mkreq("A", 65536, 0, "WAITING")
    sch, st = hooked([], [A], hold=0)
    out = sch.schedule(); assert out.num_scheduled_tokens == {"A": 32768} and out.ergo_lmpfw["m"] == "full"
    print("lone-request grant unchanged OK")


if __name__ == "__main__":
    test_lookback(); test_patch_install(); test_grant_unchanged(); test_hold(); print("ALL OK")
