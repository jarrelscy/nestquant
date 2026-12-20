# lead: harness, baseline, host-side items, integration (branch cpp/lead)

## Summary

- **Integrated on cpp/lead (committed, not pushed):** moe-b routed-expert kernel (`NQ_MOE_KERNEL=b`), FP8 small-M
  linears (`NQ_FP8_SMALLM=1`), BF16 small-M GEMMs (`NQ_BF16_SMALLM=1`), and three host-side items of mine: the MoE hook
  in one Triton kernel (`NQ_CPP_HOOK=1`), the batched slot policy (`NQ_FLASH_BATCHED_POLICY=1`, ported) and the
  deferred predictor commit (`NQ_FLASH_DEFER_COMMIT=1`). The launcher (`run_spark_dflash2.sh`) turns all six on;
  set one to `0` (`NQ_MOE_KERNEL=` for the MoE kernel) to turn it off. moe-a (`NQ_MOE_KERNEL=a`) is merged too, off:
  it ties moe-b in the server and is not deterministic. Default-off, measured no gain: `NQ_CPP_POLL_US`,
  `NQ_CPP_PIN_SLOTS` (cannot pin in this LXC). Measurement only: `NQ_CPP_EARLY_ROUTER_STATS`.
- **Speed:** decode step median 175.2 -> 149.3 ms (-14.8%), verify pass 148.8 -> 129.2 ms (-13.2%). Routed experts
  70.9 -> 58.5 ms, FP8 36.8 -> 30.5, BF16 18.8 -> 17.6, copies/elementwise/index 5.6 -> 3.6 ms per pass.
- **Quality:** KLD baseline 0.0757 / 0.0802 / 0.0780 (3 boots) vs final 0.0825 / 0.0780, all changed builds mean 0.0806
  (n = 6), within about one run-to-run sd; smoke unchanged (tool-call check failed in all runs, fixed in round 2);
  greedy "5/5 identical" in round 1 compared empty strings and proves nothing (section 3c); real-activation captures confirm the MoE and FP8 kernels (section 5).
- **SparkBench challenge (seeds 43/44):** 0.889 per scenario, TrueScore 85.5, 30.7 min (fixed build 0.842 / 0.835,
  81.0, 51.1 / 48.5 min; readfirst 0.902).
- **Slow passes:** host page migration (compaction), not clocks or kernels. Round 2: fixed by putting the expert
  slot pool in device memory (`NQ_UNIFIED=0`): 0 steps > 220 ms (was 202 of 733), step p50 146.8-148.7 ms (section 3c).
- **Round 2 (2026-12-19 evening, section 3c):** tool-call smoke fixed (launcher chat-template kwargs); boots 11 of 11 without a guard stop (old config: 2 of 3 stopped the same day).
- **Not done:** CUDA graphs (host work per layer), next-layer prefetch step 2 (measured headroom, not implemented),
  layer-major prefill (agent lmpf had not reported a passing gate when this was written).
- **Final state:** the final build is left serving through the official recipe with the memory guard on (section 9).

## 1. Harness (`spark/flash/cpp_e2e/`)

- **`~/cpp/lead/e2e.sh <worktree on Spark> [KEY=VAL ...]`** (symlink to `~/cpp/lead/e2e/e2e.sh`). It takes
  `flock -x ~/cpp/locks/spark.lock` itself for the whole boot -> tests -> teardown, so it is one command. It
  snapshots the worktree (`sm120/`, `spark/flash/`, `streaming/`), stages the dflash2 recipe from the snapshot's
  manifest (no hash pinning; the sha256 of every staged file goes to `rt/staged-receipt.json`), mounts the
  snapshot's `sm120/` and top-level `spark/flash/*.py|*.cu` over the image, boots with the KEY=VAL flags as
  container env, runs the steps, tears down and writes `summary.json`. A boot stopped by the memory guard is
  retried (up to 3). Kernel JIT builds go to `~/cpp/builds/<worktree name>` (`E2E_BUILD=served` uses the served
  `/data/build`).
- Steps (`E2E_STEPS`, default `tps,greedy,stepcorr,smoke,kld,prof`):
  - `tps`: dflash2/tps.py (prose / code / structured, 3 runs at the served temperature 0.7 + 1 greedy each, 512
    tokens, c1).
  - `greedy`: 5 fixed prompts at temperature 0, 256 tokens, two passes in the same server.
  - `stepcorr`: per-step decode time from streamed chunk arrival (4 x 512 tokens, ~750 steps), correlated with a
    100 ms host sampler. The step-time median is the most stable speed number (see section 4).
  - `smoke`: dflash2/smoke.py `--skip needle` (the 60K needle does not fit on this build; README "Context limit").
  - `kld`: the accepted sampled-ahead forced decode (`nq_spark_kld.py` hook, four BF16 confirmation windows,
    8,188 positions, full-vocabulary KL(teacher||student)).
  - `prof`: torch-profiler trace of a 40-token request, broken down per verify pass by `decgroup.py`
    (the 96-token profile with the key-averages dump pushed host memory under the guard line).
  - `hold`: keep serving (SparkBench through a tunnel) until `~/cpp/lead/hold.release`.
- `sampler.py` logs GPU SM clock / power / throttle reasons (nvidia-smi, 100 ms), CPU busy, NVMe read bytes and
  `/proc/vmstat` deltas (reclaim, refaults, compaction, page migration) every 100 ms, and the server container's
  cgroup memory every 1 s.
- **gpu-host `spark/flash/cpp_e2e/e2e_run.sh <worktree> [KEY=VAL ...]`**: rsync worktree + harness, start e2e.sh
  detached, wait, fetch the run dir, fetch and score KLD (`fetch_kld.sh`, `kld_score.py`). Results land in
  `/data/Jarrel/nq-cpp/lead/e2e-results/<label>-<UTC>/`. `compare.py` prints runs side by side.
- KLD transport: the Spark cannot download the BF16 teacher (gated dataset, no token there) and the ssh link
  uploads at <0.2 MB/s, so the teacher stays on gpu-host. The student log-probs are packed to fp16 + zstd on the
  Spark (1.75 GB for four windows, ~6 parallel ranged ssh streams) and scored on gpu-host with the same formula as
  `sampled_ahead_sentinel/score.py`. Checked on the 2026-10-12 capture: fp16 transport changes the window KLD by
  3e-7.

## 2. Baseline (79b7553 as served, served kernel build)

| | baseA | baseB |
|---|---|---|
| tps prose (t=0.7, 3 runs) | 12.98 12.95 12.20 | 14.15 13.51 12.80 |
| tps code | 14.79 12.22 16.23 | 17.77 15.20 15.43 |
| tps structured | 22.24 20.31 21.64 | 26.24 24.79 24.46 |
| step time p10 / p25 / p50 / p75 / p90 (ms) | - | 167.8 / 171.3 / 175.2 / 179.8 / 183.4 |
| verify pass (profile, ms) | - | 148.8 |
| KLD, 4 windows (top-1) | - | 0.0757 (91.0%) |
| greedy, 5 prompts | 5/5 identical across the two passes | 5/5 identical within run and to baseA |
| smoke | - | health, paris, code, speed pass; tool_call fails (known, README) |

baseA lost its profile/smoke/KLD steps to a memory-guard stop during the 96-token profile. The accepted 0.0901 is
the MTP2 build with 2,630 slots; this DFlash2 build (3,161 slots) measures 0.0757.

## 3. Slow passes = host page migration (top investigation)

- The original traces had bimodal verify passes (145 vs 330-400 ms). In slow passes every latency/ALU-bound
  kernel slows by the same factor (1.2 us elementwise kernels -> 5.9 us, nq_moe gate-up 4.5x), bandwidth-bound ones
  hardly move (deep_gemm 1.05x, down 1.35x). The slowdown is uniform over the 42 layers and comes in runs of 3-6
  passes. Side streams and cudaMemcpy traffic are negligible in both kinds of pass.
- Not clocks: SM clock 2480-2550 MHz in every 100 ms sample, no throttle reason, ~50 W.
- Step-level correlation (stepcorr, ~750 steps per run): slow steps coincide with page migration
  (`pgmigrate_success` > 0 in the step's window): corr(step ms, migrations/s) = 0.92 (baseB), 0.68 (leadC),
  0.82 (leadD); CPU, NVMe rate, kswapd reclaim and refaults do not correlate (|r| < 0.03). How often the host
  compacts varies run to run (migration in 10-12% of 100 ms samples in baseB/leadC, 42% during leadD's tps), which
  moves tps by 10-15% between boots of the same build.
- The expert slot pool (25.7 GB, cudaHostAlloc) is an ordinary shared-memory mapping (`/dev/zero (deleted)`,
  `VmPin: 0`), so compaction can migrate pages the GPU is reading; gate-up reads the hot residuals there.
- Tried: `NQ_CPP_DROP_CACHE` (fadvise DONTNEED on the record file every 20 ms): no change in host reclaim,
  refaults or migration (the container's own cgroup reclaims nothing; the churn is host-side). Removed.
  Host tunables (`compaction_proactiveness`, THP defrag, `watermark_boost_factor`) cannot be written from this LXC
  even with sudo (permission denied), so they were not tested.
- Tried: `NQ_CPP_PIN_SLOTS=1` long-term-pins the slot pool with io_uring buffer registration (FOLL_LONGTERM), so
  compaction would skip it. On this Spark it fails with ENOMEM: RLIMIT_MEMLOCK is 8 MiB (soft = hard) in the LXC and
  in the container, and CAP_IPC_LOCK inside the LXC is not CAP_IPC_LOCK in the initial user namespace. The flag is
  kept (off): it logs the failure and serves unpinned; untested where the limit allows it. `/proc/kpageflags` and
  pagemap PFNs are also unreadable here, so which pages migrate could not be observed directly.
- Conclusion: the slow passes are an environment effect of this Spark (host compaction), not a kernel problem; on
  this machine it cannot be fixed from inside the container. Kernel comparisons in this report use clean passes and
  the step-time median, which are insensitive to it.

## 3b. Boot reliability

The memory guard stopped 9 of about 30 boots during the expert-pool fill (host available memory dips to 1.7-3.7 GiB
for a few seconds; successful boots bottom out at 4.1-6 GiB). At the stop, the LXC's page cache outside the pool was
still ~11 GB. e2e.sh retries guard-stopped boots (up to 3); `bench_serve.sh` does too. A tighter container cap
(`NQ_CONTAINER_MEM=36g`, test runs mem36a/b) did not help: one boot bottomed out at 4.14 GiB (just above the kill
line), the other was stopped at 2.04 GiB, so the launcher default (40g) is unchanged. This happens with and without the changes in this branch.

## 3c. Fixes, round 2 (2026-12-19 evening)

**Slow passes: fixed by moving the expert slot pool to device memory (`NQ_UNIFIED=0`, launcher default).**
- Diagnosis: host compaction is proactive (`compact_daemon_migrate_scanned` 25.9 G of 29.8 G scanned;
  `pgmigrate_success` 565 M, `pgmigrate_fail` 1.64 G). In the server process the 25.7 GB slot pool is the only large
  movable region (shmem `/dev/zero` mapping, `VmPin 0`); anonymous memory is 4.7 GB, of which AnonHugePages 0.34 GB,
  so THP (a/b of the task) has little to act on and was not pursued.
- With `NQ_UNIFIED=0` the executor keeps the slots in a CUDA device allocation (driver-owned, not on the LRU, not
  migratable by compaction) and reads each record through 8 pinned staging buffers plus one H2D copy (the
  executor's existing non-unified path; no format, slot or policy change).
- Same day, same sampler, final kernels: host-mapped pool (x0def) steps p10/p25/p50/p75/p90 145.2/149.3/157.7/221.8/
  234.8 ms, 202 of 733 steps > 220 ms, 271 of the 384 steps with migration were slow; device pool (x1unif0)
  140.2/143.0/146.8/150.6/154.7 ms, 0 of 726 steps > 220 ms, 41 steps with migration, none slow. Median step 146.8 ms
  (vs 149.3 ms best host-mapped run): device memory also reads faster.
- Gates (x1unif0): KLD 0.0803 (baseline 0.0757-0.0802); smoke all pass (tool call included, see below).

**Tool-call smoke check: fixed in the launcher.** vLLM's glm45 parser (`Glm47MoeParser`) starts in reasoning state
unless the request's `chat_template_kwargs` say `enable_thinking: false`; a request without kwargs (smoke's second
turn after the tool result) put the whole answer in `reasoning`. With thinking off the launcher now passes
`--default-chat-template-kwargs '{"enable_thinking":false}'` (`NQ_THINKING_OFF_KWARGS=1`). Checked on the live server
(same answer moves to `content`) and in x0def/x1unif0: smoke `all_pass: true` (needle skipped).

**Boot failures: fixed (launcher defaults `NQ_UNIFIED=0`, `NQ_CONTAINER_MEM` 12g, `NQ_CPP_LOAD_NOMMAP=1`,
`NQ_CPP_POOL_PACE=1`).**
- Peak: guard "available" (ZFS `memory_available_bytes`) is free memory minus ~4.1 GiB; it counts page cache as
  used. The kernel does not reclaim page cache while free memory is above its watermarks, so only the container's
  memory cap bounds it. With the old config the container held ~25 GB of "file" pages from mmap-reading the 42
  resident layer files (`torch.load(mmap=True)`); `POSIX_FADV_DONTNEED` does not drop them on this ZFS host
  (`release_loaded_file_cache` changed nothing), and `mincore` reports them as not resident. The pool fill (26 GB)
  then had to reclaim them under the guard: available fell to 1.2-4.9 GiB at the pool allocation.
- Changes: read the layer files with `read()` (`NQ_CPP_LOAD_NOMMAP=1`, same tensors; container page cache at pool
  time 25 GB -> 1-6 GB); device pool, so the 26 GB is not charged to the container and the cap can be 12g
  (anonymous memory peaks at ~9 GB); commit the pool's memory 1 GiB at a time while host reclaim makes progress,
  then free it and allocate the pool (`NQ_CPP_POOL_PACE=1`; available at the pool step 6.7-7.2 GiB instead of a dip).
- Boots (each one exclusive-lock session, no retries, `cpp_e2e/bootloop.sh`):

| config | boots | guard stops | min available (GiB) |
|---|---|---|---|
| host pool, 40g cap, nommap on (greedyU1, same day) | 3 | 2 | 2.02, 0.31, then 4.76 |
| device pool, 16g, no pacing (boot1-2) | 2 | 1 | 4.94, 1.24 |
| device pool, 16g, pacing v1 (pboot1-3) | 3 | 0 | 5.25, 4.52, 4.83 |
| final defaults (qboot1-10 + final2) | 11 | 0 | 5.01-5.46 (median 5.33) |

- Remaining low point: during the first warmup execute (1024-token dummy prefill) the container's anonymous memory
  rises and falls by ~2.5 GB several times, so available reaches 5.0-5.5 GiB for a few seconds. That is above the
  guard's stop rule (below 5 GiB for 15 s) and kill rule (below 4 GiB), but the margin is ~1 GiB. Not chased.
- One mistake on my side: at ~23:20Z I ran a 3-second `docker run --rm` (python import check) on the Spark while
  qboot8 was booting. qboot8 booted normally (min 5.27 GiB).

**Greedy check was vacuous before this round.** `greedy.py` stored `content + "\0" + reasoning_content`. With
thinking off and no kwargs the answer was in the `reasoning` field (not `reasoning_content`), so every earlier
greedy text was the empty string `"\0"` and "5/5 identical" compared empty strings. `greedy.py` now also reads
`reasoning`, and the tool-call fix puts the answer in `content`. With real text, two temperature-0 passes on the same
server diverge after 39-291 characters (final2: 40/196/151/291/39 of ~660-1060). The old host-mapped config shows the
same (greedyU1: 49/172/347/196/79), although that run overlapped with a stray benchmark connection (below). So
temperature-0 output is not repeatable on this stack, with or without the changes; KLD is the quality gate.

**Gates for the final defaults (final2):** KLD 0.0798 (baseline 0.0757-0.0802), top-1 0.907; smoke all pass incl.
tool call (needle skipped); step p10/p25/p50/p75/p90 141.8/144.9/148.7/152.7/155.7 ms, 0 of 733 steps > 220 ms.

**Drafter off, SparkBench challenge (diagnostic only; item 4).** Same build and settings, `NUM_SPEC=0` (launcher:
no `--speculative-config`, KV pool kept at the K=5 size), seeds 43/44, run `cpp-nodrafter-20261219-235522` in
`results_cpp/`. (A first attempt at 23:36Z connected to the wrong server through a stale READY marker; all its rows
were connection errors. It is moved to `results_cpp/invalid/`, and `bench_cpp.sh` now waits for a server started after
it.)

| | drafter off | drafter on (cpp/lead, round 1) | readfirst MTP2 |
|---|---|---|---|
| mean per scenario | **0.926** | 0.889 | 0.902 |
| TrueScore | 91.3 | 85.5 | - |
| wall time, 20 x 2 | 46.3 min | 30.7 min | - |

Paired over the 20 scenarios: drafter off - drafter on = +0.036 (standard error 0.042); drafter off - readfirst =
+0.025 (SE 0.032). Largest moves vs drafter on: CODE-12 0.50 -> 1.00, RR-01 0.50 -> 1.00, VIS-04 0.50 -> 0.81;
down: SAH-03, IFH-02, CODE-13, MSC-02 (-0.13 to -0.17). Without the drafter this build scores at readfirst's level, so
the 0.889 vs 0.902 gap is consistent with the drafter path, but at 2 repeats the difference is within one standard
error and is not established. Decode without the drafter: ~12.5 tok/s in vLLM's throughput log on a long code turn.

## 3d. Drafter quality checks (2026-12-20, round 3)

Question: does drafter-on decode (DFlash2, K=5) lose quality against drafter-off? Sampler/rejection review and
1M-request simulation (cpp/dr-sampler) found it exact; state rollback (cpp/dr-state) exact except the chunk-straddle
indexer bug below; expert residency per row (cpp/dr-nq) no per-row effect. This section is the Spark side.

**Teacher-forced KLD, ABBA (dr-nq's `dr_nq_exposure_ab.sh`, NQ_DR_ROWLOG measurement on, logits kept):**

| run | KLD vs BF16 | top-1 | committed hot-salience coverage | forced-decode tok/s |
|---|---|---|---|---|
| on1 | 0.0847 | 0.904 | 77.2% | 16.1 |
| off1 (`NUM_SPEC=0`) | 0.0790 | 0.907 | 78.3% | 12.2 |
| off2 | 0.0819 | 0.909 | 78.4% | 12.2 |
| on2 | 0.0809 | 0.907 | 77.1% | 16.1 |
| wait1 (on + `NQ_FLASH_WAIT_FOR_UPGRADES=1`) | **0.0668** | 0.914 | 79.7% | 10.6 |

Arm means: on 0.0828, off 0.0805; difference 0.0023, about one boot-to-boot sd (0.0023; round-1 drafter-on boots
0.0780-0.0832). Drafter-on coverage is 1.2 pp lower (fewer I/O seconds per committed token: 2.4 tokens per pass), but
per position dKL does not correlate with dcoverage (r = 0.003). Not a drafter-specific loss beyond noise.

**Row-logit check (dr-state's proposal, `cpp_e2e/rowcompare.py`):** per-position KL between the captured log-softmax
rows of two runs on the same 8,188 teacher positions. on1 vs off1 0.0240 (SE 0.0013); off1 vs off2 0.0255 (0.0011);
on1 vs on2 0.0196 (0.0011). Grouped by verify row index 0..5 the on-vs-off and off-vs-off profiles match
(0.034/0.019/0.020/0.009/0.010/0.005 vs 0.035/0.022/0.022/0.014/0.010/0.006). The 6-row kernel paths (moe-b, FP8/BF16
small-M, 6-query attention) give the same logits as a 1-row decode up to boot-to-boot residency noise; no kernel
bisect was needed.

**Late upgrades are what limits quality (drafter on or off).** Waiting for every wanted upgrade before each pass
(wait1) lowers KLD by 0.018 (paired vs on1, block SE 0.003) for +2.4 pp coverage, at -34% speed. Cheaper waits
(drafter on; flags committed, default off) recover nothing:

| setting | KLD | coverage | step p50 / p90 ms | forced-decode tok/s |
|---|---|---|---|---|
| none (final2 / on1) | 0.0798 / 0.0847 | 77.2% | 148.7 / 155.7 | 16.1 |
| `NQ_FLASH_UPGRADE_WAIT_MS=5` | 0.0770 | 77.0% | 148.9 / 158.6 | 16.0 |
| `=10` | 0.0796 | 77.2% | 149.9 / 163.6 | 15.9 |
| `=20` | 0.0797 | 77.2% | 151.1 / 172.8 | 15.7 |
| `NQ_FLASH_UPGRADE_WAIT_FREE=1` (wait only while the GPU has queued work) | 0.0807 | 77.1% | 149.7 / 159.6 | 16.0 |
| `NQ_FLASH_UPGRADE_WAIT_FREE=2` (~25 ms of free waiting per pass, 10 layers) | 0.0821 | 77.1% | 148.3 / 156.3 | 16.1 |

The budgeted wait is spent at the first layer with reads in flight. With k=2 the GPU-lead wait finds ~25 ms per pass
at no step-time cost, and coverage still does not move: the awaited reads sit behind a saturated SSD queue. The reads that
land late cannot finish within a pass at the SSD's bandwidth, so recovering them costs the full drain. Changing what is
upgraded (slots, predictor, budgets) needs the user's sign-off. Drafter-off coverage from the SparkBench routing log
(46 requests with decode, last 2 s snapshot per request): decode hot-salience coverage 78.4% vs 76.4% drafter on,
per-request median 0.76 vs 0.71.

**`NQ_KPOOL_CHUNK_STRADDLE` gate (dr-state's fix, now default on).** One boot each, tps with the 16.8K-token prompt,
smoke with a 31.2K-token needle, teacher-forced KLD:

| | straddle on (strad1) | control (strad0) |
|---|---|---|
| KLD / top-1 | 0.0802 / 0.9075 | 0.0808 / 0.9040 |
| smoke incl. 31.2K needle, tool call | all pass (needle TTFT 203.5 s) | all pass (208.8 s) |
| tps prose / code / structured (median) | 15.7 / 22.0 / 30.5 | 16.3 / 22.5 / 30.6 |
| 16.8K-token code: TTFT, tok/s | 79.9 s, 20.9; 71.3 s, 22.3 | 77.3 s, 20.8; 73.1 s, 19.1 |
| boot min available | 5.18 GiB | |

Neutral on these checks (the needle passes without it too), as expected for a fix that changes one pool score per
1,019 prompt tokens; merged because the unit test shows it exact and long prompts were affected.

**SparkBench, drafter on vs off, 3 seed pairs (2026-12-20).**

| Scenario | on s43/44 | on s45/46 | on s47/48 | off s43/44 | off s45/46 | off s47/48 | mean off - on |
|---|---|---|---|---|---|---|---|
| AG-07 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | 1.00 | -0.019 |
| AP-01 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | +0.000 |
| CODE-12 | 0.50 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | +0.333 |
| CODE-13 | 1.00 | 0.86 | 0.93 | 0.86 | 1.00 | 0.86 | -0.024 |
| CODE-14 | 0.90 | 0.90 | 1.00 | 1.00 | 0.90 | 1.00 | +0.033 |
| CP-02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| IFH-02 | 1.00 | 1.00 | 0.85 | 0.85 | 0.85 | 0.85 | -0.100 |
| LCH-01 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| MSC-02 | 0.88 | 0.75 | 0.88 | 0.75 | 0.88 | 0.88 | +0.000 |
| PL-02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| RO-01 | 1.00 | 1.00 | 1.00 | 1.00 | 0.75 | 0.75 | -0.167 |
| RO-03 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| RR-01 | 0.50 | 0.50 | 0.50 | 1.00 | 0.50 | 0.00 | +0.000 |
| RR-02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| RR-04 | 1.00 | 0.67 | 0.67 | 1.00 | 0.33 | 1.00 | -0.000 |
| SAH-02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| SAH-03 | 1.00 | 0.50 | 0.00 | 0.83 | 0.50 | 0.33 | +0.055 |
| TUH-10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| VIS-04 | 0.50 | 0.39 | 0.84 | 0.81 | 0.71 | 0.74 | +0.176 |
| VIS-05 | 0.92 | 0.92 | 0.74 | 0.83 | 1.00 | 0.92 | +0.057 |
| **mean** | 0.889 | 0.829 | 0.851 | 0.926 | 0.848 | 0.846 | **+0.017** |

| arm | mean per scenario (s43/44, s45/46, s47/48) | TrueScore | wall time, 20 x 2 |
|---|---|---|---|
| drafter on | 0.889, 0.829, 0.851 (mean 0.856) | 85.5, 80.2, 83.9 | 30.7, 26.8, 28.0 min |
| drafter off (`NUM_SPEC=0`) | 0.926, 0.848, 0.846 (mean 0.874) | 91.3, 85.2, 82.7 | 46.3, 51.6, 51.4 min |

Per scenario, off - on averaged over the 3 seed pairs, then over 20 scenarios: **+0.017, SE 0.022, 95% CI
[-0.029, +0.063]** (t, 19 df). The gap is not established. Where the drafter loses: CODE-12 (+0.33: on 0.50, 0.50,
1.00 vs off 1.00 in all three) and VIS-04 (+0.18); it wins RO-01 (-0.17). Seeds are sent per request (42 + repeat)
and drafter on/off consume them differently, so the pairs are not paired draws (dr-sampler); the scenario is the
unit. Order run: on s45, off s45, off s47, on s47 (ABBA), all on the c4fe29b defaults with the straddle fix off.
Script: `cpp_e2e/bench_drafter_ab.py`; results `/data/Jarrel/nq-flash-sparkbench/dflash2/results_cpp/`.

## 4. Host-side items (`spark/flash/dflash2/runtime.py`, `jt_runtime.py`, `nq_flash_plugin.py`)

- `NQ_CPP_HOOK=1`: decode passes (<= 8 rows) do the MoE input casts (x->fp16, weights->fp16, ids->int64) and the
  routing row (ids, weights, |x|^2, hot, active) in one Triton kernel per layer into a preallocated per-pass buffer
  (no per-layer torch.cat, no per-pass torch.stack), and one D2H for token ids + positions. Unit test (200 random
  cases incl. strided rows, bf16/fp32 weights, int32/int64 ids, fp16-underflow weights): MoE inputs and the
  ids/weights/hot/active fields bit-identical; |x|^2 max rel 2.2e-7 (69% bitwise; fp32 sum order).
  In-server check (`NQ_CPP_HOOK_CHECK=3`, 126 layer calls): all exact fields equal, |x|^2 max rel 2.1e-7.
  Per verify pass: copy kernels 1025 -> 674 calls, 3.95 -> 2.26 ms; elementwise 1.12 -> 0.77 ms; index 0.45 -> 0.30.
- `NQ_FLASH_BATCHED_POLICY=1` (ported from the earlier agent's uncommitted work): the 42 per-layer slot-policy
  objects as one [42, 288] array update. Re-checked here: 3 seeds x 3,000 rows, 0 mismatches in `cur` and EMA state.
- `NQ_FLASH_DEFER_COMMIT=1`: the sampler hook only starts non-blocking copies; the committed-row predictor update
  runs after the drafter's proposal is enqueued (plugin `sample_tokens` hook) or at the next `begin()`. Same rows,
  same next token, same predictor calls.
- Dropped after measuring: `NQ_CPP_MAILBOX_SKIP` (mailbox calls 121 -> 113 per pass, no time change: most layers
  have an op in flight), `NQ_CPP_DROP_CACHE` (section 3).
- CUDA graphs for the verify pass: not done. In clean passes the GPU is 91-93% busy within a pass (8-12 ms/pass of
  small gaps between ~1,000 kernels, none larger than ~0.35 ms/pass in total per gap type) and the step has another
  ~5 ms of idle between passes. A graph could recover most of the ~9 ms in-pass idle (~6%), but every MoE layer
  runs host code (executor poll, prefetch pump, mailbox publication, routing snapshot) that a graph cannot contain;
  restructuring that is larger than the rest of this work and changes when expert upgrades become visible.

- Host-bound now: with the faster kernels (leadE) the GPU is idle 13.5 ms of the 129 ms verify pass (89.6% busy;
  gaps before `nq_mailbox` alone 2.4 ms/pass), and the host is only 0.01-2 ms ahead of the GPU at the moe-b launch
  (p10/p50 of launch-to-start). packet_timing: `runtime.poll` runs ~87 times per decode step at 88 us each = 7.6 ms
  of host time per step inside the layer loop (twice per layer: the MoE hook and the post-layer publication wrapper).
  `NQ_CPP_POLL_US=<us>` rate-limits those per-layer polls (forced polls in dispatch/drain still run). Tested at
  500 us (finP): step p10/p25/p50 142.7/146.2/150.9 ms vs 142.1/145.2/149.3 (leadE) and 144.3/148.1/155.2 (finK);
  profile pass 132.9 ms, 86.2% busy vs 129.2 ms, 89.6%. No gain, so it stays off (code kept, default 0). KLD 0.0782.

Combined (leadC: hook + batched policy + deferred commit): step p50 175.2 -> 168.4 ms (-3.9%), verify pass 148.8
-> 145.2 ms, step period in the profile 179.7 -> 169.8 ms. Greedy 5/5 identical to baseline. KLD 0.0832 (see 6).

## 5. Kernel integration and the end-to-end table

Merged into cpp/lead: cpp/fp8 (721a964, `NQ_FP8_SMALLM`), cpp/bf16 (224be7e, `NQ_BF16_SMALLM`), cpp/moe-b
(11308a6, `NQ_MOE_KERNEL=b`). Their notes moved to `fp8smallm/CPP_NOTES.md`, `spark/flash/bf16_smallm/CPP_NOTES.md`,
`sm120/moeb/CPP_NOTES.md`. The fp8 hook is called from the served `dflash2/nq_flash_plugin.py` (the branch had put it
in the unserved top-level plugin). The recipe stages and mounts the new files (`nq_fp8_smallm.py`, `fp8smallm.cu`,
`bf16_smallm/`, `sm120/moe.py`, `sm120/moeb/`) and passes the flags through; the launcher turns them on by default.
cpp/moe-a (25a5a8c, `NQ_MOE_KERNEL=a`) was merged later (notes `sm120/moe_a_CPP_NOTES.md`; it adds `moe_forward_a`
to `sm120/nqmoe.cu`, existing kernels unchanged; the recipe now also stages `sm120/nqmoe.cu`).

moe-a vs moe-b, in the server (run finA = final defaults with `NQ_MOE_KERNEL=a`, vs leadE/finK with `b`): routed-expert
time per verify pass 58.50 ms (a) vs 58.49 ms (b); verify pass 129.0 vs 129.2 ms; step p10/p50 143.7/151.1 vs
142.1/149.3 (leadE), 142.9/150.6 (finND), 144.3/155.2 (finK) ms; KLD 0.0812; greedy 5/5 identical to baseline. A tie
on speed, so the default stays `b`: it is bitwise deterministic (fixed-order reductions), while moe-a's fused down
accumulates with float atomics.

Real-activation checks (rule 1), from captures in run measM3 (`NQ_FP8_SMALLM_CAPTURE`, `NQ_MOE_CAPTURE`):
- MoE (`cpp_e2e/tests/moe_capture_ab.py`, moe-b's harness and fp64 reference, hot experts from the captured level
  column; all 168 captured decode calls = 4 passes x 42 layers, 42 of 1 row and 126 of 6-7 rows; rows in
  `e2e-results/moecap_ab_rows.jsonl`): mean rel-L2 vs fp64 old 2.91056e-4, moe-a 2.91063e-4, moe-b 2.91045e-4; worst
  max-rel 4.801e-4 / 4.809e-4 / 4.799e-4; moe-b <= old in 86/168 calls, moe-a in 82/168 (differences in the 8th
  digit). Per-call GPU time, median: 6-7 rows old 1178 us, moe-a 1012 us (-14%), moe-b 972 us (-17%); 1 row 363 /
  367 / 354 us.
- FP8 small-M (`fp8smallm/compare_capture.py` with a guard for all-zero references): 477 captured calls (3 per linear,
  M = 1/5/6), new kernel worse than DeepGEMM on max-abs error in 0 of them; outputs recomputed offline equal the ones
  captured in the server; 2 captures had an all-zero reference. Example: layer 9 o_proj M=6 max-abs 3.1e-4 (old) vs
  3.0e-5 (new), bf16-exact fraction 0.078 vs 1.000.
- BF16 small-M: no capture hook exists; covered by the bf16 agent's checks on real weights (its notes) and by the
  end-to-end gates.

All runs: same Spark, same prompts, one boot each. Step time = streamed per-step decode time over ~750 steps
(4 x 512 tokens); pass = verify pass in the profile (clean passes); period = step period in the profile.

| run | changes | step p10/p50/p90 ms | verify pass ms | step period ms | KLD | greedy vs baseline | smoke |
|---|---|---|---|---|---|---|---|
| baseB | none (served) | 167.8 / 175.2 / 183.4 | 148.8 | 179.7 | 0.0757 | (reference) | pass* |
| baseK | none (served), KLD only | - | - | - | 0.0802 | - | - |
| leadC | hook + batched policy + deferred commit | 161.6 / 168.4 / 176.6 | 145.2 | 169.8 | 0.0832 | 5/5 identical | pass* |
| leadD | leadC + fp8 + bf16 small-M | 154.3 / 162.0 / 169.0 | 137.5 | 162.7 | 0.0815 | 5/5 identical | pass* |
| leadE | leadD + moe-b | 142.1 / 149.3 / 156.0 | 129.2 | 152.9 | 0.0825 | 5/5 identical | pass* |

\* health, Paris, is_prime code, prose and code speed pass; tool_call fails in every run including the baseline (the
`glm45` reasoning parser puts the answer in `reasoning_content`, README).

leadE vs baseline: step p50 -14.8% (175.2 -> 149.3 ms), verify pass -13.2% (148.8 -> 129.2 ms). tps at temperature
0.7 is too noisy between boots to rank these (compaction episodes; section 3): prose 12.2-14.2 (baseline) vs
11.3-12.6 (leadE), code 12.2-17.8 vs 15.8-19.6, structured 20.3-26.2 vs 20.0-27.2; greedy runs (one each) prose
11.9/12.9 -> 15.2, code 16.6/17.7 -> 19.3, structured 26.5/25.2 -> 30.7.

Per verify pass (ms, profile of clean passes):

| kernel group | baseB | leadC | leadD | leadE |
|---|---|---|---|---|
| NQ routed experts (gate-up + down) | 46.0 + 24.9 = 70.9 | 45.1 + 24.4 = 69.5 | 47.2 + 24.0 = 71.2 | 58.5 (moe-b) |
| FP8 linears (deep_gemm / fp8_smallm) | 36.8 | 37.0 | 30.0 | 30.5 |
| BF16 GEMMs | 18.8 | 19.0 | 17.7 | 17.6 |
| KDA | 4.2 | 4.3 | 4.4 | 4.5 |
| copies | 4.0 | 2.3 | 2.2 | 2.5 |
| attention | 2.8 | 2.7 | 2.6 | 2.6 |
| mHC | 2.0 | 2.0 | 2.0 | 2.1 |
| elementwise + index | 1.6 | 1.1 | 1.0 | 1.1 |
| mailbox | 0.8 | 0.9 | 1.2 | 1.0 |
| hook kernel | - | 0.6 | 0.3 | 0.5 |
| other | 0.4 | 0.4 | 0.4 | 0.4 |
| **pass (wall)** | **148.8** | **145.2** | **137.5** | **129.2** |
| GPU busy in pass | 91.6% | 92.1% | 93.3% | 89.6% |
| between passes (drafter etc., GPU ms) | 21.4 | 23.2 | 20.4 | 20.3 |

## 6. KLD noise

| run | config | KLD | per window |
|---|---|---|---|
| baseB | baseline | 0.0757 | 0.1062 0.1153 0.0371 0.0442 |
| baseK | baseline | 0.0802 | 0.1179 0.1171 0.0351 0.0508 |
| baseK2 | baseline (all flags explicitly 0, served build) | 0.0780 | 0.1121 0.1172 0.0359 0.0468 |
| leadC | hook + batched policy + deferred commit | 0.0832 | 0.1178 0.1223 0.0403 0.0522 |
| leadD | leadC + fp8 + bf16 | 0.0815 | 0.1156 0.1158 0.0478 0.0468 |
| leadE | leadD + moe-b (= final defaults) | 0.0825 | 0.1106 0.1194 0.0444 0.0555 |
| finK | final defaults | 0.0780 | 0.1119 0.1160 0.0406 0.0434 |
| finP | final + `NQ_CPP_POLL_US=500` | 0.0782 | 0.1170 0.1130 0.0331 0.0498 |
| finND | final without the deferred commit | 0.0799 | 0.1157 0.1183 0.0402 0.0453 |

Baseline mean 0.0780 (sd 0.0023, n = 3); runs with changes mean 0.0806 (sd 0.0022, n = 6); final defaults alone
0.0825 and 0.0780. The difference (+0.0026) is about one run-to-run standard deviation; the deferred commit is not the
cause (finND 0.0799). Which experts happen to be hot depends on load timing (`NQ_FLASH_WAIT_FOR_UPGRADES=0`), which
sets this noise. Greedy outputs and whole-run hit rates / hot-salience coverage do not differ.

## 7. SparkBench (challenge tier, final build)

Served through the official recipe (`recipe.py stage/up`, launcher defaults = all six changes on, memory guard on),
by `cpp_e2e/bench_serve.sh` under the exclusive lock, with the routing stats logged every 2 s; bench driver
`cpp_e2e/bench_cpp.sh` (copy of `bench_challenge_fixed.sh`; `SPARK_BENCH_SEED_PER_REPEAT=42` -> seeds 43/44, 2 repeats,
temperature 0.7, top_p 0.95, thinking off, 64K). Results: `/data/Jarrel/nq-flash-sparkbench/dflash2/results_cpp/`.

| | cpp/lead (s43/44) | fixed build (s43/44) | fixed build (s45/46) | readfirst MTP2 |
|---|---|---|---|---|
| mean per scenario | **0.889** | 0.842 | 0.835 | 0.902 |
| TrueScore | 85.5 | 81.0 | 81.0 | - |
| wall time, 20 x 2 | 30.7 min | 51.1 min | 48.5 min | - |
| median turn latency | 18.5 s | 20.7 s | - | - |

Per-scenario table in the README. Changes vs fixed (s43/44): CODE-12 1.00 -> 0.50, VIS-04 0.81 -> 0.50, AP-01 0.80 ->
0.60; AG-07 0.76 -> 1.00, SAH-03 0.50 -> 1.00, VIS-05 0.47 -> 0.92, CODE-13 0.79 -> 1.00, MSC-02, RR-04, IFH-02,
CODE-14 up. Within the repeat-to-repeat spread seen between the two fixed-build runs.
Decode tok/s seen during the bench: vLLM's 10 s generation-throughput log over intervals with output: mean 16.0,
median 15.4, p90 29.1 tok/s (lower bound: those intervals include prefill and tool round trips). Routing during the
bench (per request, last 2 s snapshot; `e2e-results/bench-cpp/per_request.jsonl`): decode hit rate 55.5%, hot
salience coverage 76.4% token-weighted over 46 requests with decode; per request p10/p50/p90 0.62/0.71/0.77.

## 8. Next-layer router prediction (STBLarge-style), step 1: measurement only

`NQ_CPP_EARLY_ROUTER_STATS=1` (model.py overlay + runtime; no effect on outputs): after layer L's attention, layer
L+1's router is applied to L's post-attention residual streams through L+1's FFN mHC coefficients and FFN norm, ranked
by sigmoid score + correction bias (the real selection rule, n_group = 1). When L+1 runs, its real routing is compared
on the GPU. Run measM3 (704 decode passes over 4 x 512 tokens, plus prefill of the short prompts):

| | decode | prefill |
|---|---|---|
| real selections that are in the predicted top-8 / top-12 / top-16 | 68.8% / 78.4% / 83.0% | 71.0% / 81.5% / 85.8% |
| real selections that are cold (no 4-bit residual when the layer runs) | 40.4% | 66.1% |
| cold selections predicted in top-8 / 12 / 16 | 58.7% / 71.0% / 77.1% | 69.1% / 80.3% / 84.9% |
| salience share of the cold selections | 24.4% | 51.8% |
| cold salience predicted in top-8 / 12 / 16 | 81.1% / 87.5% / 90.5% | 87.4% / 92.1% / 94.1% |

So the early router names most of what matters: the cold experts it ranks in its top 8 carry 81% of the cold
salience, i.e. about 19.8 points of total decode salience. Timing and I/O bound what can be fetched in time:
- Window: in clean passes one layer takes 3.16 ms median (p10 2.73, p90 4.15; profile of baseB), so the time from
  the end of L's attention to the start of L+1's MoE is about one layer period, ~3.2 ms.
- Demand: ~47 routed selections per layer per verify pass (6-7 rows), ~19 of them cold, ~11 of those predicted in
  the top 8: roughly 7 distinct cold records x 8.31 MB = 58 MB per layer, i.e. ~18 GB/s.
- Supply: the SSD path delivers 1.2-1.4 GB/s on average to the existing prefetch during decode (peaks ~2.9 GB/s per
  100 ms in the sampler); a single O_DIRECT stream measured 1.66 GB/s. At ~1.5 GB/s spare, one 3.2 ms window moves
  ~4.8 MB, about 0.6 record per layer per pass.
- Pipeline: the host runs ahead of the GPU (eager launch). The prediction exists on the GPU only once L's attention
  has executed, so using it requires a device-to-host sync per layer (stalling the run-ahead) and the upgrade's
  mailbox apply has to be enqueued after the read lands, which the current per-layer host hook cannot do without
  waiting. Each upgrade also needs a slot (8 spares; otherwise it evicts a jT choice).
Estimate: at ~0.6 record per layer per pass, choosing the top-weighted predicted cold expert would add at most a few
points of salience coverage (if that expert carries ~20% of the cold salience: 0.6 x 0.2 x 24.4% ~ 3 points), against
a per-layer host sync and extra slot churn. Step 2 was not implemented: the measured headroom (+19.8 points) is real,
but the SSD bandwidth per layer window and the eager pipeline limit the achievable part to about the +3 point
threshold, with a speed cost. It becomes attractive if the prediction is made two layers ahead (more time per read)
or the per-layer host work moves off the critical path; the stats hook can measure the L+2 recall directly.

## 9. Final state

- Branch cpp/lead, committed, not pushed. Final configuration = launcher defaults: `NQ_MOE_KERNEL=b NQ_FP8_SMALLM=1
  NQ_BF16_SMALLM=1 NQ_CPP_HOOK=1 NQ_FLASH_BATCHED_POLICY=1 NQ_FLASH_DEFER_COMMIT=1` (all set by
  `spark/flash/dflash2/run_spark_dflash2.sh`; to reproduce the old build set them to 0 and `NQ_MOE_KERNEL=`).
- Left serving on the Spark since 17:45Z: container `nq-spark-flash-dflash2`, started with the official recipe
  (`recipe.py up` from `~/cpp/lead/wt/lead` at cpp/lead 4f21650; the commits after it change only notes/README),
  memory guard running (`~/nq-flash/dflash2-runtime/guard.py`), endpoint `127.0.0.1:8001`, model `glm-5.3-flash-nq`.
  The exclusive lock is released. The previous runtime dir was archived as `~/nq-flash/dflash2-runtime.prev-*`.
- Official smoke on it (`recipe.py smoke --skip needle`): health, Paris, is_prime code, prose 14.3 tok/s, code 31.0 tok/s
  pass; tool_call fails as in the baseline; smoke-window minimum available memory 7.76 GiB (2.76 GiB above the 5 GiB
  stop line).
- Results of every run: `/data/Jarrel/nq-cpp/lead/e2e-results/<label>-<UTC>/` (summary.json, tps, greedy, stepcorr,
  prof, smoke, kld, sampler); SparkBench: `/data/Jarrel/nq-flash-sparkbench/dflash2/results_cpp/`, routing log summary
  `e2e-results/bench-cpp/`.
- Pending / not integrated: lmpf (layer-major prefill) had not reported a passing gate.
