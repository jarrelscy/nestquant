# moe-a: NestQuant routed-expert decode kernel (`nq_moe`) on the GB10

Branch `cpp/moe-a`. Enable with `NQ_MOE_KERNEL=a` (read in `MoELayer.__init__`; default path unchanged).

## Summary (read this first)

1. **The kernel is already close to its memory floor in normal conditions. The "gate-up takes 4.4x the time of down"
   figure comes from an environmental slowdown, not from the kernel.** In the profile traces the verify passes are
   bimodal: in fast passes `nq_moe<4,1,0>` is 40-52 ms/pass (1.0-1.2 ms/layer) and down 23-26 ms, a 1.8-1.9x
   ratio that matches the 1.9x byte ratio. In slow passes gate-up is 150-245 ms while the BF16 `wmma` GEMMs also go
   16 -> 43 ms and FP8 deep_gemm stays flat (31 -> 33). No other kernel overlaps the slow gate-up calls in the trace
   (checked per call), and no other CUDA context runs then. My microbenchmark reproduces the fast mode exactly
   (old kernel: 1.00 ms gate-up, 0.52 ms down per layer at 6 rows).
2. What does NOT reproduce the slow mode on the bench: CPU memory-bandwidth load (18 processes copying 256 MB
   buffers slows gate-up AND down by the same ~1.5x), hot slots spread over a 6 GB pinned pool (TLB; no effect),
   side-stream 8 MB H2D copies (no effect), D2D copies (both kernels slow by the bandwidth they lose). The slow mode
   is something that hits gate-up 4-5x, wmma ~2.7x, down ~1.35x and deep_gemm not at all. Lead should look at SM
   clocks / power during slow passes (nsys `--gpu-metrics-device`), since the kernels most hit are the ones with
   the most ALU per byte. The kernel side cannot fix that by itself.
3. Measured floor (bytes actually needed / ~218 GiB/s measured copy bandwidth): 6 rows ~30 unique experts, 16 hot:
   gate-up 0.75 ms, down 0.39 ms per layer; 1 row (8 experts, ~4.7 hot): gate-up 0.21 ms, down 0.11 ms.
   The old kernel runs gate-up at 75% / 85% of that floor (6 / 1 rows), the new one at ~88%.
4. Kernel `a` gains (fast mode, 6 rows): gate-up 1.00 -> 0.86 ms, down 0.52 -> 0.45 ms, both 1.59 -> ~1.33 ms per
   layer (-16%; ~ -11 ms per verify pass over 42 layers). 1 row: ~410 -> ~395 us per layer (-3%).
   Most of the gate-up gain is the tile choice (more k per block). The old kernel with `[1,8,16]` tiles is as fast
   but 15% further from the fp32 reference (long tensor-core accumulation chains, see Correctness), so do NOT just
   change `tile_config` for the old kernel; kernel `a` flushes the accumulator per chunk and keeps old accuracy.

## What changed (sm120/nqmoe.cu, sm120/moe.py)

- `nq_route_a` (one small launch per layer, S blocks): dedups the routing ONCE into a global `RunTab` (same
  `route()` code, same run order), precomputes per slot xs = fp16(WHT128(x * su_g|su_u)) `[S][2][H]` and
  z_gu = x V_gu^T `[S][4]` with the same fp32 op order as the old block prologue / finisher (bit-identical values).
  Before, every one of the 24,576 gate-up blocks (and 12,288 down blocks) re-ran the 48-entry dedup, and 18 of the 48
  z-planes at 6 rows were blocks that only routed and exited.
- `nq_moe_a<4,1,MODE>`: same decode/GEMV/epilogue as `nq_moe` (do_item copied), but reads its run from the RunTab,
  issues the first two weight stages before staging token inputs (latency overlap), and flushes the tensor-core
  accumulator into an fp32 register sum after every 128-wide chunk (see correctness: long MMA accumulation chains
  measurably lose accuracy on sm_121).
- Fused down `nq_dn_f` (`cfg_dn[3] == 2`): one block = one 128-row output group of one run over the whole K = I.
  GEMV -> smem -> WHT128 * sv_o (+ low-rank) * rw -> atomicAdd into `out` (zeroed by `nq_route_a`). Removes the
  acc_d split-K atomics, the arrival counter and the serial combine block.
- Tiles (`MoELayer.cfg_gu_a = [1,8,16]`, `cfg_dn_a = [1,8,16,2]`): kslice 2048 for gate-up (2 k-slices), whole K
  for down.
- `moe.py`: `MoELayer(...).kern = os.environ.get('NQ_MOE_KERNEL','')`; `'a'` allocates 3 small workspaces
  (`rt` 8 KB, `xsg` S*2*H fp16 = 1 MB, `zg`) and calls `M.moe_forward_a`. Graph-capturable, no host sync.
  The prefill path (T > 8) is untouched. `nq_flash_runtime.add_layer` needs no change: it calls `m(xh, sel, rw)`
  and the env flag selects the kernel; its `cfg_gu/cfg_dn = tile_config(...)` only apply to the old kernel.
- Tried and dropped: a fused gate|up block per 128-column group (gate and up strips in one block, finisher through
  smem, no split-K): no faster (0.89 ms vs 0.86) and spilled at 64 registers with 8 warps.

## Microbenchmark

`sm120/moe_a_bench.py` (+ `sm120/moe_a_run.sh`, shared lock, one container): loads real layers from
`~/nq-flash/repack-tp1` (resident.load + `p4rec.row` level-4 rows pointing into pinned host-mapped slots read from
`rank0.bin`, exactly as the unified-memory executor builds them). Routing: synthetic Zipf popularity per layer
(no per-token Flash routing trace exists on the Spark), hot set = most popular experts until 55% of selections are
hot (60 hot experts/layer), verify rows reuse each expert of the previous row with p = 0.4 (bench_real.py) ->
30 unique experts (16 hot) at 6 rows. Layers 10, 25, 40 rotate per call so weights come from DRAM. CUDA graphs,
median of 10 shuffled blocks.
  - `bench L,L,L 1,6` (env `CFGS`, `TRAFFIC=h2d|d2d`), `check L.. 1,6`, `ablate`, `bw`.

## Speed (us per layer, fast mode, GB10, shared lock)

Final build (`[1,8,16]` / `[1,8,16,2]`, with the accumulator flush), layers 10/25/40, CUDA graphs:

| rows | unique experts (hot) | kernel | gate-up | down | both (incl. route launch) | floor gate-up / down |
|---|---|---|---|---|---|---|
| 1 | 8 (4.7) | old `[1,8,2]` | 249 | 135 | 408 | 215 / 113 |
| 1 | 8 (4.7) | **a** | 252 | 137 | **398** | |
| 6 | 30.2 (15.8) | old `[1,8,2]` | 1007 | 516 | 1588 | 750 / 390 |
| 6 | 30.2 (15.8) | **a** | **863** | **454** | **1342** | |

Per verify pass (x 42 MoE layers, fast mode): old 6 rows 66.7 ms -> a 56.4 ms (-10.3 ms, -15.5%); 1 row 17.1 -> 16.7 ms.
Against the trace's fast passes (gate-up 40-52 ms + down 23-26 ms per pass, i.e. ~1.1-1.2 ms + 0.6 ms per layer, a
bit above my bench because real passes had more unique experts): expect gate-up ~ -14% and down ~ -12% there too.
Against the trace average (slow passes included, gate-up ~2.9 ms/layer) the kernel change alone cannot move the
slow-pass inflation (summary point 1-2).

Tile sweep, older builds (same bench, gate-up / down us at 6 rows): old `[1,8,2]` 1005/516, old `[1,8,4]` 907/482,
old `[1,8,8]` 860/481, old `[1,8,16]` 852/471 (but less accurate, see correctness), old persistent `[1,8,8,1]`
933/506, old cpw 2 `[2,8,4]` 871/471; a `[1,8,2]` 950/508, a `[1,8,4]` 898/483, a `[1,8,8]` 874/479,
a `[1,8,16]` 862/475, a `[1,8,32]` 878/-, a sb 4 `[1,4,8]` 906/488; fused down 450 at any gate-up tile;
fused gate|up (dropped) 891-903. At 1 row every variant is 240-256 / 132-138: 1 row is at ~87% of its floor already.

Other measurements:
- DRAM copy bandwidth on the GB10 (torch clone of 512 MB): 217 GiB/s.
- Concurrent copy traffic (final build; a side stream issuing back-to-back 8 MB copies during graph replay,
  `TRAFFIC=h2d|d2d`), us per layer gate-up / down / both:

  | rows | traffic | old | a |
  |---|---|---|---|
  | 1 | none | 249 / 135 / 408 | 252 / 137 / 398 |
  | 1 | H2D pinned -> device | 307 / 162 / 495 | 293 / 166 / **465** |
  | 1 | D2D | 344 / 209 / **581** | 478 / 301 / 771 |
  | 6 | none | 1007 / 516 / 1588 | 863 / 454 / **1342** |
  | 6 | H2D pinned -> device | 1216 / 632 / 1913 | 997 / 548 / **1568** |
  | 6 | D2D | 1089 / 594 / 1756 | 1117 / 656 / 1752 |

  H2D (what a non-unified residual loader does): both slow ~20%, `a` keeps its 18% lead. D2D: `a` loses its lead
  at 6 rows and is worse at 1 row (its blocks are fewer and longer, so a copy kernel holding SMs hurts it more).
  CPU memory load (18 procs copying) slows old gate-up and down alike by ~1.25-1.5x.
- Real unified-memory serving does not issue big copies: slots are written by io_uring straight into host-mapped
  memory at ~2.7 GB/s (1% of DRAM bandwidth), so copy contention cannot explain the slow passes.
- No ncu: the Spark has GPU performance counters restricted to admin (ERR_NVGPUCTRPERM), even with SYS_ADMIN in the
  container. Instruction counts from SASS (local nvcc 12.8, sm_120a): ~330 instructions per 16x128 cold chunk and
  ~620 per hot chunk per warp (8 HMMA, 64/128 IDP), i.e. ~120 M warp-instructions per 6-row gate-up layer = ~0.26 ms
  of issue at 2.5 GHz on 48 SMs: ALU is ~35% of the memory time at full clock, so the kernel is memory-bound unless
  SM clocks drop by ~3x.

## Correctness

Reference: fp32 forward from `moe.dense_W` of the real planes (resident base + the record's P4/d4 from the slot,
level 2 or 4 per expert), `Expert.ref` math with the real scales, low-rank (incl. U4 from the record), in_had_down and
the Flash SwiGLU clamp 10. x ~ N(0,1) fp16. 5 layers (5, 15, 25, 35, 44) x 3 routings x {1, 6} rows, every case a mix
of hot (level 4) and cold (level 2) experts. Final config `[1,8,16]` / `[1,8,16,2]`:

| rows | cases | mean rel-L2 old | mean rel-L2 a | max abs old | max abs a | max rel old | max rel a | bit-identical a vs old | bit-identical old vs old (2 runs) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 15 | 5.906e-5 | **5.857e-5** | 1.104e-4 | **9.52e-5** | 8.95e-5 | **8.86e-5** | 0.22% | 0.42% |
| 6 | 15 | 6.850e-5 | **6.826e-5** | 2.697e-4 | 2.716e-4 | 9.85e-5 | 9.92e-5 | 0.25% | 0.54% |

(max rel = max abs error / max |ref|.) The old kernel is itself not deterministic (fp32 split-K atomics: two runs of
the old kernel agree bitwise on only 0.4-0.5% of outputs), so "bit-identical" is not a usable criterion here; kernel
`a` is at the same distance from the reference on average (slightly closer) and within run-to-run noise on the max.

**Important for lead: do not just raise the old kernel's tiles.** Ablation (layers 10, 40, 3 routings, mean rel-L2):

| kernel / tiles | 1 row | 6 rows |
|---|---|---|
| old `[1,8,2]` (shipping) | 6.30e-5 | 6.53e-5 |
| old `[1,8,16]` | **7.29e-5** | **7.47e-5** |
| a `[1,8,2]` | 6.36e-5 | 6.46e-5 |
| a `[1,8,16]` | 6.32e-5 | 6.44e-5 |
| a `[1,8,16]` + fused down (final) | 6.32e-5 | 6.44e-5 |

The tensor-core fp32 accumulator loses accuracy over long MMA chains on sm_121 (the old kernel with 16 chunks per
accumulator is 15% further from the reference). Kernel `a` adds each 128-wide chunk's 8-MMA result into an fp32
register sum, which keeps the long k-slices at the old accuracy. An earlier `a` build without that flush was 10-20%
worse in all 30 cases; that build was not kept.

## How to enable

`NQ_MOE_KERNEL=a` in the serving container env (the extension rebuild adds `moe_forward_a`; same NQ_DEFS).
