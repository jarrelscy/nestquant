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
   Most of the gate-up gain is the tile choice (more k per block); the old kernel with `[1,8,16]` tiles gets the same
   gate-up time (see table), so lead can also just change `tile_config` for the old kernel.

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

RESULTS_TABLE

## Correctness

CHECK_TABLE

## How to enable

`NQ_MOE_KERNEL=a` in the serving container env (the extension rebuild adds `moe_forward_a`; same NQ_DEFS).
