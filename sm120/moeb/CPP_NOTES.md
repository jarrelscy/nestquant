# moe-b: new NestQuant routed-expert decode kernel (GB10 / Flash)

Branch `cpp/moe-b`. Code: `sm120/moeb/` (kernel `nqmoe_b.cu`, wrapper `moe_b.py`, build `build_b.py`) and a
14-line hook in `sm120/moe.py`. No changes to format, drafter, predictor or slot counts.

## How to enable
`NQ_MOE_KERNEL=b` (env, read when `moe.py` is imported). `MoELayer.__call__` (the decode path, <= Bmax = 8 rows) then
goes to `moe_b.forward`. Prefill (`MoELayer.prefill`) is unchanged. If the layer is not a Flash layout
(codes bk 5/5, rk 2/10, dense P4, in_had_down 128, G 4), the wrapper falls back to the old kernel. It checks this
once per layer from a table snapshot. The default (unset) path is byte-for-byte the old one.
Other knobs: `NQB_VARIANT` = `auto` (default) | `5` | `2`, `NQB_KSG` (gate|up K split, default 4),
`NQB_DEFS=NQB_D=4` (pipeline depth). The JIT build goes to `$NQ_BUILD/moeb`.
Extra debug hook: `NQ_MOE_CAPTURE=<dir>` saves the first 168 decode-call inputs (x, sel, rw, levels).
`sm120/moeb/check_capture.py <dir>` replays them through old/new/fp64 ref. Use it for the real-activation check
(rule 1) once lead runs a server with it.

## Design
- **Group by unique expert.** One run = one distinct expert plus the <= 8 (row, pick) pairs that chose it. The order
  is deterministic: hot runs first, then by first occurrence. Each 16x128 unit of each expert is decoded once and
  multiplied on the tensor cores with all of the run's rows (m16n8k16, rows = N). The decode arithmetic is the nqdec
  spec, so the fp16 weights are bit-exact; the windows and the int-fold are the same as `nqmoe.cu`.
- **Work item**: gate|up = (run, 128 gate rows + the matching 128 up rows, K/4 slice), one warp per strip pair.
  Down = (run, 128 output rows, full K). Each warp keeps 4 units in flight in registers (about 4 KB per warp,
  64 KB per SM). Smem holds the run's rotated inputs (bank-conflict-free stride). 2 blocks per SM at 128 registers,
  no spills.
- **No float atomics. Every reduction runs in a fixed order**, so output is bitwise deterministic run to run:
  split-K partials go to a buffer and are summed in ks order; the combine sums over k in order.
  Tensor-core accumulation chains are one unit long (128 columns), then exact fp32 adds. Old chains were 256 long.
  This makes the result slightly closer to the fp32 reference than the old kernel.
- **Two schedules**, chosen per call (`auto`):
  - `5` (B >= 2): prep (dedup + input rotation + z_g, once per layer) | gate|up | mid (WHT, lr, SwiGLU, WHT) |
    down | combine.
  - `2` (B = 1): two launches. Every block dedups the routing itself, and last-arriving blocks do the finishers.
    Fewer launches, more per-block prologue.

## Correctness (BRIEF rule 1)
Real Flash weights from `~/nq-flash/repack-tp1`, layers 10, 20, 30, 40, 44. Hot experts (level 4) have their
records in pinned host slots, read from `rank0.bin` and installed with `p4rec.row`, exactly as `NQ_UNIFIED` serving
does. Cold experts are level 2. Shapes are B = 1 and B = 6, with about 55% hot picks and one rw = 0 pick.
The fp64 reference uses dense dequantized weights (`moe.dense_W` / `lane_vals` on the real planes) with no
intermediate fp16 rounding. Activations are synthetic (normal x lognormal channel scales) because no
real-activation capture exists yet; use `NQ_MOE_CAPTURE` for that.

`moeb/check.py 10,20,30,40,44 2` (20 cases):

| | old nq_moe | moe-b |
|---|---|---|
| rel L2 error vs fp64 ref, mean | 3.5138e-4 | **3.5133e-4** |
| rel L2 error vs fp64 ref, max | 3.6188e-4 | 3.6202e-4 |
| max abs err / max abs ref, max | 4.72e-4 | **4.67e-4** |
| cases where moe-b <= old (rel L2) | | 10 / 20 |
| bit-identical outputs, old vs new | ~0.2% of elements | |
| new vs old, rel L2 | 0.6e-5 to 2.7e-5 | |
| run-to-run deterministic | no (float atomics) | **yes** (20/20 bitwise) |

Both kernels' error is dominated by the fp16 rounding of the rotated inputs and of h, which they share. The
remaining differences are accumulation order. The difference between new and old is 10-20x smaller than either
kernel's error vs the reference.
With the final dispatch (`auto`), `moeb/check.py 15,35 2` (8 cases) gives rel L2 mean old 3.53242e-4 vs new
3.53237e-4 and max-err ratio old 3.97e-4 vs new 3.87e-4. Output is deterministic.
`moeb/test_hook.py`: with `NQ_MOE_KERNEL=b`, `MoELayer.__call__` output is bitwise equal to `moe_b.forward` for
B = 1, 6 and 8. Relative difference vs the old kernel is 0.7-1.6e-5.

## Speed (per MoE layer, EXCLUSIVE lock, clean: pgmigrate unchanged, SM 2.4-2.5 GHz, no throttle reasons)
`moeb/bench.py`: 3 layers x 6 routings cycled, so weights are not L2-resident; slots are pinned host memory.
Two layer sets gave the same numbers within 1%.

| rows | unique experts | floor (222 GiB/s) | floor (measured: dev 221 / pinned 190 GiB/s) | old | moe-b | gain |
|---|---|---|---|---|---|---|
| 1 | 8 | 0.303 ms | 0.328 ms | 0.400-0.404 | **0.367-0.370** (`2`) | -8.5% |
| 6 | 26.3 | 0.996 ms | 1.078 ms | 1.390-1.399 | **1.148-1.166** (`5`) | -17% |

Split at 6 rows: gate|up old 0.893 -> new 0.760-0.766 (floor2 0.704); down old 0.447-0.453 -> new 0.383-0.385
(floor2 0.374). moe-b is at **1.07x the measured-bandwidth floor**. Fused `2` at 6 rows: 1.25 ms.
Across 42 layers, the 6-row gain is about 10 ms per verify pass in steady state.

Streaming-read calibration (`moeb/prof.py`): device memory 221 GiB/s, host-mapped pinned (slot) memory 170-200
GiB/s. In serving, the residual (~60% of the bytes) comes from pinned slots, which is why floor2 > floor.

### Robustness to concurrent traffic (`moeb/bench_env.py`, per-call medians, 6 rows)
| condition | old gu / dn | moe-b (`5`) gu / dn | moe-b (`2`) gu / dn |
|---|---|---|---|
| quiet | 0.930 / 0.494 | 0.793 / 0.415 | 0.829 / 0.444 |
| side stream H2D 8 MB copies | 1.101 / 0.582 | 0.890 / 0.475 | 0.976 / 0.514 |
| side stream D2D 8 MB copies | 0.995 / 0.565 | 1.026 / 0.542 | 0.903 / 0.517 |
| side stream pinned->pinned copies | 1.011 / 0.572 | 1.021 / 0.526 | 0.934 / 0.517 |
| 4 CPU memcpy processes | 1.054 / 0.562 | 0.940 / 0.486 | (earlier run) |
| 1 ms / 5 ms CPU gaps between layers | no effect on either | | |

Both kernels slow by about the same factor under copy traffic. Neither is pathological.
**This does not reproduce the serving trace's 4-5 ms gate-up calls.** Lead traced those to host page migration
(compaction) stalls; see LEAD_MESSAGES.md.

### Serving trace vs microbench
In the 2026-12-19 torch trace, fast passes have gate-up ~1.2 ms/call and down ~0.7. In slow passes, gate-up goes to
4-8 ms (bf16 and small kernels also slow down; down and fp8 do not). In the quiet microbenchmark, old gate-up is
0.89 ms. Compared with the fast-pass figure of about 1.2 ms gate-up per layer, moe-b gate-up is ~0.76 ms in the
microbench. Expect roughly the same relative gain (~15%) in steady serving passes.
Instruction count per decoded unit is the same as the old kernel's (SASS, sm_120a: hot 623 vs ~600, cold 350 vs
342 instructions per 16x128 unit). Decode ALU work is fixed by the format. So in the page-migration (ALU/latency-
bound) passes, moe-b only removes per-block overhead (routing per block, redundant input rotation, atomics). It
cannot make those passes as fast as steady ones; that is an environment fix (lead).

## Files
- `sm120/moeb/nqmoe_b.cu`: kernels (prep, gemv, mid, combine, fused gu2/dn2, bw calibration).
- `sm120/moeb/moe_b.py`: workspace, layout check, dispatch. `build_b.py`: JIT.
- `sm120/moeb/harness.py`: real-layer setup (pinned slots or big pool), routing generator, fp64 reference, byte floor.
- `sm120/moeb/check.py`, `check_capture.py`, `test_hook.py`: correctness. `bench.py`, `bench_env.py`, `prof.py`:
  speed.
- `sm120/moe.py`: `NQ_MOE_KERNEL=b` hook and `NQ_MOE_CAPTURE` hook (both default off).

Run on the Spark: `~/cpp/moeb_dk.sh moeb/<script>.py ...` (shared lock, image digest from the BRIEF, NQ_DEFS = Flash
defs, mounts `~/cpp/moe-b` at /work).
