# bf16 agent: small-M BF16 GEMMs on GB10 (branch cpp/bf16)

Enable: `NQ_BF16_SMALLM=1` (default off). Code: `spark/flash/bf16_smallm/`
(`smallm.cu` kernels, `smallm.py` build + per-shape tile table, `nq_bf16_smallm.py` hook,
`bench_smallm.py`, `check_smallm.py`, `test_install.py`, `trace_bf16_ops.py`).

## 1. Which ops launch the sm80 WMMA / splitKreduce / gemmSN kernels

The verify pass (M = 6 rows, K=5) was mapped kernel-by-kernel from the two traces
(grid shape plus position in the layer sequence; `trace_bf16_ops.py`). The run uses
`NQ_FLASH_NATIVE_FP8=1`-style FP8 for KDA q|k|v / o_proj, shared experts and dense MLPs
(deep_gemm), so the BF16 GEMMs are:

| op | where | N x K | calls/step | weight MB | floor us (222 GiB/s) | in-model us/call, fast passes | slow passes |
|---|---|---|---|---|---|---|---|
| MLA o_proj | RowParallelLinear | 4096 x 16384 | 11 | 134 | 563 | 672 | 2130 |
| MLA q_b | ColumnParallelLinear | 16384 x 1536 | 11 | 50 | 211 | 244 | 272 |
| MLA fused q_a+kv_a | DeepSeekV2FusedQkvAProjLinear | 2048 x 4096 | 11 | 17 | 70 | 88 | 99 |
| MLA W_UK_T q-absorb | `torch.bmm` in mla_attention | 64 x (256 x 512) | 11 | 17 | 70 | 109 | 200 |
| MLA W_UV v-up | `torch.bmm` in mla_attention | 64 x (512 x 256) | 11 | 17 | 70 | 104 | 280 |
| indexer wq_b | ReplicatedLinear | 4096 x 1536 | 11 | 13 | 53 | 64 | 69 |
| indexer wk+weights_proj | MergedColumnParallelLinear | 160 x 4096 | 11 | 1.3 | 5.5 | 11+2 (splitK reduce) | 13+5 |
| indexer head-gate weights (fp32) | `torch.mm(x.float(), _wp_fp32)` (gemmSN) | 32 x 4096 fp32 | 11 | 0.5 | 2.2 | 72 | 103 |
| indexer kpool gate | `F.linear` | 128 x 4096 | 11 | 1 | 4.4 | 10+1 | 14+4 |
| MoE router gate (x2, see below) | GateLinear tier 6 (F.linear) | 288 x 4096 | 84 (= 2 x 42) | 2.4 | 9.9 | 17+6 | 23+10 |
| KDA b+f_a+g_a | in_proj_bfg_a | 320 x 4096 | 34 | 2.6 | 11 | 17+2 | 22+5 |
| KDA f_b, g_b | ColumnParallelLinear | 8192 x 128 | 68 | 2.1 | 8.8 | 14 | 18 |
| drafter fc | DFlash2 | 4096 x 20480 | 1 | 168 | 704 | (8,32,1) group: 511 avg | 1020 avg |
| drafter qkv | | 6144 x 4096 | 5 | 50 | 211 | 260 | 293 |
| drafter o_proj | | 4096 x 4096 | 5 | 34 | 141 | in (8,32,1) group | |
| drafter gate_up | | 24576 x 4096 | 5 | 201 | 845 | 996 | 1133 |
| drafter down | | 4096 x 12288 | 5 | 101 | 422 | in (8,32,1) group | |
| drafter conv kernel_projection | | 1024 x 4096 | 10 | 8.4 | 35 | 57 | 70 |
| drafter fused context-KV | `F.linear` in qwen3_dflash | 10240 x 4096 | 1 | 84 | 352 | 424 | 465 |

BF16 time per decode step: fast passes (pass < 170 ms, 12 of 33) verify 18.7 ms + drafter
12.7 ms; slow passes (21 of 33) verify 40.0 ms + drafter 20.1 ms. The drafter BF16 GEMMs run in
the gap between `execute_context_0(0)_generation_1(6)` annotations, so they were not in the
brief's 29 ms; they are as large as the verify-pass ones. (Annotations come in overlapping
pairs per pass; the brief's per-pass numbers average over both.)

Findings:
- **The router gate is computed twice per MoE layer.** `Glm5NextMoE.forward` calls
  `self.gate(x)` and passes the logits to `self.experts`, but the experts object is a
  `MoERunner` that holds the gate and recomputes `router_logits` itself (moe_runner.py
  `_forward_impl`, "If the Runner holds the gate ..."), discarding the passed ones. 42 dead
  GEMMs + 42 splitK reduces + 42 casts per step.
- cuBLAS's split-K for the small-N shapes (gate, bfg_a, wk, kpool) reduces **bf16 partials**
  (`splitKreduce_kernel<..., __nv_bfloat16, __nv_bfloat16, float, ...>`), which is why the old
  output is measurably further from fp32 than a single fp32 accumulation (table in section 3).
- **Slow passes are not a kernel-choice problem.** Per pass, MLA o_proj time (7.3 -> 30 ms) tracks
  `nq_moe<4,1,0>` time (50 -> 240 ms) while q_b (2.6-3.1 ms) and all FP8 deep_gemm (36-39 ms)
  stay flat. The same o_proj kernel runs at 650-680 us in clean passes and in isolation. I
  could not reproduce the 3x slowdown with host-DRAM memcpy contention (4 CPU threads: +25% for
  both old and new kernels) or with side-stream H2D copy-engine traffic (+15%). Whatever slows the
  MoE gate-up in slow passes also slows the long, low-memory-parallelism BF16 GEMMs right next
  to it (o_proj, W_UV bmm, drafter fc/down/o_proj). Worth an nsys trace of all processes on a
  slow pass. The new kernels keep ~2000 warps with 4x16-byte loads in flight each (vs 256
  one-warp CTAs), so they may degrade less, but only an e2e run can show that.

## 2. Kernels and speed

`smallm.cu`:
- `nk`: y = x @ W^T, W [N,K] bf16. One warp owns R rows; lanes stream 8-element (16 B)
  chunks with `ld.global.nc.L1::no_allocate`, 4 steps in flight, all M rows per weight read
  (x re-read from L1/L2). Optional split-K with fp32 partials in a workspace; the last-arriving
  block of a tile sums partials in fixed order s = 0..S-1 (deterministic, counters reset in
  kernel, per-stream counter buffer). fp32-output mode (indexer head gate) sums the exact
  bf16 x bf16 products in fp64.
- `kn_out`: batched out[b] = x[b] @ W[b] with W n-contiguous (MLA W_UK_T / W_UV layouts), any
  x strides, output written in place (bmm `out=` semantics).
- Tiles per shape in `smallm.TUNE_NK` / `TUNE_KN` (from `bench_smallm.py --sweep`, M = 1, 6, 8).

Microbench, M = 6, back-to-back calls with weights cycling through >= 1 GB (us/call):

| op | floor | torch (cuBLAS) | new |
|---|---|---|---|
| mla.o_proj | 563 | 592 | 568 |
| mla.q_b | 211 | 221 | 209 |
| mla.fused_qkv_a | 70 | 78 | 72 |
| idx.wq_b | 53 | 60 | 54 |
| idx.wk_weights | 5.5 | 14.7 | 10.2 |
| idx.kpool_gate | 4.4 | 13.8 | 8.3 |
| idx.weights_fp32 | 2.2 | 66.0 | 4.2 |
| moe.gate | 9.9 | 16.4 | 14.1 |
| kda.bfg_a | 11.0 | 17.2 | 14.9 |
| kda.f_b/g_b (K=128) | 8.8 | 12.4 | 12.4 (kept on cuBLAS) |
| mla.bmm_uk | 70 | 117 | 74 |
| mla.bmm_uv | 70 | 77 | 74 |
| drf.fc | 704 | 739 | 713 |
| drf.qkv | 211 | 220 | 213 |
| drf.o_proj | 141 | 158 | 144 |
| drf.gate_up | 845 | 868 | 835 |
| drf.down | 422 | 445 | 429 |
| drf.kproj | 35 | 46 | 38 |

M = 1 gains are larger (cuBLAS picks worse kernels there: q_b 259 -> 199, bmm 143 -> 67,
drf.qkv 291 -> 208, drf.o_proj 203 -> 138). Full sweep: `spark/flash/bf16_smallm/bench_results.txt`;
rerun with `bash ~/cpp/bf16/drun.sh spark/flash/bf16_smallm/bench_smallm.py --M 1,6,8 --sweep`.

One decode step's worth of these GEMMs, replayed back-to-back (`test_install.py`: 11 MLA +
34 KDA + 42 gate + drafter, M = 6): **old 27.4-27.7 ms, new 24.2-25.2 ms** (-2.5 to -3.3 ms,
about 10%, including removing the duplicate gate). Floor for the same bytes is about 21 ms.
So in clean passes cuBLAS was already within ~1.3x of the floor on the big shapes; the
29 ms in the brief was mostly the slow-pass inflation above, which these kernels do not
address directly. The 10 ms target is not reachable for these ops at BF16 (floor ~12 ms verify
+ ~9 ms drafter); it would need fewer bytes (e.g. FP8 MLA o_proj/q_b, a quantization change
outside this task's rules).

## 3. Correctness (BRIEF rule 1)

`check_smallm.py` (results: `spark/flash/bf16_smallm/check_results.txt`): real weights from
`fp8-backbone-nomtp` (MLA layers 3, 7, 19, 31, 43; KDA layers 4, 8, 20, 32, 44; MoE gates of
the MLA layers; FP8 tensors dequantized exactly like model.py `_dequant_fp8_block`) and all five
drafter layers; M = 1, 6, 8. Activations: real token-embedding rows, RMS-normalised, for K =
4096 ops; heavy-tailed (Student-t 3) rows for other K (no captured activations were
available without booting the model). Error is |out - fp64 reference of the same bf16 inputs|.

- 273 cases. **Max-abs error: new <= old in all 273.**
- Mean-abs error: new <= old in 249; in the other 24 the outputs are bit-identical except a
  handful of elements (bit-identical fraction 0.9969-0.99998) where a rounding tie flipped by
  one bf16 ulp; the difference does not show at 4 significant digits.
  Per-op aggregate mean error is equal or lower for every op.
- Clear improvements where cuBLAS used bf16 split-K partials (M = 6): moe.gate mean 3.30e-3
  -> 2.08e-3, kda.bfg_a 4.99e-3 -> 3.23e-3 (max 4.99e-2 -> 3.12e-2), idx.wk_weights 1.15e-2 ->
  7.1e-3, idx.kpool_gate 1.48e-2 -> 9.4e-3. idx.weights_fp32 (fp64 sums): mean 9.7e-7 -> 2.2e-7,
  max 4.5e-6 -> 1.8e-6.
- Bit-identical fraction vs old: 0.99-1.0 for the large GEMMs and the bmm's; ~0.59 for the
  four small-N ops above (expected: the old output was the less accurate one). The router-gate
  change means routing can differ from the old build where two experts were within ~1 bf16 ulp;
  lead's KLD/greedy checks (rule 2) decide whether that is within run-to-run noise.

The drafter's weights and logic are untouched (only its GEMM kernel changes; same bf16 rounding
of the same products, different summation order).

## 4. Integration (`NQ_BF16_SMALLM=1`)

- `sitecustomize.py`: after `_original_patch_runner(module)`, imports
  `bf16_smallm.nq_bf16_smallm` and calls `install()` when the flag is 1.
- `run_spark_dflash2.sh`: mounts `$RUN/bf16_smallm` at `/nq/spark/flash/bf16_smallm` and passes
  `NQ_BF16_SMALLM` (default 0). `tested-files.sha256.json` updated (two changed files, three new
  `bf16_smallm/*` entries) so `recipe.py stage` copies them.
- `install()` builds the extension into `$NQ_BUILD/bf16_smallm` (= `/data/build/bf16_smallm` in
  the server; first boot compiles ~1 min) and patches, in the worker process:
  `vllm.model_executor.layers.utils.default_unquantized_gemm` (all unquantized Linear layers),
  `torch.bmm` inside `mla_attention`, `torch.mm` / `F.linear` inside the glm5next
  `attention` module, `F.linear` inside `qwen3_dflash`, and `Glm5NextMoE.forward` (skips the dead
  model-level gate only when `self.experts.gate` is set; `NQ_BF16_SMALLM_KEEP_GATE=1` keeps it).
  Module-level patches use a proxy that overrides one attribute and forwards the rest.
- Only (N, K) shapes in `TUNE_NK` / (B, K, N) in `TUNE_KN`, with <= 8 rows, no bias, bf16 (or
  the exact-bf16 fp32 head-gate) take the new path; prefill and anything else falls through to
  the original call. `nq_bf16_smallm.STATS` counts routed calls.
- Verified in the image (`test_install.py`): patches land on the real modules, eligible calls
  route and match fp64 at least as well as the original, ineligible ones (M = 9, bias, K = 128,
  unknown N) return the original result.
- Not done (needs the exclusive lock / full boot): e2e speed, KLD, smoke, greedy agreement.

Not covered: the f16 WMMA GEMMs in the drafter gap (`cutlass_80_wmma_tensorop_f16_*`, about
0.7 ms per step in fast passes; source not identified, probably the drafter candidate selector
or the expert predictor) and KDA f_b/g_b (K = 128; no gain over cuBLAS).

## Summary

- Mapped every BF16 GEMM in decode (verify pass and the drafter gap) to its model op.
- New small-M kernels are within 1-6% of the memory floor on the large shapes and 1.2-15x faster
  on the small ones; one step's GEMMs go from 27.5 to ~24.7 ms in a clean replay, including
  removing a duplicated router-gate GEMM per MoE layer.
- Accuracy: never worse in max error, better in mean error on the split-K shapes.
- Most of the in-model BF16 time (29 ms verify + 20 ms drafter in slow passes) is a slowdown that
  tracks the MoE gate-up slowdown, not cuBLAS kernel choice. It needs a system-level look.
