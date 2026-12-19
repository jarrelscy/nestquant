# fp8 agent: small-M FP8 backbone linears (`NQ_FP8_SMALLM=1`, default off)

## What these linears are
With `NQ_FLASH_NATIVE_FP8=1` the FP8 block-quantised (128x128) linears hit at decode are listed below. The
DeepGEMM template params `<0, M, K, ...>` in the trace hold M (token count) and K, not N, so the "N" values in the
brief are really K. Ops were identified from the kernel order in the trace (K=4096 followed by K=8192 means a KDA
layer, and so on), from `model.py` and from the checkpoint index. MLA q/kv/o projections are BF16 (dequantised on
load), and `kv_b_proj` (K=512) does not go through this GEMM at decode.

| op | M | N | K | calls/pass | weight MB | floor us (237 GB/s) | trace us (old, in server) | old us (isolated, quant+GEMM) | new us | old ms/pass | new ms/pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KDA `in_proj_qkv` (q,k,v fused) | 6 | 24576 | 4096 | 34 | 100.7 | 425 | 562 | 508 | 425 | 17.26 | 14.44 |
| KDA `o_proj` | 6 | 4096 | 8192 | 34 | 33.6 | 142 | 262 | 178 | 152 | 6.06 | 5.16 |
| dense `gate_up` (L0-2) | 6 | 24576 | 4096 | 3 | 100.7 | 425 | 573 | 513 | 427 | 1.54 | 1.28 |
| dense `down` (L0-2) | 6 | 4096 | 12288 | 3 | 50.3 | 212 | 346 | 265 | 230 | 0.80 | 0.69 |
| shared expert `gate_up` (L3-44) | 6 | 4096 | 4096 | 42 | 16.8 | 71 | 103 | 91 | 76 | 3.84 | 3.19 |
| shared expert `down` (L3-44) | 6 | 4096 | 2048 | 42 | 8.4 | 35 | 51 | 45 | 40 | 1.88 | 1.69 |
| `lm_head` (verify) | 6 | 154880 | 4096 | 1 | 634 | 2677 | 3490 | 3200 | 2619 | 3.20 | 2.62 |
| `lm_head` (drafter, M=5) | 5 | 154880 | 4096 | 1 | 634 | 2677 | 3566 | 3122 | 2618 | 3.12 | 2.62 |
| **pass total** | | | | 160 | 7340 | **30.98 ms** | | | | **37.69** | **31.69** |

- Back-to-back pass total (all 160 calls with distinct weights, nothing L2-resident), EXCLUSIVE lock:
  M=6 **37.47 -> 31.73 ms** (-5.7 ms, -15%); M=1 37.22 -> 31.64 ms.
- "old" includes the `per_token_group_quant_8bit_packed` activation kernel, which the new path drops.
- Trace times are higher than isolated times for both paths because expert prefetch and other streams share DRAM in
  the server. Expect the same ~15% relative saving there, roughly 5-7 ms per pass.
- **Bandwidth floor.** The raw read ceiling measured on GB10 is about 237 GB/s (`fp8smallm/bw.py`), and lm_head reaches
  243 GB/s. The new kernel runs at 94-100% of that. The FP8 weight bytes per pass (7.3 GB) set a floor of about
  30-31 ms, so the brief's 35 -> 15 ms target cannot be reached without reading fewer weight bytes. That would mean
  a format change, which rule 3 forbids.
- Fusion: `in_proj_qkv` is already fused (q|k|v). The K=12288 (dense down) and K=8192 (KDA o_proj) calls depend on
  the output of the call before them, so fusing them saves no bytes. At most it saves a launch or a tiny
  elementwise kernel. lm_head is read twice per step (verify M=6, then drafter M=5); those two reads are sequential
  too. One real but separate option: the BF16 `in_proj_bfg_a` (b/f_a/g_a) reads the same input as `in_proj_qkv`, so
  it could be folded into this kernel's launch. That belongs to the bf16 agent's scope.
- PDL (programmatic dependent launch: weights start streaming before `griddepcontrol.wait`) is implemented. It
  gave no measured gain, so it is off by default (`NQ_FP8_SMALLM_PDL=1` turns it on).

## The kernel (`spark/flash/fp8smallm.cu`)
- Y[M<=8, N] = X (BF16, **no FP8 activation quantisation**) x W^T.
- W is the e4m3 tensor DeepGEMM already holds: vLLM requantises it in place to UE8M0 power-of-two block scales at
  load. Same bytes, no copy.
- The block scales come from a small fp32 table decoded from DeepGEMM's packed int32 UE8M0 layout: 4.6 MB for the
  whole backbone, built once at load.
- Each e4m3 weight converts exactly to bf16 (cvt e4m3x2 -> f16x2 -> f32 -> bf16x2).
- Products use `mma.sync m16n8k16` bf16 with fp32 accumulate over one 128-wide K block. The result is then scaled by
  that block's fp32 scale and added to an fp32 accumulator.
- Tiles: 16 rows x 8 warps per block. The warps split K into interleaved 128-wide blocks, and there is a
  register double buffer of weights.
- Split-K is reduced deterministically in shared memory, in a fixed order. Outputs are bit-identical run to run.

## Correctness (rule 1), `fp8smallm/test_smallm.py`, results in `fp8smallm/res_full.json`
- Weights: real checkpoint weights put through vLLM's own `deepgemm_post_process_fp8_weight_block` (UE8M0
  requant), which is exactly what the server holds. The packed-scale decode is asserted equal to the requantised fp32
  scales for every op.
- Reference: fp64 matmul of the dequantised production weights with the same BF16 activations.
- Activations: real token embeddings -> RMSNorm -> the layer's own input/post-attention/final norm weight. The down
  projections get SwiGLU (with clamp 10) of the real gate_up output. For KDA o_proj the input is the real v_proj
  output, head-RMSNormed with o_norm; this one is a proxy.
- Coverage: in_proj_qkv and o_proj on KDA layers 0, 4, 13, 25, 44; dense MLP on layers 0, 1 and 2 (the only dense
  layers); shared experts on layers 3, 10, 20, 31, 44; lm_head. Each at M=1, 6 and 8, for **81 cases**.

| op | M | layers | old max_abs/max\|ref\| (worst) | new (worst) | old: fraction == bf16(ref) | new: fraction == bf16(ref) | new == old | deterministic |
|---|---|---|---|---|---|---|---|---|
| in_proj_qkv | 1/6/8 | 5 | 3.3e-2 / 2.6e-2 / 2.8e-2 | 2.5e-3 | 0.06-0.12 | 1.000 | <=0.12 | yes |
| kda_o_proj | 1/6/8 | 5 | 3.4e-2 / 2.8e-2 / 2.8e-2 | 3.5e-3 | 0.07-0.09 | 1.000 | <=0.09 | yes |
| dense_gate_up | 1/6/8 | 3 | 1.3e-2 / 8.5e-3 / 8.5e-3 | 2.9e-3 | 0.07-0.10 | 1.000 | <=0.10 | yes |
| dense_down | 1/6/8 | 3 | 2.2e-2 / 3.2e-2 / 3.2e-2 | 3.1e-3 | 0.04-0.12 | >=0.999 | <=0.12 | yes |
| shared_gate_up | 1/6/8 | 5 | 4.7e-2 / 4.0e-2 / 3.5e-2 | 2.9e-3 | 0.06-0.08 | 1.000 | <=0.08 | yes |
| shared_down | 1/6/8 | 5 | 2.1e-2 / 3.0e-2 / 2.8e-2 | 3.2e-3 | 0.07-0.10 | 1.000 | <=0.10 | yes |
| lm_head | 1/6/8 | - | 2.6e-2 / 3.0e-2 / 3.0e-2 | 2.0e-3 | 0.07 | 1.000 | 0.07 | yes |

- The new kernel's max abs error is lower than DeepGEMM's in **81/81** cases, typically by 5-15x.
- Its remaining error is just the final bf16 output rounding (half an ulp, about 3.4e-3 relative). The DeepGEMM
  error comes from quantising activations to e4m3 with UE8M0 scales, with p99 relative error around 1 on small outputs.
- **Consequence for end-to-end (lead):** outputs WILL differ from the old build. Only 7-12% of values are
  bit-identical with DeepGEMM, and lm_head logits move by up to about 3% of max|logit|. The change is toward the
  exact result, so the BF16-reference decode KLD should go down rather than stay flat. Greedy agreement with the old
  build will be lower than two old-build runs agree with each other. That is expected from an accuracy increase, and
  the KLD harness is the right judge.
- Hook test (`fp8smallm/test_hook.py`): uses real vLLM `RowParallelLinear` / `MergedColumnParallelLinear` with
  Fp8Config. vLLM selects DeepGemmFp8BlockScaledMMKernel, and the prefix and scale are prepared correctly. Through
  the hook, M=1/6/8 output equals the standalone kernel, and M=16 output equals DeepGEMM (prefill unchanged).
- **Not yet done:** activations captured from a live server. The agent `lead` was not reachable by message. Capture
  is built in; see below.

## How to enable / integrate
- `spark/flash/nq_flash_plugin.py` calls `nq_fp8_smallm.install()` at the end of `install()` (3 lines). With
  `NQ_FP8_SMALLM` unset this does nothing.
- To enable, mount `spark/flash/nq_fp8_smallm.py` and `spark/flash/fp8smallm.cu` next to the plugin
  (`/nq/spark/flash`) and set `NQ_FP8_SMALLM=1`. Optionally set `NQ_FP8_SMALLM_BUILD=/data/build`; the JIT build
  takes about 1 minute the first time.
- What the patch does:
  - wraps `Fp8LinearMethod.process_weights_after_loading` to add `layer._nq_sm_scale`;
  - routes `Fp8LinearMethod.apply` (FlashFp8LMHead included) to the new kernel when the input is bf16 with 1..8 tokens;
  - sends everything else to DeepGEMM unchanged.
- Real-activation capture: set `NQ_FP8_SMALLM=1 NQ_FP8_SMALLM_CAPTURE=/data/fp8cap NQ_FP8_SMALLM_CAPTURE_N=3`. The
  model still receives the DeepGEMM output, so the run is unchanged, only slower. Then run
  `bash drun.sh fp8smallm/compare_capture.py /data/fp8cap` on the Spark under the shared lock.
- Spark helpers: `drun.sh` (SHARED lock, or `LOCKMODE=-x`), `fp8smallm/run_test.sh`, `fp8smallm/final_timing.sh`.
