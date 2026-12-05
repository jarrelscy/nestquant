# Ergo NestQuant 1.5/4: recipe and serve (branch `ergo`)

Weights: https://huggingface.co/jarrelscy/Ergo-NestQuant-1.5-4bit (community quantization of
[Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo), not an Amazon release; Amazon Ergo Open-Weights License).

## Serve (4x RTX PRO 6000 Blackwell, 96 GB each)

```bash
./start_ergo.sh download DIR           # hf download of the serve-ready repo (~633 GB, incl. the FP8 DSpark draft in DIR/draft)
./start_ergo.sh shard DIR /d1,/d2,...  # optional: spread the expert shards over several NVMe drives (sha256-checked copies)
python3 stripe_nvme.py --serve DIR     # optional, recommended: speed-proportional stripe copy of the 4-bit residuals
./start_ergo.sh up DIR                 # vllm/vllm-openai:amazon-fmr-ergo + NestQuant overlay, OpenAI API on :${PORT:-8001}
./start_ergo.sh down
```

Requirements:
- 4x 96 GB SM120 GPUs, Docker + NVIDIA container toolkit, the `hf` CLI, ~633 GB of disk for the repo.
- **Host RAM: 256 GB class.** The production default pins a 33 GB per-rank RAM tier for the layer-major prefill ring
  (`RING_RAM_GB=33`, 4 ranks); the container measured 166 GiB host RSS, and the 251 GB box kept 69-74 GB MemAvailable
  while serving. On a smaller host, lower `RING_RAM_GB` (slower long prefill, more NVMe reads).
- **NVMe bandwidth matters.** 4-bit hot-set swaps and every prefill sweep read the residuals from SSD. The measured box
  has 4 NVMe drives (6.4-13.1 GiB/s O_DIRECT each).
- **Stripes** (`stripe_nvme.py`, `ERGO_STRIPE`): a second copy of the residuals, ~360 GB total, written to
  `/nvme{d}/ergonq2` with each expert placed by drive speed (`--w drive:GiB/s,...`, default = this box's drives 5,1,3,4).
  `serve_ergo.sh` turns it on when `/nvme5/ergonq2/layers/L1/tp0.idx.json` exists. Without it, the ring reads the
  per-layer shards and 8K prefill is slower. Adapt `--w` / `--out` and that check to your drive names.
- An API key: `VLLM_API_KEY` from the environment (or a `.env` / `~/.bashrc` export, read at start, never committed).
  `serve_ergo.sh` refuses to start without one (`NO_AUTH=1` overrides). Both `Authorization: Bearer` and `x-api-key`
  (Anthropic clients) are accepted.

## Final configuration (`serve_ergo.sh` defaults = SERVE_PROD + PF_PROD + DEC_PROD)

- TP4, 1M context (`MAXLEN 1048576`), FP8 KV on the global layers, BF16 sliding-window KV, `UTIL 0.965`, `KVMEM 9.45e9`,
  BF16 embedding, 44 4-bit slots per layer + grow (~50-53 with the 1M config), reserve 3.
- **Prefill (PF_PROD)**: windowed layer-major prefill (LMPFW, `MNBT 8192`, window 131072). Every prefill chunk of
  >= 256 new tokens runs **every routed expert at 4 bits** (`LMPFW_MIN`, runtime knob `/dev/shm/ergo_lmpfw_min_new`).
  Fused prefill GEMMs, window-level MoE, async ring with a 33 GB/rank RAM tier + O_DIRECT stripe reads, GDS off.
  A long prefill also gets a window next to decoding requests (`LMPFW_HOLD=1`; those decodes pause <= 120 s), and SWA
  prefix-cache tails are kept for every 64-aligned point of the prompt's last 256 tokens (`PC_LOOKBACK 256`). That fixes
  the ~1/3-turn prefix-cache misses of multi-turn `/v1/messages` clients.
- **Decode (DEC_PROD)**: DSpark speculative decoding with the FP8 draft, `SPEC_K 3` (4 measured equal, 2 ~4% slower);
  decode megakernel (`ERGO_MK=1`, fused router, fp32 wire, SHOVL); `NQ_DET` deterministic split-K; hot-set predictor net
  (`serving/predictor/net_cnt.pt`, EMA fallback) with swap cap 6 and block length 4x.
- `--enable-prompt-tokens-details` (`PROMPT_DETAILS=1`): Anthropic `cache_read_input_tokens` is filled from the vLLM
  prefix cache.

## Measured (4x RTX PRO 6000 Blackwell Max-Q, 250 W cap, PCIe, 4 NVMe; single request)

| | |
|---|---|
| prefill, all experts 4-bit | 8K 1,341 tok/s, 32K ~2,150, 64K 2,201-2,371, 128K ~2,016 |
| decode, code | 92-97 tok/s (DSpark k=3 FP8 draft, AL ~2.7) |
| decode, prose | 67-81 tok/s (AL 1.9-2.3) |
| decode at depth | 77 tok/s at ~1M context (prefix hit) |
| KL(native MXFP4 \|\| this), 130,919 held-out positions | 0.071 +- 0.001 at full 4-bit prefill (NLL 1.1519 vs 1.1494); 0.140 on the old < 2048-token live hot-set path (no longer the default since the 256-token minimum) |
| needle (depth 0.5) | pass 128K / 512K / 768K, miss at 1M (coherent "not found" answer) |
| warm multi-turn TTFT | ~6-9 s per turn (each suffix >= 256 tokens is one full 4-bit expert sweep) |

Gates: probes, tool-call stress (`gates/tool_stress.py`, 20 calls PASS), auth (401 without/with a wrong key), the
teacher-forced decode quality gate for the megakernel (dNLL +0.0017 +- 0.0044 vs the NCCL path, inside the cross-boot control).

## Known open items

- 1M needle fails (coherent miss); KV-capped windows slow 1M prefill to ~595 tok/s overall (TTFT ~28 min).
- Two boots of the same config differ by mean |dlogprob| ~0.16 on teacher-forced text (boot-dependent prefill/KV
  numerics, suspected Triton/FlashInfer tactic choice; not the megakernel, residency or NQ atomics).
- Short suffixes pay a full sweep (>= 256 new tokens), so agent turns cost ~6-9 s TTFT. `LMPFW_MIN` trades this against
  quality (KL 0.14 on the live path).
- With two prefills at once there is no LMPFW window (mixed ~790 tok/s chunks).
- GPU0/GPU2 run 7-15% slower per kernel (thermals at the 250 W cap). Decode levers not done: fp8 small-M GEMV, NQ MoE
  kernels (~33% of a step), FP8 draft LM head.
- Stripe placement and its `/nvme5` detection are specific to the measured box.

## Files

| file | what |
|---|---|
| `start_ergo.sh` | download / shard / up / down |
| `serve_ergo.sh` | docker run of the official Ergo vLLM image with every production default (SERVE_PROD, PF_PROD, DEC_PROD; knobs in its header) |
| `make_overlay.py`, `overlays/`, `site/` | model patch (routed experts -> `torch.ops.vllm.ergo_nq_moe`), auth (Bearer + x-api-key), sitecustomize hooks |
| `ergo_nq.py` | per-rank kernel planes from the TP4 shards (no repack), decode/prefill paths, slot pool, streamer, hot-set predictor, vLLM worker hook |
| `ergo_lmpf_engine.py`, `ergo_lmpfw.py`, `lmpf_fast.py`, `pf_fused.py` | windowed layer-major prefill: scheduler window/hold, prefix-cache lookback, ring reader (O_DIRECT / stripes / RAM tier), fused GEMMs |
| `ergo_moe.cu`, `mk_*.cu/py` | decode kernels and the decode megakernel |
| `dspark_fp8.py` | DSpark draft -> block-FP8 checkpoint |
| `shard_nvme.py`, `stripe_nvme.py`, `bench_nvme.py` | shard placement, stripe copy (+ `--verify`), O_DIRECT benchmark |
| `test_*.py` | GPU and CPU tests (kernels, runtime, LMPFW, megakernel, prefix-cache hold) |
| `gates/`, `drivers/` | bench (decode/prefill), KLD vs native, needle, probes, tool stress, quality gates |
| `hf_release.py`, `hf_card.md` | HF staging (`plan`) + upload (`upload --workers N`), model card |

## How the serve works

- **Experts at two levels.** Every routed expert is resident at 1.5 bits (3.2 MiB per expert per GPU, ~50 GB per GPU).
  A 4-bit expert adds its residual (5.3 MiB per expert per GPU) in a slot. The kernels read the device table row of
  each routed expert, so a level change is a table-row swap (graph-safe mailbox).
- **Per-route all-reduce.** Ergo RMS-normalizes each expert's output before the weighted sum, so under TP the 8 route
  rows (plus the shared expert) are reduced before the norm.
- **Floating hot set.** Every 16 decode tokens per stream, the predictor picks the hot experts per layer. Promotions
  read the raw residual from NVMe (or page cache) and repack it on the GPU off the critical path.
- **Layer-major prefill.** A prefill window runs each MoE layer with all non-hot experts at 4 bits from a ring: layer
  L+1's residuals stream in while layer L computes.

## Recipe (threads/40-ergo)

MXFP4 reader + layer-by-layer capture (`cap_fwd.py`, `ergo_model.py`), norm-aware error weighting (`ergo_stats.py`),
TP4 encoder glue + campaign (`nqe.py`, `enc_layer.py`, `fin_layer.py`, `campaign.py`), local decode traces
(`ergo_decode.py`, `ergo_nqdec.py`) and predictor training (`pred_*.py`). Prompt sets are built from public HF datasets
(`fetch_prompts.py`, `build_prompts.py`); no traces, prompts or capture data are in this repo.
