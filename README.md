# NestQuant

**The idea: nested quantisation for MoE experts.** Each routed expert is stored once, as a low-bit base plus a
refinement residual. Base + residual decodes to the high-bit version of the same weights, so the levels are nested.
The base for every expert stays in VRAM. Only the residuals of the "hot" experts, the ones the router is about to
use, are read from NVMe into a pool of 4-bit slots. A model too big for the GPUs at 4 bits runs in close to the
memory of its low-bit base, while most of the work runs at 4 bits:

- **Decode:** a predictor watches recent routing and keeps the experts most likely to be activated in the 4-bit
  slots. The rest run at the base level.
- **Prefill:** runs layer by layer. Every expert of the current layer is loaded at 4 bits while the next layer's
  residuals stream in, so prefill runs at 4 bits throughout.
- **Hot experts trade against KV cache.** The 4-bit slot pool and the KV cache share one VRAM budget. More slots
  give better decode quality; more KV gives longer context.

## Ergo (branch `ergo`, current)

[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T total, 55B active, 256 experts top-8, 1M context) as
NestQuant 1.5/4 on 4x RTX PRO 6000 Blackwell (96 GB each, TP4). Weights:
[jarrelscy/Ergo-NestQuant-1.5-4bit](https://huggingface.co/jarrelscy/Ergo-NestQuant-1.5-4bit). Quick start and SSD
tuning: [sm120/serve/ergo/README.md](sm120/serve/ergo/README.md).

| | |
|---|---|
| Nested levels | 1.5-bit base (1.52 bits/weight, always in VRAM, ~50 GB per GPU) + residual -> 4-bit (4.19 bits/weight) |
| Hot experts (4-bit slots) | 53 of 256 per layer (20.7%) at the 1M config, a 17.7 GiB pool per GPU |
| Max KV context | 1,048,576 tokens per request (KV pool 1,057,853 tokens; FP8 KV on the global layers, BF16 on sliding-window layers) |
| Activated experts served at 4 bits, decode | ~64% of routes, ~75% of routing salience live at 53 slots (jT salience predictor, swap cap 12, RAM tier) |
| Activated experts served at 4 bits, prefill | 100% (every prefill chunk of >= 256 new tokens) |
| Slot vs context trade | one more slot on every layer costs ~342 MiB per GPU, about 40K tokens of KV |
| Speed | decode 88-92 tok/s on code, 68-76 on prose (DSpark draft); prefill ~1,080 tok/s at 8K with the default 16 GB/GPU RAM tier (1,341 at 33 GB), ~2,400 at 64K |
| Quality | KL vs Amazon's MXFP4 release 0.071 (held-out text, 4-bit prefill); forced decode KL 0.056 (full vocabulary, every position through real decode, 8 held-out windows; GLM-5.3-Flash 0.090 the same way) |
| Serving | one request at a time by default (`SEQS=1`): concurrent requests share one hot set, which hurts quality |

Estimated 4-bit share of activated experts with more slots (hot-set predictor, offline eval on held-out decode
routing; the oracle knows the next window's routing):

| 4-bit slots per layer | predictor | oracle |
|---|---|---|
| 58 | 72.4% | 75.0% |
| 72 | 77.9% | 80.9% |
| 80 | 80.6% | 83.7% |

The offline eval refreshes the hot set every 16 tokens and assumes each swap lands at once. Live serving caps swaps
per refresh and waits on NVMe reads, so the live share at 53 slots (56-63%) is below these numbers.

## GLM-5.3 (earlier, branch `main`)

Dynamic 2–4 bit version: a 2-bit trellis base stays resident in VRAM; the 3- and 4-bit refinement planes stream from
SSD on demand. Running on GLM-5.3 (vision), 4× RTX PRO 6000 (SM120, 96 GB each), TP4 + DCP4, MTP ns=3.

## How it works

- **One nested artifact.** Each routed expert is a 2-bit trellis base plus stacked 3/4-bit refinement
  bytes. The base is always loaded; refinement planes promote an expert to 3 or 4 bit.
- **Only the hot experts float.** A few experts per layer carry most of each token. A predictor picks that
  hot set and the streamer promotes/demotes planes to match. The rest sit at the 2-bit base.
- **Predictor.** Prod uses `jF` (joint): a small GPU transformer on v2 salience features, 77 floating
  experts per layer out of 80 slots, refreshed on a background thread that overlaps decode. A tap scheduler
  (horizon 64) orders the plane reads. `gbdt` (a GBDT on the same features, 26 fixed + 51 floating) is
  still available with `NQ_PREDICTOR=gbdt NQ_SLOTS_PER_LAYER=56`; it has not been re-measured on the
  current config.
- **Prefill.** During prefill the pool borrows free KV pages to hold 155 slots per layer and returns them
  for decode. When the KV pool is nearly full, used KV of some layers is parked in host RAM for the borrow.
- **Hot experts trade against KV.** The floating pool and the KV cache share one VRAM budget, so you pick
  more hot experts (quality) or more context. See below.

## Measured

2026-10-03, commit 8c8f9d5, default `./start.sh` config: 1M context (KV pool 1,083,392 tokens),
`NQ_UTIL=0.925`, 80 slots/layer, jF predictor, dual-NVMe reads, concurrency 1, MTP ns=3.

| | |
|---|---|
| Decode, empty context | 83.0 tok/s (32.6 steps/s, 2.60 accepted/step; median of 3) |
| Decode, 16K context | 78.8 tok/s (31.6 steps/s) |
| Prefill | ~1900–2000 tok/s |
| KLD vs BF16 teacher | 0.0256 mean over 4 windows (0.0147 / 0.0612 / 0.0136 / 0.0130) |
| Hot share in decode | 0.627 of activated experts served at 4 bit (held-out generations) |
| Needles | retrieved at 43K and 947K |

Decode runs range 77–89 tok/s with MTP acceptance; steps/s stays at ~31–33. KLD is full-vocab,
teacher-forced on the live server (`NQ_KLD_HOOK=1`) over the same four windows as
`threads/34-tr3/REPRODUCE.md`. Tensor-parallel all-reduce uses the b12x PCIe kernel with fused
add+RMSNorm (NCCL alone was 2.5% slower).

## Run it

```bash
./start.sh            # fetch what is missing, build kernels, start, wait for /v1/models (up is default)
./start.sh smoke      # "The capital of France is ..." coherence check
./start.sh logs
./start.sh down
```

OpenAI-compatible on `:8001`, served as `glm-5.3-nq` (alias `local`). Weights:
[huggingface.co/jarrelscy/GLM-5.3-NestQuant-2-4bit](https://huggingface.co/jarrelscy/GLM-5.3-NestQuant-2-4bit).

`start.sh` fetches or builds, once:
- the serving image `NQ_IMAGE` (public on Docker Hub): SM120 vLLM fork with the GLM-5.3 kernels and
  NestQuant hooks;
- the base checkpoint `NQ_MODEL_DIR` (~44 GB from HF `base/`): the GLM-5.3 NVFP4/ARVQ hybrid without its
  routed experts, i.e. attention, shared experts, dense layers 0-2, the MTP layer, embeddings/lm_head, the
  vision tower, tokenizer and config. Downloaded to `$NQ_MODELS_ROOT/jarrelscy/GLM-5.3-NQ-base` by default;
  `NQ_BASE_REPO` selects the HF repo it comes from (default this one);
- the NestQuant records `NQ_REPACK_DIR` (~393 GB from the HF repo root: `rankN.json`, `rankN.bin`, `res/`);
- the jF predictor `NQ_PREDICTOR_DIR` (HF `serving/predictor/`);
  records come from `NQ_REPACK_REPO`, the predictor from `NQ_PREDICTOR_REPO` (both default to this one);
- liburing 2.5 and lightgbm, built/installed inside the image;
- the NestQuant kernels. The first boot also builds the torch.compile cache and takes longer.

You supply:
- 4× RTX PRO 6000 Blackwell (SM120, 96 GB each), records on fast NVMe (~11 GB/s plane-read ceiling);
- optionally a copy of `rank*.bin`, `rank*.json`, `artifact_stamp.json` on a second NVMe at
  `NQ_REPACK_ALT_DIR` for dual-drive reads. Without it `start.sh` reads from one drive.

Every host path is an env var with a default matching the reference box:

```bash
NQ_MODELS_ROOT=/mnt/models NQ_MODEL_DIR=/data/models/glm-5.3-nq-base \
NQ_REPACK_DIR=/mnt/nq-repack NQ_REPACK_ALT_DIR=/mnt2/nq-repack \
NQ_PREDICTOR_DIR=/mnt/nq-predictor ./start.sh
```

All serving defaults live in `sm120/serve/docker-compose.standalone.yaml`; each can be overridden from
the environment. API key via `VLLM_API_KEY` or a gitignored `.env` at the repo root (`NQ_ENV_FILE`);
no key = no auth.

### Trading KV cache for hot experts

`NQ_SLOTS_PER_LAYER` (hot experts) and `NQ_MAXLEN` (max context) draw from the same VRAM budget, so set
them together. Per GPU, one more slot on every layer ≈ **195 MiB**; KV ≈ 13.4 KiB/token (MLA, DCP4), so
**one slot per layer ≈ 15k tokens of context**. At `NQ_UTIL=0.925`, 80 slots (77 floating + 3 for swaps
in flight) leaves a 1.08M-token KV pool.

```bash
# ~120 hot experts per layer, context down to 400k
NQ_SLOTS_PER_LAYER=124 NQ_MAXLEN=400000 ./start.sh
```

+44 slots ≈ +8.4 GiB/GPU ≈ 640k tokens, leaving ~440k. Approximate; check the KV pool size in the boot
log and keep the prefill-peak line a few GiB under 97.9 GB/GPU. If not, trim `NQ_SLOTS_PER_LAYER` or
`NQ_MAXLEN`. This trade was not measured for speed or KLD.

### 1.75-4 bit build

[jarrelscy/GLM-5.3-NestQuant-1.75-4bit](https://huggingface.co/jarrelscy/GLM-5.3-NestQuant-1.75-4bit)
has a 1.75-bit resident base with a 4-bit residual (format `nq-res-v2`, record 2,854,912 B, ~393 GB).
It ships only the records; the base checkpoint and the jF predictor come from the 2-4 bit repo above.

```bash
./start.sh up 1.75          # or NQ_VARIANT=1.75 ./start.sh
```

The preset sets `NQ_REPACK_REPO` to the 1.75 repo, `NQ_REPACK_DIR` (default `/home/jarrelscy/nq-175/hf`),
one-drive reads, `NQ_SLOTS_PER_LAYER=98` and a separate torch.compile cache. Every value can be overridden.
`start.sh` detects `nq-res-v2` records from `rank0.json` and builds the kernel with
`NQ_DEFS=NQ_RK_CODES=0x209,NQ_RK_GU=0x9,NQ_RK_DN=0x201,NQ_BK_CODES=0x3`. Without that the server refuses
to load the records. The smaller base frees ~5.3 GiB/GPU; one slot per layer costs ~204 MiB here, so 98
slots (95 floating) keep the same 1M KV pool as 2-4 at 80.

## Repo layout

- `BRIEF.md` goals/constraints · `DESIGN.md` format spec and adopted decisions · `LITERATURE.md` notes.
- `threads/NN-*/`: one directory per research thread, each with code, results JSON and `REPORT.md`.

Fitting: `12-reference-encoder` (reference encode/decode), `02-feedback-conflict` (nested trellis, dual
feedback), `03-nested-trellis-code` (2+2 mul1 code), `06-expert-objective` (two-sided gate/up rounding),
`08-ood-robustness` (mixed Hessian calibration), `05-exl3-harness` (EXL3/NVFP4 baselines + eval harness).
Inference: `04-decode-kernel` (SM120 tensor-core decode GEMV, additive A4/B2 + fused-B chain),
`13-moe-layer-kernel` (grouped MoE layer kernel + vLLM integration), `10-streaming-system` (plane layout
and streaming policy).

Model weights are not in this repo; fitting scripts expect the GLM FP8 experts at
`/tmp/nestquant/glm53-fp8-experts` (override with `NQ_GLM_SOURCE`).
