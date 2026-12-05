---
license: other
license_name: amazon-ergo-open-weight-license
license_link: https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md
base_model: Amazon-FMR/Ergo
base_model_relation: quantized
pipeline_tag: text-generation
library_name: vllm
language:
- en
tags:
- moe
- quantized
- nestquant
- coding
- conversational
---

# Ergo NestQuant 1.5/4

[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T-parameter MoE, 55B active, 1M context) with its routed
experts re-quantized by **NestQuant** into a nested 1.5-bit / 4-bit code. It runs on **4x RTX PRO 6000 Blackwell
(96 GB)** with the full 1M-token context:

- every expert is resident on the GPUs at the 1.5-bit level (~50 GB per GPU);
- a floating set of hot experts is upgraded to 4 bits (4.19 bpw) by adding a residual read from NVMe, steered by a
  routing predictor;
- long prompts are prefilled layer-major, with every routed expert at 4 bits.

Everything outside the routed experts is Amazon's release unchanged. Attention, shared expert and dense-layer linears
are quantized to FP8 at load; the embedding (F32), LM head (BF16), norms and router stay as released. The KV cache is
FP8 on the 16 global-attention layers and BF16 on the sliding-window layers.

This is a community quantization, not an Amazon release. Use is governed by the
[Amazon Ergo Open-Weights License](LICENSE.md) (included, with its Acceptable Use Policy, Exhibit A).

## Results

Measured on 4x RTX PRO 6000 Blackwell Max-Q (96 GB), 250 W power cap, PCIe (no NVLink), TP4, 4 NVMe drives, with the
`serve_ergo.sh` production defaults. Single request (c1).

| | |
|---|---|
| prefill (layer-major, every routed expert at 4 bits) | 8K 1,341 tok/s · 32K ~2,150 · 64K 2,201-2,371 · 128K ~2,016 |
| decode, code | 92-97 tok/s (DSpark draft, FP8, k=3; mean accepted length ~2.7) |
| decode, prose | 67-81 tok/s (accepted length 1.9-2.3) |
| decode at ~1M context | 77 tok/s |
| 4-bit share of activated experts, decode | ~56-63% live (per-2K-window oracle ~60%, static prior ~39%), ~53 4-bit slots per layer at 1M context |
| 4-bit share of activated experts, prefill | 100% (every prefill chunk of >= 256 new tokens) |
| KL(native ‖ this), teacher-forced, held-out text | **0.071** ± 0.001 at full 4-bit prefill (NLL 1.1519 vs native 1.1494) |
| needle in a haystack (depth 0.5) | pass at 128K, 512K and 768K; miss at 1M |
| terminal-bench 4 | in progress |

"Native" is Amazon's MXFP4 release. KL is measured on 130,919 held-out positions (153 segments of public chat, code,
reasoning, agent and tool-calling text not used for calibration; top-64 log-probs + tail estimate). For reference, the
same text run on the decode-time hot-set path (part 1.5-bit, part 4-bit) gives KL 0.140. Short prompt chunks used that
path in earlier configs; the default now runs every prefill chunk of >= 256 tokens at 4 bits.

Hardware notes: host RAM in the 256 GB class (the server pins a 33 GB per-GPU RAM tier for the prefill ring and used
166 GiB of host memory; `RING_RAM_GB` lowers it at a prefill-speed cost). NVMe bandwidth sets the prefill speed: the
4-bit residuals are read from SSD on every prefill sweep and hot-set swap.

### Expert quantization

| level | bits / weight | held-out relative error of the expert output (9-expert pilot) |
|---|---|---|
| 1.5-bit base (L2) | 1.52 | 0.219 |
| 4-bit (L4 = base + residual) | 4.19 | 0.035 |

Single layer, all experts at one level (layer 33, 65,536 held-out rows): layer-output cosine 0.99918 at 1.5 bits,
0.99998 at 4 bits. The encoder weights errors by what reaches the layer output (router weight, the per-expert output
RMSNorm and the post-FFN gains; two-sided for the down projection), calibrated on 3.67M tokens.

## Serve

Requirements: 4x 96 GB SM120 GPUs (RTX PRO 6000 Blackwell), Docker with the NVIDIA container toolkit, ~633 GB of disk
(several NVMe drives help), ~256 GB host RAM, the `hf` CLI, and an API key in `VLLM_API_KEY`. No repacking: this repo is
the serve format.

```bash
git clone -b ergo https://github.com/jarrelscy/nestquant && cd nestquant/sm120/serve/ergo
./start_ergo.sh download /models/Ergo-NestQuant-1.5-4bit
./start_ergo.sh shard /models/Ergo-NestQuant-1.5-4bit /nvme1,/nvme2,/nvme3,/nvme4   # optional, more SSD bandwidth
./start_ergo.sh up /models/Ergo-NestQuant-1.5-4bit                                    # OpenAI API on :8001
```

It runs the official `vllm/vllm-openai:amazon-fmr-ergo` image (Ergo chat template, reasoning and tool parsers, strict
thinking) with a bind-mounted overlay that swaps in the NestQuant expert kernels, and DSpark speculative decoding with
the FP8 draft in `draft/`. An optional speed-proportional stripe copy of the residuals (`stripe_nvme.py`, ~360 GB)
speeds up short prefills; its drive layout is box-specific (see the README). Knobs (env): `NHOT` (4-bit slots per layer), `MAXLEN`, `MNBT` (prefill chunk),
`LMPFW_MIN` (smallest chunk that runs at 4 bits), `SPEC_K` (draft tokens; empty = no draft), `RING_RAM_GB`, `PORT`; see
`serve_ergo.sh` and the [README](https://github.com/jarrelscy/nestquant/tree/ergo/sm120/serve/ergo) (final config, open
items).

## Files

| path | contents |
|---|---|
| `layers/L{1..63}/tp{0..3}.safetensors` | NestQuant 1.5/4 routed experts, 4 tensor-parallel shards per layer (`manifest.json`: format, per-projection meta, checksums) |
| `model/` | Amazon's non-expert weights (as released), config without the MXFP4 quantization block, tokenizer, chat template |
| `serving/prior.json`, `serving/prior_decode.json` | routing priors for the initial hot set (prefill / decode) |
| `serving/predictor/net_cnt.pt` | hot-set predictor (small net over recent routing counts, refreshed every 16 tokens; EMA fallback), `eval_slots.json` = its offline evaluation |
| `draft/` | [Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark) speculative-decoding draft converted to block FP8 (`dspark_fp8.py`); same license, `draft/LICENSE.md` |
| `LICENSE.md` | Amazon Ergo Open-Weights License + Acceptable Use Policy (Exhibit A) |

Recipe (encoder, capture, predictor, kernels, serve): https://github.com/jarrelscy/nestquant/tree/ergo
