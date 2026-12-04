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

Measured on 4x RTX PRO 6000 Blackwell Max-Q, 250 W power cap, PCIe (no NVLink), TP4. Single request (c1) unless noted.

| | TODO |
|---|---|
| decode, short prompt, code | TODO tok/s |
| decode, short prompt, prose | TODO tok/s |
| decode at 128K / 512K / ~1M context | TODO / TODO / TODO tok/s |
| prefill (layer-major, all experts 4-bit) 8K / 64K / 1M | TODO / TODO / TODO tok/s |
| 4-bit share of activated experts, decode (live / per-2K-window oracle, same slots) | TODO % / TODO % |
| 4-bit share of activated experts, prefill | TODO % |
| hot slots per layer at 1M context | TODO |
| KL(native MXFP4 ‖ this) on held-out text, teacher-forced | TODO (native NLL TODO, this TODO) |
| needle at ~1M tokens | TODO |

"Native" is Amazon's MXFP4 release. Held-out text = 64 windows x 2048 tokens of public chat, code, reasoning, agent and
tool-calling data not used for calibration (top-64 log-probs + tail estimate).

### Expert quantization

| level | bits / weight | held-out relative error of the expert output (9-expert pilot) |
|---|---|---|
| 1.5-bit base (L2) | 1.52 | 0.219 |
| 4-bit (L4 = base + residual) | 4.19 | 0.035 |

Single layer, all experts at one level (layer 33, 65,536 held-out rows): layer-output cosine 0.99918 at 1.5 bits,
0.99998 at 4 bits. The encoder weights errors by what reaches the layer output (router weight, the per-expert output
RMSNorm and the post-FFN gains; two-sided for the down projection), calibrated on 3.67M tokens.

## Serve

Requirements: 4x 96 GB SM120 GPUs (RTX PRO 6000 Blackwell), Docker with the NVIDIA container toolkit, ~630 GB of disk
(several NVMe drives help), the `hf` CLI. No repacking: this repo is the serve format.

```bash
git clone -b ergo https://github.com/jarrelscy/nestquant && cd nestquant/sm120/serve/ergo
./start_ergo.sh download /models/Ergo-NestQuant-1.5-4bit
./start_ergo.sh shard /models/Ergo-NestQuant-1.5-4bit /nvme1,/nvme2,/nvme3,/nvme4   # optional, more SSD bandwidth
./start_ergo.sh up /models/Ergo-NestQuant-1.5-4bit                                    # OpenAI API on :8001
```

It runs the official `vllm/vllm-openai:amazon-fmr-ergo` image (Ergo chat template, reasoning and tool parsers, strict
thinking) with a bind-mounted overlay that swaps in the NestQuant expert kernels. Knobs (env): `NHOT` (4-bit slots per
layer), `MAXLEN`, `MNBT` (prefill chunk = layer-major window), `LMPF` (0 = off), `PORT`; see `serve_ergo.sh`.

## Files

| path | contents |
|---|---|
| `layers/L{1..63}/tp{0..3}.safetensors` | NestQuant 1.5/4 routed experts, 4 tensor-parallel shards per layer (`manifest.json`: format, per-projection meta, checksums) |
| `model/` | Amazon's non-expert weights (as released), config without the MXFP4 quantization block, tokenizer, chat template |
| `serving/prior.json` | routing prior for the initial hot set |
| `serving/predictor/` | hot-set predictor (TODO: describe decode_v1) |
| `LICENSE.md` | Amazon Ergo Open-Weights License + Acceptable Use Policy |

Recipe (encoder, capture, predictor, kernels, serve): https://github.com/jarrelscy/nestquant/tree/ergo
