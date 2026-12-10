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

## Quick start (4x RTX PRO 6000 Blackwell, 96 GB)

You need 4x RTX PRO 6000 Blackwell (96 GB each), Docker with the NVIDIA container toolkit, host RAM for a ~120 GB server footprint (measured on a 251 GB box),
about 650 GB free on fast NVMe, and the `hf` CLI (`pip install -U "huggingface_hub[cli]"`).

```bash
git clone -b ergo https://github.com/jarrelscy/nestquant && cd nestquant/sm120/serve/ergo
export VLLM_API_KEY=choose-a-key
./start_ergo.sh download /models/ergo     # ~633 GB, includes the DSpark draft
./start_ergo.sh up /models/ergo           # first start takes 10-20 min (kernel build + weight load)
curl -s localhost:8001/v1/chat/completions -H "Authorization: Bearer $VLLM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model": "local", "messages": [{"role": "user", "content": "Hello"}]}'
./start_ergo.sh down                      # stop
```

The server speaks the OpenAI API and Anthropic `/v1/messages` on port 8001 (model names `ergo-nq` and `local`), with
the full 1,048,576-token context (KV pool 1,057,853 tokens) and DSpark speculative decoding. API key: `VLLM_API_KEY`
(Bearer or `x-api-key`).

**Claude Code (or other Anthropic clients).** Point `ANTHROPIC_BASE_URL` at the server, `ANTHROPIC_API_KEY` /
`ANTHROPIC_AUTH_TOKEN` at the key, model `local`, and set (Claude Code 2.1.322-2.1.337, tested):

```bash
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=900000      # window for the unrecognized model name; local hard stop = this - 23000
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=433000     # auto-compacts at min(this, MAX_CONTEXT) - 33000 = 400K
export CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000      # long tool-call arguments are sent whole at the end of the call
export API_TIMEOUT_MS=3600000
```

The window and the compaction point need a gap: with both at 700K a failed compaction leaves 10K before the client
stops with "Prompt is too long". The server sends an SSE `ping` every 15 s while a response is silent
(`VLLM_ANTHROPIC_PING_INTERVAL`), because the Ergo tool parser releases tool-call arguments only when the call
closes; text after a tool call streams at once. Claude Code's deferred-tool `tool_reference` blocks are rendered as text
(`VLLM_ANTHROPIC_TOOL_REF_AS_TEXT`, default on), so ToolSearch no longer returns a 400 or breaks the prefix cache.

**SSD KV cache (`KV_SSD=1`).** Prompt KV is also written to an SSD directory (`KV_SSD_DIR`, size cap `KV_SSD_GB`, default
256), with no host-RAM tier. After a restart or a GPU cache eviction, a long prefix is loaded back instead of prefilled:
a 228K-token prompt resumes in ~25 s instead of ~121 s (195K tokens loaded, 6.5 GB in 3.7 s; the last ~32K tokens, the
DSpark draft window, are recomputed). Keep the directory off the drives that hold the expert residuals.

## Tune for your SSDs

Every long prefill and every hot-set swap reads 4-bit expert residuals from SSD. SSD read bandwidth sets the prefill
speed. Decode is much less sensitive.

1. **One drive, or one RAID-0 array:** download onto it. There is nothing else to do.
2. **Several separate NVMe drives:** measure each drive, then make a stripe copy of the residuals (about 360 GB in
   total). Each drive gets a share in proportion to its speed.

   ```bash
   # read speed of one drive in GiB/s (repeat for each drive, then delete the test file)
   fio --name=rd --filename=/mnt/ssd0/fio.tmp --size=16G --direct=1 --rw=read --bs=4M --ioengine=libaio --iodepth=32 \
       --runtime=20 --time_based
   # stripe copy: {d} in the pattern is the drive id; the list is id:GiB/s for each drive
   ./start_ergo.sh stripe /models/ergo "/mnt/ssd{d}/ergo" "0:7.0,1:7.0,2:3.5"
   STRIPE="/mnt/ssd{d}/ergo" STRIPE_W="0:7.0,1:7.0,2:3.5" ./start_ergo.sh up /models/ergo
   ```

   Faster drives also get more read threads (8 for the fastest drive, the others in proportion). `DQ_THREADS`
   (for example `0:8,1:8,2:4`) overrides this.
3. **Optional:** `./start_ergo.sh shard /models/ergo /mnt/ssd0,/mnt/ssd1,/mnt/ssd2` spreads the per-layer shards over
   the drives too. Decode reads these for hot-set swaps.
4. **Host RAM:** `RING_RAM_GB` (default 16 per GPU, 64 GB in total) keeps part of the residuals in pinned RAM, so
   fewer reads go to SSD. It serves prefill sweeps and decode promotions. More RAM speeds up short prefills only:
   8K prefill is ~1,080 tok/s at 16 GB and ~1,220-1,340 at 33 GB. 64K prefill and decode do not change.
5. **Check the log** (`docker logs ergo-nq`): look for `ergo LMPF ring reads from stripes` and `per-drive read queues`.
   If it says `no stripe copy`, the first drive in `STRIPE_W` has no `layers/L1/tp0.idx.json`.

For reference, the measured box has 4 drives at 13.1, 6.8, 6.8 and 6.4 GiB/s (`STRIPE_W=5:13.1,1:6.8,3:6.8,4:6.4`). It
prefills 8K tokens at 1,341 tok/s and 64K at 2,201-2,371 tok/s.

## About

[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T-parameter MoE, 55B active, 1M context) with its routed
experts re-quantized by **NestQuant** into a nested 1.5-bit / 4-bit code. It runs on **4x RTX PRO 6000 Blackwell
(96 GB)** with the full 1M-token context:

- every expert is resident on the GPUs at the 1.5-bit level (~50 GB per GPU);
- a floating set of hot experts is upgraded to 4 bits (4.19 bpw) by adding a residual read from RAM or NVMe, steered
  by a salience predictor over the request's routing history;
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
| max context / KV cache | 1,048,576 tokens per request (KV pool 1,057,853 tokens; FP8 KV on the 16 global layers, BF16 on the sliding-window layers) |
| 4-bit (hot) experts | 53 of 256 per layer at the 1M config (17.7 GiB slot pool per GPU) |
| prefill (layer-major, every routed expert at 4 bits) | 8K ~1,080 tok/s (1,341 with `RING_RAM_GB=33`) · 32K ~2,150 · 64K ~2,360-2,480 · 128K ~2,016 |
| decode, code | 88-92 tok/s (DSpark draft, FP8, k=3; mean accepted length ~2.7) |
| decode, prose | 68-76 tok/s (accepted length 1.9-2.3) |
| decode KL, forced (GLM-5.3-Flash method) | **0.056** (old count predictor 0.059); full vocabulary, every position through real decode, one request, 8 held-out windows x 2,048 tokens; GLM-5.3-Flash measured 0.090 the same way |
| decode at ~1M context | 77 tok/s |
| 4-bit share of activated experts, decode | ~65% of routes and ~75% of routing salience live (jT predictor with the JT2 refresh every 4 tokens), planned vs resident gap ~0.5 point; ~55 4-bit slots per layer at 1M context |
| 4-bit share of activated experts, prefill | 100% (every prefill chunk of >= 256 new tokens) |
| KL(native ‖ this), teacher-forced, held-out text | **0.071** ± 0.001 at full 4-bit prefill (NLL 1.1519 vs native 1.1494) |
| needle in a haystack (depth 0.5) | pass at 128K, 512K and 768K; miss at 1M |
| terminal-bench 4 (preliminary) | **10 / 15 pass (67%)** so far; run in progress (63 tasks); see below |

"Native" is Amazon's MXFP4 release. KL is measured on 130,919 held-out positions (153 segments of public chat, code,
reasoning, agent and tool-calling text not used for calibration; top-64 log-probs + tail estimate). For reference, the
same text run on the decode-time hot-set path (part 1.5-bit, part 4-bit) gives KL 0.140. Short prompt chunks used that
path in earlier configs; the default now runs every prefill chunk of >= 256 tokens at 4 bits.

The forced decode KL feeds a fixed held-out text one token at a time through the real decode path (hot-set refreshes,
swaps and DSpark drafts as in serving; drafts count only when they match the text) and compares the full next-token
distribution with Amazon's release in BF16.

Terminal-bench 4 (preliminary, 2026-12-08): Claude Code 2.1.322 as the agent through the Anthropic `/v1/messages`
endpoint, one task at a time, 8 h per task, the 3 GPU tasks excluded (63 tasks), auto-compaction at 400K tokens (900K
window). 15 tasks are done: 10 pass, 5 fail, 0 timeouts. Passes: layout-config-recreation2, mp-checkpoint-consolidation,
photonic-waveguide-routing, ks-solver-cpp, react-lead-form, satb-audio-transcription, fin-saccr-rwa,
embedding-drift-monitor, pretrain-shard-corruption, sound-change-cascade. Fails: biped-contact-dynamics, lake-temp-glm,
formal-crypto, cad-model, and takens-embedding-lean (a full Lean formalisation of Takens' theorem; stopped by hand and
counted as a fail). freight-dispatch-shift is being rerun: its earlier tries were lost to serving and client problems
since fixed (a streamer hang, and Claude Code compaction stalling on withheld tool-call output). The decode stack was
updated during the run (count predictor, jT, then JT2 with the faster streamer), so early tasks ran on older settings.
The final numbers and per-task results will replace this note.

Hardware notes: the server pins a 16 GB per-GPU RAM tier (`RING_RAM_GB`) and leaves ~130 GB of a 251 GB host free.
NVMe bandwidth sets the prefill speed: the 4-bit residuals are read from SSD on every prefill sweep and hot-set swap.
Serve one request at a time (`SEQS=1`, the default): concurrent requests share one hot set, which hurts quality.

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
(several NVMe drives help), host RAM for a ~120 GB server footprint, the `hf` CLI, and an API key in `VLLM_API_KEY`. No repacking: this repo is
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
speeds up short prefills; see "Tune for your SSDs" above. Knobs (env): `NHOT` (4-bit slots per layer), `MAXLEN`, `MNBT` (prefill chunk),
`LMPFW_MIN` (smallest chunk that runs at 4 bits), `SPEC_K` (draft tokens; empty = no draft), `RING_RAM_GB`, `JT2` / `HM` (hot-set refresh; default on, hysteresis 2), `STREAM_FAST` (decode-ranked RAM tier + pipelined SSD reads; default on), `KV_SSD` / `KV_SSD_DIR` / `KV_SSD_GB` (SSD KV cache), `SEQS`
(default 1), `SWAP_CAP`, `NET` (predictor checkpoint), `PORT`; see
`serve_ergo.sh` and the [README](https://github.com/jarrelscy/nestquant/tree/ergo/sm120/serve/ergo) (final config, open
items).

## Files

| path | contents |
|---|---|
| `layers/L{1..63}/tp{0..3}.safetensors` | NestQuant 1.5/4 routed experts, 4 tensor-parallel shards per layer (`manifest.json`: format, per-projection meta, checksums) |
| `model/` | Amazon's non-expert weights (as released), config without the MXFP4 quantization block, tokenizer, chat template |
| `serving/prior.json`, `serving/prior_decode.json` | routing priors for the initial hot set (prefill / decode) |
| `serving/tier_decode_jt2.json` | decode RAM-tier fill order: experts ranked by how often the JT2 refresh promotes them (default tier fill) |
| `serving/predictor/jt_sal.pt` | hot-set predictor (jT: a small transformer over each request's per-block routing counts and routing-weight salience; predicts each expert's salience over the next 64 tokens; 5 MB), `delta_full.json` = per-expert 4-bit benefit weights it uses |
| `serving/predictor/net_cnt.pt` | fallback predictor (small net over recent routing counts), `eval_slots.json` = its offline evaluation |
| `draft/` | [Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark) speculative-decoding draft converted to block FP8 (`dspark_fp8.py`); same license, `draft/LICENSE.md` |
| `LICENSE.md` | Amazon Ergo Open-Weights License + Acceptable Use Policy (Exhibit A) |

Recipe (encoder, capture, predictor, kernels, serve): https://github.com/jarrelscy/nestquant/tree/ergo
