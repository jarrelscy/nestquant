# GLM-5.3-Flash on a 128 GB Mac

This folder runs GLM-5.3-Flash on one Apple silicon Mac with 128 GB of memory. It uses the NestQuant 1.5/4-bit checkpoint, a native MLX and Metal runtime, and DFlash2 speculative decoding. It serves an OpenAI- and Anthropic-compatible API, so Claude Code and other clients can use it.

- Model: [jarrelscy/GLM-5.3-Flash-NestQuant-1.5-4bit](https://huggingface.co/jarrelscy/GLM-5.3-Flash-NestQuant-1.5-4bit)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
- Setup guide: [RECIPE.md](RECIPE.md)

## Speed and quality

Measured on an M5 Max (40-core GPU, 128 GB) on AC power, macOS 27.2. Peak memory is about 86 GiB.

| Workload | Decode tok/s | Result |
|---|---:|---|
| Coding benchmark, 6 tasks, DFlash2 | about 37 average | Editing and fixing code 41-52, new code and tests 30-34, prose about 26 |
| Coding benchmark, 6 tasks, no drafting | about 25.5 average | |
| Terminal-Bench 2.1 with Claude Code, first 20 of 89 tasks | 39.7 overall, median request 30 | 19/20 passed (95%) |
| MMLU-Pro, first 152 test questions, through the server | 26.2 average, median 30 | 128/152 correct (84.2%) |
| GSM8K, first 100 test problems | 34.0 | 99/100 correct |

- **Prefill:** about 260-400 tok/s for new prompts. A 77,604-token prompt took 213 s (364 tok/s).
- **Context:** up to 131,072 tokens. Keep clients near 110K to stay under about 98 GiB.
- **Variation:** single runs vary by about ±15%, because draft acceptance depends on the generated text. Under hours of continuous load the GPU slows down, so expect lower and more variable speed than short benchmarks show. See [RECIPE.md](RECIPE.md#sustained-speed).
- **Terminal-Bench:** the first 20 tasks are the alphabetical start of the list, not a random sample. Z.ai reports 84.3% for the full-precision model over all 89 tasks.

## Quick start

Full steps, disk needs (about 360 GB) and options are in [RECIPE.md](RECIPE.md).

```sh
git clone -b macos-fast-decode https://github.com/jarrelscy/nestquant.git
cd nestquant
uv venv --python 3.12 .venv-macos
uv pip install --python .venv-macos/bin/python -r macos/requirements.txt 'mlx-vlm==0.7.12'
# download the model, prepare the native files and the drafter: RECIPE.md sections 3 and 4
macos/scripts/startnq.sh      # server on port 8000, ready in about 2 minutes
macos/scripts/stopnq.sh
```

Use it with Claude Code:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=local ANTHROPIC_MODEL=glm5.3-flash \
CLAUDE_CODE_ATTRIBUTION_HEADER=0 CLAUDE_CODE_MAX_CONTEXT_TOKENS=110000 CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536 \
API_TIMEOUT_MS=7200000 CLAUDE_STREAM_IDLE_TIMEOUT_MS=3600000 claude
```

Watch the server with `macos/scripts/nqstat.py -w`, or build the desktop widget with `macos/widget/build.sh`.

## What the server does

- One request at a time. Other requests wait in a queue.
- Endpoints: `POST /v1/chat/completions` (OpenAI), `POST /v1/messages` (Anthropic) and `GET /v1/models`. The model is listed as `glm5.3-flash` and `local`.
- Images, sent as OpenAI `image_url` parts.
- Thinking on request, with a budget that stops long reasoning (16,384 tokens by default).
- Prompt caching: the live conversation and up to 4 others stay in memory. Sessions that start with the same system prompt reuse it.
- Optional API key (`NQ_API_KEY`). Without one, anyone on your network can use the server.

## How it works

- **Experts:** a custom Metal kernel decodes the NestQuant weights on the GPU. All experts stay in memory at 1.5 bits. The checkpoint's expert predictor picks which experts to upgrade to 4 bits, and those upgrades stream from the SSD in the background. About half of expert calls run at 4 bits.
- **Speculative decoding:** DFlash2 drafts up to 7 tokens, and the main model checks them in one pass at full precision. Output matches plain decoding. The runtime checks only as much of each draft as is likely to be accepted.
- **Prefill:** layer by layer, with every routed expert at 4 bits.
- **Backbone:** attention, dense layers, shared experts and the router run as MLX 4-bit with 8-bit embeddings. This is lower precision than the checkpoint's reference runtime, which uses 8-bit.
- **Neural Engine:** the expert predictor can run on the Neural Engine through Core ML, which frees CPU time. Other parts were tried there and were slower than the GPU.

## Other documents

- [RECIPE.md](RECIPE.md): setup, server settings, presets, the shared KV cache, Terminal-Bench and benchmark commands.
- [PERFORMANCE.md](PERFORMANCE.md): detailed measurements.
- [HISTORY.md](HISTORY.md): how the runtime was built, including slower early paths, checks and experiments.
- [ASYNC.md](ASYNC.md): the guarded validation procedure for background expert reads.
