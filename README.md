# NestQuant: GLM-5.3-Flash on a 128 GB Mac

This branch (`macos-fast-decode`) runs GLM-5.3-Flash on one Apple silicon Mac with 128 GB of memory. It serves an OpenAI- and Anthropic-compatible API, so Claude Code and other clients can use it.

- Model: [jarrelscy/GLM-5.3-Flash-NestQuant-1.5-4bit](https://huggingface.co/jarrelscy/GLM-5.3-Flash-NestQuant-1.5-4bit)
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
- Overview: [macos/README.md](macos/README.md)
- Setup guide: [macos/RECIPE.md](macos/RECIPE.md)

## Speed and quality

Measured on an M5 Max (40-core GPU, 128 GB) on AC power, macOS 27.2. Peak memory is about 86 GiB.

| Workload | Decode tok/s | Result |
|---|---:|---|
| Coding benchmark, 6 tasks, DFlash2 drafting | about 37 average | Editing and fixing code 41-52, new code and tests 30-34, prose about 26 |
| Coding benchmark, 6 tasks, no drafting | about 25.5 average | |
| Terminal-Bench 2.1 with Claude Code, first 20 of 89 tasks | 39.7 overall, median request 30 | 19/20 passed (95%) |
| MMLU-Pro, first 152 test questions, through the server | 26.2 average, median 30 | 128/152 correct (84.2%) |
| GSM8K, first 100 test problems | 34.0 | 99/100 correct |

- **Prefill:** about 260-400 tok/s for new prompts.
- **Context:** up to 131,072 tokens.
- **Variation:** single runs vary by about ±15%. Speed drops under hours of continuous load.
- **Terminal-Bench:** the first 20 tasks are the alphabetical start of the list, not a random sample. Z.ai reports 84.3% for the full-precision model over all 89 tasks.

## Quick start

You need a 128 GB Apple silicon Mac, about 360 GB of free disk, the Xcode Command Line Tools and [uv](https://docs.astral.sh/uv/).

```sh
git clone -b macos-fast-decode https://github.com/jarrelscy/nestquant.git
cd nestquant
uv venv --python 3.12 .venv-macos
uv pip install --python .venv-macos/bin/python -r macos/requirements.txt 'mlx-vlm==0.7.12'
# download the model, prepare the native files and the drafter: macos/RECIPE.md section 3
macos/scripts/startnq.sh      # server on port 8000, ready in about 2 minutes
```

Then point Claude Code at it:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=local ANTHROPIC_MODEL=glm5.3-flash \
CLAUDE_CODE_ATTRIBUTION_HEADER=0 CLAUDE_CODE_MAX_CONTEXT_TOKENS=110000 CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536 \
API_TIMEOUT_MS=7200000 CLAUDE_STREAM_IDLE_TIMEOUT_MS=3600000 claude
```

## The idea: nested quantisation for MoE experts

Each routed expert is stored once, as a low-bit base plus a refinement. Base plus refinement decodes to the 4-bit version of the same weights, so the levels are nested. The base of every expert stays in memory. Only the refinements of the "hot" experts, the ones the model is about to use, are read from the SSD. A model too big for the machine at 4 bits runs in close to the memory of its low-bit base, while much of the work runs at 4 bits.

- **Decode:** a predictor watches recent routing and keeps the experts most likely to be used at 4 bits. The rest run at the base level.
- **Prefill:** runs layer by layer, with every expert at 4 bits.
- **Hot experts trade against memory:** more 4-bit slots give better quality, and less memory is left for context.

On the Mac the base is 1.5 bits. About half of expert calls run at 4 bits.

## Other runtimes

| Runtime | Hardware | Where |
|---|---|---|
| GLM-5.3 Flash, Mac (this branch) | One 128 GB Apple silicon Mac | [macos/](macos/README.md) |
| GLM-5.3 (vision), 2/4 bit | 4x RTX PRO 6000 Blackwell; 83 tok/s decode, about 1,900-2,000 tok/s prefill, 1M context | [GPU-SERVER.md](GPU-SERVER.md), and branch `main` |
| GLM-5.3 (vision), 1.75/4 bit | 4x RTX PRO 6000 capped at the memory of 2x DGX Spark | [GPU-SERVER.md](GPU-SERVER.md#175-4-bit-at-2x-dgx-spark-memory-startsh-up-spark) |
| Amazon Ergo, 1.5/4 bit | 4x RTX PRO 6000 Blackwell | Branch [`ergo`](https://github.com/jarrelscy/nestquant/tree/ergo) |

## Repo layout

- `macos/`: the Mac runtime, server, widget and benchmarks.
- `sm120/`, `streaming/`: the GPU server.
- `BRIEF.md` goals and constraints, `DESIGN.md` the format and adopted decisions, `LITERATURE.md` notes.
- `threads/NN-*/`: one folder per research thread, each with code, results and a `REPORT.md`.
