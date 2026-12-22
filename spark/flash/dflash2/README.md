# GLM-5.3-Flash NestQuant + DFlash2 on one DGX Spark (experimental)

> **Experimental.** It has run on one DGX Spark (2026-12-18/19): it serves, passes
> the short smoke checks and has measured decode speeds. The first runs had two
> speculative-decoding bugs that lowered output quality; both are fixed on this
> branch (see [Two speculative-decoding bugs](#two-speculative-decoding-bugs-fixed-2026-12-19)).
> The accepted sampled-ahead KLD result (0.0901) and the readfirst SparkBench
> score (87.5) do **not** apply to this variant. Its own decode KLD (same four
> BF16 windows and scorer) and a SparkBench challenge-tier run are in
> [Faster decode](#faster-decode-2026-12-19); no full-tier SparkBench result is claimed.

This variant takes the accepted [sampled-ahead runtime](../sampled_ahead_sentinel/README.md)
(branch `spark-flash-sampled-ahead`, 08f51c9) and changes four things:

1. **No MTP head.** The GLM-5.3-Flash MTP layer (layer 45: 288 FP8 routed
   experts, attention, shared expert, projections, 6.98 GiB) is not fetched,
   indexed, loaded or run.
2. **Inco AI DFlash2 drafter** (`incoai/GLM-5.3-Flash-DFlash2`) does the
   speculative decoding, through vLLM's `dflash` method. Default K=5 drafts per step.
3. **65,536-token context** (was 262,144 in the accepted run).
4. **More 4-bit expert slots with a larger fixed share**: 3,161 active slots
   (was 2,630), of which 1,054 are fixed (33.3%, was 20%).

## Run on a DGX Spark

**Prerequisites:**
- a native ARM64 DGX Spark (GB10) with CUDA 13-capable drivers and Docker GPU
  support (`docker run --gpus all` works);
- host ZFS memory telemetry at `/proc/spl/kstat/zfs/arcstats`, which the memory
  guard requires (the recipe fails closed without it);
- an idle machine with no other running containers, and at least 5 GiB of free
  host memory at `up`;
- at least 400 GB of free disk. Downloads are about 184 GB (checkpoint without
  the MTP experts and evaluation files, plus the 2.3 GB drafter). The packed
  record file is about 100.5 GB and the FP8 backbone about 14 GB, plus caches;
- the image `docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364`
  (linux/arm64, 12 GB compressed). The DFlash2 vLLM support is bind-mounted
  over this unchanged image, so no image build is needed;
- `python3` (3.10 or later) on the host, and `VLLM_API_KEY` set privately.
  `HF_TOKEN` is optional, since both repositories are public.

**Timing:** on an Enverge GB10 Spark, `docker pull` plus `fetch` took 30 minutes
and left 171 GB in `$NQ_FLASH_DATA`, `prepare` took 36 minutes, and `up` took
7 to 10 minutes to "Application startup complete". `prepare` runs on CPU,
one layer at a time, and writes about 115 GB; plan on 1 to 2 hours. If an MTP
recipe already prepared this data directory, skip both steps: run `fetch` only
for the drafter (it re-checks the checkpoint) and then `prepare-nomtp`, which
takes seconds.

```bash
git clone --branch spark-flash-dflash2 https://github.com/jarrelscy/nestquant.git
cd nestquant
export NQ_FLASH_DATA="$HOME/nq-flash"
export NQ_FLASH_IMAGE='docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364'
export NQ_FLASH_CONTAINER=nq-spark-flash-dflash2
: "${VLLM_API_KEY:?Set your serving API key privately (not in shell history)}"
docker pull "$NQ_FLASH_IMAGE"
bash spark/flash/dflash2/run_spark_dflash2.sh fetch      # checkpoint without mtp_experts-*, drafter @ bf582e4e (sha256 checked)
bash spark/flash/dflash2/run_spark_dflash2.sh prepare    # CPU repack + FP8 backbone + MTP-free index (/data/fp8-backbone-nomtp)
python3 spark/flash/dflash2/recipe.py stage              # hash-check and copy the exact overlays to $NQ_FLASH_DATA/dflash2-runtime
python3 spark/flash/dflash2/recipe.py up                 # idle check, memory guard, start (NUM_SPEC=5 by default)
docker logs -f "$NQ_FLASH_CONTAINER"                     # wait for "Application startup complete" and the nq_flash ready line
bash spark/flash/dflash2/smoke.sh                        # writes $NQ_FLASH_DATA/dflash2-runtime/smoke-<UTC>.json
python3 spark/flash/dflash2/recipe.py down               # stop; keeps serving.log and container state
```

The endpoint is `http://127.0.0.1:8001/v1`, model `glm-5.3-flash-nq`. Keep it
local or reach it through an authenticated tunnel. Before running `up` again,
archive or remove `$NQ_FLASH_DATA/dflash2-runtime/{portable-launch-receipt.json,serving.log}`
and the stopped container. The wrapper will not overwrite a previous run.

**Knobs:**
- `NUM_SPEC`: drafts per step (1 to 7, default 5). Each extra draft costs 4 KV
  pool blocks (0.204 GiB) of KDA speculative state. The launcher sizes the pool
  for the chosen K, but the slot budget below assumes K=5, so K=6 or 7 removes
  0.2 or 0.4 GiB of headroom. K=8 is refused: a verify step must fit in the MoE
  decode kernel's eight rows.
- `NQ_MAXLEN`: context length (default 65,536). The pool is sized from this
  value. Any length up to 70,400 uses the same 5 attention blocks.
- `NQ_FLASH_FIXED_FRACTION` (default 0.3333), `NQ_THINKING=on|off`, `NQ_PORT`.
- `DFLASH2_REVISION`: drafter revision. Hash checks apply only to the default revision.
- Faster decode (on by default, see [Faster decode](#faster-decode-2026-12-19)):
  `NQ_MOE_KERNEL=b`, `NQ_FP8_SMALLM=1`, `NQ_BF16_SMALLM=1`, `NQ_CPP_HOOK=1`,
  `NQ_FLASH_BATCHED_POLICY=1`, `NQ_FLASH_DEFER_COMMIT=1`. Set one to `0`
  (`NQ_MOE_KERNEL=` for the MoE kernel) to turn it off. The first boot builds
  the new kernels into `$NQ_FLASH_DATA/build` (2 to 3 minutes).

### Smoke test

`smoke.sh` (equivalent to `recipe.py smoke`, which runs `smoke.py`) uses only
the Python standard library on the host. It reads `VLLM_API_KEY` from the
environment and never prints it. It checks:

- `/health` and the model id;
- a one-word Paris answer at temperature 0;
- a short code generation (`is_prime`, checked by parsing the code);
- c1 decode tok/s for prose and for code at the server's default sampling
  (512 tokens each), computed as (completion_tokens - 1) / streamed span;
- DFlash2 acceptance from `/metrics` deltas: mean accepted length per verify
  step (1 + accepted/steps), draft acceptance rate, and per-position
  acceptance, for each speed run and for the whole smoke run;
- a needle in a haystack of about 60,000 tokens (calibrated with `/tokenize`,
  kept within 65,536);
- a tool-call round trip (`get_current_weather`, `glm47` parser);
- peak host memory and headroom above the guard's 5 GiB and 4 GiB thresholds,
  from the guard's `host-memory.jsonl`, over the smoke window and the whole
  run, plus `docker stats` and the routing hit rates.

It writes one JSON summary and exits non-zero if any check fails. Use
`--skip needle,tool` to skip checks.

`tps.py` measures decode speed in more detail (prose, code and structured
prompts, plus code after 16.8K tokens of context). It reads `VLLM_API_KEY`,
appends each run to `tps_runs.jsonl` and resumes if rerun after a guard stop.

## Final configuration and memory budget

| | Accepted MTP2 runs (readfirst / sampled-ahead) | This variant |
|---|---|---|
| Speculative decoding | MTP head, K=2 | DFlash2, K=5 (no MTP head) |
| Context | 262,144 | **65,536** |
| KV pool (`--kv-cache-memory-bytes`) | 2.000 GiB (36 blocks x 59.6 MB) | **1.935 GiB** (2,077,560,320 B = 38 blocks x 54.7 MB) |
| MTP layer weights | 6.979 GiB | **0** |
| Drafter weights (BF16) | 0 | **2.181 GiB**, plus a 0.25 GiB runtime allowance |
| Active expert slots | 2,630 | **3,161** (+531, +4.11 GiB) |
| Fixed / floating | 526 / 2,104 (20.0%) | **1,054 / 2,107 (33.3%)** |
| Slots per layer (min / max / mean) | 48 / 114 / 62.6 | **57 / 137 / 75.3** |
| Fixed per layer (min / max) | 9 / 23 | 19 / 45 |
| Spare slots | 8 | 8 |
| Memory left over vs the MTP2 runs | measured steady state ≈ 6.0 to 6.1 GiB free | **+0.50 GiB** by design (estimate, unmeasured) |

`budget.py report` prints these numbers.

**Freed memory** is 6.979 GiB of MTP weights plus 0.065 GiB of KV, a total of
7.044 GiB. The MTP figure is the sum of the layer-45 tensor sizes in the
pinned checkpoint's safetensors headers. The readfirst-era `kld-nomtp` Spark run
showed more host memory free than the matched MTP run: 7.2 GiB more at the 5th
percentile and 8.4 GiB more at the median. That suggests MTP's runtime buffers
free some memory on top of the weights. This extra is **not** counted.

**Spent memory** is 2.181 GiB of drafter weights, a 0.25 GiB drafter runtime
allowance (activations, the aux hidden states of 5 target layers, draft logits)
and a 0.5 GiB safety margin for the untested path. The remaining 4.113 GiB buys
531 more 8,310,784-byte expert records. The memory guard is unchanged: it stops
serving immediately below 4 GiB of available memory, or after 15 seconds below
5 GiB or above 50% full PSI. The accepted sampled-ahead run's steady state was
about 1.0 to 1.1 GiB above the 5 GiB line. This variant aims to leave about
0.5 GiB more than that. Verify this with the smoke summary's `memory` block
before using the variant for anything else. The branch head's untested
sampled-ahead default (1 GiB KV at 110,592 tokens) is not the baseline, because
it never ran on Spark.

**Why the KV pool barely shrinks.** Cutting the context from 262,144 to 65,536
tokens drops the attention blocks from 19 to 5. In this hybrid layout, each of
the 4 KDA groups needs 1 + K state blocks during speculative decoding. That is
24 blocks at K=5, against 9 for MTP2. Removing the MTP MLA layer also raises
the group count from 3 to 4. The drafter's 2,048-token sliding window costs 7
blocks. The count is attention 5 + KDA 24 + kpool tail 1 + drafter 7 + null 1
= 38 blocks. A pool block id is 11 MLA pages (14,080 x 320 B) plus 11 indexer
pages (3,520 x 132 B), which is 54,672,640 B.

**Drafter KV block.** The upstream drafter-group patch shares the MLA tensors
and pads each drafter page to an MLA page, using 64-token drafter blocks. Here
the MLA manager block is 14,080 tokens, so one block id is about 52 MiB, and the
drafter window would take 49 ids (2.5 GiB). `DFLASH2-NQ-BLOCK` instead picks the
largest multiple of 64 that divides 14,080 and fits one MLA page: 704 tokens, or
7 ids. The page is still padded and strided, so the drafter backend must use the
704-token block unsplit. The launcher pins `attention_backend=FLASH_ATTN`.
FLASH_ATTN and TRITON_ATTN accept multiples of 16; FlashInfer on SM12x splits
pages larger than 64 and would corrupt the view. You can override the block
with `NQ_DFLASH2_DRAFT_BLOCK`.

**Fixed share.** The only fixed-share evidence in this repository is the
2026-10-09 local SM120 screen (U050 shape, frequency-ranked fixed IDs, ten
tasks, one seed, 35 tok/s cap). Its ranking was F20 0.782 > F00 0.677 > F05 0.612
> F10 0.597. The salience-ranked F20 then became the accepted default. Nothing
above 20% was measured. The 33.3% used here is a reasoned, **unmeasured**
choice: every added slot becomes a fixed salience-ranked expert, and the
floating (predictor-driven) pool keeps its validated size (2,107 vs 2,104). Four
layers end up with one fewer floating slot than before (layers 10, 12, 26, 37).
The per-layer shape is the U050 flat50 allocation, rescaled to 3,161 by the
same 0.5 x U + 0.5 x uniform largest-remainder formula. `gen_u_distribution.py`
reproduces the shipped 2,630 file exactly before rescaling. The fixed fraction
is applied per layer before rounding, as in [FIXED_EXPERIMENT.md](../FIXED_EXPERIMENT.md).

## How DFlash2 is wired into the pinned vLLM

The image's vLLM (487ecf187 plus `glm5next.patch`) already has the DFlash v1
speculator on the V2 model runner (`method: dflash`, `DFlashDraftModel`). It
lacks three things:
- the DFlash2 architecture (`DFlash2DraftModel`: grouped dynamic convs and a
  top-16 candidate-path selector);
- the EAGLE3 aux-hidden-state interface on Glm5Next, which supplies target
  layers 5/14/24/33/42 with the mHC streams contracted;
- a KV group for the drafter's five sliding-window layers in the GLM-5-Next
  hybrid layout.

`vllm_overlay/` adds these as nine files bind-mounted over `/opt/vllm/vllm`.
They are generated by `vllm_overlay/build.py` from byte-identical image files
and the MIT-licensed patches of the
[GLM-5.3 One-Spark](https://github.com/gitcommit90/glm-5.3-one-spark) recipe
(ddc28b11, which derives from Mia's AI Lab's recipe and upstream vLLM's
`qwen3_dflash2.py`). Local changes: parameterised paths and the
`DFLASH2-NQ-BLOCK` drafter block. `sitecustomize.py` refuses to start if any
mounted file's hash differs.

The drafter shares the target's FP8 LM head and embeddings. Its own KV stays
BF16. Probabilistic draft sampling and standard rejection sampling are used,
as in the One-Spark recipe.

## Interaction with the jT predictor and residual streaming

- **jT/EMA advance only on committed tokens.** A verify step stages K+1 rows
  (the guaranteed first token and K drafts) in `RowLedger`. After rejection
  sampling, `sampled()` commits `K + 1 - num_rejected` rows. Rejected drafts
  never reach the predictor, because they are dropped from the ledger. The next
  step must start at the committed position, or the runtime raises.
- **Sampled-ahead stays correct for any K.** `commit(rows, next_token)` takes
  the last emitted token, which is the bonus or corrected token after the
  accepted prefix. It is the first input row of the next verify block.
  `preforward` advances jT on that one guaranteed row before the forward pass,
  and on no draft row. If the next step's first token or position differs, it
  raises.
- **Verify shape.** K+1 ≤ 8 rows stay on the MoE decode kernel
  (`MoELayer(Bmax=8)`); prefill chunks above 8 rows use the prefill kernel, as
  before. The plugin and the FP4 MLA spec allow MTP with 1 or 2 drafts, or
  DFlash2 with 1 to 7 drafts. Under DFlash2 the DSA indexer runs its existing
  flattened decode path (next_n = K+1, which MTP2's next_n = 3 already used).
  The FP4 sparse attention processes queries in 16-row chunks.
- **Residual streaming.** It is unchanged. A wider verify block activates up to
  8 x (K+1) expert routes per layer per step. Cold routes run at the 1.5-bit
  base, exactly as with MTP. Upgrades are selected from committed-token jT/EMA,
  never from drafts.
- **No MTP code path.** The speculator is DFlash, so the MTP model class is
  never built. The target loader skips layer-45 tensors, as it did under MTP,
  where only the MTP speculator read them. `prepare-nomtp` writes
  `/data/fp8-backbone-nomtp`: symlinks into the unchanged backbone, plus an
  index without layer 45. The MTP experts are then neither required nor read.
  `config.json` keeps `num_nextn_predict_layers: 1`, because the loader's
  layer-45 skip depends on it.

## DFlash2 weights and licence

The launcher downloads the drafter from Inco AI's repository at the pinned
revision `bf582e4eacc1810f76656d1811693ff6c6737d2a` into `$NQ_FLASH_DATA/dflash2`
and checks sha256 `b038e1d9…59dac` (weights) and `c4aeac01…12573` (config). The
weights are never vendored or re-uploaded here. At that revision the model card
states **CC BY-NC-ND 4.0** (research and evaluation; for commercial use,
contact Inco AI). The repository's later head (6cc6c481, 2026-11-10) republished
the same weight file under Apache-2.0. Check Inco's current terms yourself. This
recipe makes no licensing claim on their behalf. The same pin is used by the
One-Spark recipe, whose K sweep (structured / prose / code: K=4 48.6/28.8/37.7,
K=5 53.5/29.9/40.1 tok/s on an EXL3 2.05-bpw target) is the only evidence for
the K=5 default. That is a different target quantization and runtime, so the
numbers will not transfer.

## Files and provenance

`tested-files.sha256.json` (`manifest.py write|check`) lists every staged file
with its source and its status relative to the accepted sampled-ahead KLD run:

- **unchanged** (byte-identical, from `../sampled_ahead_sentinel/`):
  `runtime.py`, `startup_thp.py`, `startup_sentinel.py`, `packet_timing.py`,
  `prewarm_mla.py`, `gdn_attn_initcheck.py`, `sparse_attn_indexer_kpool.py`,
  `guard.py`, `resource_snapshot.py`, `thinking_on.jinja`;
- **changed, so they differ from the accepted KLD run:**
  - `sitecustomize.py`: new hashes, and no KLD capture hook;
  - `nq_flash_plugin.py`: DFlash2 K ≤ 7;
  - `jt_runtime.py`: the `spark_64K_U_3161_flat50` preset;
  - `loader_memory_diagnostic.py`: the slot-total invariant comes from
    `NQ_FLASH_EXPECTED_ACTIVE_SLOTS`, and the drafter's page cache is released;
- **new:**
  - `nq_flash_fp4_kv.py`: the image's file with the K limit widened;
  - `u_distribution_3161_flat50.json`, `run_spark_dflash2.sh`, `budget.py`,
    `prepare_nomtp.py` and `smoke.py`;
  - the nine `vllm_overlay/files/**`.
- **faster decode (2026-12-19), all new or changed relative to the accepted run:**
  - `runtime.py` (now in this directory, from `../sampled_ahead_sentinel/runtime.py`):
    `NQ_CPP_HOOK`, `NQ_FLASH_DEFER_COMMIT`, `NQ_CPP_PIN_SLOTS` and the
    measurement-only `NQ_CPP_EARLY_ROUTER_STATS`; identical behaviour with all
    of them off;
  - `jt_runtime.py`: `NQ_FLASH_BATCHED_POLICY`;
  - `nq_flash_plugin.py`: calls the FP8 small-M installer and, for the deferred
    commit, flushes after `sample_tokens`;
  - `nq_fp8_smallm.py`, `fp8smallm.cu` (from `..`), `bf16_smallm/*` (from
    `../bf16_smallm`), `sm120/moe.py` and `sm120/moeb/*` (from the repository's
    `sm120/`, mounted over the image's `/nq/sm120`);
  - `vllm_overlay/files/models/glm5next/nvidia/model.py`: the measurement-only
    early-router hook (inactive unless `NQ_CPP_EARLY_ROUTER_STATS=1`).
  The end-to-end harness used for the measurements is in `../cpp_e2e/`.

The runtime directory `$NQ_FLASH_DATA/dflash2-runtime` is mounted at the
container path `/data/kld-sampled-ahead-sentinel`. Receipts from the unchanged
modules land there without editing those modules. The MTP2-specific four-window
KLD client, scorer and capture hook are not part of this variant.

## Spark attempts

**2026-12-18, Enverge DGX Spark (GB10, aarch64, 116 GiB, 3.2 TB disk, ZFS ARC 4 GiB cap).**
- `docker pull` and `fetch` finished in 30 minutes. Both drafter sha256 checks passed.
- `fetch` then failed writing `dflash2/REVISION`. The download container runs as
  root, so it created `dflash2/` as root, and the host shell could not write into
  it. Fixed in 8b66a91: the file is now written by a container, which also returns
  `dflash2/` to the calling user. If you hit this on an older checkout, run
  `docker run --rm -v "$NQ_FLASH_DATA:/data" --entrypoint chown "$NQ_FLASH_IMAGE" -R "$(id -u):$(id -g)" /data/dflash2`,
  write `REVISION` by hand, and continue with `prepare`.
- `fetch` was rerun with the fix. It skipped the existing files, passed both
  hash checks, wrote `REVISION` and returned `dflash2/` to `user`.
- Smoke test: health, Paris and `is_prime` pass. Speed at the server default
  (temperature 0.7): prose 9.6 tok/s (mean accepted length 2.15 of 6), code
  22.5 tok/s (5.15). The 60K needle and the tool call did not run: the memory
  guard stopped the server during the needle prefill.
- Decode speed (`tps.py`, c1, 512 tokens, `ignore_eos`, one server lifetime):

  | Case | Prompt tokens | tok/s, temperature 0.7 (3 runs) | median | tok/s, temperature 0 | mean accepted length |
  |---|---|---|---|---|---|
  | Prose | 26 | 10.9, 13.4, 13.2 | 13.2 | 12.6 | 2.2 to 2.4 |
  | Code | 29 | 17.9, 16.8, 18.1 | 17.9 | 19.4 | 3.0 to 3.4 |
  | Structured JSON | 35 | 23.6, 27.0, 20.8 | 23.6 | 25.2 | 4.3 to 4.9 |
  | Code after filler | 16,835 | 14.0, 15.4 | 14.7 | | 3.4 to 3.7 |

  Prefill ran at about 115 tok/s (time to first token 145 s at 16.8K tokens).
  Speed follows acceptance: structured output keeps most of the 5 drafts, prose
  keeps about 1.3.
- Memory guard: it stopped the server twice, both times on the pressure rule
  (full PSI above 50% for 15 seconds), once during the 60K needle prefill and
  once during a short code request. Available host memory stayed at 7.7 to
  8.1 GiB, above both the 5 GiB and 4 GiB lines. The larger slot pool leaves
  less page cache for streaming the remaining expert records, which is the
  likely cause. Fewer slots or a lower `NQ_FLASH_FIXED_FRACTION` are the
  levers to test next.

## Where NestQuant pays (decode model, 2026-12-22)

![NestQuant against a plain expert cache: speed against bits per selected expert, and where NestQuant is faster](docs/nq_pareto.png)

A simple decode model compares NestQuant with a plain expert cache that misses to the SSD, on one DGX Spark with no
drafter. Time per token is non-expert time (35 ms) + expert bytes read at 178 GiB/s + the SSD stall for cache misses
(11 GiB/s, 25% hidden by prefetch). NestQuant keeps a low-bit base of every expert in memory, so it never waits on the
SSD; the memory left over holds 4-bit experts. Coverage follows a Zipf curve per layer, fitted to one point per model
from STBLarge's reports (a cache of 39% of the experts covers about 82% of GLM-5.3-Flash selections and about 95% of
DeepSeek-V4.1 selections). Bits per selected expert stands in for quality; it is not a KLD.

| Model (expert memory) | Cache at release precision | 4-bit cache | NestQuant, 1.5-bit base |
|---|---|---|---|
| GLM-5.3-Flash, FP8 (100 GiB) | 5.4 tok/s | 12.3 tok/s | 18.1 tok/s, 3.64 bits, 78% of selections at 4-bit |
| DeepSeek-V4.1-1214, MXFP4 (104 GiB) | 13.5 tok/s | 13.5 tok/s | 18.4 tok/s, 3.48 bits, 72% of selections at 4-bit |

- On GLM most of the gain over an FP8 cache comes from 4-bit experts (5.4 to 12.3 tok/s). The base adds about 1.5x on
  top of a 4-bit cache.
- On DeepSeek the base also buys about 1.36x, but at a larger quality cost: its base takes more memory, so fewer
  selections hit a 4-bit expert.
- NestQuant gains most when routing is spread out, the model at 4 bits is several times larger than expert memory, or
  the SSD is slow (right-hand panel). When the 4-bit model nearly fits in memory it gains little.
- Checks: the model predicts 13.5 tok/s for STBLarge's DeepSeek engine without drafting (measured 12.6) and 78% 4-bit
  coverage for GLM at a 1.5-bit base (measured 77% on this Spark).
- Not modelled: drafting, prefill, and the SSD bandwidth NestQuant needs to keep its 4-bit slots fresh. On this Spark
  that bandwidth keeps real coverage 2-3 points below what memory alone allows (see the upgrade-wait runs in the next section).

`docs/nq_pareto.py` regenerates the figure (`python nq_pareto.py`, needs matplotlib and numpy).

## Faster decode (2026-12-19)

Branch `cpp/lead`. Six changes shorten the decode step. Each is behind an
environment variable. The launcher turns all six on; set a variable to `0`
(`NQ_MOE_KERNEL=` for the MoE kernel) to turn it off. None changes the drafter,
the expert predictor, the slot counts or the quantization format.

| Change | Variable (launcher default) | What it does |
|---|---|---|
| Routed-expert decode kernel | `NQ_MOE_KERNEL=b` | New NestQuant MoE kernel for <= 8 rows (`sm120/moeb/`): each selected expert is decoded once for all rows that chose it, loads are pipelined in registers, reductions run in a fixed order (bitwise deterministic; the old kernel used float atomics). Prefill is unchanged. |
| FP8 linears, 1-8 tokens | `NQ_FP8_SMALLM=1` | New kernel for the block-FP8 backbone linears and the LM head at decode (`spark/flash/fp8smallm.cu`). It keeps activations in BF16 instead of quantizing them to FP8, so it is closer to the exact product than DeepGEMM. |
| BF16 GEMMs, 1-8 rows | `NQ_BF16_SMALLM=1` | New kernels for the small BF16 GEMMs of MLA, the indexer, KDA gates, the router and the drafter (`spark/flash/bf16_smallm/`), and the router gate is no longer computed twice per MoE layer. |
| MoE hook in one kernel | `NQ_CPP_HOOK=1` | Per MoE layer, one Triton kernel converts the MoE inputs and writes the routing row for the predictor, instead of about 15 small kernels and a `torch.cat`. |
| Batched slot policy | `NQ_FLASH_BATCHED_POLICY=1` | The 42 per-layer slot policies as one array update. Checked equal to the per-layer objects on 3 x 3,000 rows. |
| Deferred predictor commit | `NQ_FLASH_DEFER_COMMIT=1` | The committed-row predictor update runs while the GPU runs the drafter, instead of before it. |

A second MoE kernel, `NQ_MOE_KERNEL=a` (`sm120/nqmoe.cu`, `moe_forward_a`), is
included but off: in the server it takes the same time per verify pass as `b`
(58.5 ms), and its fused down projection accumulates with float atomics, so
its output is not bitwise repeatable. On 168 captured real decode calls (4
passes x 42 layers) both are as close to an fp64 reference as the old kernel
(mean relative L2 2.91e-4 for all three); per call with 6-7 rows, old 1,178 us,
`a` 1,012 us, `b` 972 us (medians). The FP8
kernel was checked on 477 captured calls: its max-abs error was not larger
than DeepGEMM's in any of them.

### Measured on the Spark

One boot per run, same Spark, same prompts. "Step" is the decode step time
taken from the streamed chunk arrival times over about 750 steps (4 requests x
512 tokens). "Pass" is the verify pass in a torch-profiler trace.

| Run | Step time p10 / p50 / p90 (ms) | Verify pass (ms) | KLD vs BF16 (4 windows) | Greedy, 5 prompts | Smoke |
|---|---|---|---|---|---|
| Baseline (79b7553), boot 1 | 167.8 / 175.2 / 183.4 | 148.8 | 0.0757 | reference | pass (tool call fails) |
| Baseline (79b7553), boots 2 and 3 | | | 0.0802, 0.0780 | | |
| All six changes | 142.1 / 149.3 / 156.0 | 129.2 | 0.0825, 0.0780 | 5/5 identical to baseline | pass (tool call fails) |

The median step is 14.8% shorter (175.2 to 149.3 ms) and the verify pass 13.2%
shorter. Intermediate runs: host-side changes only (hook, batched policy,
deferred commit) 168.4 ms median step, KLD 0.0832; plus the FP8 and BF16
kernels 162.0 ms, KLD 0.0815.

Per verify pass, in ms (profile of passes without page-migration stalls):

| Kernel group | Baseline | All six changes |
|---|---|---|
| Routed experts (gate-up + down) | 46.0 + 24.9 = 70.9 | 58.5 |
| FP8 linears | 36.8 | 30.5 |
| BF16 GEMMs | 18.8 | 17.6 |
| KDA | 4.2 | 4.5 |
| Copies, elementwise, index | 5.6 | 3.6 |
| Attention, mHC, mailbox, other | 6.0 | 6.1 |
| MoE hook kernel | | 0.5 |
| Pass (wall) | 148.8 | 129.2 |

The drafter and the rest of the step outside the verify pass take about 20 ms
of GPU time in both builds.

Decode tok/s at the served temperature (0.7) depends on acceptance and varies
by 10 to 15% between boots of the same build (next section), so three runs per
prompt do not rank the builds. Ranges over the three runs: prose 12.2 to 14.2
(baseline, two boots) vs 11.3 to 12.6; code 12.2 to 17.8 vs 15.8 to 19.6;
structured 20.3 to 26.2 vs 20.0 to 27.2. Greedy (one run each): prose
11.9 / 12.9 vs 15.2, code 16.6 / 17.7 vs 19.3, structured 26.5 / 25.2 vs 30.7.

**KLD.** Three boots of the unchanged baseline measured 0.0757, 0.0802 and
0.0780 (mean 0.0780); which experts happen to be loaded at 4 bits depends on
load timing, so the value moves between boots. Six runs with changes measured
0.0780 to 0.0832 (mean 0.0806; the final configuration measured 0.0825 and
0.0780). The difference of the means, +0.0026, is about one run-to-run standard
deviation (0.0023). The FP8 and BF16 kernels
are closer to the exact products than the ones they replace (their notes). (An
earlier version of this section said greedy output did not change. That check
compared empty strings: the answer was in the `reasoning` field, which the
script did not read. With the text read, two temperature-0 passes on the same
server diverge after 40 to 290 characters, with or without these changes, so
greedy identity is not a usable check on this stack.) This
build's KLD is lower than the accepted MTP2 run's 0.0901 because it keeps more
experts at 4 bits (3,161 slots).

**SparkBench, challenge tier** (20 scenarios, 2 repeats, seeds 43 and 44
(`SPARK_BENCH_SEED_PER_REPEAT=42`), the same settings as the fixed-build runs:
temperature 0.7, top_p 0.95, thinking off, 64K context). The server ran through
`recipe.py stage/up` with the launcher defaults above and the memory guard on.

| Scenario | This build (s43/44) | Fixed build (s43/44) | Fixed build (s45/46) | Readfirst MTP2 |
|---|---|---|---|---|
| AG-07 | 1.00 | 0.76 | 1.00 | 1.00 |
| AP-01 | 0.60 | 0.80 | 0.60 | 0.60 |
| CODE-12 | 0.50 | 1.00 | 1.00 | 1.00 |
| CODE-13 | 1.00 | 0.79 | 0.86 | 0.93 |
| CODE-14 | 0.90 | 0.80 | 0.40 | 0.50 |
| CP-02 | 1.00 | 1.00 | 1.00 | 1.00 |
| IFH-02 | 1.00 | 0.85 | 1.00 | 0.85 |
| LCH-01 | 1.00 | 1.00 | 1.00 | 1.00 |
| MSC-02 | 0.88 | 0.75 | 0.75 | 0.88 |
| PL-02 | 1.00 | 1.00 | 1.00 | 1.00 |
| RO-01 | 1.00 | 1.00 | 1.00 | 1.00 |
| RO-03 | 1.00 | 1.00 | 1.00 | 1.00 |
| RR-01 | 0.50 | 0.50 | 0.00 | 1.00 |
| RR-02 | 1.00 | 1.00 | 1.00 | 1.00 |
| RR-04 | 1.00 | 0.83 | 1.00 | 1.00 |
| SAH-02 | 1.00 | 1.00 | 1.00 | 1.00 |
| SAH-03 | 1.00 | 0.50 | 0.50 | 0.50 |
| TUH-10 | 1.00 | 1.00 | 1.00 | 1.00 |
| VIS-04 | 0.50 | 0.81 | 0.75 | 0.95 |
| VIS-05 | 0.92 | 0.47 | 0.83 | 0.83 |
| **Mean per scenario** | **0.889** | **0.842** | **0.835** | **0.902** |
| TrueScore | 85.5 | 81.0 | 81.0 | |
| Wall time, 40 scenario runs | 30.7 min | 51.1 min | 48.5 min | |
| Median turn latency | 18.5 s | 20.7 s | | |

The per-scenario scores move by up to 0.5 between repeats and seeds (for
example CODE-12 and VIS-04 here, CODE-14 and RR-01 between the two fixed-build
runs), so one 2-repeat run does not show that the changes raised quality. It
shows no loss against the fixed build at the same seeds. Over the bench, vLLM's
10-second "generation throughput" log, averaged over the intervals with output,
was 16.0 tok/s (median 15.4, 90th percentile 29.1); those intervals include
prefill and tool round trips, so this is a lower bound on decode speed. The
fixed-build runs have no comparable log. The routing stats were logged every
2 seconds: decode hit rate 55.5% and hot salience coverage 76.4% (token
weighted over 46 requests with decode; per request 62% to 77%, 10th to 90th
percentile).

### Slow passes: host page migration

Some verify passes take two to three times longer than others. In those passes
every latency-bound kernel slows by the same factor (a 1.2 us elementwise
kernel takes 5.9 us, the MoE gate-up 4.5x), while bandwidth-bound kernels
barely change (FP8 GEMMs 1.05x). The GPU clock does not change (2,480 to 2,550
MHz in every 100 ms sample, no throttle reason). A 100 ms sampler of
`/proc/vmstat` shows that slow steps coincide with the kernel migrating pages
(compaction): the correlation between step time and pages migrated per second
was 0.92, 0.68 and 0.82 in three runs, and less than 0.03 for CPU load, SSD read
rate, reclaim and page-cache refaults. How often the host compacts varies from
boot to boot (migration in 10 to 42% of samples), which is why tok/s moves
between boots. The expert slot pool is ordinary shared memory (`VmPin: 0`), so
compaction can move pages that the GPU is reading.

The host settings (`vm.compaction_proactiveness`, THP defrag,
`vm.watermark_boost_factor`) are read-only in the Enverge LXC even with sudo, and
pinning the slot pool fails because the locked-memory limit is 8 MiB.

Fix (2026-12-19, default): `NQ_UNIFIED=0` keeps the slot pool in CUDA device
memory, which compaction does not move. Records are read into 8 pinned staging
buffers and copied to the slot (the executor's existing path). Same day, same
sampler:

| Slot pool | step p10 / p50 / p90 (ms) | steps > 220 ms | slow steps among steps with migration |
|---|---|---|---|
| host-mapped (`NQ_UNIFIED=1`, old default) | 145.2 / 157.7 / 234.8 | 202 of 733 | 271 of 384 |
| device (`NQ_UNIFIED=0`) | 140.2 / 146.8 / 154.7 | 0 of 726 | 0 of 41 |

KLD 0.0803 (baseline runs 0.0757 to 0.0802), smoke all pass.

### Drafter off (diagnostic, 2026-12-20)

`NUM_SPEC=0` serves the same build without the drafter (diagnostic only; the
KV pool keeps its K=5 size). SparkBench challenge tier, seeds 43 and 44, same
settings: mean per scenario **0.926** (TrueScore 91.3, 46.3 min) against 0.889
with the drafter and 0.902 for readfirst. Paired difference to the drafter run
+0.036 (standard error 0.042): CODE-12, RR-01 and VIS-04 gained, SAH-03,
IFH-02, CODE-13 and MSC-02 lost a little. So the build without the drafter is
at readfirst's level, and the remaining gap may come from the drafter path, but
2 repeats cannot establish it.

### Drafter quality checks (2026-12-20)

Teacher-forced KLD against the BF16 teacher, drafter on and off in ABBA order:
on 0.0847 and 0.0809, off 0.0790 and 0.0819. The difference of the means
(0.0023) is one boot-to-boot standard deviation. Per-position KL between the
logits of two runs on the same 8,188 positions is the same for on vs off
(0.024) as for two drafter-off boots (0.026), at every verify row index, so
the 6-row verify pass computes the same logits as a 1-row decode. The sampler
and rejection step were checked separately by simulation (exact) and the
target state rollback by unit tests (exact, apart from the indexer fix below).

What does limit quality, with or without the drafter, is expert upgrades that
land too late. Waiting for every wanted upgrade before each pass
(`NQ_FLASH_WAIT_FOR_UPGRADES=1`, diagnostic) lowers KLD to 0.0668 but costs
34% of decode speed. Bounded waits (`NQ_FLASH_UPGRADE_WAIT_MS=5/10/20`) and a
wait that only uses time the GPU is still busy (`NQ_FLASH_UPGRADE_WAIT_FREE`)
recover nothing: the late reads sit behind a full SSD queue. Both flags stay
off.

Indexer fix: with K=5 drafts, prefill chunks are 1,019 tokens, so DSA indexer
pools that straddle a chunk boundary were never written to the indexer key
cache. `NQ_KPOOL_CHUNK_STRADDLE=1` (now default) completes them. Gate: KLD
0.0802 vs 0.0808 for the control, smoke passes in both including a 31K-token
needle, decode and long-prompt speed unchanged.

### SparkBench, drafter on vs off, 3 seed pairs (2026-12-20)

| Scenario | on s43/44 | on s45/46 | on s47/48 | off s43/44 | off s45/46 | off s47/48 | mean off - on |
|---|---|---|---|---|---|---|---|
| AG-07 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | 1.00 | -0.019 |
| AP-01 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | +0.000 |
| CODE-12 | 0.50 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | +0.333 |
| CODE-13 | 1.00 | 0.86 | 0.93 | 0.86 | 1.00 | 0.86 | -0.024 |
| CODE-14 | 0.90 | 0.90 | 1.00 | 1.00 | 0.90 | 1.00 | +0.033 |
| CP-02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| IFH-02 | 1.00 | 1.00 | 0.85 | 0.85 | 0.85 | 0.85 | -0.100 |
| LCH-01 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| MSC-02 | 0.88 | 0.75 | 0.88 | 0.75 | 0.88 | 0.88 | +0.000 |
| PL-02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| RO-01 | 1.00 | 1.00 | 1.00 | 1.00 | 0.75 | 0.75 | -0.167 |
| RO-03 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| RR-01 | 0.50 | 0.50 | 0.50 | 1.00 | 0.50 | 0.00 | +0.000 |
| RR-02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| RR-04 | 1.00 | 0.67 | 0.67 | 1.00 | 0.33 | 1.00 | -0.000 |
| SAH-02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| SAH-03 | 1.00 | 0.50 | 0.00 | 0.83 | 0.50 | 0.33 | +0.055 |
| TUH-10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.000 |
| VIS-04 | 0.50 | 0.39 | 0.84 | 0.81 | 0.71 | 0.74 | +0.176 |
| VIS-05 | 0.92 | 0.92 | 0.74 | 0.83 | 1.00 | 0.92 | +0.057 |
| **mean** | 0.889 | 0.829 | 0.851 | 0.926 | 0.848 | 0.846 | **+0.017** |

| arm | mean per scenario (s43/44, s45/46, s47/48) | TrueScore | wall time, 20 x 2 |
|---|---|---|---|
| drafter on | 0.889, 0.829, 0.851 (mean 0.856) | 85.5, 80.2, 83.9 | 30.7, 26.8, 28.0 min |
| drafter off (`NUM_SPEC=0`) | 0.926, 0.848, 0.846 (mean 0.874) | 91.3, 85.2, 82.7 | 46.3, 51.6, 51.4 min |

Per scenario, off - on averaged over the 3 seed pairs, then over 20 scenarios: **+0.017, SE 0.022, 95% CI
[-0.029, +0.063]** (t, 19 df). The gap is not established. Where the drafter loses: CODE-12 (+0.33: on 0.50, 0.50,
1.00 vs off 1.00 in all three) and VIS-04 (+0.18); it wins RO-01 (-0.17). Seeds are sent per request (42 + repeat)
and drafter on/off consume them differently, so the pairs are not paired draws (dr-sampler); the scenario is the
unit. Order run: on s45, off s45, off s47, on s47 (ABBA), all on the c4fe29b defaults with the straddle fix off.
Script: `cpp_e2e/bench_drafter_ab.py`; results `/data/Jarrel/nq-flash-sparkbench/dflash2/results_cpp/`.

### Limits

- The 60K-token needle does not fit in the 64K context.
- Tool calls with thinking off: fixed. vLLM's glm45 reasoning parser treats a
  request as thinking unless `chat_template_kwargs` says otherwise, so the answer
  after a tool result landed in `reasoning_content`. The launcher now passes
  `--default-chat-template-kwargs '{"enable_thinking":false}'` when
  `NQ_THINKING=off` (`NQ_THINKING_OFF_KWARGS=0` drops it). Smoke passes the
  tool-call case.
- Boots: with the old host-mapped pool the memory guard stopped about one boot
  in three during the pool fill. The container's page cache from mmap-reading
  the resident layer files (~25 GB, not released by `POSIX_FADV_DONTNEED` on
  ZFS) had to be reclaimed while the pool filled. Now: the layer files are read
  without mmap (`NQ_CPP_LOAD_NOMMAP=1`), the container cap is 16g with the
  device pool (40g with `NQ_UNIFIED=1`), and the device pool's memory is
  committed 1 GiB at a time while waiting for host reclaim
  (`NQ_CPP_POOL_PACE=1`). With these defaults 11 of 11
  boots passed with no guard stop (10 boot-only runs plus one gate run; the old
  host-mapped configuration had 2 of 3 boots stopped the same evening). The lowest point is
  now a few seconds at 5.0 to 5.5 GiB during the first warmup prefill, about
  1 GiB above the guard's limits.
- The first boot compiles the new kernels (about 2 to 3 minutes, cached in
  `$NQ_FLASH_DATA/build`).
- Measured on one Spark with one prompt set; tok/s numbers are single runs.

## Two speculative-decoding bugs (fixed 2026-12-19)

A SparkBench challenge-tier run (20 scenarios, seeds 43 and 44, same settings as
readfirst except 64K context) scored a mean of 0.84 per scenario against 0.90 for
readfirst. CODE-12 and SAH-03 failed in both repeats. The same server with
`--speculative-config` removed passed them, with the same expert hot share
(decode 53 to 56%), so the loss came from the speculative-decoding path. Standard
rejection sampling should not change the output distribution. Two bugs did.

1. **Draft and resample shared Gumbel noise.** The DFlash2 draft walk
   (`_selector_walk_kernel`) seeded its Gumbel noise from the same (seed,
   position, token id) keys that the rejection sampler's resample kernel uses.
   After a rejection, the resample was conditioned on the draft having won, which
   moved probability onto tokens outside the drafter's 16 candidates. Running the
   real Triton kernels on CPU (`TRITON_INTERPRET=1`, 15,000 to 20,000 trials per
   setting, temperature 0.7, top_p 0.95): emitted tokens failed a chi-square test
   against the target distribution (p = 1e-10 and 1e-12, per-position total
   variation up to 0.036). With the fix they pass (p = 0.82 and 0.24). Temperature
   0 was exact before and after. **Fix:** the walk XORs the seed with a constant
   (`DRAFT_GUMBEL_SALT`), so the draft uses an independent random stream.
   Acceptance rate is unchanged. The upstream MTP/EAGLE draft path shares noise
   the same way by design, so the readfirst MTP2 recipe has the same bias at a
   lower rejection rate.
2. **Indexer tail ring not rolled back after rejected rows.** The DSA indexer
   keeps a 4-slot ring (`pos % 4`) of the newest keys and compresses each full
   pool of 4 into its key cache. A verify block of K+1 rows that crosses a pool
   boundary wrote rejected rows over accepted ones still waiting in the ring, so
   the next compressed key was built from rejected tokens and stayed wrong. CPU
   simulation with the pinned kernel at 55% per-draft acceptance: 0% of pools
   corrupted at K=1, 22% at K=2, 50% at K=3, 78% at K=5. **Fix:**
   `sparse_attn_indexer_kpool.py` restores the ring to its committed-only state
   before each decode or verify launch (`NQ_KPOOL_TAIL_ROLLBACK=1`, the default;
   `0` turns it off). 0% corruption at K=1 to 7 in the same simulation. It only
   matters once the context passes about 2K tokens.

Checked and ruled out: the target-model hidden-state hook for the drafter (reads
only), the drafter's KV group (no overlap with target blocks), KDA/GDN recurrent
state after rejections (rolled back correctly), and logits row selection.

**Results with both fixes** (K=5, CODE-12/CODE-13/SAH-03, SparkBench seeds 43 to 45):

| Scenario | DFlash2 before (2 runs) | DFlash2 fixed (3 runs) | No speculation (2 runs) | Readfirst MTP2 (2 runs) |
|---|---|---|---|---|
| CODE-12 | 0, 0 | 0, 1.0, 1.0 | 0, 1.0 | 1.0, 1.0 |
| CODE-13 | 0.71, 0.57 | 0.71, 0.57, 0.71 | 1.0, 1.0 | 0.86, 1.0 |
| SAH-03 | 0, 0 | 1.0, 1.0, 1.0 | 1.0, 1.0 | 0, 1.0 |

CODE-13 loses one of seven tests when the model names the exception
`APIConnectionError` rather than `ConnectionError`. In 24 samples of that prompt
on the fixed server, 19 used `ConnectionError`. Decode speed with the fixes
(`tps.py`, temperature 0.7): prose 12.4 to 13.5 tok/s, code 15.9 to 17.4 tok/s,
in line with the runs before the fix.

The subset results above used the first version of the rollback fix. The version
on this branch is a vectorized rewrite with the same behaviour in the CPU
simulation. It was booted on the Spark from 37b1962 through `recipe.py stage/up`
and gave the following.

**Challenge tier with both fixes** (20 scenarios, seeds 43 and 44, 64K context,
otherwise the readfirst settings): TrueScore 81.0, capability 84.6, Pass@1 100%.
Mean per-scenario score:

| Build | Mean of 20 scenarios (2 repeats) |
|---|---|
| DFlash2 before the fixes | 0.834 |
| DFlash2 with the fixes | 0.842 |
| Readfirst MTP2 (262K context) | 0.902 |

CODE-12 now passes both repeats and SAH-03 one, as readfirst did. Other scenarios
had single-repeat misses with no common pattern (RR-01 sent the wrong signal,
VIS-05 scene structure, CODE-14 ordering). With 2 repeats of 20 scenarios at
temperature 0.7, a 0.06 gap is within about one standard error, so this run
neither shows parity with readfirst nor a remaining loss. More repeats are
needed to settle it.

A second run on the same build (seeds 45 and 46) scored TrueScore 81.0 again.
Over all 4 repeats the fixed build averages **0.838** per scenario against
readfirst's 0.902 (2 repeats). The paired difference is -0.063 with a standard
error of 0.040, so a small remaining gap is possible but not established. The
largest gaps are RR-01 (1 pass in 4; the model runs `kill -TERM 4218 && echo ...`
where the grader expects exactly one bare scoped SIGTERM, or sends no signal),
VIS-04 and VIS-05 (visual scene scores), MSC-02, CODE-13 and AG-07. CODE-12 now
passes 4 of 4 and SAH-03 2 of 4 (readfirst 1 of 2).

Decode speed on the 37b1962 build (`tps.py`, temperature 0.7, 3 runs):
prose 9.2, 12.1, 12.8 tok/s; code 18.3 to 19.1; structured JSON 24.9 to 27.3;
code after 16,835 prompt tokens 13.0. Greedy prose/code/structured: 13.9, 17.6,
26.1. The loop version of the rollback measured 14.9 and 13.9 on the long
prompt, so the vectorized version may cost about 10% there.

**Context limit.** A 60K-token prompt does not fit, before or after these fixes.
During the 60K prefill, host available memory drops from about 7.9 GiB to under
4 GiB within a second: either the memory guard stops the container, or the
engine stalls on host-wide reclaim until the request is cancelled. A 16.8K
prompt is fine. Treat the usable context as well below 60K until prefill memory
is reduced.

**Tool-call smoke check.** The model calls the tool and answers correctly
("17°C, light rain"), but the `glm45` reasoning parser returns that answer in
`reasoning_content`, leaving `content` empty, so `smoke.py` reports a failure.
Not yet checked on the server without speculation.

`smoke.py --skip` now matches check names by prefix: `needle` skips
`needle_60k`, `tool` skips `tool_call`, `speed` skips both speed checks.

The server is not deterministic at temperature 0, even on one server: whether an
expert runs at 4 bit depends on load timing (`NQ_FLASH_WAIT_FOR_UPGRADES=0`), and
first-token log-probabilities vary by 0.1 to 0.3 nats between identical requests.
Compare variants with repeated benchmark runs, not token-by-token greedy output.

**Boot memory.** Two boots were stopped by the memory guard (available memory
below 4 GiB) while the expert pool loaded. The container's page cache (about
24 GB of weight reads) was not reclaimed before the guard's threshold.
`run_spark_dflash2.sh` now caps the container at 40 GB (`NQ_CONTAINER_MEM`,
empty to disable), so its page cache is reclaimed inside its cgroup; GPU
allocations are not charged to the cap. With the cap, available memory bottomed
out near 8 GiB during boot.

## What was checked

All checks ran on an x86 host without GPUs:
- **vLLM overlay.** `build.py` applied all three patchers cleanly to the files
  extracted from the pinned arm64 image. The image's files are byte-identical to
  upstream 487ecf187 plus `glm5next.patch`. The patched tree was imported on CPU
  in an x86 vLLM container: the `DFlash2DraftModel` registry entry,
  `DFlash2Speculator`, the Glm5Next `SupportsEagle3` mixin and the patched
  `kv_cache_utils` all import.
- **KV layout.** The patched grouping and memory functions ran on CPU. They
  reproduce the accepted Spark log exactly (MTP2, 262,144 tokens: 12 x
  162,201,600 + 12 x 16,727,040 B tensors, needed 1,729,643,520 B). With
  DFlash2 at K=5 they give 38 blocks: drafter group at a 704-token block, padded
  to the MLA page and riding MLA tensors 0 to 4; needed 2,022,887,680 B ≤ pool
  2,077,560,320 B. The same holds for K=1 to 7.
- **Drafter.** It downloaded at the pinned revision, the sha256 values match,
  and the safetensors header has 1,171,080,448 BF16 parameters. Tensor names
  match the model code (`fc`, `hidden_norm`, five layers with
  `attention_conv`/`mlp_conv`, `candidate_selector`). It has no embedding or LM
  head, so it shares the target's.
- **Other.** Shell syntax and Python compilation; the jT preset, per-layer
  allocation and fixed/floating split; `prepare_nomtp.py` on a stub backbone;
  `smoke.py` against a local mock OpenAI server; stage plus manifest hash checks.

Not checked: anything on a GPU. That includes FA2 for the drafter on SM121 (the
image's FA2 has sm_80 SASS and PTX only, so it relies on PTX JIT), real
acceptance on the NQ target, memory, speed and quality.
