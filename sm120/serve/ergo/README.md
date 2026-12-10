# Ergo NestQuant 1.5/4: recipe and serve (branch `ergo`)

Weights: https://huggingface.co/jarrelscy/Ergo-NestQuant-1.5-4bit (community quantization of
[Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo), not an Amazon release; Amazon Ergo Open-Weights License).

## Quick start (4x RTX PRO 6000 Blackwell, 96 GB)

You need 4x RTX PRO 6000 Blackwell (96 GB each), Docker with the NVIDIA container toolkit, about 256 GB of host RAM,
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

## Serve details (4x RTX PRO 6000 Blackwell, 96 GB each)

```bash
./start_ergo.sh download DIR           # hf download of the serve-ready repo (~633 GB, incl. the FP8 DSpark draft in DIR/draft)
./start_ergo.sh shard DIR /d1,/d2,...  # optional: spread the expert shards over several NVMe drives (sha256-checked copies)
./start_ergo.sh stripe DIR PATTERN W   # optional, recommended: speed-proportional stripe copy of the 4-bit residuals
./start_ergo.sh up DIR                 # vllm/vllm-openai:amazon-fmr-ergo + NestQuant overlay, OpenAI API on :${PORT:-8001}
./start_ergo.sh down
```

Requirements:
- 4x 96 GB SM120 GPUs, Docker + NVIDIA container toolkit, the `hf` CLI, ~633 GB of disk for the repo.
- **Host RAM:** the default pins a 16 GB per-rank RAM tier (`RING_RAM_GB=16`, 4 ranks). The 251 GB box kept ~130 GB
  MemAvailable while serving (container ~89-113 GiB RSS). `RING_RAM_GB=33` needs a 256 GB class host (62 GB left) and
  speeds up 8K prefill by ~13%.
- **One request at a time.** `SEQS` defaults to 1. Concurrent requests share one hot set and mix their routing, which
  breaks the decode quality of the hot set. `SEQS=4` still works if you accept that.
- **NVMe bandwidth matters.** 4-bit hot-set swaps and every prefill sweep read the residuals from SSD. The measured box
  has 4 NVMe drives (6.4-13.1 GiB/s O_DIRECT each).
- **Stripes** (`stripe_nvme.py`, `ERGO_STRIPE`): a second copy of the residuals, ~360 GB total, written to
  `/nvme{d}/ergonq2` with each expert placed by drive speed (`--w drive:GiB/s,...`, default = this box's drives 5,1,3,4).
  `serve_ergo.sh` turns it on when the first drive of `STRIPE_W` has `layers/L1/tp0.idx.json` under the `STRIPE`
  pattern. Without it, the ring reads the per-layer shards and 8K prefill is slower. See "Tune for your SSDs" above.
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
  decode megakernel (`ERGO_MK=1`, fused router, fp32 wire, SHOVL); `NQ_DET` deterministic split-K; block length 4x.
- **Hot set (DEC_PROD, 2026-12-07)**: jT salience predictor (`serving/predictor/jt_sal.pt`, 5 MB; `ERGO_NET`) fed with
  per-block routing counts and sum of p^2 (`ERGO_SALP=1`, `ERGO_SALP_CE=serving/predictor/delta_full.json`). If the
  checkpoint is missing it falls back to the count net `serving/predictor/net_cnt.pt` with a warning.
- **JT2 refresh (default since 2026-12-08, `JT2=0` = old block refresh)**: the hot set is re-planned every 4 committed
  tokens (`JT2_TOK`) with jT re-run on 16-token history blocks ending at that point, hysteresis 2 (`HM`), a token-bucket
  swap budget of 0.25 swaps/layer/token (`JT2_RATE`) and swap cap 12 per layer per refresh. A promoted expert is not
  demoted before its first hit (`PROTECT=16` refreshes of grace under JT2). Main gain: the first ~64 tokens of each
  response (+13 points offline); live salience coverage ~75% at ~0.06 swaps/layer/token. Hysteresis 1 swaps ~40% more
  but delivers less (promotions queue behind SSD reads).
- **Streamer (default since 2026-12-08, `STREAM_FAST=0` = old)**: promotions come from the pinned RAM tier
  (`ERGO_DEC_RAMTIER=1`, 16 GB/rank) filled by JT2's decode promotion ranking (`serving/tier_decode_jt2.json`; live hit
  rate ~28% vs ~23% with the prior fill); misses use O_DIRECT stripe reads (`ERGO_DEC_DIO=1`) with 2 staging sets, and the
  next group's misses are read in one merged batch on a reader thread (`ERGO_DEC_PIPE=1`). Live gap between planned and
  resident salience ~0.5 point. Streamer waits are bounded (`ERGO_STREAM_FAILSAFE=1`) and an LMPFW slot borrow gives up
  after 20 s (`ERGO_LMPFW_DRAIN_MAX_S`) so a stuck streamer cannot kill the engine (2026-12-08 04:18Z incident:
  `ERGO_SWAP_SKIP` leaked slots; it now skips promotions only and stays off). The tier is filled at boot before any lazy
  fill (`ERGO_TIER_LAZY_HOLD=1`). Each flag is an env var of the same name without `ERGO_` (`NET=`, `PROTECT=`,
  `SWAP_CAP=`, ...).
- `SEQS 1` (max-num-seqs). See requirements.
- `--enable-prompt-tokens-details` (`PROMPT_DETAILS=1`): Anthropic `cache_read_input_tokens` is filled from the vLLM
  prefix cache.

## Measured (4x RTX PRO 6000 Blackwell Max-Q, 250 W cap, PCIe, 4 NVMe; single request)

| | |
|---|---|
| prefill, all experts 4-bit | 8K ~1,080 tok/s at `RING_RAM_GB=16` (1,341 at 33), 32K ~2,150, 64K ~2,360-2,480, 128K ~2,016 |
| decode, code | 88-92 tok/s (DSpark k=3 FP8 draft, AL ~2.7; 2026-12-07 stack, 85-95 per run) |
| decode, prose | 68-76 tok/s (AL 1.9-2.3) |
| decode KL, forced (Flash method) | 0.056 with jT, 0.059 with the old count net (paired diff -0.0025 +- 0.0024); full vocabulary, every position through real decode, one request, 8 held-out windows x 2,048 tokens (chat / code / reasoning / agent), vs BF16 native. GLM-5.3-Flash measured 0.090 the same way. |
| hot set live (forced decode) | 75% of routing salience at 4 bits (jT; count net 70%); 0.05 swaps per layer per token; RAM tier serves ~24% of promotions at 16 GB (~60% at 33 GB); 3% of promotions evicted unused |
| decode at depth | 77 tok/s at ~1M context (prefix hit) |
| KL(native MXFP4 \|\| this), 130,919 held-out positions | 0.071 +- 0.001 at full 4-bit prefill (NLL 1.1519 vs 1.1494); 0.140 on the old < 2048-token live hot-set path (no longer the default since the 256-token minimum) |
| needle (depth 0.5) | pass 128K / 512K / 768K, miss at 1M (coherent "not found" answer) |
| warm multi-turn TTFT | ~6-9 s per turn (each suffix >= 256 tokens is one full 4-bit expert sweep) |

Gates: probes, tool-call stress (`gates/tool_stress.py`, 20 calls PASS), auth (401 without/with a wrong key), the
teacher-forced decode quality gate for the megakernel (dNLL +0.0017 +- 0.0044 vs the NCCL path, inside the cross-boot control).

## SSD KV tier (optional, `KV_SSD=1`, default off; not yet GPU-validated)

`KV_SSD=1 ./serve_ergo.sh` keeps prompt KV on a local SSD so a long context survives GPU-cache eviction and server
restarts without a cold re-prefill. `ergo_kvssd.py` plugs a file backend into vLLM's native `OffloadingConnector`. That
connector already handles the hybrid groups: full-attention chunks are looked up as a prefix, SWA tails at the prefix-cache
replay points (including `PC_LOOKBACK`), and loads run asynchronously. There is no host-RAM KV tier.

- Knobs: `KV_SSD_DIR` (default `/data/Jarrel/ergo-nq/kvssd`; `/pool` and `/nvme*` are refused because the expert
  stripes stream from them), `KV_SSD_GB` (cap, 256), `KV_SSD_RESERVE_GB` (free space kept on the disk, 20),
  `KV_SSD_THREADS` (8 load threads per rank), `KV_SSD_DIO`, `KV_SSD_CRC`, `KV_SSD_NS` (namespace salt; change it when
  the weights change), `KV_SSD_KEEP_ON_RESET`.
- Each file holds one GPU block of one KV group on one rank, with a 4 KiB header (key, page layout and FP8-scale
  fingerprint, CRC). Files are written through a temp name and renamed. A missing or bad file fails only that load: the
  request recomputes and the file is dropped.
- Eviction takes the oldest request first and the deepest chunk first, so a prefix keeps its head. In-flight chunks are
  never evicted. Deletes run on a background thread that ignores errors.
- The DSpark draft pool stays GPU-only. A restored request therefore recomputes the last ~33K tokens (the draft window).
- Tests: `test_kvssd_cpu.py` (image python, no GPU) and `test_kvssd_serve.sh` (flags-off parity of the docker command).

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
| `ergo_kvssd.py`, `ergo_kvssd_hooks.py` | optional SSD KV tier (`KV_SSD=1`): connector, file index / eviction, GPU <-> file worker, planner hook |
| `test_*.py` | GPU and CPU tests (kernels, runtime, LMPFW, megakernel, prefix-cache hold, SSD KV tier) |
| `gates/`, `drivers/` | bench (decode/prefill), KLD vs native, needle, probes, tool stress, quality gates |
| `hf_release.py`, `hf_card.md` | HF staging (`plan`) + upload (`upload --workers N`), model card |

## How the serve works

- **Experts at two levels.** Every routed expert is resident at 1.5 bits (3.2 MiB per expert per GPU, ~50 GB per GPU).
  A 4-bit expert adds its residual (5.3 MiB per expert per GPU) in a slot. The kernels read the device table row of
  each routed expert, so a level change is a table-row swap (graph-safe mailbox).
- **Per-route all-reduce.** Ergo RMS-normalizes each expert's output before the weighted sum, so under TP the 8 route
  rows (plus the shared expert) are reduced before the norm.
- **Floating hot set.** Every 4 committed tokens (JT2), the jT predictor scores every expert of every layer from the
  request's routing history (counts and sum of p^2 per 16-token block) and up to 12 experts per layer are swapped in.
  Promotions read the raw residual from the RAM tier or NVMe and repack it on the GPU off the critical path. A promoted
  expert stays until it has been routed at least once (or 16 refreshes pass).
- **Layer-major prefill.** A prefill window runs each MoE layer with all non-hot experts at 4 bits from a ring: layer
  L+1's residuals stream in while layer L computes.

## Recipe (threads/40-ergo)

MXFP4 reader + layer-by-layer capture (`cap_fwd.py`, `ergo_model.py`), norm-aware error weighting (`ergo_stats.py`),
TP4 encoder glue + campaign (`nqe.py`, `enc_layer.py`, `fin_layer.py`, `campaign.py`), local decode traces
(`ergo_decode.py`, `ergo_nqdec.py`) and predictor training (`pred_*.py`). Prompt sets are built from public HF datasets
(`fetch_prompts.py`, `build_prompts.py`); no traces, prompts or capture data are in this repo.
