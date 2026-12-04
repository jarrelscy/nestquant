# Ergo NestQuant 1.5/4 — recipe and serve (branch `ergo`)

Weights: https://huggingface.co/jarrelscy/Ergo-NestQuant-1.5-4bit (model card has the measured numbers).

## Serve (4x RTX PRO 6000 Blackwell, 96 GB each)

```bash
./start_ergo.sh download DIR          # hf download of the serve-ready repo (~630 GB)
./start_ergo.sh shard DIR /d1,/d2,...  # optional: spread the expert shards over several NVMe drives
./start_ergo.sh up DIR                # vllm/vllm-openai:amazon-fmr-ergo + NestQuant overlay, OpenAI API on :8001
```

| file | what |
|---|---|
| `serve_ergo.sh` | docker run of the official Ergo vLLM image: TP4, 1M context, FP8 KV on global layers (BF16 sliding), online FP8 per-block linears, CUDA graphs for decode (1/2/4/8), Ergo tool + reasoning parsers; builds the overlay and the CUDA header dir on first use |
| `make_overlay.py` | patches the image's `vllm/models/ergo/model.py`: routed experts -> `torch.ops.vllm.ergo_nq_moe`; the shared expert's partial rides in the routes' all-reduce |
| `ergo_nq.py` | per-rank kernel planes from the TP4 shards (no repack), decode/prefill paths, slot pool, streamer (pread -> pinned -> GPU repack -> mailbox), EMA hot-set predictor, layer-major prefill ring, vLLM worker hook |
| `ergo_moe.cu` | decode kernels (generated from `sm120/nqmoe.cu` by `patch_ergo_moe.py`): base K 1.5, residual up K 2.5 / down K 2.8125, up-only relu², fp32 down input with an exact per-route power-of-two scale, per-route outputs; prefill dense decode |
| `shard_nvme.py`, `bench_nvme.py` | expert shards -> drives (layer L rank r on drive (2L+r) mod n, sha256-checked) and the O_DIRECT read benchmark |
| `test_kernel.py`, `test_runtime.py` | GPU tests vs the trace decoder's expert path; streamer/mailbox/ring |
| `gates/` | bench (decode/prefill), KLD vs native on held-out windows, needle, probes, hot-share report |
| `hf_release.py`, `hf_card.md` | HF staging + upload, model card |

## How the serve works

- **Experts at two levels.** Every routed expert is resident at 1.5 bits (3.2 MiB per expert per GPU, ~50 GB per GPU).
  A 4-bit expert adds its residual (5.3 MiB per expert per GPU) in a slot; the kernels read the device table row of
  each routed expert, so a level change is a table-row swap (graph-safe mailbox).
- **Per-route all-reduce.** Ergo RMS-normalizes each expert's output before the weighted sum, so under TP the 8 route
  rows (plus the shared expert) are all-reduced before the norm. Prefill does it per expert group (no [9T, H] buffer).
- **Floating hot set.** Every 16 decode tokens an EMA of routing counts picks the hot experts per layer; promotions read
  the raw residual from NVMe (or page cache) and repack it on the GPU off the critical path.
- **Layer-major prefill.** A prefill chunk (`--max-num-batched-tokens`, the window) runs each MoE layer with all
  non-hot experts at 4 bits from a two-half ring: layer L+1's residuals stream in while layer L computes.

## Recipe (threads/40-ergo)

MXFP4 reader + layer-by-layer capture (`cap_fwd.py`, `ergo_model.py`), norm-aware error weighting (`ergo_stats.py`),
TP4 encoder glue + campaign (`nqe.py`, `enc_layer.py`, `fin_layer.py`, `campaign.py`), local decode traces
(`ergo_decode.py`, `ergo_nqdec.py`) and predictor training (`pred_*.py`). Progress log with every measurement:
`threads/40-ergo/PROGRESS.md`.
