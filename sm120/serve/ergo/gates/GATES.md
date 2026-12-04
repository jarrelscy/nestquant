# Ergo NQ serve: gate plan (run the moment the decode chain frees the GPUs)

All client scripts: `/data/Jarrel/nqenv/bin/python gates/<script>.py` (numpy). Results -> /data/Jarrel/ergo-nq/serve/gates/.
Before every GPU step: `nvidia-smi` (only our containers), `free -g` (no other job's RAM guard at risk).

## 0. Boot and memory fit (target: 1M context with the most hot slots)
1. `ERGO_ROUTELOG=/ergobuild/routelog NHOT=70 KVMEM= ./serve_ergo.sh` with `EXTRA_ARGS="--max-logprobs 64"`; watch
   `docker logs -f ergo-nq` for: JIT build, per-layer "level 2 resident", slot/ring allocation, initial hot set time,
   vLLM "GPU KV cache size: N tokens", graph capture. Record per-GPU memory (nvidia-smi) and load time.
2. If KV < 1,048,576 tokens (or the engine refuses max-model-len): lower NHOT by the shortfall
   (8 KB/token/GPU FP8 global KV; 1 slot/layer = 63 x 5.31 MiB = 335 MiB per GPU), or shrink the LMPF ring
   (`EXTRA_ENV="-e ERGO_LMPF_RING=..."`). If KV is far above 1M: raise NHOT. Converge in <= 3 boots.
   Report slots vs context vs tok/s to the coordinator if 80% hot share needs more slots than fit at 1M.
3. Probe MNBT (prefill window) 8192 -> 16384 -> 32768 if activation memory allows (prefill speed, step 4).

## 1. Probes (correctness first)
`probes.py`: Paris / 391 / is_prime code / get_weather tool call through the ergo tool parser, reasoning split present.
Any garbage -> stop, debug (compare one layer's served MoE output vs test_kernel's reference path).

## 2. Quality: KLD vs native, held-out
`kld_eval.py --k 64 --out kld.json`: 64 val windows (~131K positions; native NLL 1.021 / 1.278 on the two halves).
Reports KL(native || NQ) mean +- SE, miss mass, NQ vs native NLL. Run once with LMPF on (default; prompts <= 2048 ->
mostly below LMPF_MIN, so also run with `ERGO_LMPF_MIN=256` to measure the layer-major prefill quality) and note the
hot-set state (prefill-only: decode hot set does not matter here except via the resident 4-bit experts).

## 3. Speed
- `bench.py short --n 1024 --reps 3` (code, prose; c1): decode tok/s.
- `bench.py long --lens 8192,65536,262144,1000000`: prefill tok/s (TTFT) and decode tok/s at depth.
- container log: "ergo hot % of activated (decode)", "ergo LMPF ... level-4 share" lines, streamer io.

## 4. Hot share (decode) vs oracle, same slots
After the short + long benches: `hot_report.py /data/Jarrel/ergo-nq/serve/build/routelog.r0.bin --nhot NHOT`
-> live / static / per-2K-window oracle (feedback rule: candidate vs oracle on the same trace and slots; prod-jF row
does not exist for Ergo, the EMA-count predictor is the production baseline until decode_v1 lands).

## 5. Needle ~1M
`needle.py --len 1000000 --depth 0.5` (and 0.1 / 0.9 if time). Expect a long TTFT (prefill tok/s from step 3).

## 6. Predictor swap (decode_v1, /data/Jarrel/ergo-nq/pred/decode_v1/)
Wire the checkpoint into Runtime._end (ERGO_PRED=net), replay the routing log offline first (same blocks: EMA vs net
vs oracle), then live A/B: same prompts, hot share + tok/s. Ship the better one as default.

## 7. Release
`hf_release.py plan` (dry run) -> card numbers filled -> coordinator OK -> `hf_release.py upload`; GitHub branch `ergo`
(secrets scrub), switch.sh `ergo-nq` boot via `./switch.sh ergo-nq` once.
