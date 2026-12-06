# Ergo-NQ tb4.0 with harbor claude-code (c1)

Launch: `./go.sh smoke` then `./go.sh full` (add `--dry-run` to only write the config, resolve tasks and run
`harbor run --print-config`). go.sh starts `watch_tb4cc.py` (~/.venv/bin/python); the watcher waits for :8011
(/v1/models lists `local` + 1-token /v1/messages), runs harbor, logs metrics, pauses/archives/resumes on outage.

- Run dirs: smoke-<date>/, full-<date>/ (config.json, resolved.txt, watch.out, harbor.out, harbor.pid, watch.pid,
  status.json, metrics.tsv, alerts.log). Jobs: /home/jarrelscy/homeassistant/benchmarks/ergo-nq-tb40-cc-{smoke,8h-c1}-<date>;
  archived CancelledError/unfinished trials: <job>-archived/.
- Key: watcher reads `export VLLM_API_KEY=` from ~/.bashrc and passes it to harbor only; configs hold `${VLLM_API_KEY}`.
- Stop: `touch <run dir>/STOP` (watcher never launches/resumes again), then SIGINT and, if it is still alive after ~30 s, SIGTERM the harbor PID in harbor.pid (harbor ignores SIGINT while the agent exec runs).
- Status: `python3 status.py <job dir> --expected 63 [--turns <trial name>]` (per-turn input / cache-read / hit rate).
- metrics.tsv: per interval prefix-cache hit rate (hits/queries deltas), prompt/gen tokens, TTFT mean, KV usage, MemAvailable.
  alerts.log gets MemAvailable < 62 GB, outages, and unexpected harbor exits.

Wiring facts verified with mock_anthropic.py (mockrun.sh, port 18011, never :8011):
- containers reach the host at 172.17.0.1 (default bridge, compose networks, network_mode: service:<sidecar>).
- harbor installs Claude Code 2.1.322 via bootstrap.sh; requests are POST /v1/messages?beta=true with Bearer + x-api-key,
  model local, max_tokens 64000, thinking {type: adaptive}, output_config.effort high, 12 tools; no count_tokens,
  no /v1/models, no haiku side calls (nonessential traffic off).
- Unrecognized model => Claude Code assumes a 200K window and caps CLAUDE_CODE_AUTO_COMPACT_WINDOW at it.
  CLAUDE_CODE_MAX_CONTEXT_TOKENS (via harbor agent kwarg config -> settings env) raises it: 700000 here (coordinator: needle passed 768K, failed 1M).
  In these -p runs compaction fired only once context passed the model window, not at AUTO_COMPACT_WINDOW,
  so the effective compaction point is ~700K (+ a turn of growth + 64K output stays <= the 768K needle pass).
- Do not put any *TOKEN*/*KEY* var in the agent env as a literal: harbor scrubs those values from all trial files,
  incl. trial config.json, and `harbor jobs resume` then refuses ("Existing trial config does not match").
- Expected TTFT (coordinator, 2026-12-05): server runs full 4-bit prefill for every chunk >= 256 new tokens, so
  ~6.5-8 s TTFT per turn is normal (very short suffixes stay fast). Not a fault; nothing in the watcher acts on TTFT.
