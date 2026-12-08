#!/usr/bin/env python3
"""Write a harbor JobConfig for the Ergo-NQ tb4.0 claude-code run.

usage: make_config.py OUT.json --job-name NAME [--jobs-dir DIR] [--base-url URL] [--timeout SEC]
                      [--task T ...] [--exclude-file F] [--version V] [--compact-window N]
Secrets: the API key is written as the template ${VLLM_API_KEY}; harbor resolves it from the launch
environment (the watcher reads it from ~/.bashrc and exports it to harbor only), so no key ever lands on disk."""
import argparse, json

p = argparse.ArgumentParser()
p.add_argument('out')
p.add_argument('--job-name', required=True)
p.add_argument('--jobs-dir', default='/home/jarrelscy/homeassistant/benchmarks')
p.add_argument('--base-url', default='http://172.17.0.1:8001')
p.add_argument('--timeout', type=float, default=28800.0)
p.add_argument('--task', action='append', default=[])
p.add_argument('--exclude-file', default='/data/Jarrel/ergo-nq/tb4cc/excluded.txt')
p.add_argument('--version', default='2.1.322')
p.add_argument('--compact-window', default='433000')
p.add_argument('--max-context', default='900000', help='CLAUDE_CODE_MAX_CONTEXT_TOKENS (server max-model-len 1048576)')
p.add_argument('--model', default='local')
p.add_argument('--extra-env', action='append', default=[], help='KEY=VALUE (non-secret) added to agent env')
a = p.parse_args()

env = {
    'ANTHROPIC_BASE_URL': a.base_url,
    'ANTHROPIC_API_KEY': '${VLLM_API_KEY}',
    'ANTHROPIC_AUTH_TOKEN': '${VLLM_API_KEY}',
    'API_TIMEOUT_MS': '3600000',
    'CLAUDE_CODE_AUTO_COMPACT_WINDOW': a.compact_window,  # 2.1.322 compacts at min(ACW, MAX_CONTEXT) - 33000
    'CLAUDE_STREAM_IDLE_TIMEOUT_MS': '1800000',  # withheld tool-call args; the server also pings every 15 s
    'DISABLE_TELEMETRY': '1',
    'DISABLE_AUTOUPDATER': '1',
    'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1',
}
for kv in a.extra_env:
    k, v = kv.split('=', 1)
    env[k] = v

ds = {'name': 'terminal-bench/terminal-bench', 'ref': '4.0.0'}
if a.task:
    ds['task_names'] = ['terminal-bench/' + t if '/' not in t else t for t in a.task]
    ds['exclude_task_names'] = []
else:
    excl = [l.strip() for l in open(a.exclude_file) if l.strip() and not l.startswith('#')]
    ds['exclude_task_names'] = ['terminal-bench/' + t for t in excl]

cfg = {
    'job_name': a.job_name,
    'jobs_dir': a.jobs_dir,
    'agent_timeout_multiplier': 1.0,
    'n_concurrent_trials': 1,
    'quiet': True,
    'agents': [{
        'name': 'claude-code',
        'model_name': a.model,
        'override_timeout_sec': a.timeout,
        # Claude Code assumes a 200K window for an unrecognized model and caps the auto-compact window at it;
        # CLAUDE_CODE_MAX_CONTEXT_TOKENS raises the model window (honoured for non-claude model names). It goes in the
        # Claude Code settings env (harbor uploads it as --settings), NOT the agent env: harbor treats *TOKEN* env keys
        # as secrets and scrubs their values from every trial file, which also breaks `harbor jobs resume`.
        'kwargs': {'version': a.version, 'config': {'env': {'CLAUDE_CODE_MAX_CONTEXT_TOKENS': a.max_context}}},
        'env': env,
    }],
    'datasets': [ds],
}
json.dump(cfg, open(a.out, 'w'), indent=2)
print(a.out)
