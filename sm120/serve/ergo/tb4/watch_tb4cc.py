#!/usr/bin/env python3
"""Watcher for the Ergo-NQ tb4.0 claude-code run (run with ~/.venv/bin/python).

Phases: wait_server -> launch (harbor run, or harbor jobs resume if the job dir exists) -> running
        -> [outage: SIGINT harbor by PID, wait for server, archive CancelledError/unfinished trials, harbor jobs resume]
        -> done | stopped.
Health = API only: GET /v1/models lists the model, plus (before every launch/resume) a 1-token /v1/messages request.
No kill rule uses server-wide metrics; /metrics is only logged (per interval: prefix-cache hit rate from
vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total deltas, prompt/gen tokens, mean TTFT, KV usage) together
with host MemAvailable. MemAvailable < --mem-alert-gb writes an ALERT line to alerts.log (nothing is killed).
STOP file in the run dir: never launch/resume again; exit after harbor ends (harbor itself is not touched).
Secrets: key read at runtime from the `export VLLM_API_KEY=` line in ~/.bashrc (fallback homeassistant/.env), never logged."""
import argparse, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

import httpx

ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True, help='harbor job config json')
ap.add_argument('--dir', required=True, help='run-state dir (logs, pids, status)')
ap.add_argument('--probe', default='http://127.0.0.1:8011', help='host-side server URL for health/metrics')
ap.add_argument('--model', default='local')
ap.add_argument('--container-base-url', default=None, help='ANTHROPIC_BASE_URL exported to harbor (default: from config)')
ap.add_argument('--interval', type=float, default=60.0)
ap.add_argument('--outage-sec', type=float, default=180.0, help='models probe failing this long while running = outage')
ap.add_argument('--mem-alert-gb', type=float, default=62.0)
ap.add_argument('--max-resumes', type=int, default=20)
ap.add_argument('--expected', type=int, required=True, help='number of tasks the job should finish')
ap.add_argument('--key-env', default='VLLM_API_KEY', help='name of the key in homeassistant/.env')
ap.add_argument('--key-literal-env', default=None, help='(mock test) take the key from this host env var instead')
a = ap.parse_args()

D = Path(a.dir); D.mkdir(parents=True, exist_ok=True)
CFG = json.loads(Path(a.config).read_text())
JOB = Path(CFG['jobs_dir']) / CFG['job_name']
ARCH = Path(CFG['jobs_dir']) / (CFG['job_name'] + '-archived')
H = '/home/jarrelscy/.local/share/uv/tools/harbor/bin/harbor'
STOP = D / 'STOP'
if a.key_literal_env:
    KEY = os.environ[a.key_literal_env]
else:
    KEY = None
    for src in ('/home/jarrelscy/.bashrc', '/home/jarrelscy/homeassistant/.env'):
        try:
            mm = re.findall(rf'^\s*(?:export\s+)?{a.key_env}=["\']?([^"\'\s]+)', Path(src).read_text(), re.M)
        except OSError:
            mm = []
        if mm:
            KEY = mm[-1]
            break
    if not KEY:
        sys.exit(f'{a.key_env} not found in ~/.bashrc or homeassistant/.env')
HDR = {'Authorization': 'Bearer ' + KEY, 'x-api-key': KEY, 'anthropic-version': '2023-06-01'}
CBASE = a.container_base_url or CFG['agents'][0]['env']['ANTHROPIC_BASE_URL']


def now():
    return time.strftime('%FT%TZ', time.gmtime())


def log(m):
    print(now(), m, flush=True)


def alert(m):
    log('ALERT ' + m)
    with open(D / 'alerts.log', 'a') as f:
        f.write(f'{now()} {m}\n')


state = {'phase': 'init', 'harbor_pid': None, 'resumes': 0, 'job_dir': str(JOB), 'watcher_pid': os.getpid()}


def save():
    state['updated'] = now()
    (D / 'status.json').write_text(json.dumps(state, indent=1) + '\n')


def phase(p):
    state['phase'] = p; save(); log('phase ' + p)


def models_ok():
    try:
        r = httpx.get(a.probe + '/v1/models', headers=HDR, timeout=30)
        ids = [m['id'] for m in r.json().get('data', [])]
        if r.status_code == 200 and a.model in ids:
            mm = {m['id']: m.get('max_model_len') for m in r.json()['data']}
            state['max_model_len'] = mm.get(a.model)
            return True
    except Exception:
        pass
    return False


def smoke_ok():
    try:
        r = httpx.post(a.probe + '/v1/messages', headers=HDR, timeout=600,
                       json={'model': a.model, 'max_tokens': 1, 'messages': [{'role': 'user', 'content': 'Say OK.'}]})
        ok = r.status_code == 200 and r.json().get('type') == 'message'
        log(f'smoke request: http {r.status_code} ok={ok} usage={r.json().get("usage") if ok else r.text[:200]}')
        return ok
    except Exception as e:
        log(f'smoke request failed: {type(e).__name__}')
        return False


def mem_avail_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable:'):
            return int(l.split()[1]) / 1048576
    return -1.0


MKEYS = {'hits': 'vllm:prefix_cache_hits_total', 'queries': 'vllm:prefix_cache_queries_total',
         'prompt': 'vllm:prompt_tokens_total', 'gen': 'vllm:generation_tokens_total',
         'ttft_sum': 'vllm:time_to_first_token_seconds_sum', 'ttft_n': 'vllm:time_to_first_token_seconds_count',
         'req_ok': 'vllm:request_success_total'}
GKEYS = {'running': 'vllm:num_requests_running', 'waiting': 'vllm:num_requests_waiting', 'kv': 'vllm:kv_cache_usage_perc'}


def metrics():
    try:
        t = httpx.get(a.probe + '/metrics', headers=HDR, timeout=20).text
    except Exception:
        return None
    out = {}
    for k, name in {**MKEYS, **GKEYS}.items():
        vals = re.findall(rf'^{re.escape(name)}(?:\{{[^}}]*\}})? ([0-9.eE+-]+)$', t, re.M)
        out[k] = sum(float(v) for v in vals) if vals else None
    return out


TSV = D / 'metrics.tsv'
if not TSV.exists():
    TSV.write_text('utc\tphase\tmem_avail_gb\thit_rate\thits_d\tqueries_d\tprompt_tok_d\tgen_tok_d\tttft_n\tttft_mean_s\treq_ok_d\trunning\twaiting\tkv_usage\n')
prev_m = None
last_mem_alert = 0.0


def sample():
    global prev_m, last_mem_alert
    mem = mem_avail_gb()
    if 0 <= mem < a.mem_alert_gb and time.time() - last_mem_alert > 1800:
        last_mem_alert = time.time()
        top = subprocess.run("ps -eo rss=,pid=,comm= --sort=-rss | head -5 | awk '{printf \"%s(%d) %.1fGB; \", $3, $2, $1/1048576}'",
                             shell=True, capture_output=True, text=True).stdout.strip()
        alert(f'MemAvailable {mem:.1f} GB < {a.mem_alert_gb} GB; top RSS: {top}')
    m = metrics()
    row = [now(), state['phase'], f'{mem:.1f}']
    if m and prev_m and all(m[k] is not None and prev_m[k] is not None for k in MKEYS):
        d = {k: m[k] - prev_m[k] for k in MKEYS}
        if d['queries'] < 0:  # server restarted
            d = {k: m[k] for k in MKEYS}
        hr = d['hits'] / d['queries'] if d['queries'] > 0 else None
        tm = d['ttft_sum'] / d['ttft_n'] if d['ttft_n'] > 0 else None
        row += [f'{hr:.4f}' if hr is not None else '', f'{d["hits"]:.0f}', f'{d["queries"]:.0f}', f'{d["prompt"]:.0f}', f'{d["gen"]:.0f}',
                f'{d["ttft_n"]:.0f}', f'{tm:.2f}' if tm is not None else '', f'{d["req_ok"]:.0f}']
    else:
        row += [''] * 8
    if m:
        row += [f'{m["running"]:.0f}' if m['running'] is not None else '', f'{m["waiting"]:.0f}' if m['waiting'] is not None else '',
                f'{m["kv"]:.4f}' if m['kv'] is not None else '']
    else:
        row += ['', '', '']
    prev_m = m if m else prev_m
    with open(TSV, 'a') as f:
        f.write('\t'.join(row) + '\n')


def harbor_env():
    keep = ('PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'SHELL', 'TMPDIR', 'XDG_RUNTIME_DIR', 'XDG_CACHE_HOME',
            'http_proxy', 'https_proxy', 'no_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY')
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update({k: v for k, v in os.environ.items() if k.startswith(('DOCKER_', 'HARBOR_', 'HF_'))})
    env['TERM'] = 'dumb'
    env['VLLM_API_KEY'] = KEY               # resolves ${VLLM_API_KEY} in the agent env templates
    env['ANTHROPIC_BASE_URL'] = CBASE       # host value would point at the companion gateway
    env['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] = os.environ.get('TB4_MAX_OUT', '128000')  # harbor reads this from the host env
    # deliberately absent: CLAUDE_CODE_OAUTH_TOKEN, MAX_THINKING_TOKENS, CLAUDE_CODE_* of the parent session
    return env


proc = None


def alive(pid):
    if pid is None:
        return False
    if proc is not None and proc.pid == pid:
        return proc.poll() is None
    try:
        os.kill(pid, 0)
        return 'harbor' in Path(f'/proc/{pid}/cmdline').read_text(errors='ignore')
    except Exception:
        return False


def other_harbor():
    out = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True).stdout
    return [l.strip() for l in out.splitlines() if re.search(r'harbor (run|jobs resume|job start)', l) and str(state.get('harbor_pid')) != l.split()[0]]


def start_harbor():
    global proc
    others = other_harbor()
    if others:
        alert(f'another harbor is running, not launching: {others}')
        return False
    if (JOB / 'config.json').exists():
        cmd = [H, 'jobs', 'resume', '-p', str(JOB)]
        state['resumes'] += 1
    else:
        cmd = [H, 'run', '-c', str(Path(a.config).resolve())]
    out = open(D / 'harbor.out', 'a')
    out.write(f'\n===== {now()} {" ".join(cmd)}\n'); out.flush()
    proc = subprocess.Popen(cmd, env=harbor_env(), cwd='/home/jarrelscy/homeassistant', stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True)
    state['harbor_pid'] = proc.pid
    (D / 'harbor.pid').write_text(f'{proc.pid}\n')
    log(f'started harbor pid {proc.pid}: {" ".join(cmd[1:])}')
    return True


def stop_harbor(reason):
    pid = state['harbor_pid']
    log(f'stopping harbor pid {pid} ({reason}) with SIGINT')
    try:
        os.kill(pid, signal.SIGINT)
    except ProcessLookupError:
        return
    for _ in range(30):
        if not alive(pid):
            return
        time.sleep(1)
    log(f'harbor pid {pid} still alive after 30 s (harbor ignores SIGINT while the agent exec runs), SIGTERM')
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(120):
        if not alive(pid):
            return
        time.sleep(1)
    alert(f'harbor pid {pid} survived SIGINT+SIGTERM; leaving it (no SIGKILL)')


def trial_dirs():
    return [p for p in JOB.iterdir() if p.is_dir() and '__' in p.name] if JOB.exists() else []


def trial_exc(p):
    try:
        r = json.loads((p / 'result.json').read_text())
        return 'ok', (r.get('exception_info') or {}).get('exception_type')
    except Exception:
        return 'missing', None


def completed():
    n = 0
    for p in trial_dirs():
        s, ex = trial_exc(p)
        if s == 'ok' and ex != 'CancelledError':
            n += 1
    return n


def archive():
    ARCH.mkdir(exist_ok=True)
    for p in trial_dirs():
        s, ex = trial_exc(p)
        if s == 'missing' or ex == 'CancelledError':
            dst = ARCH / f'{p.name}.{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}'
            shutil.move(str(p), str(dst))
            log(f'archived {p.name} ({ex or "no result.json"}) -> {dst}')


def wait_server():
    phase('wait_server')
    while True:
        if STOP.exists():
            return False
        if models_ok() and smoke_ok():
            log(f'server ready (max_model_len {state.get("max_model_len")})')
            return True
        sample()
        time.sleep(a.interval)


def main():
    save()
    log(f'job {JOB} expected {a.expected}; container base url {CBASE}; probe {a.probe}')
    unhealthy_since = None
    last_unhealthy = 0.0
    if not wait_server():
        phase('stopped'); return
    if not start_harbor():
        phase('stopped'); return
    phase('running')
    while True:
        time.sleep(a.interval)
        healthy = models_ok()
        if not healthy:
            last_unhealthy = time.time()
            unhealthy_since = unhealthy_since or time.time()
        else:
            unhealthy_since = None
        sample()
        hpid = state['harbor_pid']
        if alive(hpid):
            if unhealthy_since and time.time() - unhealthy_since >= a.outage_sec:
                alert(f'server outage ({time.time() - unhealthy_since:.0f} s of failing /v1/models): pausing harbor')
                phase('outage_pause')
                stop_harbor('server outage')
            else:
                continue
        rc = proc.returncode if proc is not None and proc.pid == hpid else None
        done = completed()
        state['completed'] = done; save()
        log(f'harbor pid {hpid} exited rc={rc}; completed {done}/{a.expected}')
        if done >= a.expected:
            phase('done'); return
        recent_outage = state['phase'] == 'outage_pause' or (time.time() - last_unhealthy < 600) or not models_ok()
        if STOP.exists():
            alert('harbor ended and STOP file present: not resuming'); phase('stopped'); return
        if not recent_outage:
            alert(f'harbor exited rc={rc} with job incomplete ({done}/{a.expected}) while the server is healthy: NOT resuming (check harbor.out)')
            phase('stopped'); return
        if state['resumes'] >= a.max_resumes:
            alert(f'max resumes ({a.max_resumes}) reached, not resuming'); phase('stopped'); return
        if not wait_server():
            phase('stopped'); return
        archive()
        if not start_harbor():
            phase('stopped'); return
        unhealthy_since = None
        phase('running')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        alert(f'watcher crashed: {type(e).__name__}: {e}')
        raise
