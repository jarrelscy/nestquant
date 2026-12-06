#!/usr/bin/env python3
"""Status of a tb4cc job: done/pass/fail/timeout/err, timeout-excluded pass rate, running trial, and per-turn
stats of a trial from claude-code.txt (stream-json): input/cache-read tokens -> prefix-cache hit rate per turn.

usage: status.py JOB_DIR [--turns TRIAL_DIR_OR_NAME] [--expected N]"""
import argparse, datetime, glob, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument('job')
ap.add_argument('--turns', default=None, help='trial dir (or name) to print per-turn usage for')
ap.add_argument('--expected', type=int, default=None)
ap.add_argument('--otok-file', default=None, help='write OutputTokenExceededError trial task names here')
a = ap.parse_args()


def turns(trial):
    f = os.path.join(trial, 'agent', 'claude-code.txt')
    seen, rows, result = {}, [], None
    if not os.path.exists(f):
        return rows, result
    for line in open(f, errors='ignore'):
        if not line.startswith('{'):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get('type') == 'result':
            result = ev
        if ev.get('type') != 'assistant':
            continue
        m = ev.get('message') or {}
        mid = m.get('id')
        u = m.get('usage') or {}
        kinds = [c.get('type') for c in m.get('content') or []]
        if mid not in seen:
            seen[mid] = len(rows)
            rows.append({'id': mid, 'ts': ev.get('timestamp'), 'sub': ev.get('parent_tool_use_id') is not None, 'usage': u, 'kinds': kinds})
        else:
            r = rows[seen[mid]]
            r['usage'] = u or r['usage']
            r['kinds'] += kinds
    return rows, result


def hit(u):
    inp = (u.get('input_tokens') or 0) + (u.get('cache_read_input_tokens') or 0) + (u.get('cache_creation_input_tokens') or 0)
    return inp, (u.get('cache_read_input_tokens') or 0) / inp if inp else None


P = F = T = E = 0
run, rows, otok = [], [], []
for d in sorted(glob.glob(os.path.join(a.job, '*__*'))):
    if not os.path.isdir(d):
        continue
    n = os.path.basename(d).split('__')[0]
    f = os.path.join(d, 'result.json')
    if not os.path.exists(f):
        run.append(d)
        continue
    r = json.load(open(f))
    ex = (r.get('exception_info') or {}).get('exception_type')
    rew = ((r.get('verifier_result') or {}).get('rewards') or {}).get('reward')
    if ex == 'OutputTokenExceededError':
        otok.append((n, rew))
    if ex == 'AgentTimeoutError':
        T += 1; tag = f'TIMEOUT({rew})'
    elif rew is None:
        E += 1; tag = f'ERR:{ex}'
    elif rew >= 1:
        P += 1; tag = 'PASS' + (f' [{ex}]' if ex else '')
    else:
        F += 1; tag = f'FAIL({rew})' + (f' [{ex}]' if ex else '')
    ae = r.get('agent_execution') or {}
    mins = ''
    try:
        mins = f'{(datetime.datetime.fromisoformat(ae["finished_at"].replace("Z", "+00:00")) - datetime.datetime.fromisoformat(ae["started_at"].replace("Z", "+00:00"))).total_seconds() / 60:.0f}m'
    except Exception:
        pass
    rows.append(f'{n} {tag} {mins}')
den = P + F
exp = a.expected
oP = sum(1 for _, r in otok if r is not None and r >= 1)
oF = sum(1 for _, r in otok if r is not None and r < 1)
P2, den2 = P - oP, den - oP - oF
fin = P + F + T + E
print(f"{datetime.datetime.now(datetime.timezone.utc).strftime('%H:%MZ')} finished {fin}{'/' + str(exp) if exp else ''}: pass {P}, fail {F}, timeout {T}, err {E}; "
      f"timeout-excluded pass {P}/{den}{' = %.1f%%' % (100 * P / den) if den else ''}; all-in {P}/{fin}{' = %.1f%%' % (100 * P / fin) if fin else ''}")
print(f"   excl. timeouts and OutputTokenExceeded: {P2}/{den2}{' = %.1f%%' % (100 * P2 / den2) if den2 else ''}; "
      f"OutputTokenExceeded trials ({len(otok)}): {', '.join(f'{n}({r})' for n, r in otok) or 'none'}")
if a.otok_file:
    open(a.otok_file, 'w').write(''.join(n + '\n' for n, _ in otok))
for r in rows:
    print('  ', r)
for d in run:
    tr, _ = turns(d)
    main = [t for t in tr if not t['sub']]
    last = main[-1] if main else None
    ctx = hit(last['usage'])[0] if last else 0
    hs = [hit(t['usage'])[1] for t in main[-20:] if hit(t['usage'])[1] is not None]
    print(f'   RUNNING {os.path.basename(d)}: {len(main)} main turns (+{len(tr) - len(main)} subagent), ctx {ctx}, '
          f'last-20-turn mean hit {sum(hs) / len(hs):.3f}' if hs else f'   RUNNING {os.path.basename(d)}: {len(main)} turns')

if a.turns:
    d = a.turns if os.path.isdir(a.turns) else (glob.glob(os.path.join(a.job, a.turns + '*')) or [a.turns])[0]
    tr, res = turns(d)
    print(f'\nper-turn usage {d}')
    print('turn  utc                       sub  input_total  cache_read  new_prefill  hit    out   content')
    for i, t in enumerate(tr):
        u = t['usage']
        inp, h = hit(u)
        newp = (u.get('input_tokens') or 0) + (u.get('cache_creation_input_tokens') or 0)
        print(f'{i:4d}  {t["ts"] or "":24s}  {"y" if t["sub"] else " "}  {inp:11d}  {u.get("cache_read_input_tokens") or 0:10d}  {newp:11d}  '
              f'{h if h is not None else 0:.3f}  {u.get("output_tokens") or 0:5d}  {",".join(t["kinds"])}')
    if res:
        print('result:', {k: res.get(k) for k in ('subtype', 'is_error', 'num_turns', 'duration_ms', 'duration_api_ms', 'api_error_status', 'terminal_reason')},
              'modelUsage:', {m: {k: v.get(k) for k in ('contextWindow', 'maxOutputTokens', 'inputTokens', 'cacheReadInputTokens', 'outputTokens')}
                              for m, v in (res.get('modelUsage') or {}).items()})
