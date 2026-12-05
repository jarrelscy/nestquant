"""summarise gates/dsweep.jsonl per arm: slots, spec_bench code/prose t0/t1 (AL), codebench means, hot share"""
import json, sys, collections
A = collections.OrderedDict()
for l in open('/data/Jarrel/ergo-nq/serve/gates/dsweep.jsonl'):
    try: d = json.loads(l)
    except Exception: continue
    a = d.get('arm')
    if not a: continue
    r = A.setdefault(a, {})
    if 'slots' in d: r['slots'] = d['slots']
    if 'r' in d: r.setdefault('sb', {})[(d['r']['kind'], d['r']['temp'])] = (d['r']['tok_s'], d['r']['accept_len'])
    if 'cb' in d: r.setdefault('cb', {})[d['cb']['temp']] = (d['cb']['code_mean_tok_s'], d['cb']['code_AL'])
    if 'cb2' in d: r.setdefault('cb2', {})[d['cb2']['temp']] = (d['cb2']['code_mean_tok_s'], d['cb2']['code_AL'])
    if 'hot' in d: r['hot'] = d['hot'][:40]
    if 'status' in d: r['status'] = d['status']
sel = sys.argv[1:] or list(A)
for a in sel:
    r = A.get(a, {}); sb = r.get('sb', {}); cb = r.get('cb', {}); cb2 = r.get('cb2', {})
    f = lambda k: '%.1f (%.2f)' % sb[k] if k in sb and sb[k][1] else ('%.1f' % sb[k][0] if k in sb else '-')
    g = lambda c, t: '%.1f (%.2f)' % c[t] if t in c else '-'
    print(f"{a:14s} slots {r.get('slots','-'):>3s} | sb code {f(('code',0.0))} / {f(('code',1.0))} | prose {f(('prose',0.0))} / {f(('prose',1.0))} | cb {g(cb,0.0)} / {g(cb,1.0)} | cb2 {g(cb2,0.0)} / {g(cb2,1.0)} | {r.get('hot','')} | {r.get('status','')}")
