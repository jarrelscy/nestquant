"""Per-request routing coverage from a 2 s routing.json log (bench_serve.sh routing-log.jsonl): the last snapshot
of each request number. usage: routing_requests.py routing-log.jsonl > per_request.jsonl"""
import json,sys
last={}
for l in open(sys.argv[1]):
    try:d=json.loads(l)['routing']
    except Exception:continue
    c=d.get('current_request') or {}
    if not c:continue
    row={'t':json.loads(l)['t'] if False else None,'request':d.get('requests')}
    for ph in ('prefill_committed','decode_committed'):
        v=c.get(ph)
        if v:row[ph]={k:v.get(k) for k in ('token_rows','hit_rate','mean_hot_of_8','hot_salience_coverage','desired_salience_coverage')}
    last[d.get('requests')]=row
for k in sorted(last):print(json.dumps(last[k]))
