#!/usr/bin/env python3
"""Summarise a run dir's metrics.tsv: TTFT distribution, overall prefix-cache hit rate, per-turn hit list."""
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1] + '/metrics.tsv'), delimiter='\t'))
since = sys.argv[2] if len(sys.argv) > 2 else ''
rows = [r for r in rows if r['utc'] >= since]
f = lambda x: float(x) if x not in ('', None) else 0.0
tt = [(r['utc'][11:19], f(r['ttft_mean_s']), f(r['prompt_tok_d'])) for r in rows if f(r['ttft_n']) > 0]
H = sum(f(r['hits_d']) for r in rows); Q = sum(f(r['queries_d']) for r in rows)
hits = [(r['utc'][11:19], f(r['hits_d']), f(r['queries_d'])) for r in rows if f(r['hits_d']) > 0]
lows = [h for h in hits if h[1] / h[2] < 0.5]
v = [t for _, t, _ in tt]
if v:
    print(f'requests {len(v)}: TTFT median {statistics.median(v):.2f} s, p90 {sorted(v)[int(.9 * len(v))]:.2f}, min {min(v):.2f}, max {max(v):.2f}; >9 s: {[(u, round(t, 1)) for u, t, _ in tt if t > 9]}')
print(f'overall prefix-cache hits/queries {H / Q:.3f}' if Q else 'no queries')
print(f'intervals with hits {len(hits)}, of which hit share < 0.5: {len(lows)} {lows[:10]}')
mem = [f(r['mem_avail_gb']) for r in rows if r['mem_avail_gb']]
print(f'MemAvailable min {min(mem):.1f} GB' if mem else '')
