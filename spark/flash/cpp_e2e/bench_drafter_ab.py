"""SparkBench drafter on vs off over several seed pairs: per-scenario paired difference (off - on), SE and 95% CI.
usage: bench_drafter_ab.py <spark_bench.csv> on=<run_id substr>,... off=<run_id substr>,...
Each run's per-scenario score is the mean of its 2 repeats. Unit for the SE: the scenario (mean over seed pairs of
off - on), so scenario difficulty cancels and repeats within a scenario are not treated as independent."""
import csv,sys,statistics as S,collections,math
path=sys.argv[1];arms={}
for a in sys.argv[2:]:k,v=a.split('=',1);arms[k]=v.split(',')
rows=list(csv.DictReader(open(path)))
def scen(sub):
    d={};meta={}
    for r in rows:
        if sub not in r['run_id']:continue
        if r['tier']=='eval' and r['metric']=='score':
            try:d[r['workload']]=float(r['value'])
            except ValueError:pass
        if r['metric'] in('true_score','truescore','TrueScore'):meta['ts']=r['value']
    return d
on=[scen(s) for s in arms['on']];off=[scen(s) for s in arms['off']]
ids=sorted(set.intersection(*[set(x) for x in on+off]))
T={19:2.093}
print('| Scenario | '+' | '.join(f'on {s}' for s in arms['on'])+' | '+' | '.join(f'off {s}' for s in arms['off'])+' | mean off - on |')
print('|---|'+'---|'*(len(on)+len(off)+1))
diffs=[]
for i in ids:
    d=S.mean(x[i] for x in off)-S.mean(x[i] for x in on);diffs.append(d)
    print(f'| {i} | '+' | '.join(f'{x[i]:.2f}' for x in on)+' | '+' | '.join(f'{x[i]:.2f}' for x in off)+f' | {d:+.3f} |')
m=S.mean(diffs);se=S.stdev(diffs)/math.sqrt(len(diffs));t=T.get(len(diffs)-1,2.0)
print(f'| **mean** | '+' | '.join(f'{S.mean(x[i] for i in ids):.3f}' for x in on)+' | '+' | '.join(f'{S.mean(x[i] for i in ids):.3f}' for x in off)+f' | **{m:+.3f}** |')
print(f'\nscenarios {len(ids)}; on mean {S.mean(S.mean(x[i] for x in on) for i in ids):.3f}, off mean {S.mean(S.mean(x[i] for x in off) for i in ids):.3f}')
print(f'off - on = {m:+.4f}, SE {se:.4f}, 95% CI [{m-t*se:+.4f}, {m+t*se:+.4f}] (t={t}, df={len(diffs)-1})')
print('drafter loses most (off - on > 0.1):',', '.join(f'{i} {d:+.2f}' for i,d in sorted(zip(ids,diffs),key=lambda z:-z[1]) if d>0.1))
print('drafter wins (off - on < -0.1):',', '.join(f'{i} {d:+.2f}' for i,d in sorted(zip(ids,diffs),key=lambda z:z[1]) if d<-0.1))
