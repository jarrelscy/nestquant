"""Per-scenario SparkBench table: new results dir vs reference CSVs.  usage: bench_table.py <label=csv[:run_id_substr]> ..."""
import csv,sys,collections,statistics
cols=[]
for a in sys.argv[1:]:
    lab,spec=a.split('=',1);path,sub=(spec.split(':',1)+[''])[:2]
    d=collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r['tier']!='eval' or r['metric']!='score' or (sub and sub not in r['run_id']):continue
        try:d[r['workload']].append(float(r['value']))
        except ValueError:pass
    cols.append((lab,d))
ids=sorted(set(cols[0][1]))
print('| Scenario | '+' | '.join(l for l,_ in cols)+' |');print('|---|'+'---|'*len(cols))
for i in ids:print(f'| {i} | '+' | '.join(', '.join(f'{x:.2f}' for x in d.get(i,[])) or '-' for _,d in cols)+' |')
print('| **Mean per scenario** | '+' | '.join(f'**{statistics.mean(statistics.mean(d[i]) for i in ids if d.get(i)):.3f}**' for _,d in cols)+' |')
