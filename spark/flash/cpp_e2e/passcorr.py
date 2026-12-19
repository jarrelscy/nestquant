"""Correlate per-verify-pass kernel time (torch trace) with host sampler data (sampler.py) by wall time.
usage: passcorr.py trace.json.gz sampler.jsonl [--json out]"""
import gzip,json,sys,statistics
tr=json.load(gzip.open(sys.argv[1]));base=tr['baseTimeNanoseconds']/1e9;t=tr['traceEvents']
ev=sorted([e for e in t if e.get('cat')=='kernel'],key=lambda e:e['ts'])
ann=sorted([e for e in t if e.get('cat')=='gpu_user_annotation' and 'generation_1' in e.get('name','') and 'context_0(0)' in e.get('name','')],key=lambda e:e['ts'])
win=[]
for a in ann:
    s,e=a['ts'],a['ts']+a['dur']
    if win and s<win[-1][1]:win[-1][1]=max(win[-1][1],e)
    else:win.append([s,e])
S=[json.loads(l) for l in open(sys.argv[2])]
rows=[]
for s,e in win:
    gu=sum(k['dur'] for k in ev if s<=k['ts']<e and 'nq_moe<4, 1, 0>' in k['name'])/1e3
    small=[k['dur'] for k in ev if s<=k['ts']<e and 'elementwise' in k['name'] and k['dur']<20]
    a,b=base+s/1e6-0.05,base+e/1e6+0.05
    h=[x for x in S if x['k']=='host' and a<=x['t']<=b];g=[x for x in S if x['k']=='gpu' and a<=x['t']<=b]
    vm={}
    for x in h:
        for k,v in x['vm'].items():vm[k]=vm.get(k,0)+v
    dur=(e-s)/1e6
    rows.append(dict(t=round(base+s/1e6,2),pass_ms=round((e-s)/1e3,1),gateup_ms=round(gu,1),small_kernel_us=round(statistics.median(small),2) if small else None,
        cpu_busy=round(statistics.mean(x['busy'] for x in h),3) if h else None,nvme_mb_s=round(sum(x['nvme_read_mb'] for x in h)/max(len(h)*0.1,1e-9),0) if h else None,
        sm_mhz=round(statistics.mean(x['sm'] for x in g)) if g else None,power=round(statistics.mean(x['power'] for x in g if x['power']),1) if g else None,
        **{k:round(vm.get(k,0)/max(len(h)*0.1,1e-9)) for k in ('pgsteal_kswapd','workingset_refault_file','compact_migrate_scanned','compact_free_scanned','pgmigrate_success','nr_tlb_remote_flush','pgsteal_direct','allocstall_movable')}))
for r in rows:print(json.dumps(r))
def corr(x,y):
    mx,my=statistics.mean(x),statistics.mean(y);sx=sum((a-mx)**2 for a in x)**.5;sy=sum((b-my)**2 for b in y)**.5
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/(sx*sy) if sx and sy else None
keys=[k for k in rows[0] if k not in ('t','pass_ms','gateup_ms') and all(r[k] is not None for r in rows)]
C={k:round(corr([r['gateup_ms'] for r in rows],[r[k] for r in rows]) or 0,3) for k in keys}
print('correlation with gate-up ms per pass:',json.dumps(C))
med=statistics.median(r['gateup_ms'] for r in rows);fast=[r for r in rows if r['gateup_ms']<med];slow=[r for r in rows if r['gateup_ms']>=med]
print('fast/slow means:',json.dumps({k:(round(statistics.mean(r[k] for r in fast),2),round(statistics.mean(r[k] for r in slow),2)) for k in ['gateup_ms']+keys}))
if '--json' in sys.argv:json.dump(dict(rows=rows,corr=C),open(sys.argv[sys.argv.index('--json')+1],'w'),indent=1)
