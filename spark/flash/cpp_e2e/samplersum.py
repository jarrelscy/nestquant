"""Summarize a sampler.jsonl over the serving window: totals/rates of reclaim, refaults, compaction, migration; GPU
power; container cgroup file/anon/shmem.  usage: samplersum.py sampler.jsonl [t0 t1]"""
import json,sys,statistics
r=[json.loads(l) for l in open(sys.argv[1])]
if len(sys.argv)>3:a,b=float(sys.argv[2]),float(sys.argv[3]);r=[x for x in r if a<=x['t']<=b]
h=[x for x in r if x['k']=='host'];g=[x for x in r if x['k']=='gpu'];c=[x for x in r if x['k']=='cg']
T=(h[-1]['t']-h[0]['t']) if len(h)>1 else 1
tot={}
for x in h:
    for k,v in x.get('vm',{}).items():tot[k]=tot.get(k,0)+v
mig_s=sum(1 for x in h if x.get('vm',{}).get('pgmigrate_success',0)>0)
out=dict(seconds=round(T),nvme_gb=round(sum(x['nvme_read_mb'] for x in h)/1e3,1),
  rates_per_s={k:round(tot.get(k,0)/T) for k in ('pgsteal_kswapd','pgsteal_direct','workingset_refault_file','compact_migrate_scanned','compact_free_scanned','pgmigrate_success','compact_stall')},
  samples_with_migration_pct=round(100*mig_s/max(len(h),1),2),gpu_power_mean=round(statistics.mean(x['power'] for x in g if x['power']),1) if g else None,
  sm_mhz_min=min(x['sm'] for x in g) if g else None)
if c:out['cgroup_gb_last']={k:round(c[-1][k]/2**30,1) for k in ('current','anon','file','shmem','file_mapped') if k in c[-1]};out['cgroup_pgsteal_per_s']=round(statistics.mean(x.get('d_pgsteal',0) for x in c[1:]))  if len(c)>1 else None
print(json.dumps(out))
