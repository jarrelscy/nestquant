"""Boot memory timeline: guard host-available + container cgroup (sampler 'cg') + EngineCore (sampler 'proc').
usage: boottrace.py <run dir> [step_s=5]"""
import json,sys,glob,time,bisect
rd=sys.argv[1];st=float(sys.argv[2]) if len(sys.argv)>2 else 5
S=[json.loads(l) for l in open(rd+'/sampler.jsonl')]
cg=[x for x in S if x['k']=='cg'];pr=[x for x in S if x['k']=='proc']
for gdir in sorted(glob.glob(rd+'/guard-attempt*'))+[rd+'/rt/guard']:
    try:G=[json.loads(l) for l in open(gdir+'/host-memory.jsonl')]
    except Exception:continue
    print('==',gdir.split('/')[-1],'min avail %.2f'%min(g['host']['memory_available_bytes']/2**30 for g in G))
    t0=G[0]['time'];last=-1e9;ct=[x['t'] for x in cg];pt=[x['t'] for x in pr]
    for g in G:
        if g['time']-last<st:continue
        last=g['time'];i=bisect.bisect_left(ct,g['time'])-1;j=bisect.bisect_left(pt,g['time'])-1
        c=cg[i] if 0<=i<len(cg) and g['time']-cg[i]['t']<3 else {};p=pr[j] if 0<=j<len(pr) and g['time']-pr[j]['t']<3 else {}
        GB=lambda v:'%5.1f'%(v/2**30) if v is not None else '  -  '
        print('%5.0fs avail %5.2f free %5.2f | cg anon %s file %s shmem %s act_file %s | proc anon %s file %s shmem %s'%(g['time']-t0,g['host']['memory_available_bytes']/2**30,g['host']['memory_free_bytes']/2**30,
            GB(c.get('anon')),GB(c.get('file')),GB(c.get('shmem')),GB(c.get('active_file')),GB((p.get('Pss_Anon') or 0)*1024 if p else None),GB((p.get('Pss_File') or 0)*1024 if p else None),GB((p.get('Pss_Shmem') or 0)*1024 if p else None)))
        if g['time']-t0>900:break
