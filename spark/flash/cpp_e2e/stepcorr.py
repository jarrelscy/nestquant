"""Per-step decode timing from streamed chunk arrival (one chunk per verify step) for N requests, then correlate
step time with the host sampler (sampler.py) by wall time. No profiler, no server-side overhead.
usage: stepcorr.py <sampler.jsonl> <out.json> [n_requests=4]"""
import json,os,sys,time,statistics,urllib.request
URL="http://127.0.0.1:"+os.environ.get("NQ_PORT","8001");H={"Authorization":"Bearer "+os.environ["VLLM_API_KEY"],"Content-Type":"application/json"}
P=["Write a long, detailed essay about the history of lighthouses and the people who kept them.",
   "Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, with docstrings and unit tests."]
steps=[]
for i in range(int(sys.argv[3]) if len(sys.argv)>3 else 4):
    b=dict(model="glm-5.3-flash-nq",messages=[dict(role="user",content=P[i%2])],max_tokens=512,stream=True,ignore_eos=True)
    prev=None
    with urllib.request.urlopen(urllib.request.Request(URL+"/v1/chat/completions",data=json.dumps(b).encode(),headers=H),timeout=1800) as r:
        for raw in r:
            l=raw.decode().strip()
            if not l.startswith("data: ") or l=="data: [DONE]":continue
            j=json.loads(l[6:])
            if not j.get("choices") or not (j["choices"][0].get("delta") or {}).get("content"):continue
            now=time.time()
            if prev is not None:steps.append((prev,now))
            prev=now
time.sleep(1)
S=[json.loads(l) for l in open(sys.argv[1])];h=[x for x in S if x['k']=='host'];g=[x for x in S if x['k']=='gpu']
import bisect
ht=[x['t'] for x in h];gt=[x['t'] for x in g]
rows=[]
for a,b in steps:
    i,j=bisect.bisect_left(ht,a),bisect.bisect_right(ht,b);hh=h[i:j]
    k,l=bisect.bisect_left(gt,a),bisect.bisect_right(gt,b);gg=g[k:l]
    if not hh:continue
    vm={}
    for x in hh:
        for kk,v in x['vm'].items():vm[kk]=vm.get(kk,0)+v
    dt=b-a;rows.append(dict(step_ms=dt*1e3,cpu=statistics.mean(x['busy'] for x in hh),nvme=sum(x['nvme_read_mb'] for x in hh)/dt,
        kswapd=vm.get('pgsteal_kswapd',0)/dt,refault=vm.get('workingset_refault_file',0)/dt,compact=(vm.get('compact_migrate_scanned',0)+vm.get('compact_free_scanned',0))/dt,
        migrate=vm.get('pgmigrate_success',0)/dt,direct=vm.get('pgsteal_direct',0)/dt,sm=statistics.mean(x['sm'] for x in gg) if gg else None,power=statistics.mean(x['power'] for x in gg if x['power']) if gg else None))
def corr(x,y):
    mx,my=statistics.mean(x),statistics.mean(y);sx=sum((a-mx)**2 for a in x)**.5;sy=sum((b-my)**2 for b in y)**.5
    return round(sum((a-mx)*(b-my) for a,b in zip(x,y))/(sx*sy),3) if sx and sy else None
keys=[k for k in rows[0] if k!='step_ms' and all(r[k] is not None for r in rows)]
C={k:corr([r['step_ms'] for r in rows],[r[k] for r in rows]) for k in keys}
q=sorted(r['step_ms'] for r in rows);lo,hi=q[len(q)//4],q[3*len(q)//4]
fast=[r for r in rows if r['step_ms']<=lo];slow=[r for r in rows if r['step_ms']>=hi]
M={k:(round(statistics.mean(r[k] for r in fast),2),round(statistics.mean(r[k] for r in slow),2)) for k in ['step_ms']+keys}
res=dict(steps=len(rows),step_ms_quartiles=[round(q[len(q)//10],1),round(lo,1),round(statistics.median(q),1),round(hi,1),round(q[9*len(q)//10],1)],corr_with_step_ms=C,fast_quartile_vs_slow_quartile=M,rows=rows)
json.dump(res,open(sys.argv[2],'w'),indent=1);print(json.dumps({k:v for k,v in res.items() if k!='rows'},indent=1))
