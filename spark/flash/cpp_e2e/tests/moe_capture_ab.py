"""A/B of the routed-expert decode kernels on captured real decode inputs (moe.py NQ_MOE_CAPTURE): old nq_moe,
moe-a (NQ_MOE_KERNEL=a path) and moe-b, each against the fp64 reference of moe-b's harness, plus per-call GPU time.
Run with the repository mounted at /work (moe-b's harness paths).  usage: moe_capture_ab.py <capture dir> [max calls]"""
import sys,glob,json
sys.path[:0]=['/work/sm120/moeb','/work/sm120','/work/streaming']
import numpy as np,torch
from harness import Layer
import moe_b
def stats(a,r):
    d=(a.double()-r).abs();m=r.abs().max().item();n=r.norm().item()
    return dict(maxrel=d.max().item()/m if m else 0.,rel_l2=d.norm().item()/n if n else 0.)
def timed(f,it=20):
    f();torch.cuda.synchronize();e0=torch.cuda.Event(True);e1=torch.cuda.Event(True);e0.record()
    for _ in range(it):f()
    e1.record();torch.cuda.synchronize();return e0.elapsed_time(e1)/it*1e3
fs=sorted(glob.glob(sys.argv[1]+'/call*.pt'))[:int(sys.argv[2]) if len(sys.argv)>2 else None]
rows=[];cache={}
for f in fs:
    d=torch.load(f);L=d['L'] if d['L'] is not None else 3+d['i']%42
    hot=tuple((d['level']==4).nonzero().flatten().tolist())
    if (L,hot) not in cache:cache.clear();cache[(L,hot)]=Layer(L,hot)
    Ly=cache[(L,hot)];m=Ly.m;xs,ss,ws=d['x'].cuda(),d['sel'].cuda(),d['rw'].cuda()
    if not hasattr(m,'rt'):
        S=m.out.shape[0]*8;m.rt=torch.zeros(8192,dtype=torch.uint8,device='cuda');m.xsg=torch.zeros(S,2,m.H,dtype=torch.float16,device='cuda');m.zg=torch.zeros(S,4,dtype=torch.float32,device='cuda')
    def run(k):
        m.kern=k;o=m(xs,ss,ws).clone();m.kern='';return o
    o_old=run('');o_a=run('a');o_b=moe_b.forward(m,xs,ss,ws).clone();torch.cuda.synchronize()
    r=Ly.ref(xs,ss,ws)
    row=dict(L=L,B=int(xs.shape[0]),old=stats(o_old,r),a=stats(o_a,r),b=stats(o_b,r),
             us_old=timed(lambda:run('')),us_a=timed(lambda:run('a')),us_b=timed(lambda:moe_b.forward(m,xs,ss,ws)))
    rows.append(row);print(json.dumps(row),flush=True)
def agg(B):
    R=[r for r in rows if (r['B']>1)==(B>1)]
    if not R:return None
    return dict(n=len(R),**{f'{k}_rel_l2_mean':float(np.mean([r[k]['rel_l2'] for r in R])) for k in ('old','a','b')},
                **{f'{k}_maxrel_max':max(r[k]['maxrel'] for r in R) for k in ('old','a','b')},
                **{f'us_{k}_median':float(np.median([r['us_'+k] for r in R])) for k in ('old','a','b')})
print('SUMMARY',json.dumps({'rows_gt1':agg(6),'rows_1':agg(1)}))
