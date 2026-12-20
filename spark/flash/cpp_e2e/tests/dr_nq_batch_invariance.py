"""dr-nq: does a row's routed-expert output depend on the other rows in the decode batch? (moe-b, real Flash weights)
For each layer: a 6-row verify-shaped batch (harness.routing overlap, ~55% hot picks), then every row recomputed
(a) alone (B=1, served dispatch = variant '2'), (b) alone through variant '5', (c) inside a permuted batch,
(d) inside a batch whose other 5 rows are replaced by different rows. Reports bitwise equality and rel-L2 vs the
6-row result, and each one's rel-L2 vs the fp64 reference of the dequantized weights.
usage: NQ_REPACK=<repack-tp1> python dr_nq_batch_invariance.py [layers] [seeds]"""
import os,sys,json
W=os.path.abspath(os.path.join(os.path.dirname(__file__),'../../../..'))
sys.path[:0]=[W+'/sm120/moeb',W+'/sm120',W+'/streaming']
import numpy as np,torch
from harness import Layer,routing,activations
import moe_b
def rl2(a,b):a=a.double();b=b.double();return float((a-b).norm()/b.norm().clamp_min(1e-30))
def run(l,x,sel,rw,variant):
    moe_b.VARIANT=variant;out=torch.zeros(x.shape[0],l.H,dtype=torch.float32,device=x.device)
    moe_b.forward(l.m,x.contiguous(),sel.contiguous(),rw.contiguous(),out=out);torch.cuda.synchronize();return out.clone()
layers=[int(v) for v in (sys.argv[1] if len(sys.argv)>1 else '10,30,44').split(',')]
seeds=int(sys.argv[2]) if len(sys.argv)>2 else 3
res=[]
for L in layers:
    g=np.random.default_rng(L);hot=g.choice(288,120,replace=False)
    l=Layer(L,hot,dev='cuda',pinned=True)
    for sd in range(seeds):
        gen=np.random.default_rng(1000*L+sd)
        sel,rw=routing(6,hot,gen);x=activations(6,l.H,gen).cuda();sel=sel.cuda();rw=rw.cuda()
        sel2,rw2=routing(6,hot,gen);x2=activations(6,l.H,gen).cuda();sel2=sel2.cuda();rw2=rw2.cuda()
        base=run(l,x,sel,rw,'5');ref=l.ref(x,sel,rw)
        perm=torch.tensor([5,3,1,0,4,2],device='cuda');outp=run(l,x[perm],sel[perm],rw[perm],'5')[torch.argsort(perm)]
        for r in range(6):
            a1=run(l,x[r:r+1],sel[r:r+1],rw[r:r+1],'2')[0];a5=run(l,x[r:r+1],sel[r:r+1],rw[r:r+1],'5')[0]
            xo=x2.clone();so=sel2.clone();wo=rw2.clone();xo[r]=x[r];so[r]=sel[r];wo[r]=rw[r]
            ao=run(l,xo,so,wo,'5')[r]
            b=base[r];rr=ref[r]
            res.append(dict(L=L,seed=sd,row=r,
                alone_v2_bitwise=bool(torch.equal(a1,b)),alone_v2_rel=rl2(a1,b),
                alone_v5_bitwise=bool(torch.equal(a5,b)),alone_v5_rel=rl2(a5,b),
                permuted_bitwise=bool(torch.equal(outp[r],b)),permuted_rel=rl2(outp[r],b),
                other_rows_bitwise=bool(torch.equal(ao,b)),other_rows_rel=rl2(ao,b),
                err_batch6_vs_ref=rl2(b,rr),err_alone_v2_vs_ref=rl2(a1,rr)))
    del l;torch.cuda.empty_cache()
for r in res:print(json.dumps(r))
k=['alone_v2','alone_v5','permuted','other_rows']
summ={c:dict(bitwise=sum(r[c+'_bitwise'] for r in res)/len(res),max_rel=max(r[c+'_rel'] for r in res)) for c in k}
summ['err_vs_ref_mean']=dict(batch6=float(np.mean([r['err_batch6_vs_ref'] for r in res])),alone_v2=float(np.mean([r['err_alone_v2_vs_ref'] for r in res])))
summ['rows']=len(res)
print(json.dumps({'summary':summ}))
