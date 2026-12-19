"""Correctness (BRIEF rule 1): old nq_moe vs moe-b kernel vs fp64 reference from the dequantized weights, on real
Flash layers, 1-row and 6-row shapes, hot (level 4, pinned slots) and cold (level 2) experts.
usage: python moeb/check.py L1,L2,... [n_routings]"""
import sys,json,time
import numpy as np,torch
from harness import Layer,routing,activations
import moe_b
V0=moe_b.VARIANT

def stats(a,r):
    d=(a.double()-r).abs();m=r.abs().max().item()
    return dict(maxabs=d.max().item(),maxrel=(d.max()/m).item(),rel_l2=(d.norm()/r.norm()).item())

layers=[int(v) for v in sys.argv[1].split(',')];NR=int(sys.argv[2]) if len(sys.argv)>2 else 2
rows=[];gen=np.random.default_rng(1234)
for L in layers:
    hot=gen.choice(288,48,replace=False)
    t=time.time();Ly=Layer(L,hot);print(f'L{L} loaded {time.time()-t:.1f}s',flush=True)
    assert moe_b.supported(Ly.m)
    for B in (1,6):
        for it in range(NR):
            sel,rw=routing(B,Ly.hot,gen);x=activations(B,Ly.H,gen)
            if it==0 and B==6:rw[1,3]=0    # an inactive pick (rw == 0) must contribute nothing
            xs,ss,ws=x.cuda(),sel.cuda(),rw.cuda()
            o_old=Ly.m(xs,ss,ws).clone()
            o_b=moe_b.forward(Ly.m,xs,ss,ws).clone();moe_b.VARIANT="5" if moe_b.VARIANT!="5" else "2";o_b5=moe_b.forward(Ly.m,xs,ss,ws).clone();moe_b.VARIANT=V0
            o_b2=moe_b.forward(Ly.m,xs,ss,ws).clone()
            torch.cuda.synchronize()
            r=Ly.ref(xs,ss,ws)
            act=ws!=0;nh=sum(Ly.level[int(e)]==4 for e in ss[act].tolist());nu=len(set(ss[act].tolist()))
            so,sb=stats(o_old,r),stats(o_b,r)
            row=dict(L=L,B=B,it=it,unique=nu,hot_picks=int(nh),picks=int(act.sum()),old=so,new=sb,
                     bitid_old_new=(o_old==o_b).float().mean().item(),new_deterministic=bool((o_b==o_b2).all()),
                     new_vs_old=stats(o_b,o_old.double()),new5=stats(o_b5,r),bitid_new_new5=(o_b==o_b5).float().mean().item())
            rows.append(row)
            print(json.dumps(row),flush=True)
    del Ly;torch.cuda.empty_cache()
agg=lambda k,f:max(r[k][f] for r in rows)
print('SUMMARY',json.dumps({'n':len(rows),'old_maxrel':agg('old','maxrel'),'new_maxrel':agg('new','maxrel'),
      'old_rel_l2_max':agg('old','rel_l2'),'new_rel_l2_max':agg('new','rel_l2'),
      'old_rel_l2_mean':float(np.mean([r['old']['rel_l2'] for r in rows])),'new_rel_l2_mean':float(np.mean([r['new']['rel_l2'] for r in rows])),
      'new_le_old_rows':sum(r['new']['rel_l2']<=r['old']['rel_l2']*1.0001 for r in rows),
      'deterministic':all(r['new_deterministic'] for r in rows)}))
