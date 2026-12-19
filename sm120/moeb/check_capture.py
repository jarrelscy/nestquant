"""Replay captured real decode inputs (moe.py NQ_MOE_CAPTURE) through old nq_moe, moe-b and the fp64 reference.
Hot experts = the captured level-4 rows (records re-read from rank0.bin into pinned slots).
usage: python moeb/check_capture.py <capture dir> [max calls]; layer = 3 + ordinal % 42 unless the file has L."""
import sys,glob,json
import numpy as np,torch
from harness import Layer
import moe_b
from check import stats

fs=sorted(glob.glob(sys.argv[1]+'/call*.pt'))[:int(sys.argv[2]) if len(sys.argv)>2 else None]
rows=[];cache={}
for f in fs:
    d=torch.load(f);L=d['L'] if d['L'] is not None else 3+d['i']%42
    hot=tuple((d['level']==4).nonzero().flatten().tolist())
    if (L,hot) not in cache:cache.clear();cache[(L,hot)]=Layer(L,hot)
    Ly=cache[(L,hot)]
    xs,ss,ws=d['x'].cuda(),d['sel'].cuda(),d['rw'].cuda()
    o_old=Ly.m(xs,ss,ws).clone();o_b=moe_b.forward(Ly.m,xs,ss,ws).clone();torch.cuda.synchronize()
    r=Ly.ref(xs,ss,ws);act=ws!=0
    row=dict(f=f.split('/')[-1],L=L,B=int(xs.shape[0]),unique=len(set(ss[act].tolist())),
             hot_picks=int(sum(Ly.level[int(e)]==4 for e in ss[act].tolist())),old=stats(o_old,r),new=stats(o_b,r),
             bitid_old_new=(o_old==o_b).float().mean().item())
    rows.append(row);print(json.dumps(row),flush=True)
print('SUMMARY',json.dumps({'n':len(rows),'old_rel_l2_mean':float(np.mean([r['old']['rel_l2'] for r in rows])),
      'new_rel_l2_mean':float(np.mean([r['new']['rel_l2'] for r in rows])),'old_maxrel':max(r['old']['maxrel'] for r in rows),
      'new_maxrel':max(r['new']['maxrel'] for r in rows)}))
