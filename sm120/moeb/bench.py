"""Per-layer timing, old nq_moe vs moe-b, on real layers with realistic routing (cycled over layers x routings so the
weights are not L2-resident). usage: python moeb/bench.py L1,L2,L3 [n_routings] [pinned=1]"""
import sys,json,os
import numpy as np,torch
from harness import Layer,routing,activations,bytes_moved
import moe_b

layers=[int(v) for v in sys.argv[1].split(',')];NR=int(sys.argv[2]) if len(sys.argv)>2 else 6
pinned={'0':False,'1':True,'pool':'pool'}[sys.argv[3]] if len(sys.argv)>3 else True
gen=np.random.default_rng(7);Ls=[]
for L in layers:Ls.append(Layer(L,gen.choice(288,48,replace=False),pinned=pinned))
GIB=222*2**30
import subprocess
def clocks():
    try:
        v={l.split()[0]:int(l.split()[1]) for l in open('/proc/vmstat') if l.startswith(('pgmigrate_success','compact_migrate_scanned'))}
        return str(v.get('pgmigrate_success'))+' '+subprocess.run(['nvidia-smi','--query-gpu=clocks.sm,power.draw,clocks_event_reasons.active','--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout.strip()
    except Exception as e:return str(e)
def run(fn,cases,reps=6):
    for c in cases:fn(*c)
    torch.cuda.synchronize()
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        for c in cases:fn(*c)
    b.record();torch.cuda.synchronize()
    return a.elapsed_time(b)/(reps*len(cases))
res={}
for B in (1,6):
    cases=[];gb=db=gm=dm=0;nu=nh=np_=0
    for Ly in Ls:
        for i in range(NR):
            sel,rw=routing(B,Ly.hot,gen);x=activations(B,Ly.H,gen)
            g,d=bytes_moved(Ly,sel,rw);gb+=g;db+=d;g2,d2=bytes_moved(Ly,sel,rw,split=True);gm+=g2;dm+=d2
            nu+=len(set(sel.flatten().tolist()));nh+=sum(Ly.level[int(e)]==4 for e in sel.flatten().tolist());np_+=sel.numel()
            cases.append((Ly.m,x.cuda(),sel.cuda(),rw.cuda()))
    n=len(cases);r=dict(unique=nu/n,hot_share=nh/np_,floor_gu_ms=gb/n/GIB*1e3,floor_dn_ms=db/n/GIB*1e3,floor2_gu_ms=gm/n*1e3,floor2_dn_ms=dm/n*1e3)
    def mk(v):
        def f(m,x,s,w,wh):moe_b.VARIANT=v;return moe_b.forward(m,x,s,w,which=wh)
        return f
    for name,fn in [('old',lambda m,x,s,w,wh:m(x,s,w,which=wh)),('new',mk('2')),('new5',mk('5'))]:
        if name=='old' and os.environ.get('NQB_SKIP_OLD'):continue
        for wh,tag in ((3,'all'),(1,'gu'),(2,'dn')):
            r[f'{name}_{tag}_ms']=run(lambda m,x,s,w:fn(m,x,s,w,wh),cases,reps=12)
            r[f'{name}_{tag}_clk']=clocks()
    r['floor_all_ms']=r['floor_gu_ms']+r['floor_dn_ms'];r['floor2_all_ms']=r['floor2_gu_ms']+r['floor2_dn_ms']
    res[B]=r;print(B,json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()}),flush=True)
