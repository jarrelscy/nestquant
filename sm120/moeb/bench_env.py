"""Why does serving see gate|up at 2-8 ms when the quiet microbenchmark sees ~0.9 ms? Per-call timing of old/new
gate|up and down under (a) CPU idle gaps between layers (clock ramp), (b) CPU memory-bandwidth stress.
usage: python moeb/bench_env.py L1,L2,L3"""
import sys,json,os,time,multiprocessing as mp
import numpy as np,torch
from harness import Layer,routing,activations
import moe_b

def stress(stop,n):
    a=np.ones(1<<27,np.float64);b=np.empty_like(a)   # 1 GiB each
    while not stop.is_set():np.copyto(b,a)

import threading
def copier(stop,kind):
    """side stream streaming 8 MB record copies (as the residual loader), kept ~16 deep"""
    st=torch.cuda.Stream();RB=8310784;n=16
    src=[torch.empty(RB,dtype=torch.uint8).pin_memory() if kind=='h2d' else torch.empty(RB,dtype=torch.uint8,device='cuda') for _ in range(n)]
    dst=[torch.empty(RB,dtype=torch.uint8,device='cuda') if kind!='h2h' else torch.empty(RB,dtype=torch.uint8).pin_memory() for _ in range(n)]
    if kind=='h2h':src=[torch.empty(RB,dtype=torch.uint8).pin_memory() for _ in range(n)]
    cnt=0
    with torch.cuda.stream(st):
        while not stop.is_set():
            for i in range(n):dst[i].copy_(src[i],non_blocking=True)
            st.synchronize();cnt+=n
    copier.n=cnt

def percall(fn,cases,gap):
    ev=[];torch.cuda.synchronize()
    for rep in range(3):
        for c in cases:
            if gap:torch.cuda.synchronize();time.sleep(gap)
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);m=torch.cuda.Event(enable_timing=True)
            a.record();fn(*c,1);m.record();fn(*c,2);b.record();ev.append((a,m,b))
    torch.cuda.synchronize()
    g=[a.elapsed_time(m) for a,m,b in ev];d=[m.elapsed_time(b) for a,m,b in ev]
    return dict(gu=float(np.median(g)),gu_p90=float(np.percentile(g,90)),dn=float(np.median(d)))

if __name__=='__main__':
    layers=[int(v) for v in sys.argv[1].split(',')]
    gen=np.random.default_rng(7);Ls=[Layer(L,gen.choice(288,48,replace=False)) for L in layers]
    cases=[]
    for Ly in Ls:
        for i in range(6):
            sel,rw=routing(6,Ly.hot,gen);x=activations(6,Ly.H,gen);cases.append((Ly.m,x.cuda(),sel.cuda(),rw.cuda()))
    old=lambda m,x,s,w,wh:m(x,s,w,which=wh)
    def mk(v):
        def f(m,x,s,w,wh):moe_b.VARIANT=v;return moe_b.forward(m,x,s,w,which=wh)
        return f
    conds=sys.argv[2].split(',') if len(sys.argv)>2 else ['base','gap1ms','copy_h2d','copy_d2d','copy_h2h','cpu_stress4']
    for cond in conds:
        stop=mp.Event();ps=[];th=None
        if cond.startswith('cpu'):
            for _ in range(int(cond[10:])):p=mp.Process(target=stress,args=(stop,0));p.start();ps.append(p)
            time.sleep(2)
        if cond.startswith('copy'):
            th=threading.Thread(target=copier,args=(stop,cond[5:]));th.start();time.sleep(1)
        gap={'gap1ms':1e-3,'gap5ms':5e-3}.get(cond,0)
        t0=time.time()
        r={'old':percall(old,cases,gap),'new5':percall(mk('5'),cases,gap),'new2':percall(mk('2'),cases,gap)}
        dt=time.time()-t0
        stop.set();[p.join() for p in ps]
        if th:th.join();r['copy_GBps']={'v':copier.n*8310784/dt/1e9}
        print(cond,json.dumps({k:{a:round(b,3) for a,b in v.items()} for k,v in r.items()}),flush=True)
