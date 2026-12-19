"""kernel breakdown of moe-b (torch profiler) + bandwidth calibration. usage: python moeb/prof.py L1,L2,L3"""
import sys,json
import numpy as np,torch
from harness import Layer,routing,activations
import moe_b
from build_b import get
M=get();print('regs/local per kernel (prep,gu,mid,dn,combine):',M.attrs())
out=torch.zeros(4,dtype=torch.int32,device='cuda')
for name,t in [('device',torch.empty(1<<30,dtype=torch.uint8,device='cuda')),('pinned',torch.empty(1<<30,dtype=torch.uint8).pin_memory())]:
    for blocks in (96,192,384):
        M.bw_read(t.data_ptr(),t.numel(),out,blocks);torch.cuda.synchronize()
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
        for _ in range(5):M.bw_read(t.data_ptr(),t.numel(),out,blocks)
        b.record();torch.cuda.synchronize();print(name,blocks,'GiB/s',round(5*t.numel()/2**30/(a.elapsed_time(b)/1e3),1))
    del t
layers=[int(v) for v in sys.argv[1].split(',')]
gen=np.random.default_rng(7);Ls=[Layer(L,gen.choice(288,48,replace=False)) for L in layers]
cases=[]
for Ly in Ls:
    for i in range(6):
        sel,rw=routing(6,Ly.hot,gen);x=activations(6,Ly.H,gen);cases.append((Ly.m,x.cuda(),sel.cuda(),rw.cuda()))
for c in cases:moe_b.forward(*c);c[0](*c[1:])
torch.cuda.synchronize()
from torch.profiler import profile,ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for _ in range(3):
        for c in cases:moe_b.forward(*c);c[0](*c[1:])
    torch.cuda.synchronize()
n=3*len(cases)
for e in sorted(p.key_averages(),key=lambda e:-e.device_time_total):
    if e.device_time_total>0:print(f'{e.key[:60]:60s} {e.device_time_total/n/1000:.4f} ms/layer  calls/layer {e.count/n:.1f}')
