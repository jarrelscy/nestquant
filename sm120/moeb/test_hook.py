"""NQ_MOE_KERNEL=b drop-in: MoELayer.__call__ must route decode calls to moe-b and match moe_b.forward bitwise;
prefill (> Bmax rows) is untouched; default (unset) still runs the old kernel."""
import os;os.environ['NQ_MOE_KERNEL']='b'
import numpy as np,torch
from harness import Layer,routing,activations
import moe as MO,moe_b
gen=np.random.default_rng(5);Ly=Layer(11,gen.choice(288,48,replace=False))
for B in (1,6,8):
    sel,rw=routing(B,Ly.hot,gen);x=activations(B,Ly.H,gen).cuda();sel,rw=sel.cuda(),rw.cuda()
    a=Ly.m(x,sel,rw).clone();b=moe_b.forward(Ly.m,x,sel,rw).clone()
    MO._KERNEL_B=False;c=Ly.m(x,sel,rw).clone();MO._KERNEL_B=True
    print(B,'hook==moe_b',bool((a==b).all()),'old vs b rel',((c-a).norm()/c.norm()).item())
