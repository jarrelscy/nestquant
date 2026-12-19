"""Per-op and per-pass timing of the FP8 backbone linears: DeepGEMM path (group quant + sm120 GEMM) vs small-M.

One decode/verify pass = for every layer its FP8 linears in model order (KDA: in_proj_qkv, o_proj; layers 0-2:
dense gate_up, down; 3-44: shared gate_up, down) + lm_head at M=6 (verify) and M=5 (drafter), all with distinct
weight tensors (6.7 GB, so nothing is L2-resident, as in the server). Weight values are random (timing only).
Reports per-op isolated times (rotating copies) and the back-to-back pass total, PDL on/off.
Use the EXCLUSIVE Spark lock for numbers that are reported as final."""
import json,sys,time
import torch
sys.path.insert(0,'/w/spark/flash');sys.path.insert(0,'/w/fp8smallm')
import nq_fp8_smallm as sm
from test_smallm import production,old_path

M=int(sys.argv[1]) if len(sys.argv)>1 else 6
kinds=json.load(open('/data/fp8-backbone-nomtp/config.json'))['text_config']['layer_types']
SH={'in_proj_qkv':(24576,4096),'kda_o_proj':(4096,8192),'dense_gate_up':(24576,4096),'dense_down':(4096,12288),
    'shared_gate_up':(4096,4096),'shared_down':(4096,2048),'lm_head':(154880,4096)}
seq=[]
for L,k in enumerate(kinds):
 if k=='linear_attention':seq+=['in_proj_qkv','kda_o_proj']
 seq+=['dense_gate_up','dense_down'] if L<3 else ['shared_gate_up','shared_down']
seq+=['lm_head','lm_head5']
torch.manual_seed(0)
W={}
def mk(n,k):
 w=(torch.randn(n,k,device='cuda')*0.05).to(torch.float8_e4m3fn)
 s=(torch.rand((n+127)//128,k//128,device='cuda')*1e-3+1e-4)
 dw,ds,_=production(w,s);return dw,ds,sm.scales_from_deepgemm(ds,n,k)
ops=[]
for i,o in enumerate(seq):
 n,k=SH['lm_head' if o=='lm_head5' else o]
 key=o if o in('lm_head','lm_head5') else (o,i)
 if o=='lm_head5':ops.append((o,)+W['lm_head']);continue
 W[o if o=='lm_head' else key]=mk(n,k);ops.append((o,)+W[o if o=='lm_head' else key])
xs={K:torch.randn(M,K,device='cuda').bfloat16() for K in (2048,4096,8192,12288)}
x5={K:torch.randn(5,K,device='cuda').bfloat16() for K in (4096,)}
print(f'M={M} pass: {len(ops)} FP8 linear calls, {sum(o[1].numel() for o in ops)/1e9:.2f} GB weights',flush=True)

def run(kind,pdl=True):
 for o,dw,ds,s32 in ops:
  x=x5[4096] if o=='lm_head5' else xs[dw.shape[1]]
  if kind=='old':old_path(x,dw,ds)
  else:sm.apply(x,dw,s32,0,0,pdl)
def t(fn,reps=5):
 fn();torch.cuda.synchronize();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record()
 for _ in range(reps):fn()
 b.record();torch.cuda.synchronize();return a.elapsed_time(b)/reps
r={}
for name,fn in [('old',lambda:run('old')),('new_pdl',lambda:run('new',True)),('new_nopdl',lambda:run('new',False))]:
 r[name]=t(fn);print(f'pass total {name:10s} {r[name]:.2f} ms',flush=True)
# per-op breakdown inside the pass (sum of isolated per-call times, events around each call)
per={}
for kind in ('old','new'):
 ev=[]
 for _ in range(2):run(kind)
 torch.cuda.synchronize()
 for rep in range(3):
  for o,dw,ds,s32 in ops:
   x=x5[4096] if o=='lm_head5' else xs[dw.shape[1]]
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record()
   if kind=='old':old_path(x,dw,ds)
   else:sm.apply(x,dw,s32,0,0,False)
   b.record();ev.append((o,a,b))
 torch.cuda.synchronize()
 for o,a,b in ev:per.setdefault((o,kind),[]).append(a.elapsed_time(b)*1e3)
floor=237.0  # GB/s, measured raw read ceiling
print(f"{'op':15s} {'calls':>5s} {'N':>6s} {'K':>5s} {'MB':>6s} {'floor us':>8s} {'old us':>7s} {'new us':>7s} {'old ms/pass':>11s} {'new ms/pass':>11s}")
tot=[0,0,0]
for o in dict.fromkeys(seq):
 n,k=SH['lm_head' if o=='lm_head5' else o];c=seq.count(o)
 vo=sum(per[(o,'old')])/len(per[(o,'old')]);vn=sum(per[(o,'new')])/len(per[(o,'new')])
 fl=n*k/floor/1e3;tot[0]+=c*fl;tot[1]+=c*vo;tot[2]+=c*vn
 print(f'{o:15s} {c:5d} {n:6d} {k:5d} {n*k/1e6:6.1f} {fl:8.1f} {vo:7.1f} {vn:7.1f} {c*vo/1e3:11.2f} {c*vn/1e3:11.2f}')
print(f"{'sum':15s} {len(seq):5d} {'':6s} {'':5s} {'':6s} {tot[0]/1e3:7.2f}ms {'':7s} {'':7s} {tot[1]/1e3:11.2f} {tot[2]/1e3:11.2f}")
