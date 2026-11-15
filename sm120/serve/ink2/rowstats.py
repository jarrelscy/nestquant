"""row statistics of decoded gate / up / down: even vs odd rows, per-32-block position (interleave / shuffle check)"""
import os,sys,types,json,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import ink2_nq as K
from moe import H128
Q=types.ModuleType('exllamav3.modules.quant.exl3_lib.quantize');Q.LDLQ_DRIFT={}
def _hl(w,n):k,m=w.shape;return (H128(w.device,n).to(w.dtype)@w.reshape(-1,n,m)).reshape(k,m)
def _hr(w,n):k,m=w.shape;return (w.reshape(k,-1,n)@H128(w.device,n).to(w.dtype)).reshape(k,m)
Q.preapply_had_l,Q.preapply_had_r=_hl,_hr
for n in ('exllamav3','exllamav3.modules','exllamav3.modules.quant','exllamav3.modules.quant.exl3_lib'):sys.modules[n]=types.ModuleType(n)
sys.modules['exllamav3.modules.quant.exl3_lib'].quantize=Q;sys.modules[Q.__name__]=Q
import nqload as NQ,nq_decode as D
sys.path.insert(0,K.NQ_HOME+"/threads/35-nq15");import nq15
L=int(sys.argv[1]);dev='cuda'
d=NQ.layer_dir('/nqart',L);man=json.load(open(f'{d}/manifest.json'))
parts={s:NQ.load_part(d,s) for s in (0,1)}
G,U,Dn=[],[],[]
for E in range(16):
    g,u,dn=[w.float() for w in D.decode_expert(NQ.group_art(parts,man,E,[0,1]),4,dev)];G.append(g);U.append(u);Dn.append(dn)
G,U,Dn=torch.stack(G),torch.stack(U),torch.stack(Dn)
print('shapes',G.shape,U.shape,Dn.shape)
for nm,W in (('gate',G),('up',U)):
    rn=W.norm(dim=2)                     # [E, rows]
    print(f'{nm}: row-norm mean {rn.mean():.4f}  even {rn[:,0::2].mean():.4f} odd {rn[:,1::2].mean():.4f}  first half {rn[:,:rn.shape[1]//2].mean():.4f} second {rn[:,rn.shape[1]//2:].mean():.4f}')
    print(f'  per-expert even/odd ratio', [round(float(rn[e,0::2].mean()/rn[e,1::2].mean()),3) for e in range(8)])
    print(f'  pos in 32-block', [round(float(rn.view(16,-1,32)[:,:,j].mean()),3) for j in range(32)])
cn=Dn.norm(dim=1)                        # down column norms [E, I]
print(f'down col-norm even {cn[:,0::2].mean():.4f} odd {cn[:,1::2].mean():.4f}')
# correlation of gate row i with up row i (same intermediate channel) vs a shifted row
def cs(a,b):return torch.nn.functional.cosine_similarity(a,b,dim=-1).abs().mean().item()
print('|cos| gate_i,up_i',cs(G,U),' gate_i,up_{i+1}',cs(G[:,:-1],U[:,1:]),' gate_i,gate_{i+1}',cs(G[:,:-1],G[:,1:]))
