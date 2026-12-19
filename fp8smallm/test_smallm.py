"""Correctness + speed of the small-M FP8 kernel vs the production DeepGEMM path, on real weights.

Weights: ~/nq-flash/fp8-backbone-nomtp (as /data/...), put through vLLM's own DeepGEMM post-processing
(UE8M0 requantisation + packed scale layout), i.e. exactly the tensors the server holds.
Reference: fp64 matmul of the dequantised production weights with the same BF16 activations.
Activations: real by default where cheap (token embeddings -> RMSNorm -> layer norm weight; MLP down inputs =
SwiGLU of the real gate_up output), or captured activations via --capture DIR (NQ_FP8_SMALLM_CAPTURE dumps).
"""
import argparse,json,os,sys,time
import torch
sys.path.insert(0,'/w/spark/flash')
import nq_fp8_smallm as sm
from safetensors import safe_open

MODEL='/data/fp8-backbone-nomtp'
P='model.language_model.layers.'
IDX=json.load(open(MODEL+'/model.safetensors.index.json'))['weight_map']
def T(name):
 with safe_open(MODEL+'/'+IDX[name],'pt',device='cuda') as f:return f.get_tensor(name)

def wpair(names):
 w=torch.cat([T(n+'.weight') for n in names]);s=torch.cat([T(n+'.weight_scale_inv') for n in names])
 return w,s

def production(w,s):
 """Exactly what DeepGemmFp8BlockScaledMMKernel.process_weights_after_loading produces."""
 from vllm.model_executor.layers.quantization.utils.fp8_utils import deepgemm_post_process_fp8_weight_block
 from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
 wq=w.clone();ws=s.clone().float()
 dw,ds=deepgemm_post_process_fp8_weight_block(wq,ws,(128,128),use_e8m0=is_deep_gemm_e8m0_used())
 return dw,ds,ws  # ws: fp32 power-of-two scales after in-place requant

_q=None
def old_path(x,dw,ds):
 global _q
 from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
 from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
 from vllm.utils.deep_gemm import fp8_gemm_nt,is_deep_gemm_e8m0_used
 import vllm.envs as envs
 if _q is None:
  from vllm.config import VllmConfig,set_current_vllm_config
  with set_current_vllm_config(VllmConfig()):
   _q=QuantFP8(static=False,group_shape=GroupShape(1,128),use_ue8m0=is_deep_gemm_e8m0_used(),
              tma_aligned_scales=envs.VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES,column_major_scales=True)
 q,qs=_q.forward_cuda(x)  # the server runs the CUDA kernel (per_token_group_quant_8bit_packed...)
 y=torch.empty(x.shape[0],dw.shape[0],dtype=torch.bfloat16,device=x.device)
 fp8_gemm_nt((q,qs),(dw,ds),y,is_deep_gemm_e8m0_used=is_deep_gemm_e8m0_used())
 return y

def dequant(w,s32):
 n,k=w.shape
 return w.double()*s32.double().repeat_interleave(128,0)[:n].repeat_interleave(128,1)[:,:k]

def rms(x,wt=None,eps=1e-5):
 x=x.float();x=x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+eps)
 return (x*wt.float() if wt is not None else x).bfloat16()

def swiglu(h,limit=10.0):
 g,u=h.float().chunk(2,-1);g=g.clamp(max=limit);u=u.clamp(-limit,limit)
 return (torch.nn.functional.silu(g)*u).bfloat16()

def metrics(y,ref):
 e=(y.double()-ref).abs();m=ref.abs().max().item()
 rel=(e/ref.abs().clamp_min(1e-3*m))
 return dict(max_abs=e.max().item(),mean_abs=e.mean().item(),max_rel_to_max=e.max().item()/m,
             p99_rel=rel.flatten().kthvalue(int(0.99*rel.numel())).values.item(),
             bf16_exact=(y==ref.bfloat16()).float().mean().item())

def bench(fn,reps=50):
 for _ in range(5):fn()
 torch.cuda.synchronize();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
 a.record()
 for _ in range(reps):fn()
 b.record();torch.cuda.synchronize();return a.elapsed_time(b)/reps*1e3  # us

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--ops',default='all');ap.add_argument('--M',default='1,6,8')
 ap.add_argument('--time',action='store_true');ap.add_argument('--tiles',default='')
 ap.add_argument('--out',default='')
 a=ap.parse_args()
 torch.manual_seed(0)
 Ms=[int(m) for m in a.M.split(',')]
 cfg=json.load(open(MODEL+'/config.json'))['text_config']
 kinds=cfg['layer_types']
 emb=T('model.language_model.embed_tokens.weight') if 'model.language_model.embed_tokens.weight' in IDX else T('model.embed_tokens.weight')
 ids=torch.tensor([9707,11,1879,0,315,3974,4128,6633],device='cuda')  # fixed token ids
 base=emb[ids].contiguous()
 ops=[]
 for L in (0,4,13,25,44):  # KDA layers
  ops.append(('in_proj_qkv',L,[f'{P}{L}.self_attn.{p}_proj' for p in 'qkv'],'ln'))
  ops.append(('kda_o_proj',L,[f'{P}{L}.self_attn.o_proj'],'o'))
 for L in (0,1,2):
  ops.append(('dense_gate_up',L,[f'{P}{L}.mlp.gate_proj',f'{P}{L}.mlp.up_proj'],'post'))
  ops.append(('dense_down',L,[f'{P}{L}.mlp.down_proj'],'down'))
 for L in (3,10,20,31,44):
  ops.append(('shared_gate_up',L,[f'{P}{L}.mlp.shared_experts.gate_proj',f'{P}{L}.mlp.shared_experts.up_proj'],'post'))
  ops.append(('shared_down',L,[f'{P}{L}.mlp.shared_experts.down_proj'],'down'))
 ops.append(('lm_head',45,['lm_head'],'final'))
 if a.ops!='all':ops=[o for o in ops if o[0] in a.ops.split(',')]
 res=[];prev_gu={}
 for name,L,names,src in ops:
  w,s=wpair(names);dw,ds,ws32=production(w,s)
  N,K=dw.shape
  s32=sm.scales_from_deepgemm(ds,N,K)
  assert torch.equal(s32,ws32[:s32.shape[0]]),'packed UE8M0 scale decode mismatch'
  Wd=dequant(dw,s32)
  for M in Ms:
   if src=='ln':x=rms(base[:M],T(f'{P}{L}.input_layernorm.weight'))
   elif src=='post':x=rms(base[:M],T(f'{P}{L}.post_attention_layernorm.weight'))
   elif src=='final':x=rms(base[:M],T('model.language_model.norm.weight'))
   elif src=='down':
    gu=[f'{P}{L}.mlp.gate_proj',f'{P}{L}.mlp.up_proj'] if name=='dense_down' else [f'{P}{L}.mlp.shared_experts.gate_proj',f'{P}{L}.mlp.shared_experts.up_proj']
    gw,gs=wpair(gu);gdw,gds,g32=production(gw,gs)
    h=(rms(base[:M],T(f'{P}{L}.post_attention_layernorm.weight')).double()@dequant(gdw,g32).T)
    x=swiglu(h);del gw,gs,gdw,gds
   elif src=='o':
    vw,vs=wpair([f'{P}{L}.self_attn.v_proj']);vdw,vds,v32=production(vw,vs)
    v=(rms(base[:M],T(f'{P}{L}.input_layernorm.weight')).double()@dequant(vdw,v32).T).float()
    on=T(f'{P}{L}.self_attn.o_norm.weight').float()
    v=v.view(M,-1,on.numel());x=rms(v.reshape(M,-1,on.numel()),on).reshape(M,-1)
    x=x.repeat(1,K//x.shape[1]) if x.shape[1]<K else x[:,:K].contiguous()
   x=x.contiguous()
   ref=x.double()@Wd.T
   yo=old_path(x,dw,ds);yn=sm.apply(x,dw,s32)
   yn2=sm.apply(x,dw,s32)
   r=dict(op=name,layer=L,M=M,N=N,K=K,old=metrics(yo,ref),new=metrics(yn,ref),
          new_vs_old_identical=(yn==yo).float().mean().item(),deterministic=bool(torch.equal(yn,yn2)))
   if a.time:
    # rotate over enough weight copies to defeat the 24 MB L2 (decode reads every weight from DRAM)
    nc=max(2,int(256e6//dw.numel())+1) if dw.numel()<300e6 else 1
    cw=[dw]+[dw.clone() for _ in range(nc-1)];i=[0]
    def fo():
     i[0]=(i[0]+1)%nc;old_path(x,cw[i[0]],ds)
    def fn():
     i[0]=(i[0]+1)%nc;sm.apply(x,cw[i[0]],s32)
    r['us_old']=bench(fo);r['us_new']=bench(fn)
    r['gbps_new']=dw.numel()/r['us_new']/1e3;r['gbps_old']=dw.numel()/r['us_old']/1e3
    for t in [t for t in a.tiles.split(';') if t]:
     mt,kw=map(int,t.split(','))
     def ft():
      i[0]=(i[0]+1)%nc;sm.apply(x,cw[i[0]],s32,mt,kw)
     r[f'us_{mt}x{kw}']=bench(ft)
    del cw
   res.append(r)
   o,n=r['old'],r['new']
   print(f"{name:15s} L{L:<2d} M={M} N={N:6d} K={K:5d} | old max_abs {o['max_abs']:.3e} relmax {o['max_rel_to_max']:.2e} p99rel {o['p99_rel']:.2e} exact {o['bf16_exact']:.3f}"
         f" | new max_abs {n['max_abs']:.3e} relmax {n['max_rel_to_max']:.2e} p99rel {n['p99_rel']:.2e} exact {n['bf16_exact']:.3f} | new==old {r['new_vs_old_identical']:.3f} det {r['deterministic']}"
         +(f" | us old {r['us_old']:.1f} new {r['us_new']:.1f} ({r['gbps_old']:.0f}->{r['gbps_new']:.0f} GB/s) "+' '.join(f'{k}={v:.1f}' for k,v in r.items() if k.startswith('us_') and k not in('us_old','us_new')) if a.time else ''),flush=True)
  del w,s,dw,ds,Wd;torch.cuda.empty_cache()
 if a.out:json.dump(res,open(a.out,'w'),indent=1)

if __name__=='__main__':main()
