"""Hook test: real vLLM FP8 linear layers (Fp8Config, block 128x128, DeepGEMM kernel selection), real weights.
Checks that NQ_FP8_SMALLM=1 routes M<=8 to the new kernel, M>8 to DeepGEMM, and that the patched layer output
equals the standalone kernel and is closer to the fp64 reference than the original apply."""
import os,sys,json
os.environ['NQ_FP8_SMALLM']='1';os.environ.setdefault('NQ_FP8_SMALLM_BUILD','/w/.build')
sys.path.insert(0,'/w/spark/flash');sys.path.insert(0,'/w/fp8smallm')
import torch
from vllm.config import VllmConfig,set_current_vllm_config
from vllm.model_executor.layers.quantization.fp8 import Fp8Config,Fp8LinearMethod
orig_apply=Fp8LinearMethod.apply
import nq_fp8_smallm as sm
sm.install()
from vllm.distributed import init_distributed_environment,initialize_model_parallel
from vllm.model_executor.layers.linear import RowParallelLinear,MergedColumnParallelLinear
from test_smallm import T,P,dequant,rms,metrics
cfg=VllmConfig()
from types import SimpleNamespace
# Minimal model_config stand-in: what Fp8LinearMethod / DeepGEMM kernel selection read.
with set_current_vllm_config(cfg):
 init_distributed_environment(world_size=1,rank=0,local_rank=0,distributed_init_method='tcp://127.0.0.1:29533',backend='nccl')
 initialize_model_parallel(1)
 object.__setattr__(cfg,'model_config',SimpleNamespace(dtype=torch.bfloat16,hf_text_config=SimpleNamespace(model_type='glm5_next_text'),
                    hf_config=SimpleNamespace(model_type='glm5_next'),quantization='fp8',is_deepseek_mla=False))
 qc=Fp8Config(is_checkpoint_fp8_serialized=True,activation_scheme='dynamic',weight_block_size=[128,128])
 torch.set_default_dtype(torch.bfloat16)
 cases=[]
 for L in (4,25):
  pre=f'{P}{L}.self_attn.o_proj'
  lay=RowParallelLinear(8192,4096,bias=False,quant_config=qc,prefix=pre).cuda()
  lay.weight.weight_loader(lay.weight,T(pre+'.weight'));lay.weight_scale_inv.weight_loader(lay.weight_scale_inv,T(pre+'.weight_scale_inv'))
  cases.append((pre,lay,f'{P}{L}.input_layernorm.weight'))
 for L in (10,44):
  pre=f'{P}{L}.mlp.shared_experts.gate_up_proj'
  lay=MergedColumnParallelLinear(4096,[2048,2048],bias=False,quant_config=qc,prefix=pre).cuda()
  for i,nm in enumerate(('gate_proj','up_proj')):
   b=f'{P}{L}.mlp.shared_experts.{nm}'
   lay.weight.weight_loader(lay.weight,T(b+'.weight'),i);lay.weight_scale_inv.weight_loader(lay.weight_scale_inv,T(b+'.weight_scale_inv'),i)
  cases.append((pre,lay,f'{P}{L}.post_attention_layernorm.weight'))
 emb=T('model.language_model.embed_tokens.weight')
 ids=torch.arange(100,124,device='cuda')*37
 for pre,lay,ln in cases:
  lay.quant_method.process_weights_after_loading(lay)
  print(pre,type(lay.quant_method).__name__,'kernel',type(lay.quant_method.fp8_linear).__name__,
        'weight',tuple(lay.weight.shape),lay.weight_scale_inv.dtype,tuple(lay.weight_scale_inv.shape),
        'prefix_tag',getattr(lay,'_nq_sm_prefix',None)==pre,'sm_scale',tuple(lay._nq_sm_scale.shape))
  Wd=dequant(lay.weight,lay._nq_sm_scale)
  for M in (1,6,8,16):
   x=rms(emb[ids[:M]],T(ln))
   x=torch.cat([x,x.flip(-1)],-1).contiguous() if lay.weight.shape[1]==8192 else x.contiguous()
   ref=x.double()@Wd.T
   y_hook=lay(x);y_hook=y_hook[0] if isinstance(y_hook,tuple) else y_hook
   y_orig=orig_apply(lay.quant_method,lay,x,None)
   y_k=sm.apply(x,lay.weight,lay._nq_sm_scale) if M<=8 else None
   mh,mo=metrics(y_hook,ref),metrics(y_orig,ref)
   print(f'  M={M:2d} hook==kernel {bool(torch.equal(y_hook,y_k)) if y_k is not None else "n/a(M>8)"} hook==deepgemm {bool(torch.equal(y_hook,y_orig))}'
         f' | hook max_abs {mh["max_abs"]:.2e} exact {mh["bf16_exact"]:.3f} | deepgemm max_abs {mo["max_abs"]:.2e} exact {mo["bf16_exact"]:.3f}')
print('prepared layers',Fp8LinearMethod._nq_sm_stats)
