"""Small-M block-FP8 linear for decode on GB10 (NQ_FP8_SMALLM=1, default off).

Replaces DeepGEMM's sm120 FP8 GEMM (and the per-token-group FP8 activation quantisation in front of it) for
Fp8LinearMethod layers when the flattened token count is 1..8 (decode and K=5 verify). The kernel reads the
weight tensor DeepGEMM already holds (the UE8M0-requantised e4m3 tensor, untouched) plus a small fp32 copy of
the block scales decoded from DeepGEMM's packed UE8M0 layout (~4.6 MB for the whole backbone), and keeps the
activations in BF16. Prefill (more than 8 tokens) still goes to DeepGEMM unchanged.

Env:
  NQ_FP8_SMALLM=1               enable (default off)
  NQ_FP8_SMALLM_BUILD=dir       JIT build root (default $NQ_BUILD or /tmp)
  NQ_FP8_SMALLM_PDL=1           launch with programmatic dependent launch (default off: no gain measured)
  NQ_FP8_SMALLM_CAPTURE=dir     correctness capture: for the first NQ_FP8_SMALLM_CAPTURE_N (default 3) small-M
                                calls of every layer save x, the DeepGEMM output and the new output to
                                dir/<prefix>.pt (slow; diagnostic runs only). The DeepGEMM result is returned
                                to the model during capture so the run itself is unchanged.
"""
import glob,os,sys
import torch

_mod=None
MAX_M=8
PDL=os.environ.get('NQ_FP8_SMALLM_PDL','0')=='1'


def build():
 global _mod
 if _mod is None:
  from torch.utils.cpp_extension import load
  d=os.path.dirname(os.path.abspath(__file__))
  inc=glob.glob(os.path.join(os.path.dirname(torch.__file__),'..','nvidia','*','include'))
  flags=[f for p in inc for f in ('-isystem',p)]
  b=os.path.join(os.environ.get('NQ_FP8_SMALLM_BUILD',os.environ.get('NQ_BUILD','/tmp')),'fp8smallm');os.makedirs(b,exist_ok=True)
  _mod=load('nq_fp8smallm',[os.path.join(d,'fp8smallm.cu')],extra_cflags=flags,
            extra_cuda_cflags=flags+['-O3','-lineinfo'],build_directory=b,verbose=False)
 return _mod


def scales_from_deepgemm(ws,n,k):
 """Weight block scales -> fp32 [ceil(n/128), k/128].

 DeepGEMM sm120 + UE8M0: ws is int32 [n(+pad), ceil(k/512)] (MN-major); word j of row r packs the exponents of
 K blocks 4j..4j+3 (byte b = block 4j+b, little endian); rows of one 128-row block repeat the same word.
 Plain fp32 [ceil(n/128), k/128] block scales are returned as a contiguous copy."""
 kb=k//128
 if ws.dtype==torch.float32:
  if tuple(ws.shape)==((n+127)//128,kb):return ws.contiguous().clone()
  raise ValueError(f'unexpected fp32 scale shape {tuple(ws.shape)} for weight {(n,k)}')
 if ws.dtype!=torch.int32 or ws.dim()!=2 or ws.shape[0]<n or ws.shape[1]*4<kb:
  raise ValueError(f'unexpected scale {ws.dtype} {tuple(ws.shape)} for weight {(n,k)}')
 rows=ws[:n:128]
 e=rows.contiguous().view(torch.uint8).reshape(rows.shape[0],-1)[:,:kb]
 return (e.to(torch.int32)<<23).view(torch.float32).contiguous()


def apply(x2d,weight,scale32,mt=0,kw=0,pdl=None):
 """x2d [M<=8, K] bf16, weight [N, K] e4m3, scale32 [ceil(N/128), K/128] fp32 -> [M, N] bf16."""
 return build().fp8_smallm(x2d,weight,scale32,mt,kw,PDL if pdl is None else pdl)


def prepare_layer(layer):
 """Run after the normal process_weights_after_loading; sets layer._nq_sm_scale when the layer is usable."""
 w=getattr(layer,'weight',None);s=getattr(layer,'weight_scale_inv',None)
 if w is None or s is None or w.dtype!=torch.float8_e4m3fn or w.dim()!=2 or not w.is_contiguous():return False
 bs=getattr(layer,'weight_block_size',None)
 if bs is not None and list(bs)!=[128,128]:return False
 n,k=w.shape
 if k%128 or n%16:return False
 try:layer._nq_sm_scale=scales_from_deepgemm(s,n,k)
 except ValueError as e:
  print(f'[nq_fp8_smallm] skip {getattr(layer,"_nq_sm_prefix","?")}: {e}',file=sys.stderr);return False
 return True


_cap={'dir':os.environ.get('NQ_FP8_SMALLM_CAPTURE'),'n':int(os.environ.get('NQ_FP8_SMALLM_CAPTURE_N','3')),'count':{}}


def _capture(layer,x2,y_old,y_new):
 p=getattr(layer,'_nq_sm_prefix','unknown');c=_cap['count'].get(p,0)
 if c>=_cap['n']:return
 _cap['count'][p]=c+1
 os.makedirs(_cap['dir'],exist_ok=True);f=os.path.join(_cap['dir'],p+'.pt')
 rec=torch.load(f) if os.path.exists(f) else []
 rec.append(dict(x=x2.cpu(),y_old=y_old.cpu(),y_new=y_new.cpu(),N=layer.weight.shape[0],K=layer.weight.shape[1],
                 wsig=layer.weight[:2,:64].view(torch.uint8).cpu()))
 torch.save(rec,f)


def install():
 """Patch Fp8LinearMethod (and subclasses, e.g. FlashFp8LMHead) when NQ_FP8_SMALLM=1. Call before model init."""
 if os.environ.get('NQ_FP8_SMALLM')!='1':return
 from vllm.model_executor.layers.quantization.fp8 import Fp8Config,Fp8LinearMethod
 if getattr(Fp8LinearMethod,'_nq_sm_installed',False):return
 build()
 orig_pw=Fp8LinearMethod.process_weights_after_loading
 orig_apply=Fp8LinearMethod.apply
 orig_gqm=Fp8Config.get_quant_method
 stats={'layers':0}
 def get_quant_method(self,layer,prefix):
  m=orig_gqm(self,layer,prefix)
  if isinstance(m,Fp8LinearMethod):layer._nq_sm_prefix=prefix
  return m
 def process_weights_after_loading(self,layer):
  orig_pw(self,layer)
  if getattr(self,'block_quant',False) and not getattr(self,'use_marlin',False) and prepare_layer(layer):
   stats['layers']+=1
 def apply_(self,layer,x,bias=None):
  sc=getattr(layer,'_nq_sm_scale',None)
  if sc is not None and x.dtype==torch.bfloat16 and x.dim()>=1:
   K=x.shape[-1];M=x.numel()//K if K else 0
   if 0<M<=MAX_M:
    x2=x.reshape(M,K)
    if x2.stride(-1)!=1 or x2.stride(0)%8 or x2.data_ptr()%16:x2=x2.contiguous()
    y=build().fp8_smallm(x2,layer.weight,sc,0,0,PDL)
    if _cap['dir']:
     y_old=orig_apply(self,layer,x,None).reshape(M,-1);_capture(layer,x2,y_old,y);y=y_old
    if bias is not None:y=y+bias
    return y.view(*x.shape[:-1],y.shape[-1])
  return orig_apply(self,layer,x,bias)
 Fp8Config.get_quant_method=get_quant_method
 Fp8LinearMethod.process_weights_after_loading=process_weights_after_loading
 Fp8LinearMethod.apply=apply_
 Fp8LinearMethod._nq_sm_installed=True
 Fp8LinearMethod._nq_sm_stats=stats
 print('[nq_fp8_smallm] installed: FP8 block linears with 1..8 tokens use the small-M BF16-activation kernel'
       +(f' (CAPTURE to {_cap["dir"]}, model sees DeepGEMM output)' if _cap['dir'] else ''),file=sys.stderr)
