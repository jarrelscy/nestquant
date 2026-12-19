import torch, json, os
import vllm.envs as envs
print("VLLM_USE_DEEP_GEMM_E8M0", envs.VLLM_USE_DEEP_GEMM_E8M0, "TMA_ALIGNED", envs.VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES)
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used, is_deep_gemm_supported
print("supported", is_deep_gemm_supported(), "e8m0 used", is_deep_gemm_e8m0_used())
from safetensors import safe_open
M="/data/fp8-backbone-nomtp"
idx=json.load(open(M+"/model.safetensors.index.json"))["weight_map"]
name="model.language_model.layers.4.self_attn.o_proj.weight"
with safe_open(M+"/"+idx[name],"pt") as f:
    w=f.get_tensor(name); s=f.get_tensor(name+"_scale_inv")
print(w.dtype,w.shape,s.dtype,s.shape, s.flatten()[:8])
from vllm.model_executor.layers.quantization.utils.fp8_utils import deepgemm_post_process_fp8_weight_block
wq=w.cuda().clone(); ws=s.cuda().clone()
dw,ds=deepgemm_post_process_fp8_weight_block(wq,ws,(128,128),use_e8m0=is_deep_gemm_e8m0_used())
print("dg weight",dw.dtype,dw.shape,dw.stride(),"equal to ckpt:",torch.equal(dw.cpu().view(torch.uint8),w.view(torch.uint8)))
print("dg scale",ds.dtype,ds.shape,ds.stride())
print(ds.flatten()[:8], "ratio", (ds.float().flatten()[:8]/s.flatten()[:8].cuda()))
