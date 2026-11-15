"""Copy the image's vllm/models/inkling2 files that need SM120 / NestQuant changes into an overlay dir (bind-mounted
over the image's copies) and patch them. Every patch asserts its anchor, so a changed image fails loudly.
usage: make_overlay.py SRC_DIR OUT_DIR   (SRC_DIR = the image's vllm/models/inkling2, extracted)"""
import os,sys,shutil
SRC,OUT=sys.argv[1],sys.argv[2]

def patch(rel,subs):
    s=open(os.path.join(SRC,rel)).read()
    for a,b in subs:
        assert s.count(a)==1,(rel,a[:80],s.count(a));s=s.replace(a,b)
    p=os.path.join(OUT,rel);os.makedirs(os.path.dirname(p),exist_ok=True);open(p,'w').write(s);print('patched',rel)

IMPORT_INK2="""import os as _os, sys as _sys
_INK2_DIR = _os.environ.get("NQ_HOME", "/nq") + "/sm120/serve/ink2"
if _INK2_DIR not in _sys.path:
    _sys.path.insert(0, _INK2_DIR)
"""

# Triton paged relative attention (ink2_attn.py) in place of tml_fa4 / the tcgen05 decode kernels
patch('ops/attention.py',[
    ("_INKLING2_FA4_REL_ATTENTION_KERNEL = Inkling2FA4RelAttentionKernel()\n",
     "_INKLING2_FA4_REL_ATTENTION_KERNEL = Inkling2FA4RelAttentionKernel()\n"+IMPORT_INK2+
     "_INK2_SM120 = _os.environ.get(\"INK2_SM120\", \"0\") == \"1\"\n"
     "if _INK2_SM120:\n    from ink2_attn import Ink2RelAttention\n\n"
     "    _INKLING2_FA4_REL_ATTENTION_KERNEL = Ink2RelAttention()\n"),
    ("    if max_query_len > _VERIFY_BLOCK_M // (num_heads // num_kv_heads):\n        return 0\n",
     "    if _INK2_SM120 or max_query_len > _VERIFY_BLOCK_M // (num_heads // num_kv_heads):\n        return 0\n"),
])

# small-M bf16 linears: cuBLAS (flashinfer's cute-dsl mm_bf16 is SM100 only)
patch('ops/linear.py',[
    ("    if x.shape[0] > LOW_M_MAX_TOKENS or is_flashinfer_autotuning():\n",
     "    if (\n        x.shape[0] > LOW_M_MAX_TOKENS\n        or is_flashinfer_autotuning()\n"
     "        or __import__(\"os\").environ.get(\"INK2_SM120\", \"0\") == \"1\"\n    ):\n"),
    # >=2048-row TMA tiles: 128x128 K tiles x 4 stages need 197 KB smem, SM120 has 99 KB -> 64-wide K, fewer stages
    # (the 1024-wide K-group summation order is unchanged)
    ("        block_n = 64 if tokens < 4096 else 128\n",
     "        block_n = 64 if tokens < 4096 else 128\n"
     "        sm120 = __import__(\"os\").environ.get(\"INK2_SM120\", \"0\") == \"1\"\n"
     "        bk = 64 if sm120 else 128\n"),
    ("            TensorDescriptor.from_tensor(x, [128, 128]),\n            TensorDescriptor.from_tensor(weight, [block_n, 128]),\n",
     "            TensorDescriptor.from_tensor(x, [128, bk]),\n            TensorDescriptor.from_tensor(weight, [block_n, bk]),\n"),
    ("            128,\n            block_n,\n            128,\n            launch_dependents,\n            num_warps=4 if block_n == 64 else 8,\n            num_stages=4 if block_n == 64 else 3,\n",
     "            128,\n            block_n,\n            bk,\n            launch_dependents,\n            num_warps=4 if block_n == 64 else 8,\n"
     "            num_stages=(3 if block_n == 64 else 2) if sm120 else (4 if block_n == 64 else 3),\n"),
])

# NestQuant experts (ink2_nq.py) when INK2_NQ is set
patch('moe.py',[
    ("class Inkling2MoE(nn.Module):\n    def __init__(self, config, quant_format: QuantFormat) -> None:\n        super().__init__()\n"
     "        assert config.n_shared_experts == 0\n        self.gate = Inkling2Gate(config)\n        self.experts = Inkling2Experts(config, quant_format)\n",
     "class Inkling2MoE(nn.Module):\n    def __init__(\n        self, config, quant_format: QuantFormat, layer_id: int | None = None\n    ) -> None:\n"
     "        super().__init__()\n        assert config.n_shared_experts == 0\n        self.gate = Inkling2Gate(config)\n"
     "        self.nq_layer = None\n"
     "        if __import__(\"os\").environ.get(\"INK2_NQ\") and layer_id is not None:\n"
     "            # NestQuant experts: resident planes built here, no expert parameters\n"
     "            import ink2_nq\n\n"
     "            self.nq_layer = layer_id\n"
     "            dev = torch.device(\"cuda\", torch.cuda.current_device())\n"
     "            ink2_nq.RT.add_layer(layer_id, get_tensor_model_parallel_rank(), dev)\n"
     "            ink2_nq.hook_worker()\n"
     "            return\n"
     "        self.experts = Inkling2Experts(config, quant_format)\n"),
    ("        x = x.contiguous()\n        gate, experts = self.gate, self.experts\n",
     "        x = x.contiguous()\n"
     "        if self.nq_layer is not None:\n"
     "            import ink2_nq\n\n"
     "            assert reduce and push is None, \"NestQuant experts: reduce only\"\n"
     "            g = self.gate\n"
     "            out = ink2_nq.forward(self.nq_layer, x, g.weight, g.bias, g.route_scale)\n"
     "            # Each rank's fp32 partial is rounded once to bf16 before the all-reduce.\n"
     "            return tensor_model_parallel_all_reduce(out.to(x.dtype))\n"
     "        gate, experts = self.gate, self.experts\n"),
])
s=open(os.path.join(OUT,'moe.py')).read()
assert 'get_tensor_model_parallel_rank' in s and 'tensor_model_parallel_all_reduce' in s,'moe.py imports'
s=s.replace("from vllm.forward_context import",IMPORT_INK2+"from vllm.forward_context import",1);open(os.path.join(OUT,'moe.py'),'w').write(s)

patch('model.py',[("        self.mlp = Inkling2MoE(config, expert_format)\n","        self.mlp = Inkling2MoE(config, expert_format, layer_id)\n")])

# vision encoder attention: tml_fa4 varlen is SM100 only; per-image SDPA on SM120
patch('vision.py',[
    ("        q, k, v = qkv.view(-1, 3, self.num_heads, self.head_dim).unbind(1)\n        out, _ = flash_attn_varlen_func(\n",
     "        q, k, v = qkv.view(-1, 3, self.num_heads, self.head_dim).unbind(1)\n"
     "        if __import__(\"os\").environ.get(\"INK2_SM120\", \"0\") == \"1\":\n"
     "            cu = metadata.cu_seqlens.tolist()\n"
     "            out = torch.empty_like(q)\n"
     "            for a, b in zip(cu[:-1], cu[1:]):\n"
     "                out[a:b] = torch.nn.functional.scaled_dot_product_attention(\n"
     "                    q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1),\n"
     "                    scale=self.head_dim**-0.5).transpose(0, 1)\n"
     "            return self.out_proj(out.view(hidden.shape))\n"
     "        out, _ = flash_attn_varlen_func(\n"),
])
