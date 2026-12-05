"""Build the vLLM overlay for the Ergo NQ serve from the image's own vllm/models/ergo/model.py.

  python make_overlay.py SRC_model.py OUT_model.py

Changes (exact, asserted-unique replacements), active only when ERGO_NQ is set in the environment:
  * ErgoMoEFeedForward: no FusedMoE; `experts` = a small module with routed_experts.expert_output_norm_scale [256, H]
    (loaded by the stock loader) and expert_map None; the shared expert's down projection does not all-reduce (its
    partial rides in the routes' all-reduce); process_weights_after_loading registers the layer with ergo_nq.RT;
    forward = torch.ops.vllm.ergo_nq_moe (router, NQ experts, one all-reduce, per-expert norm + weighted sum).
  * the worker hook (predictor steps, graph-warmup gate) is installed at import.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)


rep('''class ErgoMoEFeedForward(nn.Module):''', '''_ERGO_NQ = bool(os.environ.get("ERGO_NQ"))
if _ERGO_NQ:
    import sys as _sys
    _sys.path.insert(0, os.environ.get("ERGO_NQ_CODE", "/nq/sm120/serve/ergo"))
    import ergo_nq as _ENQ

    def _ergo_nq_moe(x: torch.Tensor, shared: torch.Tensor, gate_kernel: torch.Tensor, router_bias: torch.Tensor,
                     norm_scale: torch.Tensor, layer: int, top_k: int, scale: float, eps: float) -> torch.Tensor:
        return _ENQ.moe(layer, x, gate_kernel, router_bias, norm_scale, shared, top_k, scale, eps)

    def _ergo_nq_moe_fake(x, shared, gate_kernel, router_bias, norm_scale, layer, top_k, scale, eps):
        return torch.empty(2, x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)

    direct_register_custom_op(op_name="ergo_nq_moe", op_func=_ergo_nq_moe, mutates_args=[], fake_impl=_ergo_nq_moe_fake)
    _ENQ.hook_worker()


class _NQRouted(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int) -> None:
        super().__init__()
        self.expert_map = None
        self.local_num_experts = num_experts
        self.expert_output_norm_scale = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.float32), requires_grad=False)


class _NQExperts(nn.Module):
    """stand-in for the routed experts (NestQuant planes live in ergo_nq.RT, outside the module tree)"""

    def __init__(self, num_experts: int, hidden_size: int) -> None:
        super().__init__()
        self.routed_experts = _NQRouted(num_experts, hidden_size)

    def update_expert_map(self) -> None:
        pass


class ErgoMoEFeedForward(nn.Module):''')
rep('''        if self.fuses_shared_expert:
            self._init_mega_moe_experts(vllm_config, config, prefix)
        else:''', '''        if _ERGO_NQ:
            self.fuses_shared_expert = False
            self.experts = _NQExperts(num_experts, hidden_size)
            self.n_local_physical_experts = num_experts
            self.layer_id = int(prefix.split(".layers.")[1].split(".")[0])
        elif self.fuses_shared_expert:
            self._init_mega_moe_experts(vllm_config, config, prefix)
        else:''')
rep('''        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,''', '''        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=not _ERGO_NQ,''')
rep('''    def process_weights_after_loading(self) -> None:
        if isinstance(self.experts, DeepGemmMegaMoEExperts):
            return''', '''    def process_weights_after_loading(self) -> None:
        if _ERGO_NQ:
            dev = self.gate_kernel.device
            _ENQ.RT.add_layer(self.layer_id, get_tensor_model_parallel_rank(), dev)
            _ENQ.SHMOD[self.layer_id] = self        # shared expert run inside the op (ERGO_MK_SHOVL side stream)
            return
        if isinstance(self.experts, DeepGemmMegaMoEExperts):
            return''')
rep('''        if self.fuses_shared_expert:
            return torch.ops.vllm.ergo_mega_moe(x, self.prefix), None
        shared = self._shared_expert(x)''', '''        if self.fuses_shared_expert:
            return torch.ops.vllm.ergo_mega_moe(x, self.prefix), None
        if _ERGO_NQ:
            res = torch.ops.vllm.ergo_nq_moe(
                x, x if _ERGO_MK_SHOVL else self._shared_expert(x), self.gate_kernel, self.router_bias,
                self.experts.routed_experts.expert_output_norm_scale, self.layer_id, self.top_k,
                float(self.routed_scaling_factor), float(self.eps))
            return res[0].to(x.dtype), res[1]
        shared = self._shared_expert(x)''')
rep('''            params_dtype=torch.float32,
            prefix=f"{prefix}.embed_tokens",''', '''            # ERGO_EMBED_BF16=1 (serve default): BF16 embedding table (user spec: embed/head BF16; -1 GiB per GPU)
            params_dtype=torch.bfloat16 if os.environ.get("ERGO_EMBED_BF16", "0") == "1" else torch.float32,
            prefix=f"{prefix}.embed_tokens",''')
# ERGO_MK_AR=1 (decode megakernel, default off): the attention wo partials skip vLLM's all-reduce; the block boundary
# runs ergo_mk_arrn (P2P all-reduce fused with residual_norm for T <= 16 tokens, NCCL + residual_norm otherwise)
rep('''            reduce_results=not sequence_parallel,
            quant_config=quant_config,
            prefix=f"{prefix}.wo",''', '''            reduce_results=not sequence_parallel and not _ERGO_MK_AR,
            quant_config=quant_config,
            prefix=f"{prefix}.wo",''')
rep('''    direct_register_custom_op(op_name="ergo_nq_moe", op_func=_ergo_nq_moe, mutates_args=[], fake_impl=_ergo_nq_moe_fake)
''', '''    direct_register_custom_op(op_name="ergo_nq_moe", op_func=_ergo_nq_moe, mutates_args=[], fake_impl=_ergo_nq_moe_fake)

    def _ergo_mk_arrn(x: torch.Tensor, residual: torch.Tensor, post_w: torch.Tensor, bcoef: torch.Tensor,
                      rcoef: torch.Tensor, next_w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        return _ENQ.mk_arrn(x, residual, post_w, bcoef, rcoef, next_w, eps)

    def _ergo_mk_arrn_fake(x, residual, post_w, bcoef, rcoef, next_w, eps):
        return torch.empty_like(residual), torch.empty_like(x)

    direct_register_custom_op(op_name="ergo_mk_arrn", op_func=_ergo_mk_arrn, mutates_args=[], fake_impl=_ergo_mk_arrn_fake)
''')
rep('''_ERGO_NQ = bool(os.environ.get("ERGO_NQ"))
''', '''_ERGO_NQ = bool(os.environ.get("ERGO_NQ"))
_ERGO_MK_AR = _ERGO_NQ and os.environ.get("ERGO_MK_AR", "0") == "1"
_ERGO_MK_SHOVL = _ERGO_NQ and os.environ.get("ERGO_MK_SHOVL", "0") == "1"   # shared expert computed in the op
''')
rep('''        residual, ffn_input = residual_norm(
            self.attention(positions, attention_input),
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.eps,
        )''', '''        if _ERGO_MK_AR:
            residual, ffn_input = torch.ops.vllm.ergo_mk_arrn(
                self.attention(positions, attention_input),
                residual,
                self.post_attention_norm.weight,
                self.post_attention_residual.branch_coefficient,
                self.post_attention_residual.residual_coefficient,
                self.ffn_norm.weight,
                float(self.post_attention_norm.eps),
            )
        else:
            residual, ffn_input = residual_norm(
                self.attention(positions, attention_input),
                residual,
                self.post_attention_norm.weight,
                self.post_attention_residual.branch_coefficient,
                self.post_attention_residual.residual_coefficient,
                self.ffn_norm.weight,
                self.post_attention_norm.eps,
            )''')
if "\nimport os\n" not in s:
    rep('from collections import defaultdict\n', 'import os\nfrom collections import defaultdict\n')
open(dst, "w").write(s)
print("overlay written", dst)
