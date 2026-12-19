"""NQ_BF16_SMALLM=1: route decode-time small-M BF16 GEMMs to the hand-written kernels in smallm.cu.

install() (call once in the vLLM worker process, before the first forward) patches:
  1. vllm.model_executor.layers.utils.default_unquantized_gemm  (every unquantized Linear:
     MLA fused_qkv_a / q_b / o_proj, indexer wq_b / wk_weights_proj, KDA in_proj_bfg_a,
     MoE router gate (GateLinear tier 6), all DFlash2 drafter linears)
  2. glm5next attention module: torch.mm (indexer fp32 head-gate weights) and F.linear
     (indexer kpool compress gate)
  3. mla_attention module: torch.bmm (W_UK_T q-absorb and W_UV v-up projection)
  4. qwen3_dflash module: F.linear (drafter fused context-KV projection)
  5. Glm5NextMoE.forward: drop the model-level router-gate GEMM when the MoE runner holds
     the gate (the runner recomputes router_logits and ignores the passed ones)
Only shapes in smallm.TUNE_NK / TUNE_KN with <= MAX_M rows take the new path; everything else
(prefill, unknown shapes, bias, odd strides) falls through to the original call unchanged.
"""
import os, sys, types, torch
import torch.nn.functional as _F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smallm  # noqa: E402

MAX_M = 8
_orig_linear = _F.linear
_orig_mm = torch.mm
_orig_bmm = torch.bmm
STATS = {}


def _count(k):
    STATS[k] = STATS.get(k, 0) + 1


def _aligned(t):
    return t.stride(-1) == 1 and t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0


def small_linear(x, w):
    """x @ w.T via smallm.nk when eligible, else None."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and w.dim() == 2):
        return None
    N, K = w.shape
    if (N, K) not in smallm.TUNE_NK or x.shape[-1] != K or not w.is_contiguous() or w.data_ptr() % 16:
        return None
    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    if M == 0 or M > MAX_M:
        return None
    if not _aligned(x2):
        x2 = x2.contiguous()
    _count((N, K))
    return smallm.nk(x2, w).view(*x.shape[:-1], N)


def _patched_gemm(layer, x, weight, bias=None):
    if bias is None and not torch.compiler.is_compiling():
        y = small_linear(x, weight)
        if y is not None:
            return y
    return _ORIG_GEMM(layer, x, weight, bias)


def _linear(x, w, bias=None):
    if bias is None and not torch.compiler.is_compiling():
        y = small_linear(x, w)
        if y is not None:
            return y
    return _orig_linear(x, w, bias)


_wp_cache = {}


def _mm(a, b, *args, **kw):
    # indexer: weights = torch.mm(hidden_states.float(), _wp_fp32) where _wp_fp32 = W_bf16.t().float()
    if (not args and not kw and a.is_cuda and a.dtype == torch.float32 and b.dtype == torch.float32
            and a.dim() == 2 and 0 < a.shape[0] <= MAX_M and b.dim() == 2
            and (b.shape[1], b.shape[0]) in smallm.TUNE_NK and not torch.compiler.is_compiling()):
        key = (b.data_ptr(), tuple(b.shape))
        w = _wp_cache.get(key)
        if w is None:
            wt = b.t().contiguous()
            wb = wt.bfloat16()
            if not torch.equal(wb.float(), wt):  # only exact bf16-valued weights qualify
                _wp_cache[key] = False
                return _orig_mm(a, b)
            _wp_cache[key] = w = wb
        if w is not False:
            _count(('fp32', b.shape[1], b.shape[0]))
            # a = bf16 hidden_states.float(): exactly bf16-valued, so the bf16 view is lossless
            return smallm.nk(a.bfloat16(), w, out_fp32=True)
    return _orig_mm(a, b, *args, **kw)


def _bmm(a, b, *args, out=None, **kw):
    if (out is not None and not args and not kw and a.is_cuda and a.dtype == torch.bfloat16
            and b.dtype == torch.bfloat16 and out.dtype == torch.bfloat16 and a.dim() == 3 and b.dim() == 3
            and 0 < a.shape[1] <= MAX_M and (b.shape[0], b.shape[1], b.shape[2], b.dtype) in smallm.TUNE_KN
            and b.stride(2) == 1 and out.stride(2) == 1 and b.data_ptr() % 16 == 0
            and not torch.compiler.is_compiling()):
        _count(('bmm',) + tuple(b.shape))
        smallm.kn_out(a, b, out)
        return out
    if out is None:
        return _orig_bmm(a, b, *args, **kw)
    return _orig_bmm(a, b, *args, out=out, **kw)


class _Proxy(types.ModuleType):
    """Module stand-in: overrides a few attributes, forwards everything else to the real module."""

    def __init__(self, real, **over):
        super().__init__(real.__name__)
        self.__dict__['_real'] = real
        self.__dict__.update(over)

    def __getattr__(self, k):
        return getattr(self.__dict__['_real'], k)


_ORIG_GEMM = None
_installed = False


def _moe_forward_factory(cls):
    from vllm.model_executor.models.utils import sequence_parallel_chunk
    from vllm.distributed import tensor_model_parallel_all_gather
    orig = cls.forward

    def forward(self, hidden_states, already_sequence_parallel=False):
        if getattr(self.experts, 'gate', None) is None:
            return orig(self, hidden_states, already_sequence_parallel)
        num_tokens, hidden_dim = hidden_states.shape
        if self.is_sequence_parallel and not already_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)
        # The runner holds the gate and recomputes router_logits after its stream sync
        # (MoERunner._forward_impl), so the model-level gate GEMM is dead work: pass a placeholder.
        router_logits = hidden_states.new_empty((hidden_states.shape[0], self.n_routed_experts),
                                                dtype=self.gate.out_dtype or hidden_states.dtype)
        _count('moe.gate_skipped')
        final_hidden_states = self.experts(hidden_states=hidden_states, router_logits=router_logits)
        if self.is_sequence_parallel and not already_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(final_hidden_states, 0)
            final_hidden_states = final_hidden_states[:num_tokens]
        return final_hidden_states.view(num_tokens, hidden_dim)

    return forward


def install(skip_dup_gate=True):
    global _ORIG_GEMM, _installed
    if _installed:
        return
    smallm.ext()  # build/load now so a toolchain problem fails at startup, not mid-request
    import vllm.model_executor.layers.utils as U
    _ORIG_GEMM = U.default_unquantized_gemm
    U.default_unquantized_gemm = _patched_gemm
    import vllm.model_executor.layers.attention.mla_attention as MLA
    MLA.torch = _Proxy(torch, bmm=_bmm)
    import vllm.models.glm5next.nvidia.attention as GA
    GA.torch = _Proxy(torch, mm=_mm)
    GA.F = _Proxy(_F, linear=_linear)
    try:
        import vllm.model_executor.models.qwen3_dflash as QD
        QD.F = _Proxy(_F, linear=_linear)
    except ImportError:
        pass
    if skip_dup_gate and os.environ.get('NQ_BF16_SMALLM_KEEP_GATE') != '1':
        import vllm.models.glm5next.nvidia.model as GM
        GM.Glm5NextMoE.forward = _moe_forward_factory(GM.Glm5NextMoE)
    _installed = True


def maybe_install():
    if os.environ.get('NQ_BF16_SMALLM') == '1':
        install()
