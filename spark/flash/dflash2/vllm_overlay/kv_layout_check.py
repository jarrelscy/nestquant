"""CPU check of the GLM-5-Next KV grouping/memory math with the DFlash2 overlay.

Calibrated against the accepted Spark log (readfirst/sampled-ahead, MTP2,
262,144 tokens, 2 GiB): tensors 12x162,201,600 + 12x16,727,040 (36 blocks),
needed 1,729,643,520 bytes. Then evaluates the DFlash2 configuration for K=1..7
with the pool budget.py sizes, asserting needed <= pool and the block count.

Run with the image's vLLM python tree plus files/ overlaid, on any CPU torch:
    cp -r <extracted /opt/vllm/vllm> /tmp/v/vllm && cp -r files/. /tmp/v/vllm/
    find /tmp/v -name '*.so' -delete
    docker run --rm --network none --entrypoint python3 -v /tmp/v:/src:ro \
      -v $PWD/..:/d:ro -e PYTHONPATH=/src:/d <any x86 vllm image> /d/vllm_overlay/kv_layout_check.py
"""
import json,sys,types,torch
from dataclasses import replace
import vllm.v1.kv_cache_interface as I
import vllm.v1.core.kv_cache_utils as U

FP4='nq_fp4_g16'
old_page=I.MLAAttentionSpec.real_page_size_bytes.fget
def page(self):
    if self.model_version==FP4:return self.storage_block_size*320
    return old_page(self)
I.MLAAttentionSpec.real_page_size_bytes=property(page)

B=14080
def cfg(max_len,k,mnbt=1024,inflight_batches=2):
    sc=types.SimpleNamespace(max_num_batched_tokens=mnbt,max_num_seqs=1,disable_hybrid_kv_cache_manager=False,async_scheduling=True)
    cc=types.SimpleNamespace(mamba_cache_mode='none',num_gpu_blocks_override=None,enable_prefix_caching=False,block_size=B)
    pc=types.SimpleNamespace(pipeline_parallel_size=1,decode_context_parallel_size=1,prefill_context_parallel_size=1)
    mc=types.SimpleNamespace(max_model_len=max_len)
    v=types.SimpleNamespace(scheduler_config=sc,cache_config=cc,parallel_config=pc,model_config=mc,
        max_in_flight_tokens=inflight_batches*mnbt,max_concurrent_batches=inflight_batches,
        speculative_config=types.SimpleNamespace(num_speculative_tokens=k),kv_transfer_config=None)
    return v

def specs(n_mla,k,drafter):
    s={}
    mla_layers=[3,7,11,15,19,23,27,31,35,39,43,45][:n_mla]
    for L in mla_layers:
        s[f'model.layers.{L}.self_attn.attn']=I.MLAAttentionSpec(block_size=B,num_kv_heads=1,head_size=576,dtype=torch.uint8,cache_dtype_str='fp8_ds_mla',model_version=FP4)
        s[f'model.layers.{L}.self_attn.indexer.k_cache']=I.MLAAttentionSpec(block_size=B,num_kv_heads=1,head_size=132,dtype=torch.uint8,compress_ratio=4)
        s[f'model.layers.{L}.self_attn.indexer.tail']=I.KpoolTailSpec(block_size=4,num_kv_heads=1,head_size=128,dtype=torch.bfloat16,sliding_window=4)
    kda=[L for L in range(45) if L not in mla_layers]
    # KDA state: 64 heads x 128 x 128 fp32 recurrent + 3 short convs (q,k,v) bf16 width 3
    shapes=((64,128,128),(3,64*128),(3,64*128),(3,64*128))
    dtypes=(torch.float32,torch.bfloat16,torch.bfloat16,torch.bfloat16)
    for L in kda:
        s[f'model.layers.{L}.self_attn.kda']=I.MambaSpec(shapes=shapes,dtypes=dtypes,block_size=B,mamba_cache_mode='none',num_speculative_blocks=k)
    if drafter:
        for i in range(5):
            s[f'draft.layers.{i}.self_attn.attn']=I.SlidingWindowSpec(block_size=B,num_kv_heads=8,head_size=128,dtype=torch.bfloat16,sliding_window=2048)
    return s

def run(name,n_mla,k,max_len,avail,drafter):
    v=cfg(max_len,k);sp=specs(n_mla,k,drafter)
    groups=U._get_kv_cache_groups_glm5_next(v,sp)
    need=U._max_memory_usage_bytes_from_groups(v,groups)
    conf=U.get_kv_cache_config_from_groups(v,groups,avail)
    sizes=sorted({t.size for t in conf.kv_cache_tensors})
    lay=U._glm5_next_tensor_layout(groups)
    per_block=U._pool_bytes_per_block(v,groups)
    out=dict(name=name,k=k,max_len=max_len,available=avail,needed=need,num_blocks=conf.num_blocks,
             per_block=per_block,tensor_sizes=sizes,n_tensors=len(conf.kv_cache_tensors),
             group_blocks=[(type(g.kv_cache_spec).__name__,g.kv_cache_spec.block_size,len(g.layer_names)) for g in groups],
             mamba_page_real=next(x for x in sp.values() if isinstance(x,I.MambaSpec)).real_page_size_bytes)
    if drafter:
        dg=groups[-1];inner=next(iter(dg.kv_cache_spec.kv_cache_specs.values()))
        out['draft_block']=inner.block_size;out['draft_page_padded']=inner.page_size_padded
        out['draft_blocks_per_req']=dg.kv_cache_spec.max_memory_usage_pages(v)
        out['draft_shared_by']=[t.shared_by for t in conf.kv_cache_tensors if any(n.startswith('draft') for n in t.shared_by)][:2]
    print(json.dumps(out))
    return out

r=run('calib-readfirst-mtp2',12,2,262144,2147483648,False)
assert r['needed']==1729643520,r['needed']
assert r['tensor_sizes']==[16727040,162201600] and r['n_tensors']==24,r
import budget
for k in (1,2,3,4,5,6,7):
    pool=budget.kv_bytes(k)
    r=run(f'dflash2-K{k}',11,k,65536,pool,True)
    assert r['needed']<=pool and r['num_blocks']==budget.kv_blocks(k)['total'] and r['draft_block']==budget.DRAFT_BLOCK_TOKENS,r
    assert r['per_block']==budget.POOL_BLOCK_BYTES and r['needed']==(r['num_blocks']-1)*r['per_block'],r
print('kv layout check: ok')
