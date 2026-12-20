"""DSA indexer kpool keys under chunked prefill with DFlash's chunk size.

With DFlash K drafts, vLLM's scheduler caps every prefill chunk at
min(max_num_scheduled_tokens, max_num_batched_tokens - K) (scheduler.py,
``input_budget - draft_slots``; SpeculativeConfig.max_num_new_slots_for_drafting
is K for dflash, 0 for MTP). The Spark launcher uses --max-num-batched-tokens
1024, so DFlash K=5 prefills in 1019-token chunks while the no-spec and MTP
builds use 1024-token chunks. ``_kpool_compress_insert`` assumes pool-aligned
chunk starts, so every pool of 4 that straddles a misaligned chunk boundary is
never written to the indexer K cache.

This test runs the real helpers from spark/flash/dflash2/sparse_attn_indexer_kpool.py
(``_kpool_compress_insert``, ``_kpool_complete_straddling_pools``) and the
pinned kernels (``kpool_compress_and_write_cache``, ``kpool_seed_tail_cache``)
in the prefill-branch order (insert -> [straddle fix] -> tail seed), chunk by
chunk, and compares every pool slot against a one-shot prefill of the whole
prompt. Unwritten slots keep a 0xA5 sentinel.

Run (GPU, ~20 MB):
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=<pinned vllm src>:<deps> python test_kpool_chunk_straddle.py
"""
import importlib.util
import os
import pathlib
import random
import sys

import types

import torch
import vllm

# Import the glm5next ops without running the package __init__ (which builds
# the whole model and needs the compiled vLLM extensions).
_root = pathlib.Path(vllm.__file__).parent / "models" / "glm5next"
for _name, _path in [("vllm.models.glm5next", _root),
                     ("vllm.models.glm5next.nvidia", _root / "nvidia"),
                     ("vllm.models.glm5next.nvidia.ops", _root / "nvidia" / "ops")]:
    _m = types.ModuleType(_name)
    _m.__path__ = [str(_path)]
    sys.modules[_name] = _m
from vllm.models.glm5next.nvidia.ops.kpool_compress import kpool_seed_tail_cache  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "nq_kpool_indexer", HERE.parent / "sparse_attn_indexer_kpool.py"
)
idx_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(idx_mod)

dev = torch.device("cuda")
D, KP = 128, 4
PAGE = 64  # pool slots per indexer page
SENT = 0xA5


def run(N, chunks, fix, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(N, D, generator=g).bfloat16().to(dev)
    gate = torch.randn(N, D, generator=g).bfloat16().to(dev)
    ape = (torch.randn(KP, D, generator=g) * 0.1).float().to(dev)
    npools = N // KP
    nblocks = npools // PAGE + 2
    pos = torch.arange(N, device=dev)
    # pool-granular slot mapping (compressor_utils.get_compressed_slot_mapping
    # with an identity block table): last token of each pool -> pool id.
    slots = torch.where((pos + 1) % KP == 0, pos // KP, torch.full_like(pos, -1))
    tail_block = 1
    tslot = tail_block * KP + pos % KP

    ref = torch.full((nblocks, PAGE, D + 4), SENT, dtype=torch.uint8, device=dev)
    idx_mod._kpool_compress_insert(k, gate, ape, ref, slots, KP, D, round_scale=True)

    cache = torch.full_like(ref, SENT)
    tail = torch.zeros(3, 2, KP, D, dtype=torch.bfloat16, device=dev)
    s = 0
    for c in chunks:
        e = min(s + c, N)
        sl = slice(s, e)
        idx_mod._kpool_compress_insert(k[sl], gate[sl], ape, cache, slots[sl], KP, D, round_scale=True)
        if fix:
            idx_mod._kpool_complete_straddling_pools(
                k[sl], gate[sl], ape, cache, slots[sl], pos[sl], tslot[sl], tail, KP, D,
                round_scale=True,
            )
        kpool_seed_tail_cache(tail, k[sl], gate[sl], tslot[sl], KP, D)
        s = e
        if s >= N:
            break
    assert s >= N
    flat_r, flat_c = pool_bytes(ref, npools), pool_bytes(cache, npools)
    diff = (flat_r != flat_c).any(dim=1)
    unwritten = (flat_c == SENT).all(dim=1)
    return int(diff.sum()), int(unwritten.sum()), npools, diff.nonzero().flatten()[:6].tolist()


def pool_bytes(cache, npools):
    """[npools, D+4] = fp8 K bytes + fp32 scale bytes of each pool slot.

    Page layout (kpool_compress_and_write_cache): PAGE*D fp8 values, then PAGE
    fp32 scales."""
    flat = cache.view(cache.shape[0], -1)
    loc = torch.arange(npools, device=cache.device)
    page, off = loc // PAGE, loc % PAGE
    kb = flat[page[:, None], off[:, None] * D + torch.arange(D, device=cache.device)]
    sb = flat[page[:, None], PAGE * D + off[:, None] * 4 + torch.arange(4, device=cache.device)]
    return torch.cat([kb, sb], dim=1)


def chunk_sizes(N, size):
    return [size] * (N // size + 1)


def main():
    N = 8192
    fails = 0
    print(f"prompt {N} tokens, {N // KP} pools; pools differing from one-shot prefill:")
    for label, size in [("no spec / MTP (1024)", 1024), ("DFlash K=5 (1019)", 1019),
                        ("DFlash K=7 (1017)", 1017), ("DFlash K=2 (1022)", 1022)]:
        for fix in (False, True):
            d, u, npools, ex = run(N, chunk_sizes(N, size), fix)
            print(f"  {label:22s} straddle_fix={int(fix)}: {d:3d} differ, {u:3d} never written"
                  f"  (pool ids {ex})")
            if fix and d:
                fails += 1
            if size == 1024 and d:
                fails += 1
    # Irregular chunk sizes (e.g. an image placeholder cuts a chunk short).
    rng = random.Random(3)
    for trial in range(5):
        sizes = [rng.randint(5, 1024) for _ in range(64)]
        d0, _, _, _ = run(N, sizes, False, seed=trial)
        d1, _, _, _ = run(N, sizes, True, seed=trial)
        print(f"  random chunk sizes trial {trial}: {d0:3d} differ without fix, {d1} with fix")
        fails += d1 != 0
    print("RESULT:", "PASS (fix exact vs one-shot)" if fails == 0 else f"FAIL ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
