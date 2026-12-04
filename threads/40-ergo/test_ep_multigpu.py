"""T40 regression test (2026-12-04 run-3 crash: pf_decode launched on the current device's stream while the planes
lived on another GPU -> illegal memory access): expert-parallel routed sum on all visible GPUs (mixed gpu/ram/l2 tiers,
8-slot staging rounds) == the same tiers on one GPU, to summation-order noise.
    CUDA_VISIBLE_DEVICES=0,1,2,3 python test_ep_multigpu.py      (pass: rel < 1e-3 and identical L4 route counts)"""
import os, sys, tempfile
import torch
import ergo_decode as E
import ergo_model as M

torch.backends.cuda.matmul.allow_tf32 = False
ds = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
assert len(ds) >= 2, "needs >= 2 GPUs"
plan = os.path.join(tempfile.mkdtemp(), "plan.json")
A = E.Model([0, 1, 2], ds, "nq", 2, 1024, ram_tier_gb=6, gpu_tier_cap_gib=0.15, stage_slots=8, no_head=True, plan_out=plan)
B = E.Model([0, 1, 2], [ds[0]], "nq", 2, 1024, tiers_file=plan, stage_slots=8, no_head=True)
g = torch.Generator(device=ds[0]); g.manual_seed(0)
ok = True
for L in (1, 2):
    for R in (24, 1500):
        x = torch.randn(R, 8192, device=ds[0], generator=g).to(torch.bfloat16)
        ids, p = M.route(B.H[L].lay, x)
        h = A.H[L].dev
        ra = A.E.forward(L, x.to(h), ids.to(h), p.to(h), h).to(ds[0])
        rb = B.E.forward(L, x, ids, p, ds[0])
        torch.cuda.synchronize()
        rel = float((ra - rb).norm() / rb.norm())
        good = rel < 1e-3 and A.E.l4[L] == B.E.l4[L]
        ok &= good
        print(f"L{L} rows {R}: {len(ds)}-GPU vs 1-GPU rel {rel:.2e}, L4 routes {A.E.l4[L]} vs {B.E.l4[L]} {'PASS' if good else 'FAIL'}")
# layer-ahead prefetch of the whole RAM tier, one-copy path (contiguous pinned rows, precomputed tables), cyclic
del A; torch.cuda.empty_cache()
A = E.Model([0, 1, 2], ds, "nq", 2, 1024, tiers_file=plan, no_head=True, prefetch=True)
npf = sum(1 for p_ in A.E.prov.values() if hasattr(p_, "nql") and p_.nql.pf_tables is not None)
print(f"one-copy prefetch tables on {npf} (layer, GPU) pairs")
assert npf > 0
for it in range(3):
    for L in (1, 2):
        x = torch.randn(64, 8192, device=ds[0], generator=g).to(torch.bfloat16)
        ids, p = M.route(B.H[L].lay, x)
        h = A.H[L].dev
        ra = A.E.forward(L, x.to(h), ids.to(h), p.to(h), h).to(ds[0])
        rb = B.E.forward(L, x, ids, p, ds[0])
        torch.cuda.synchronize()
        rel = float((ra - rb).norm() / rb.norm())
        good = rel < 1e-3 and A.E.l4[L] == B.E.l4[L]
        ok &= good
        print(f"prefetch pass {it} L{L}: rel {rel:.2e}, L4 routes {A.E.l4[L]} vs {B.E.l4[L]} {'PASS' if good else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
