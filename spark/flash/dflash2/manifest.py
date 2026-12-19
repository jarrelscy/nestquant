"""Regenerate or verify dflash2/tested-files.sha256.json.

    python3 manifest.py write    # after changing any staged file
    python3 manifest.py check    # also verifies the hashes embedded in sitecustomize.py

Each staged file records its source (relative to this directory), its sha256
and how it relates to the accepted sampled-ahead KLD run
(sampled_ahead_sentinel/tested-files.sha256.json): "unchanged", "changed", or
"new". Files listed as changed or new were NOT part of that accepted run.
"""
import hashlib,json,pathlib,re,sys
HERE=pathlib.Path(__file__).resolve().parent
SA=HERE.parent/'sampled_ahead_sentinel'
UNCHANGED=['startup_thp.py','startup_sentinel.py','packet_timing.py','prewarm_mla.py','gdn_attn_initcheck.py',
           'guard.py','resource_snapshot.py','thinking_on.jinja']
CHANGED=['sitecustomize.py','sparse_attn_indexer_kpool.py','nq_flash_plugin.py','jt_runtime.py','loader_memory_diagnostic.py','runtime.py']
NEW=['nq_flash_fp4_kv.py','u_distribution_3161_flat50.json','run_spark_dflash2.sh','budget.py','prepare_nomtp.py','smoke.py']
PARENT_NEW=['nq_fp8_smallm.py','fp8smallm.cu',   # cpp/fp8 small-M FP8 decode kernel (NQ_FP8_SMALLM)
            'bf16_smallm/nq_bf16_smallm.py','bf16_smallm/smallm.py','bf16_smallm/smallm.cu']   # cpp/bf16 (NQ_BF16_SMALLM)
ROOT_NEW=['sm120/moe.py','sm120/nqmoe.cu','sm120/moeb/moe_b.py','sm120/moeb/build_b.py','sm120/moeb/nqmoe_b.cu']   # cpp/moe-a (NQ_MOE_KERNEL=a, nqmoe.cu) and cpp/moe-b (=b) over the image's /nq/sm120
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def build():
    accepted=json.loads((SA/'tested-files.sha256.json').read_text())
    out={}
    for n in UNCHANGED:
        h=sha(SA/n)
        if n in accepted and accepted[n]!=h:raise SystemExit(f'{n} differs from the accepted run')
        out[n]=dict(source=f'../sampled_ahead_sentinel/{n}',sha256=h,vs_accepted_kld_run='unchanged')
    for n in CHANGED:
        h=sha(HERE/n)
        if accepted.get(n)==h:raise SystemExit(f'{n} is listed as changed but is identical')
        out[n]=dict(source=n,sha256=h,vs_accepted_kld_run='changed')
    for n in NEW:out[n]=dict(source=n,sha256=sha(HERE/n),vs_accepted_kld_run='new')
    for n in ROOT_NEW:out[n]=dict(source=f'../../../{n}',sha256=sha(HERE.parents[2]/n),vs_accepted_kld_run='new')
    for n in PARENT_NEW:out[n]=dict(source=f'../{n}',sha256=sha(HERE.parent/n),vs_accepted_kld_run='new')
    for p in sorted((HERE/'vllm_overlay/files').rglob('*.py')):
        rel=p.relative_to(HERE).as_posix();out[rel]=dict(source=rel,sha256=sha(p),vs_accepted_kld_run='new')
    return out

def check_sitecustomize(files):
    text=(HERE/'sitecustomize.py').read_text()
    want={'jt_runtime':'jt_runtime.py','nq_flash_plugin':'nq_flash_plugin.py','nq_flash_runtime':'runtime.py','nq_flash_fp4_kv':'nq_flash_fp4_kv.py'}
    bad=[]
    for mod,f in want.items():
        if f"'{mod}': '{files[f]['sha256']}'" not in text:bad.append(mod)
    for f in ['loader_memory_diagnostic.py','prewarm_mla.py','packet_timing.py','startup_sentinel.py','sparse_attn_indexer_kpool.py','u_distribution_3161_flat50.json']:
        if files[f]['sha256'] not in text:bad.append(f)
    for rel,v in files.items():
        if rel.startswith('vllm_overlay/files/') and f"'{rel[len('vllm_overlay/files/'):]}': '{v['sha256']}'" not in text:bad.append(rel)
    if bad:raise SystemExit(f'sitecustomize.py embedded hashes are stale: {bad}')

if __name__=='__main__':
    files=build();path=HERE/'tested-files.sha256.json'
    if sys.argv[1:]==['write']:
        path.write_text(json.dumps(files,indent=1,sort_keys=True)+'\n');check_sitecustomize(files);print(f'wrote {len(files)} entries')
    elif sys.argv[1:]==['check']:
        if json.loads(path.read_text())!=files:raise SystemExit('tested-files.sha256.json is stale; run manifest.py write')
        check_sitecustomize(files);print(f'ok: {len(files)} entries')
    else:raise SystemExit(__doc__)
