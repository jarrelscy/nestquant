"""Refresh the module hashes embedded in dflash2/sitecustomize.py, then rewrite tested-files.sha256.json."""
import hashlib,pathlib,re,subprocess,sys
D=pathlib.Path(__file__).resolve().parents[1]/'dflash2';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
t=(D/'sitecustomize.py').read_text()
for mod,f in {'jt_runtime':'jt_runtime.py','nq_flash_plugin':'nq_flash_plugin.py','nq_flash_runtime':'runtime.py','nq_flash_fp4_kv':'nq_flash_fp4_kv.py'}.items():
    t=re.sub(rf"'{mod}': '[0-9a-f]{{64}}'",f"'{mod}': '{sha(D/f)}'",t,count=1)
for p in sorted((D/'vllm_overlay/files').rglob('*.py')):
    rel=p.relative_to(D/'vllm_overlay/files').as_posix()
    if f"'{rel}': '" in t:t=re.sub(rf"'{re.escape(rel)}': '[0-9a-f]{{64}}'",f"'{rel}': '{sha(p)}'",t,count=1)
for f in ('loader_memory_diagnostic.py','sparse_attn_indexer_kpool.py'):
    if (D/f).exists():t=re.sub(rf"'{re.escape(f)}': '[0-9a-f]{{64}}'",f"'{f}': '{sha(D/f)}'",t)
(D/'sitecustomize.py').write_text(t)
subprocess.run([sys.executable,str(D/'manifest.py'),'write'],check=True)
