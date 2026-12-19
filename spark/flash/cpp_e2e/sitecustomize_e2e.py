# cpp_e2e variant of dflash2/sitecustomize.py: records module provenance (sha256) but does not pin hashes, so
# experimental builds can boot; installs the sampled-ahead KLD forced-decode hook (inert unless the force file exists).
try:
 import startup_thp
except BaseException:
 import os;os._exit(78)
import os,pathlib,hashlib,json,importlib.machinery
out=pathlib.Path('/data/kld-sampled-ahead-sentinel')
try:
 proof={}
 for name in ('nq_flash_runtime','jt_runtime','nq_flash_plugin','nq_flash_fp4_kv','nq_flash_pool','nq_flash_prefetch','nq_flash_layout'):
  spec=importlib.machinery.PathFinder.find_spec(name,['/nq/spark/flash'])
  if spec:proof[name]=hashlib.sha256(pathlib.Path(spec.origin).read_bytes()).hexdigest()
 for p in sorted(pathlib.Path('/nq/sm120').glob('*.cu'))+[pathlib.Path('/nq/sm120/moe.py'),pathlib.Path('/opt/vllm/vllm/models/glm5next/nvidia/model.py')]:
  if p.exists():proof[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 proof['env']={k:v for k,v in os.environ.items() if k.startswith(('NQ_','E2E_')) and 'KEY' not in k and 'TOKEN' not in k}
 out.mkdir(exist_ok=True);(out/f'module-provenance-{os.getpid()}.json').write_text(json.dumps(proof,indent=1))
except BaseException as e:
 try:(out/f'provenance-error-{os.getpid()}.txt').write_text(repr(e))
 except BaseException:pass
import loader_memory_diagnostic
startup_thp.install(loader_memory_diagnostic)
_original_patch_runner=loader_memory_diagnostic.patch_runner
def _patch_runner(module):
    import nq_flash_runtime,jt_runtime
    _original_patch_runner(module)
    if os.environ.get('NQ_BF16_SMALLM')=='1':
        # cpp/bf16 small-M BF16 GEMM kernels (spark/flash/bf16_smallm/CPP_NOTES.md)
        from bf16_smallm import nq_bf16_smallm
        nq_bf16_smallm.install()
    import packet_timing
    packet_timing.install(nq_flash_runtime,jt_runtime,str(out))
    if os.environ.get('NQ_E2E_KLD','1')=='1':
        import nq_spark_kld
        nq_spark_kld.install_force()
loader_memory_diagnostic.patch_runner=_patch_runner
loader_memory_diagnostic.install()
