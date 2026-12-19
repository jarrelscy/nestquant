try:
 import startup_thp
except BaseException:
 import os;os._exit(78)
import os,pathlib,hashlib,json,importlib.machinery
# DFlash2 variant of sampled_ahead_sentinel/sitecustomize.py. Differences: the
# expected hashes below (plugin, jT preset, FP4 spec limit, U3161 allocation and
# the DFlash2 vLLM overlay) and no nq_spark_kld capture hook (the four-window
# KLD tooling is MTP2-specific and is not part of this variant).
# Receipts still go to /data/kld-sampled-ahead-sentinel: the launcher mounts the
# variant's own runtime directory there so the unchanged modules stay byte-identical.
expected={'nq_flash_runtime': '23833e6a483369570e1424e9fe5463b920def8328311c4970233a17d68db8b9f', 'jt_runtime': 'c74f2bdf69ce6698ae1d9fb5fb17a624ad083b840ed3b725de8e3e7f0832ffaa', 'nq_flash_plugin': '8426d5d27e0ebdbce55c9b13abc2f71d078d7ff4f423a4eabcd84cba2a2f53fa', 'nq_flash_fp4_kv': 'b527c76074b7e8c9e5bef1f1d04d70f459d9c4b6ad79e3b8ffe87bc888101f1e'}
files={'/nq/spark/flash/u_distribution_3161_flat50.json': 'c6a7ddb1cf7287f41060f7838ef792d82b011b1a7b0946dcea68c2c3816b9467'}
vllm_overlay={'model_executor/models/qwen3_dflash.py': '40b3a4c7b8893fe92b9e291b566d763a2c6e29712f3a4d56d1a5b246d1815745', 'model_executor/models/qwen3_dflash2.py': '81e5294543d584644572e5de18a792a0987fc45d6b12df4be23941387beeba8b', 'model_executor/models/registry.py': '72e2d1b1699726ee4570af28ef3f89b7afdb45bf138f122503298e5850044ad5', 'models/glm5next/nvidia/model.py': '9b28579742d7818d4707469afcb707ea73126c9dea65ca6ff6f07cb1ae5d9ea8', 'v1/core/kv_cache_utils.py': '0bb6782b20767c96cb2f5606f41366db65f7e5055da53405c765055ce9dd7d40', 'v1/worker/gpu/spec_decode/__init__.py': '9d0949eb408f25e16d970c40aef8e921dbdace38dcc1e27d49587c841a63c230', 'v1/worker/gpu/spec_decode/dflash/utils.py': '94106b29446769d71cd82297c7320715bcdefaea9b97341bc166ca3f14088690', 'v1/worker/gpu/spec_decode/dflash2/__init__.py': '6c6ec57de9f82ef42d82760f144a4571cb16b3cd6de33aaa7aa9fd65e8ab1fa1', 'v1/worker/gpu/spec_decode/dflash2/speculator.py': '2c55b4f7ee982869bee76c1d7dbb92534ecae06bf441e45129af3f58647f46ec'}
try:
 proof={}
 for name,h in expected.items():
  spec=importlib.machinery.PathFinder.find_spec(name,['/nq/spark/flash']);path=pathlib.Path(spec.origin);actual=hashlib.sha256(path.read_bytes()).hexdigest()
  assert str(path)==f'/nq/spark/flash/{name}.py' and actual==h,(name,str(path),actual)
  proof[name]={'origin':str(path),'sha256':actual}
 for path,want in files.items():
  actual=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest();assert actual==want,(path,actual);proof[path]={'sha256':actual}
 for rel,want in vllm_overlay.items():
  path=pathlib.Path('/opt/vllm/vllm',rel);actual=hashlib.sha256(path.read_bytes()).hexdigest();assert actual==want,(rel,actual);proof['vllm/'+rel]={'origin':str(path),'sha256':actual}
 pub=importlib.machinery.PathFinder.find_spec('post_layer_publication',['/diag']);pp=pathlib.Path(pub.origin);ph=hashlib.sha256(pp.read_bytes()).hexdigest();assert str(pp)=='/diag/post_layer_publication.py' and ph=='1f5d5e732c4df4a3a48fbac7ef998499adeb2ad3029f242af41644299309091c';proof['publication']={'origin':str(pp),'sha256':ph}
 for name,want in {'startup_sentinel.py': '20d2ab578bf7adf5cad6e12cd09d0d048dbd734c957001b8f3923733e83d13b5'}.items():
  actual=hashlib.sha256(pathlib.Path("/diag",name).read_bytes()).hexdigest();assert actual==want;proof[name]={"origin":"/diag/"+name,"sha256":actual}
 for name,want in {'packet_timing.py': '1119d77107272da87b3edcf335ac25dd77f522f0d770df5ad05bfa28bec1c3ec'}.items():
  actual=hashlib.sha256(pathlib.Path("/diag",name).read_bytes()).hexdigest();assert actual==want;proof[name]={"origin":"/diag/"+name,"sha256":actual}
 for name,want in {'prewarm_mla.py': 'c173bfd9c3a1d779f73a3254af66cb27288660875ffaa3cf7488360ad3aa56b0', 'loader_memory_diagnostic.py': 'bd524d0f217c5961af4b70cdaf701d6d953b6979b11588cd4c3e8e974a716782'}.items():
  actual=hashlib.sha256(pathlib.Path('/diag',name).read_bytes()).hexdigest();assert actual==want,(name,actual);proof[name]={'origin':'/diag/'+name,'sha256':actual}
 indexer_path=pathlib.Path("/opt/vllm/vllm/model_executor/layers/sparse_attn_indexer_kpool.py");indexer_sha=hashlib.sha256(indexer_path.read_bytes()).hexdigest();assert indexer_sha=="e14eac4a55a21658ea0d70243b472fa491b6f6786e1ea692be2801333acde61e";proof["indexer"]={"origin":str(indexer_path),"sha256":indexer_sha}
 out=pathlib.Path('/data/kld-sampled-ahead-sentinel');out.mkdir(exist_ok=True);(out/f'module-provenance-{os.getpid()}.json').write_text(json.dumps(proof))
except BaseException:os._exit(78)
import loader_memory_diagnostic
startup_thp.install(loader_memory_diagnostic)
_original_patch_runner=loader_memory_diagnostic.patch_runner
def _patch_runner(module):
    import nq_flash_runtime,jt_runtime,nq_flash_plugin
    for name,m in [('nq_flash_runtime',nq_flash_runtime),('jt_runtime',jt_runtime),('nq_flash_plugin',nq_flash_plugin)]:
        if hashlib.sha256(pathlib.Path(m.__file__).read_bytes()).hexdigest()!=expected[name]:os._exit(78)
    _original_patch_runner(module)
    if os.environ.get('NQ_BF16_SMALLM')=='1':
        # small-M BF16 GEMM kernels for decode (default off; spark/flash/bf16_smallm/CPP_NOTES.md)
        from bf16_smallm import nq_bf16_smallm
        nq_bf16_smallm.install()
    import packet_timing
    packet_timing.install(nq_flash_runtime,jt_runtime,str(out))
loader_memory_diagnostic.patch_runner=_patch_runner
loader_memory_diagnostic.install()
