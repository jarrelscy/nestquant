"""Build the DFlash2 vLLM overlay files for the pinned NestQuant Spark image.

The image's vLLM (487ecf187 + spark/flash/glm5next.patch) already has the
DFlash v1 speculator (method "dflash") on the V2 model runner, but not the
DFlash2 drafter architecture (DFlash2DraftModel: grouped dynamic convs and a
candidate-path selector), not the EAGLE3 aux-hidden interface on Glm5Next, and
not a KV group for the drafter's sliding-window layers in the GLM-5-Next hybrid
layout. The three patchers in patches/ and the two sources in src/ add them.
They come from the MIT-licensed GLM-5.3 One-Spark recipe
(github.com/gitcommit90/glm-5.3-one-spark @ ddc28b11, overlay/), derived from
Mia's AI Lab's recipe and upstream vLLM's qwen3_dflash2.py. Local changes:
site paths are parameters, and the padded drafter block is sized for the
NestQuant 14,080-token hybrid block (DFLASH2-NQ-BLOCK).

Usage (offline, CPU only; no GPU or container is started):
    docker create --platform linux/arm64 --name nq-vllm-src <image digest>
    docker cp nq-vllm-src:/opt/vllm/vllm /tmp/pristine-vllm && docker rm nq-vllm-src
    python3 build.py /tmp/pristine-vllm

It refuses inputs that are not byte-identical to the image's files, applies
the patchers to a temporary copy, byte-compiles the results and writes them
under files/ (paths relative to the vllm package) with overlay-manifest.json.
The launcher bind-mounts the staged files read-only over /opt/vllm/vllm.
"""
import hashlib,json,os,pathlib,shutil,subprocess,sys,tempfile

HERE=pathlib.Path(__file__).resolve().parent
# sha256 of the unmodified files in
# docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364
PRISTINE={
 'model_executor/models/qwen3_dflash.py':'434246ec0423cb47035e5cde08eb398a6406a2f5ba3323fb45ed460926f270a5',
 'model_executor/models/registry.py':'396a63499bf71a5c316065a0b4f0b601dfceb3d4c40a195e6e3a1369928ddd90',
 'v1/worker/gpu/spec_decode/dflash/utils.py':'41a1f26c72f0f4c6150821a310632a09e0e76b252e24d4e1e0f47f62321f155d',
 'v1/worker/gpu/spec_decode/__init__.py':'5d53a1730458019f3f08b628194bd78ba09ecd697b40ba80d7b6f8f5f83a1879',
 'models/glm5next/nvidia/model.py':'40ac52d923e1c62de6e2344f9d5fdc9762bb49c71840f5fa7ee0f8b910ec9a7d',
 'v1/core/kv_cache_utils.py':'f1c553daa9f214e03126fe30de9c89e764b0a5168464e66fd9f739e168ffffc7',
}
NEW=['model_executor/models/qwen3_dflash2.py','v1/worker/gpu/spec_decode/dflash2/__init__.py','v1/worker/gpu/spec_decode/dflash2/speculator.py']
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def build(pristine,out):
 pristine=pathlib.Path(pristine).resolve();out=pathlib.Path(out).resolve()
 for rel,want in PRISTINE.items():
  got=sha(pristine/rel)
  if got!=want:raise SystemExit(f'{rel}: not the pinned image file ({got})')
 for rel in NEW:
  if (pristine/rel).exists():raise SystemExit(f'{rel}: unexpectedly present in pristine vLLM')
 with tempfile.TemporaryDirectory() as tmp:
  site=pathlib.Path(tmp)/'vllm'
  for rel in PRISTINE:
   (site/rel).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(pristine/rel,site/rel)
  env=dict(os.environ,VLLM_SITE=str(site),DFLASH2_SRC=str(HERE/'src'))
  py=[sys.executable,'-I']
  subprocess.run(py+[str(HERE/'patches/patch_dflash2.py')],env=env,check=True)
  subprocess.run(py+[str(HERE/'patches/patch_glm_eagle3.py')],env=env,check=True)
  subprocess.run(py+[str(HERE/'patches/patch_glm5_drafter_group.py'),'--kv-file',str(site/'v1/core/kv_cache_utils.py')],env=env,check=True)
  manifest={}
  if out.exists():shutil.rmtree(out)
  for rel in list(PRISTINE)+NEW:
   src=site/rel;compile(src.read_text(),str(src),"exec")
   if rel in PRISTINE and sha(src)==PRISTINE[rel]:raise SystemExit(f'{rel}: patch had no effect')
   dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
   manifest[rel]={'sha256':sha(dst),'pristine_sha256':PRISTINE.get(rel)}
 (HERE/'overlay-manifest.json').write_text(json.dumps(manifest,indent=1,sort_keys=True)+'\n')
 print(json.dumps({'built':len(manifest),'out':str(out)}))

if __name__=='__main__':
 if len(sys.argv) not in (2,3):raise SystemExit(__doc__)
 build(sys.argv[1],sys.argv[2] if len(sys.argv)==3 else HERE/'files')
