"""Host orchestration for the DFlash2 Spark variant (after sampled_ahead_sentinel/recipe.py).

    python3 recipe.py stage    # verify hashes, copy exact files to $NQ_FLASH_DATA/dflash2-runtime
    python3 recipe.py up       # idle-machine checks, memory guard, then run_spark_dflash2.sh up
    python3 recipe.py smoke    # smoke.py against the running server; writes one JSON summary
    python3 recipe.py down     # stop, keep logs and container state
UNTESTED on Spark hardware.
"""
import argparse,hashlib,json,os,pathlib,shutil,subprocess,sys,time
HERE=pathlib.Path(__file__).resolve().parent
IMAGE='docker.io/jarrelscy/nestquant@sha256:3859a4e0018ec915ca0d4a3f9488158026fc2525534051433e2b37a729102364'
DATA=pathlib.Path(os.environ.get('NQ_FLASH_DATA',str(pathlib.Path.home()/'nq-flash'))).expanduser().resolve()
P=DATA/'dflash2-runtime';NAME=os.environ.get('NQ_FLASH_CONTAINER','nq-spark-flash-dflash2')
def run(args,**kw):return subprocess.run(args,check=True,**kw)
def stage():
 P.mkdir(parents=True,exist_ok=True)
 manifest=json.loads((HERE/'tested-files.sha256.json').read_text())
 for name,entry in manifest.items():
  src=(HERE/entry['source']).resolve()
  assert hashlib.sha256(src.read_bytes()).hexdigest()==entry['sha256'],name
  target=P/name;target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==entry['sha256']:continue
  shutil.copyfile(src,target)
 shutil.copymode(HERE/'run_spark_dflash2.sh',P/'run_spark_dflash2.sh')
 shutil.copyfile(HERE/'tested-files.sha256.json',P/'tested-files.sha256.json')
 (P/'staged-receipt.json').write_text(json.dumps(dict(image=IMAGE,files={k:v['sha256'] for k,v in manifest.items()}),indent=2))
def stop():
 run(['docker','stop','-t','10',NAME])
 with (P/'serving.log').open('wb') as f:run(['docker','logs',NAME],stdout=f,stderr=subprocess.STDOUT)
 (P/'final-container-state.json').write_text(subprocess.check_output(['docker','inspect','--format','{{json .State}}',NAME],text=True))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['stage','up','smoke','down']);ap.add_argument('rest',nargs=argparse.REMAINDER)
 a=ap.parse_args()
 if a.action=='stage':stage();print(f'staged {P}');return
 if a.action=='down':stop();print(f'stopped {NAME}; logs in {P}/serving.log');return
 if a.action=='smoke':
  run([sys.executable,'-I',str(HERE/'smoke.py'),'--runtime-dir',str(P),'--container',NAME]+a.rest);return
 if a.action=='up':
  assert os.environ.get('VLLM_API_KEY'),'Set VLLM_API_KEY privately in environment'
  assert not subprocess.check_output(['docker','ps','-q'],text=True).strip(),'Use an idle Spark; no other containers are stopped'
  assert not subprocess.check_output(['docker','ps','-aq','--filter','name=^/'+NAME+'$'],text=True).strip(),'Preserve/remove previous named container explicitly before starting'
  for n in ('portable-launch-receipt.json','serving.log'):
   assert not (P/n).exists(),f'{P/n} exists: archive the previous run directory first'
  stage()
  info=json.loads(subprocess.check_output(['docker','image','inspect',IMAGE,'--format','{{json .}}'],text=True));assert info['Architecture']=='arm64' and info['Os']=='linux'
  sys.path.insert(0,str(P));from resource_snapshot import snapshot
  (P/'prelaunch-resources.json').write_text(json.dumps(snapshot(),indent=2))
  env=os.environ.copy();env.update(NQ_FLASH_IMAGE=IMAGE,NQ_FLASH_DATA=str(DATA),NQ_FLASH_CONTAINER=NAME,NQ_GUARD_LOG_DIR=str(P/'guard'))
  with (P/'guard-supervisor.log').open('ab') as f:g=subprocess.Popen([sys.executable,str(P/'guard.py')],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  time.sleep(2);assert g.poll() is None,'Memory guard did not start'
  try:
   with (P/'launch.log').open('wb') as f:run(['bash',str(P/'run_spark_dflash2.sh'),'up'],env=env,stdout=f,stderr=subprocess.STDOUT)
  except BaseException:g.terminate();raise
  (P/'portable-launch-receipt.json').write_text(json.dumps(dict(image=IMAGE,container=NAME,guard_pid=g.pid,num_spec=os.environ.get('NUM_SPEC','5'),time=time.time()),indent=2))
  print('Started '+NAME+' with memory guard; wait for readiness in docker logs, then run recipe.py smoke.')
if __name__=='__main__':main()
