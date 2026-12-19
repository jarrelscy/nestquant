"""Teacher-forced decode capture for the four BF16 confirmation windows (runs INSIDE the container, port 8000).
Same procedure as sampled_ahead_sentinel/client.py (force file -> /v1/completions of len-1 tokens from the first
teacher token at temperature 0.7/top_p 0.95/seed 1234 -> remove force -> 1-token flush request -> decode.json check),
without the MTP2 startup-sentinel gates."""
import os,json,pathlib,time,urllib.request,numpy as np
P=pathlib.Path('/data/kld-sampled-ahead-sentinel');state={'stage':'running','completed':0,'total':4,'windows':[]}
def save():state['updated_at']=time.time();(P/'kld-status.json').write_text(json.dumps(state,indent=2))
def request(path,payload=None):
 data=None if payload is None else json.dumps(payload).encode();req=urllib.request.Request('http://127.0.0.1:8000'+path,data=data,headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['VLLM_API_KEY']});return json.load(urllib.request.urlopen(req,timeout=3600))
save()
try:
 for i in range(4):
  tag=f'confirmation-{i:04d}';tokens=np.load(P/'tokens'/f'{tag}.tokens.npy').astype('int64').tolist();state['window']=tag;save()
  (P/'force').write_text(f'{tag} /data/kld-sampled-ahead-sentinel/tokens/{tag}.tokens.npy')
  start=time.monotonic()
  r=request('/v1/completions',{'model':'glm-5.3-flash-nq','prompt':[tokens[0]],'max_tokens':len(tokens)-1,'temperature':0.7,'top_p':0.95,'ignore_eos':True,'seed':1234})
  elapsed=time.monotonic()-start;(P/'force').unlink()
  request('/v1/completions',{'model':'glm-5.3-flash-nq','prompt':[tokens[0]],'max_tokens':1,'temperature':0.7,'top_p':0.95,'ignore_eos':True})
  m=json.loads((P/'output'/tag/'decode.json').read_text());ok=m['positions']==2047 and m['dup']==0 and m['first_mismatch']==0 and not m['missing']
  state['windows'].append(dict(tag=tag,ok=ok,elapsed_seconds=elapsed,usage=r.get('usage'),steps=m['steps'],rows=m['rows'],positions=m['positions'],dup=m['dup'],first_mismatch=m['first_mismatch'],missing=len(m['missing'])))
  assert ok,m
  state['completed']=i+1;save()
 state['stage']='capture_complete';save()
except Exception as e:
 state['stage']='failed';state['error']=repr(e);save();raise
finally:
 (P/'force').unlink(missing_ok=True)
