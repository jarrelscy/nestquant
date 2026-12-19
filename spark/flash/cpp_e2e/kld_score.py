"""Score fetched fp16 student log-probs against the BF16 teacher (gpu-host; needs numpy).
usage: kld_score.py <local run dir with output/confirmation-*/decode.f16(.zst) + decode.json>
Same formula as sampled_ahead_sentinel/score.py (full-vocab KL(teacher||student), top-1, ppl); fp16 transport
changes the 4-window KLD by ~3e-7 (checked on the 2026-10-12 capture). Writes kld.json and merges into summary.json."""
import sys,json,math,pathlib,subprocess
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'sampled_ahead_sentinel'))
import numpy as np
from score import safemmap,lsm
TEACH=pathlib.Path('/home/jarrelscy/enverge-spark-watch/kld-spark/teacher')
rd=pathlib.Path(sys.argv[1]);res=[]
for i in range(4):
    tag=f'confirmation-{i:04d}';d=rd/'output'/tag
    if (d/'decode.f16.zst').exists() and not (d/'decode.f16').exists():subprocess.run(['zstd','-q','-d','-T8',str(d/'decode.f16.zst'),'-o',str(d/'decode.f16')],check=True)
    meta=json.loads((d/'decode.json').read_text());assert meta['positions']==meta['expected_positions']==2047 and not meta['missing'] and meta['dup']==0 and meta['first_mismatch']==0,meta
    t=safemmap(TEACH/f'logits/full-panel/confirmation/{tag}.safetensors');s=np.memmap(d/'decode.f16',mode='r',dtype='<f2',shape=t.shape)
    tok=np.load(TEACH/f'calibration/panel-v1/arrays/{tag}.tokens.npy');n=t.shape[0];sums=np.zeros(4);per=[]
    for a in range(0,n,16):
        b=min(a+16,n);lp=lsm(t[a:b]);q=np.asarray(s[a:b],dtype=np.float64);assert np.isfinite(q).all()
        kl=(np.exp(lp)*(lp-q)).sum(-1);tg=tok[a+1:b+1];ix=np.arange(b-a)
        sums+=np.array([kl.sum(),(lp.argmax(-1)==q.argmax(-1)).sum(),-q[ix,tg].sum(),-lp[ix,tg].sum()]);per.extend(kl.tolist())
    res.append(dict(tag=tag,positions=n,kld=sums[0]/n,top1_agreement=sums[1]/n,student_ppl=math.exp(sums[2]/n),teacher_ppl=math.exp(sums[3]/n),steps=meta['steps'],rows=meta['rows']))
    np.save(d/'per_position_kld.npy',np.array(per,dtype=np.float32));(d/'decode.f16').unlink();print(res[-1],flush=True)
n=sum(x['positions'] for x in res)
K=dict(positions=n,kld=sum(x['kld']*x['positions'] for x in res)/n,top1_agreement=sum(x['top1_agreement']*x['positions'] for x in res)/n,
 student_ppl=math.exp(sum(math.log(x['student_ppl'])*x['positions'] for x in res)/n),teacher_ppl=math.exp(sum(math.log(x['teacher_ppl'])*x['positions'] for x in res)/n),
 windows=res,transport='fp16 log-softmax rows (zstd)')
(rd/'kld.json').write_text(json.dumps(K,indent=1))
sp=rd/'summary.json'
if sp.exists():S=json.loads(sp.read_text());S['kld']={k:v for k,v in K.items() if k!='windows'}|{'per_window':[round(x['kld'],5) for x in res]};sp.write_text(json.dumps(S,indent=1))
print(json.dumps({k:v for k,v in K.items() if k!='windows'}))
