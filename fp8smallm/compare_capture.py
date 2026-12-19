"""Offline check on activations captured from a live server (NQ_FP8_SMALLM_CAPTURE=dir).

For every captured layer/call: rebuild the production weight from the checkpoint (DeepGEMM UE8M0 post-process),
check it matches the captured weight signature, recompute the fp64 reference, and report old (DeepGEMM output
captured in the server) vs new (small-M kernel output captured in the server, and recomputed here).
usage: python compare_capture.py <capture dir> [--out res.json]"""
import glob,json,os,re,sys
import torch
sys.path.insert(0,'/w/spark/flash');sys.path.insert(0,'/w/fp8smallm')
import nq_fp8_smallm as sm
from test_smallm import T,P,wpair,production,dequant,metrics

def ckpt_names(prefix):
 if prefix.endswith('lm_head'):return ['lm_head']
 m=re.search(r'layers\.(\d+)\.(.*)$',prefix);p=f'{P}{m[1]}.{m[2]}'
 if p.endswith('in_proj_qkv'):return [p[:-len('in_proj_qkv')]+f'{c}_proj' for c in 'qkv']
 if p.endswith('gate_up_proj'):return [p[:-len('gate_up_proj')]+'gate_proj',p[:-len('gate_up_proj')]+'up_proj']
 if p.endswith('lm_head'):return ['lm_head']
 return [p]

def main():
 d=sys.argv[1];out=sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else ''
 res=[]
 for f in sorted(glob.glob(d+'/*.pt')):
  prefix=os.path.basename(f)[:-3];recs=torch.load(f)
  try:w,s=wpair(ckpt_names(prefix))
  except KeyError as e:print('skip',prefix,e);continue
  dw,ds,_=production(w,s);N,K=dw.shape;s32=sm.scales_from_deepgemm(ds,N,K);Wd=dequant(dw,s32)
  for i,r in enumerate(recs):
   assert (r['N'],r['K'])==(N,K) and torch.equal(r['wsig'],dw[:2,:64].view(torch.uint8).cpu()),f'weight mismatch {prefix}'
   x=r['x'].cuda();ref=x.double()@Wd.T
   yo=r['y_old'].cuda();yn=r['y_new'].cuda();yr=sm.apply(x,dw,s32)
   e=dict(prefix=prefix,call=i,M=x.shape[0],N=N,K=K,old=metrics(yo,ref),new=metrics(yn,ref),
          new_server_eq_offline=bool(torch.equal(yn,yr)),new_vs_old_identical=(yn==yo).float().mean().item(),
          x_absmax=x.abs().max().item())
   res.append(e);o,n=e['old'],e['new']
   print(f"{prefix[-48:]:48s} c{i} M={e['M']} | old max_abs {o['max_abs']:.2e} relmax {o['max_rel_to_max']:.2e} exact {o['bf16_exact']:.3f}"
         f" | new max_abs {n['max_abs']:.2e} relmax {n['max_rel_to_max']:.2e} exact {n['bf16_exact']:.3f} | server==offline {e['new_server_eq_offline']}",flush=True)
  del w,s,dw,ds,Wd;torch.cuda.empty_cache()
 worse=[e for e in res if e['new']['max_abs']>e['old']['max_abs']]
 print(f'{len(res)} calls, new worse than old on max_abs in {len(worse)}')
 if out:json.dump(res,open(out,'w'),indent=1)

if __name__=='__main__':main()
