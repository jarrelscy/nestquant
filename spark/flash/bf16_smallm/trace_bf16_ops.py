import gzip,json,sys,collections,re
tot=collections.Counter();cnt=collections.Counter();npass=0
for f in sys.argv[1:]:
  t=json.load(gzip.open(f))['traceEvents']
  ann=sorted([e for e in t if e.get('cat')=='gpu_user_annotation' and 'generation_1' in e.get('name','') and 'context_0(0)' in e.get('name','')],key=lambda a:a['ts'])
  ks=sorted([e for e in t if e.get('cat')=='kernel'],key=lambda e:e['ts'])
  for a in ann:
    npass+=1
    seq=[k for k in ks if a['ts']<=k['ts']<a['ts']+a['dur']]
    last=None
    for i,k in enumerate(seq):
      n=k['name'];g=tuple(k['args']['grid'])
      lab=None
      if 'wmma' in n or 'gemmSN' in n or 'splitKreduce' in n:
        if 'splitKreduce' in n: lab={10:'kda.bfg_a',9:'moe.gate',5:'idx.wk_weights',4:'idx.kpool_gate'}.get(g[0],'splitK?%s'%(g,)); lab+='.reduce'
        elif 'gemmSN' in n: lab='idx.weights_fp32'
        elif '32x32_32x1' in n: lab='mla.bmm_uk'
        elif '32x32_64x2_nn' in n: lab='mla.bmm_uv'
        elif g==(8,16,1): lab='mla.fused_qkv_a'
        elif g==(8,128,1): lab='mla.q_b'
        elif g==(8,32,1): lab='idx.wq_b' if last=='mla.q_b' else 'mla.o_proj'
        elif g==(8,2,8): lab='idx.wk_weights'
        elif g==(8,1,8): lab='idx.kpool_gate'
        elif g==(8,64,1): lab='kda.fb_gb'
        elif g==(8,3,8):
          nx=seq[i+1]['name'] if i+1<len(seq) else ''
          lab='kda.bfg_a' if ('splitK' in nx and seq[i+1]['args']['grid'][0]==10) else 'moe.gate(x2)'
        else: lab='other%s %s'%(g,re.sub(r'\(.*','',n)[-60:])
        if 'reduce' not in lab: last=lab
        tot[lab]+=k['dur'];cnt[lab]+=1
s=0
for l,v in sorted(tot.items(),key=lambda x:-x[1]):
  s+=v;print('%-22s %7.3f ms/pass %6.1f calls/pass  %6.1f us/call'%(l,v/npass/1e3,cnt[l]/npass,v/cnt[l]))
print('total %.2f ms/pass over %d passes, %.1f calls'%(s/npass/1e3,npass,sum(cnt.values())/npass))
