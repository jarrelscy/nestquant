"""Per-verify-pass GPU breakdown of a vLLM torch-profiler trace (stdlib only).
usage: python3 decgroup.py trace.json.gz [--json out.json]
A verify pass = union of the GPU annotations 'execute_context_0(0)_generation_1(..)' of one step (one per stream).
Kernels (and memcpy/memset) are attributed to the pass whose window contains their start; work between passes
(drafter, sampling, host gaps) is reported separately per step."""
import gzip,json,sys,collections,re,statistics
GROUPS=[('cpp_hook',r'^k$'),('moe_b',r'\bk_(prep|gemv|mid|combine|gu2|dn2)\b'),('moe_a',r'nq_moe_a|nq_route_a|nq_dn_f'),('moe_gateup',r'nq_moe<\d+, ?\d+, ?0>'),('moe_down',r'nq_moe<\d+, ?\d+, ?1>'),('moe_other',r'nq_moe|nq_pf_'),
 ('mailbox',r'nq_mailbox'),('fp8_gemm',r'deep_gemm|fp8_fp4|per_token_group_quant|fp8_smallm'),('bf16_gemm',r'cutlass.*bf16|wmma|gemmSN|splitKreduce|cublas|gemv|nk_kernel|kn_kernel'),
 ('kda',r'gated_delta|causal_conv1d|layer_norm_gated'),('mhc',r'mhc_'),('attention',r'_attention|flash|mla|sparse|indexer|topk_|_fwd_'),
 ('router_topk',r'single_group_topk|grouped_topk|topk'),('copy',r'direct_copy|copy_kernel|CatArrayBatched|Memcpy|memcpy|Memset|memset'),
 ('index',r'index|gather|scatter'),('elementwise',r'elementwise|reduce_kernel|softmax|norm')]
def group(n):
 for g,p in GROUPS:
  if re.search(p,n):return g
 return 'other'
def main(path,out=None):
 t=json.load(gzip.open(path) if path.endswith('.gz') else open(path))['traceEvents']
 ann=sorted([e for e in t if e.get('cat')=='gpu_user_annotation' and 'generation_1' in e.get('name','') and 'context_0(0)' in e.get('name','')],key=lambda e:e['ts'])
 win=[]
 for a in ann:
  s,e=a['ts'],a['ts']+a['dur']
  if win and s<win[-1][1]:win[-1][1]=max(win[-1][1],e)
  else:win.append([s,e])
 ks=sorted([e for e in t if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')],key=lambda e:e['ts'])
 n=len(win)
 if not n:raise SystemExit('no decode verify passes in trace')
 agg=collections.Counter();cnt=collections.Counter();gagg=collections.Counter();gcnt=collections.Counter();between=collections.Counter()
 busy=0;wall=0;j=0;walls=[]
 for i,(s,e) in enumerate(win):
  wall+=e-s;walls.append((e-s)/1e3);iv=[]
  nxt=win[i+1][0] if i+1<n else None
  while j<len(ks) and ks[j]['ts']<s:j+=1
  k=j
  while k<len(ks) and ks[k]['ts']<e:
   x=ks[k];nm=x['name'] if x.get('cat')=='kernel' else x.get('cat');agg[nm[:90]]+=x['dur'];cnt[nm[:90]]+=1;g=group(nm);gagg[g]+=x['dur'];gcnt[g]+=1
   iv.append((x['ts'],x['ts']+x['dur']));k+=1
  if nxt is not None:
   while k<len(ks) and ks[k]['ts']<nxt:between[group(ks[k]['name'] if ks[k].get('cat')=='kernel' else ks[k].get('cat'))]+=ks[k]['dur'];k+=1
  iv.sort();cur=None
  for x,y in iv:
   if cur is None or x>cur[1]:
    if cur:busy+=cur[1]-cur[0]
    cur=[x,y]
   else:cur[1]=max(cur[1],y)
  if cur:busy+=cur[1]-cur[0]
 periods=[(win[i+1][0]-win[i][0])/1e3 for i in range(n-1)]
 r=dict(trace=path,passes=n,pass_ms_mean=wall/n/1e3,pass_ms_median=statistics.median(walls),busy_pct=100*busy/wall,
  step_period_ms_median=statistics.median(periods) if periods else None,step_period_ms_mean=statistics.mean(periods) if periods else None,
  groups_ms_per_pass={g:round(v/n/1e3,3) for g,v in gagg.most_common()},groups_calls_per_pass={g:round(v/n,1) for g,v in gcnt.most_common()},
  between_passes_ms_per_step={g:round(v/max(n-1,1)/1e3,3) for g,v in between.most_common()},
  top_kernels=[dict(name=k,ms_per_pass=round(v/n/1e3,3),calls_per_pass=round(cnt[k]/n,1)) for k,v in agg.most_common(30)])
 print('passes %d  pass ms mean %.1f median %.1f  busy %.1f%%  step period median %s ms'%(n,r['pass_ms_mean'],r['pass_ms_median'],r['busy_pct'],r['step_period_ms_median'] and round(r['step_period_ms_median'],1)))
 for g,v in r['groups_ms_per_pass'].items():print('  %-12s %8.2f ms/pass %7.1f calls'%(g,v,r['groups_calls_per_pass'][g]))
 print('  between passes (per step):',r['between_passes_ms_per_step'])
 for x in r['top_kernels'][:20]:print('    %8.2f ms %6.1f  %s'%(x['ms_per_pass'],x['calls_per_pass'],x['name']))
 if out:json.dump(r,open(out,'w'),indent=1)
 return r
if __name__=='__main__':
 a=sys.argv[1:];o=None
 if '--json' in a:i=a.index('--json');o=a[i+1];a=a[:i]+a[i+2:]
 main(a[0],o)
