"""TP1 Flash executor, release jT policy and committed-row handoff.

No Python streaming thread: failures propagate to serving instead of leaving a
waiter hung. io_uring/H2D remain asynchronous; mailbox acknowledgments own reuse.
The predictor runs on a dedicated CUDA stream. Graphs and prefix restores are
explicitly disabled until routing-history buffers support them.

DFlash2 variant (cpp/lead): sampled_ahead_sentinel/runtime.py plus three host/launch-overhead
options, each behind an environment flag and off by default (same predictor inputs, same expert
choices, same MoE inputs):
  NQ_CPP_HOOK=1          decode passes (<= 8 rows) convert the MoE inputs (x -> fp16, weights -> fp16,
                         ids -> int64) and write the routing row (ids, weights, |x|^2, hot, active) in one
                         Triton kernel per layer into a preallocated per-pass buffer, instead of ~15 small
                         torch kernels plus a per-layer torch.cat and a per-pass torch.stack; the input
                         token ids and positions come back in one D2H copy. The fp16/int64 MoE inputs and
                         the ids/weights/hot/active row fields are bit-identical; |x|^2 is an fp32 sum in a
                         different order (a few ulp). NQ_CPP_HOOK_CHECK=<n> recomputes the torch reference
                         for the first n decode passes and fails on any difference beyond that.
  NQ_CPP_PIN_SLOTS=1     long-term pin the host-mapped expert slot pool (cudaHostAlloc memory; on GB10 these
                         are ordinary shared-memory pages, VmPin 0, so kernel compaction may migrate them while
                         the GPU reads them) by registering it as io_uring fixed buffers (FOLL_LONGTERM). Pinned
                         pages are skipped by compaction. Same memory, same contents. Needs RLIMIT_MEMLOCK >= the
                         pool size or CAP_IPC_LOCK in the initial user namespace: on the Enverge Spark (LXC, memlock
                         hard limit 8 MiB) registration fails with ENOMEM, which is logged and serving continues
                         unpinned. Untested where it is allowed.
  NQ_CPP_POLL_US=<us>    rate-limit the per-layer executor/prefetch polls (default 0 = every call, as before).
  NQ_FLASH_DEFER_COMMIT=1  the sampler hook only starts non-blocking copies of the rejection-sampler
                         outputs; the committed-row predictor update runs after the drafter's proposal is
                         enqueued (plugin sample_tokens hook), or at the next begin(). Same rows, same next
                         token, same predictor calls, later in host time.
  NQ_DR_ROWLOG=<path>    (cpp/dr-nq, measurement only, default off) append one float64 record per executed decode row
                         (verify rows included, rejected ones marked) with its hot / desired / total salience and hit
                         counts at MoE execution, so per-token 4-bit exposure can be compared between drafter-on and
                         drafter-off runs and joined with per-position KLD. Fields: ROWLOG_FIELDS. No effect on outputs.
"""
ROWLOG_FIELDS=('request','position','row_in_pass','rows_in_pass','committed_in_pass','accepted','salience_total',
               'salience_hot','salience_desired','active','hot','desired','t_step_start')
import os,sys,time,json
from pathlib import Path
import numpy as np
import torch
from nq_flash_layout import validate_repack,tile_config
from nq_flash_pool import Pool
from jt_runtime import RowLedger,CommittedPredictor
from nq_flash_metrics import RoutingMetrics
from nq_flash_prefetch import ThroughputPrefetch
def known_next_token(sampled_token_ids,emitted):
 if sampled_token_ids.ndim!=2 or sampled_token_ids.shape[0]!=1 or not 0<=emitted<=sampled_token_ids.shape[1]:
  raise ValueError('Invalid single-request sampled-token layout')
 if emitted==0:return None # partial prefill emits no next token
 token=int(sampled_token_ids[0,emitted-1].detach().cpu())
 if not 0<=token<155008:raise ValueError('Invalid known sampled token')
 return token
def _flag(name,default='0'):
 v=os.environ.get(name,default)
 if v not in ('0','1'):raise ValueError(f'{name} must be 0 or 1')
 return v=='1'
_HOOK=None
def _hook_kernel():
 """Triton: one program per row. fp16 x copy and fp32 sum of squares over H, fp16 weights, int64 ids,
 and the 33-float routing row [ids(8) | weights(8) | |x|^2 | hot(8) | active(8)]."""
 global _HOOK
 if _HOOK is None:
  import triton,triton.language as tl
  @triton.jit
  def k(x_ptr,sx,w_ptr,sw,id_ptr,sid,tab_ptr,stab,xh_ptr,rw_ptr,sel_ptr,row_ptr,srow,H:tl.constexpr,K:tl.constexpr,BH:tl.constexpr):
   r=tl.program_id(0)
   acc=tl.zeros([BH],dtype=tl.float32)
   for h0 in range(0,H,BH):
    o=h0+tl.arange(0,BH)
    v=tl.load(x_ptr+r*sx+o).to(tl.float32)
    tl.store(xh_ptr+r*H+o,v.to(tl.float16))
    acc+=v*v
   xn=tl.sum(acc,axis=0)
   kk=tl.arange(0,K)
   wv=tl.load(w_ptr+r*sw+kk).to(tl.float32)
   iv=tl.load(id_ptr+r*sid+kk).to(tl.int64)
   w16=wv.to(tl.float16)
   tl.store(rw_ptr+r*K+kk,w16);tl.store(sel_ptr+r*K+kk,iv)
   base=row_ptr+r*srow
   tl.store(base+kk,iv.to(tl.float32));tl.store(base+K+kk,wv);tl.store(base+2*K,xn)
   lvl=tl.load(tab_ptr+iv*stab)
   tl.store(base+2*K+1+kk,(lvl==4).to(tl.float32));tl.store(base+3*K+1+kk,(w16!=0).to(tl.float32))
  _HOOK=k
 return _HOOK
ROOT=Path(os.environ.get('NQ_HOME',Path(__file__).resolve().parents[2]))
sys.path[:0]=[str(ROOT/'streaming'),str(ROOT/'sm120')]

class Runtime:
 def __init__(s):
  s.layers={};s.layer_ids=list(range(3,45));s.started=False;s.dummy=True;s.batch=None;s.rows={}
  s.ledger=RowLedger();s.pace_deadline=0.;s.tps=float(os.environ.get('NQ_FLASH_TPS','0'))
  s.hook=_flag('NQ_CPP_HOOK');s.hook_check=int(os.environ.get('NQ_CPP_HOOK_CHECK','0'))
  s.defer=_flag('NQ_FLASH_DEFER_COMMIT');s.lwait=float(os.environ.get('NQ_FLASH_UPGRADE_WAIT_MS','0'))/1e3;s.lwait_free=int(os.environ.get('NQ_FLASH_UPGRADE_WAIT_FREE','0'));s.lev=[];s.lwait_left=0.;s.lwait_stats=[0,0.,0,0];s.poll_us=float(os.environ.get('NQ_CPP_POLL_US','0'))/1e6;s.last_poll=0.
  s.layer_index={L:i for i,L in enumerate(s.layer_ids)};s.rowbuf=None;s.fused_pass=False;s.pending_sample=None;s.pinned={}
  s.early_pred={};s.early_stats=None;s.early_passes=0
  s.rowlog=open(os.environ['NQ_DR_ROWLOG'],'ab') if os.environ.get('NQ_DR_ROWLOG') else None
 def add_layer(s,L,device):
  from resident import load
  from moe import MoELayer,Mailbox
  ex,H,I=load(f"{os.environ['NQ_REPACK']}/res/rank0/L{L}.pt",device)
  if (H,I,len(ex))!=(4096,2048,288):raise ValueError(f'Wrong resident dimensions L{L}')
  m=MoELayer(288,H,I,Bmax=8,dev=device)
  if m.M.swiglu_limit()!=10:raise ValueError('Flash kernel must use SwiGLU clamp 10')
  for E,x in ex.items():
   if (x.gu.bk,x.dn.bk,x.gu.rk,x.dn.rk)!=(5,5,2,10):raise ValueError(f'Wrong Flash codes L{L} E{E}')
   m.set(E,x,2)
  m.cfg_gu=tile_config(4096,4096);m.cfg_dn=tile_config(4096,2048)
  s.layers[L]=(m,Mailbox(m),ex)
  if set(s.layers)==set(s.layer_ids):s.start(device)
 def start(s,device):
  from stream_engine import RankFile,unified_default
  from executor import RankExecutor
  validate_repack(os.environ['NQ_REPACK'])
  s.metrics=RoutingMetrics(s.layer_ids,os.environ.get('NQ_FLASH_ROUTING_STATS','/artifacts/nq-flash-routing.json'))
  s.metrics.export(force=True)
  s.predictor=CommittedPredictor(os.environ['NQ_FLASH_MODEL'],os.environ.get('NQ_FLASH_PRESET','spark_128K'),device,n_fixed=int(os.environ.get('NQ_FLASH_FIXED_PER_LAYER','0')),fixed_fraction=os.environ.get('NQ_FLASH_FIXED_FRACTION'))
  s.pool=Pool(s.layer_ids,288,s.predictor.prepare())
  nactive=sum(s.predictor.budgets.values());spares=int(os.environ.get('NQ_FLASH_SPARE_SLOTS','8'))
  s.prefetch=None
  mode=os.environ.get('NQ_FLASH_PREFETCH','throughput')
  if mode not in ('throughput','legacy'):raise ValueError('Unknown Flash prefetch mode')
  s.executor=RankExecutor(RankFile(os.environ['NQ_REPACK'],0),s.layers,nactive+spares,
                         n_host=8,qd=8,device=device.index,unified=unified_default(device),wait_for_slot=(mode=="legacy"))
  if mode=='throughput':
   s.prefetch=ThroughputPrefetch(s.pool,s.executor,s.predictor.budgets,s.predictor.loading_priority,
       max_pending=int(os.environ.get('NQ_FLASH_PREFETCH_MAX_PENDING','64')),
       max_demotions=int(os.environ.get('NQ_FLASH_PREFETCH_MAX_DEMOTIONS','32')),
       lookahead_seconds=float(os.environ.get('NQ_FLASH_PREFETCH_SECONDS','0.1')))
  else:s.executor.apply(*s.pool.operations(),s.pool)
  if _flag('NQ_CPP_PIN_SLOTS'):
   try:s.pin_slots()
   except OSError as e:print(json.dumps({'nq_cpp_pin_slots':'failed','error':str(e),'note':'needs RLIMIT_MEMLOCK >= pool size (or CAP_IPC_LOCK in the initial user namespace); serving continues unpinned'}),flush=True)
  s.started=True;s.drain();s.executor.io_stats("routing_metrics")
  print(json.dumps({'nq_flash':'ready','active_slots':nactive,'spare_slots':spares,'fixed':s.predictor.n_fixed,'fixed_per_layer':s.predictor.fixed_counts,'fixed_ranking':'fixed_set.json:score','fixed_ids':{str(L):ids.tolist() for L,ids in zip(s.predictor.layers,s.predictor.fixed_ids)},'floating_slots':nactive-s.predictor.n_fixed,
        'record_bytes':s.executor.rb,'host_mapped_slots':s.executor.unified,
        'slot_bytes':(nactive+spares)*s.executor.rb,'predictor_bytes':sum(p.numel()*p.element_size() for p in s.predictor.net.model.parameters()),
        'cpp_hook':s.hook,'defer_commit':s.defer}),flush=True)
 def pin_slots(s):
  """Pin the slot pool with io_uring buffer registration (raw syscalls; aarch64 io_uring_setup=425, register=427)."""
  import ctypes
  t0=time.monotonic();sl=s.executor.slots;base=sl.data_ptr();size=sl.numel()*sl.element_size()
  libc=ctypes.CDLL(None,use_errno=True);libc.syscall.restype=ctypes.c_long
  params=(ctypes.c_uint8*120)()
  fd=libc.syscall(425,ctypes.c_uint(4),params)
  if fd<0:raise OSError(ctypes.get_errno(),'io_uring_setup')
  chunk=1<<30;n=(size+chunk-1)//chunk
  class iovec(ctypes.Structure):_fields_=[('base',ctypes.c_void_p),('len',ctypes.c_size_t)]
  iov=(iovec*n)(*[iovec(base+i*chunk,min(chunk,size-i*chunk)) for i in range(n)])
  r=libc.syscall(427,ctypes.c_int(fd),ctypes.c_uint(0),iov,ctypes.c_uint(n))
  if r<0:raise OSError(ctypes.get_errno(),'io_uring_register(IORING_REGISTER_BUFFERS)')
  s._pin_ring=fd
  vmpin=[l for l in open('/proc/self/status') if l.startswith('VmPin')]
  print(json.dumps({'nq_cpp_pin_slots':'pinned','bytes':size,'buffers':n,'seconds':round(time.monotonic()-t0,2),'vmpin':vmpin[0].split(':')[1].strip() if vmpin else None}),flush=True)
 def poll(s,force=False):
  # NQ_CPP_POLL_US: per-layer polls (MoE hook and the post-layer publication wrapper, ~87 per decode step at ~88 us
  # each) are skipped if the previous poll was less than this many microseconds ago. Forced polls (dispatch, drain)
  # always run. Completions are observed up to that much later; nothing else changes.
  if s.poll_us and not force:
   now=time.perf_counter()
   if now-s.last_poll<s.poll_us:return
   s.last_poll=now
  s.executor.poll(s.pool)
  if s.prefetch is not None:s.prefetch.pump()
 def dispatch(s):
  s.poll(force=True)
  if s.prefetch is None:s.executor.apply(*s.pool.operations(),s.pool)
  else:s.prefetch.pump(force=True)
 def drain(s):
  start=time.monotonic()
  while s.executor.busy() or np.any(s.pool.wanted & (s.pool.state!=2)):
   s.poll(force=True)
   if s.prefetch is not None:s.prefetch.pump(force=True,bootstrap=True)
   for _,mb,_ in s.layers.values():mb.apply()
   torch.cuda.synchronize()
   if time.monotonic()-start>300:raise TimeoutError('Flash initial residual load')
   time.sleep(.001)
 def begin(s,input_ids,positions):
  s.rows={};s.fused_pass=False
  if s.dummy:return
  s.flush_sampled()
  if torch.cuda.is_current_stream_capturing():raise RuntimeError('Flash predictor history requires eager execution')
  if s.batch is None:raise RuntimeError('Flash worker input hook missing')
  s.metric_skip=any(r.startswith(("_warmup_","_v2_mixed_warmup","_dummy_req_")) for r in s.batch.req_ids)
  n=int(s.batch.num_tokens)
  # Worker IDs remain available even when multimodal forward uses inputs_embeds.
  if s.hook:
   # One D2H for ids and positions (both exact in int64).
   if positions.ndim!=1:raise ValueError('Unsupported multi-axis positions')
   both=torch.cat((s.batch.input_ids[:n].detach().to(torch.int64),positions[:n].detach().to(torch.int64))).cpu().numpy()
   s.tokens=both[:n].copy();s.positions=both[n:].copy()
   if n<=8:
    if s.rowbuf is None:
     d=positions.device;s.rowbuf=torch.empty(8,len(s.layer_ids),33,dtype=torch.float32,device=d)
     s.hx=torch.empty(8,4096,dtype=torch.float16,device=d);s.hrw=torch.empty(8,8,dtype=torch.float16,device=d);s.hsel=torch.empty(8,8,dtype=torch.int64,device=d)
    s.fused_pass=True
  else:
   s.tokens=s.batch.input_ids[:n].detach().cpu().numpy().copy()
   s.positions=positions[:n].detach().cpu().numpy().copy()
  if s.positions.ndim!=1:raise ValueError('Unsupported multi-axis positions')
  if len(s.positions) and s.positions[0]==0:
   s.predictor.reset();s.ledger.reset();s.pace_deadline=0.
   if not s.metric_skip:s.metrics.new_request()
  if s.ledger.pending:
   raise RuntimeError('Previous target rows were not resolved by the sampler hook')
  if len(s.positions) and int(s.positions[0])!=s.ledger.committed_end:
   raise RuntimeError('Predictor history discontinuity; prefix restores are disabled')
  if s.tps>0 and not s.batch.has_prefill:
   delay=s.pace_deadline-time.monotonic()
   if delay>0:time.sleep(delay)
  s.metric_phase="prefill" if s.batch.has_prefill else "decode"
  s.step_started=time.monotonic()
  s.pool.wanted=s.predictor.preforward(int(s.tokens[0]),int(s.positions[0]));s.dispatch()
  # Diagnostic only: ensure every selected upgrade is ready before verify.
  # Preserve jT selection and active budgets; pay the delivery delay explicitly.
  if not s.batch.has_prefill and os.environ.get('NQ_FLASH_WAIT_FOR_UPGRADES')=='1':
   s.drain()
  s.lwait_left=s.lwait if not s.batch.has_prefill else 0.
  if s.lwait_free and not s.batch.has_prefill and s.lwait_left<=0:s.lwait_left=1.  # free mode: bounded by GPU lead, 1 s safety cap
  s.lev=[]
 def layer_wait(s,L):
  """NQ_FLASH_UPGRADE_WAIT_MS=N: before layer L's MoE is enqueued in a decode/verify pass, wait for that layer's
  in-flight upgrades (wanted, read issued, not landed) to land, spending at most N ms per pass over all layers.
  Selection, budgets and I/O order are unchanged; only when the host enqueues the layer moves."""
  li=s.layer_index[L];st=s.pool.state[li];w=s.pool.wanted[li]
  if not (w&(st==1)).any():return
  # NQ_FLASH_UPGRADE_WAIT_FREE=k: wait only while the GPU still has work queued, i.e. while the event recorded after
  # the MoE of the layer k layers back has not completed, so the wait never starves the GPU (k>=1 layers stay queued).
  gate=s.lev[-s.lwait_free] if s.lwait_free and len(s.lev)>=s.lwait_free else None
  if s.lwait_free and gate is None:return
  t0=time.perf_counter();end=t0+s.lwait_left;hit=False
  while True:
   s.poll(force=True)
   if not (w&(s.pool.state[li]==1)).any():break
   if time.perf_counter()>=end or (gate is not None and gate.query()):hit=True;break
   time.sleep(2e-5)
  dt=time.perf_counter()-t0;s.lwait_left=max(0.,s.lwait_left-dt)
  st=s.lwait_stats;st[0]+=1;st[1]+=dt;st[2]+=hit
 def early_account(s,L,m,x,weights,ids):
  """NQ_CPP_EARLY_ROUTER_STATS (measurement only): compare layer L's early routing prediction (made right after
  layer L-1's attention) with its real routing, on the GPU without host syncs. Per phase (decode=0, prefill=1):
  [selections, hits@8, hits@12, hits@16, cold selections, cold hits@8/12/16, salience, cold salience,
   cold salience hit@8/12/16]. Cold = no 4-bit residual in a slot when L runs; salience = w^2 * |x|^2."""
  p=s.early_pred.pop(L,None)
  if p is None or s.dummy or not hasattr(s,'tokens'):return
  n=len(s.tokens);sel=ids[:n].long();pr=p[:n]
  if s.early_stats is None:s.early_stats=torch.zeros(2,13,dtype=torch.float64,device=sel.device)
  w=weights[:n].float();act=(w!=0).double();cold=(m.table[sel,0]!=4).double()*act
  sal=(w.square()*x[:n].float().square().sum(-1,keepdim=True)).double()*act
  hit=[(sel[:,:,None]==pr[:,None,:k]).any(-1).double() for k in (8,12,16)]
  row=torch.stack([act.sum()]+[(h*act).sum() for h in hit]+[cold.sum()]+[(h*cold).sum() for h in hit]+[sal.sum(),(sal*cold).sum()]+[(sal*cold*h).sum() for h in hit])
  s.early_stats[1 if s.batch.has_prefill else 0]+=row
 def forward(s,L,x,weights,ids):
  m,mb,_=s.layers[L];s.poll()
  if s.lwait_left>0 and not s.dummy:s.layer_wait(L)
  if s.early_pred:s.early_account(L,m,x,weights,ids)
  mb.apply()
  if s.fused_pass and len(x)==len(s.tokens) and x.shape[1]==4096 and weights.shape[1]==8 and x.stride(1)==1 and weights.stride(1)==1 and ids.stride(1)==1:
   n=len(x);r=s.rowbuf[:,s.layer_index[L]]
   _hook_kernel()[(n,)](x,x.stride(0),weights,weights.stride(0),ids,ids.stride(0),m.table,m.table.stride(0),s.hx,s.hrw,s.hsel,r,r.stride(0),H=4096,K=8,BH=1024)
   xh,rw,sel=s.hx[:n],s.hrw[:n],s.hsel[:n]
   if s.hook_check>0:s.check_hook(L,m,x,weights,ids,xh,rw,sel,r[:n])
   out=m(xh,sel,rw)
   s.rows[L]=True
   if s.lwait_free:ev=torch.cuda.Event();ev.record();s.lev.append(ev)
   return out.to(x.dtype)
  if s.fused_pass:raise RuntimeError('NQ_CPP_HOOK: unexpected MoE input layout in a fused pass')
  xh=x.half().contiguous();rw=weights.half().contiguous();sel=ids.long().contiguous()
  out=m.prefill(xh,sel,rw) if len(x)>8 else m(xh,sel,rw)
  if not s.dummy:
   n=len(s.tokens)
   # Own the snapshot: routing buffers may be reused by the next layer.
   # IDs are <=287 and exact in float32; one packed D2H at finish avoids
   # three synchronous copies per layer on the eager serving thread.
   s.rows[L]=torch.cat((ids[:n].detach().float(),weights[:n].detach().float(),
                       x[:n].float().square().sum(-1,keepdim=True),
                       (m.table[sel[:n],0]==4).float(),(rw[:n]!=0).float()),dim=-1)
  return out.to(x.dtype)
 def check_hook(s,L,m,x,weights,ids,xh,rw,sel,row):
  n=len(s.tokens)
  ref=torch.cat((ids[:n].detach().float(),weights[:n].detach().float(),x[:n].float().square().sum(-1,keepdim=True),
                 (m.table[ids.long()[:n],0]==4).float(),(weights.half()[:n]!=0).float()),dim=-1)
  same=lambda a,b:bool(torch.equal(a,b))
  ok=same(xh,x.half())&same(rw,weights.half())&same(sel,ids.long())&same(row[:,:16],ref[:,:16])&same(row[:,17:],ref[:,17:])
  rel=float(((row[:,16]-ref[:,16]).abs()/ref[:,16].abs().clamp_min(1e-30)).max())
  print(json.dumps({'nq_cpp_hook_check':'layer','layer':L,'rows':n,'exact_fields':ok,'xn_max_rel':rel,'xn_bitwise':same(row[:,16],ref[:,16])}),flush=True)
  if not ok or rel>1e-5:raise RuntimeError(f'NQ_CPP_HOOK check failed L{L}: exact={ok} xn_max_rel={rel}')
 def finish(s):
  if s.dummy:return
  if (s.lwait>0 or s.lwait_free) and not s.batch.has_prefill:
   st=s.lwait_stats;st[3]+=1
   if st[3]%256==0:print(json.dumps({'nq_upgrade_wait':{'passes':st[3],'budget_ms':s.lwait*1e3,'free_k':s.lwait_free,'waits':st[0],'mean_ms_per_pass':st[1]*1e3/st[3],'budget_exhausted':st[2]}}),flush=True)
  if set(s.rows)!=set(s.layer_ids):raise RuntimeError('Incomplete target routing rows')
  if s.fused_pass:
   packed=s.rowbuf[:len(s.tokens)].cpu().numpy()
   if s.hook_check>0:s.hook_check-=1
  else:packed=torch.stack([s.rows[L] for L in s.layer_ids],1).cpu().numpy()
  s.routing_desired=np.take_along_axis(s.pool.wanted[None,:,:],packed[:,:,:8].astype(np.int64),axis=2)
  s.routing_salience=np.square(packed[:,:,8:16].astype(np.float64))*packed[:,:,16:17].astype(np.float64)
  s.routing_hot=packed[:,:,17:25].astype(bool);s.routing_active=packed[:,:,25:33].astype(bool)
  if s.early_stats is not None:
   s.early_passes+=1
   if s.early_passes%64==0:
    e=s.early_stats.cpu().numpy();out={}
    for ph,r in zip(('decode','prefill'),e):
     if r[0]==0:continue
     out[ph]=dict(selections=r[0],recall_at={k:r[1+i]/r[0] for i,k in enumerate((8,12,16))},cold_fraction=r[4]/r[0],
       cold_recall_at={k:r[5+i]/max(r[4],1) for i,k in enumerate((8,12,16))},cold_salience_share=r[9]/max(r[8],1e-30),
       cold_salience_recall_at={k:r[10+i]/max(r[9],1e-30) for i,k in enumerate((8,12,16))})
    print(json.dumps({'nq_cpp_early_router':out,'passes':s.early_passes}),flush=True)
  s.ledger.stage(s.positions,s.tokens,packed[:,:,:8].astype(np.int64),
                 packed[:,:,8:16].copy(),packed[:,:,16].copy())
 def host_copy(s,name,t):
  t=t.detach();key=(name,tuple(t.shape),t.dtype)
  if key not in s.pinned:s.pinned[key]=torch.empty(t.shape,dtype=t.dtype,pin_memory=True)
  h=s.pinned[key];h.copy_(t,non_blocking=True);return h
 def sampled(s,num_rejected,num_sampled,sampled_token_ids):
  if s.dummy:return
  if s.defer:
   if s.pending_sample is not None:raise RuntimeError('Previous sampler output was not committed')
   # Ordered after the rejection sampler on the current stream; no host sync here.
   host=(s.host_copy('rejected',num_rejected.reshape(-1)[:1]),s.host_copy('sampled',num_sampled.reshape(-1)[:1]),s.host_copy('tokens',sampled_token_ids))
   ev=torch.cuda.Event();ev.record();s.pending_sample=(host,ev,(s.batch.has_prefill,s.metric_phase,s.metric_skip,s.step_started));return
  s.commit_sampled(num_rejected,num_sampled,sampled_token_ids,(s.batch.has_prefill,s.metric_phase,s.metric_skip,s.step_started))
 def flush_sampled(s):
  if s.pending_sample is None:return
  (r,n,t),ev,ctx=s.pending_sample;s.pending_sample=None
  ev.synchronize();s.commit_sampled(r,n,t,ctx)
 def commit_sampled(s,num_rejected,num_sampled,sampled_token_ids,ctx):
  has_prefill,metric_phase,metric_skip,step_started=ctx
  rejected=int(num_rejected.detach().cpu().reshape(-1)[0])
  count=len(s.ledger.pending)-rejected
  if count<0:raise RuntimeError('Rejected count exceeds target rows')
  if s.rowlog is not None and not metric_skip and not has_prefill:s.log_rows(count,step_started)
  if not metric_skip:
   s.metrics.add(s.routing_hot,s.routing_active,count,metric_phase,desired=s.routing_desired,salience=s.routing_salience)
   if time.monotonic()-s.metrics.last_write>=2:
    s.metrics.io=s.executor.io_stats("routing_metrics")
    s.metrics.io.update(host_mapped_slots=s.executor.unified,mailbox_pending=len(s.executor.wait_apply))
    s.metrics.io["prefetch"]=s.prefetch.stats() if s.prefetch is not None else {"mode":"legacy"}
    s.metrics.export()
  rows=s.ledger.accept_before(s.ledger.committed_end+count)
  s.predictor.trace_phase=metric_phase
  emitted=int(num_sampled.detach().cpu().reshape(-1)[0])
  next_token=known_next_token(sampled_token_ids,emitted)
  s.pool.wanted=s.predictor.commit(rows,next_token=next_token)
  if s.prefetch is not None and not has_prefill:
   s.prefetch.observe_decode(count,time.monotonic()-step_started)
  s.dispatch()
  emitted=int(num_sampled.detach().cpu().reshape(-1)[0])
  if s.tps>0 and not has_prefill:s.pace_deadline=step_started+emitted/s.tps
def _log_rows(s,count,step_started):
 """NQ_DR_ROWLOG: one record of len(ROWLOG_FIELDS) float64 per executed row of this decode pass (host data only)."""
 hot=s.routing_hot&s.routing_active;des=s.routing_desired.astype(bool)&s.routing_active;sal=s.routing_salience
 n=len(hot);rec=np.empty((n,len(ROWLOG_FIELDS)),np.float64)
 rec[:,0]=s.metrics.requests;rec[:,1]=s.positions[:n];rec[:,2]=np.arange(n);rec[:,3]=n;rec[:,4]=count;rec[:,5]=np.arange(n)<count
 rec[:,6]=(sal*s.routing_active).sum((1,2));rec[:,7]=(sal*hot).sum((1,2));rec[:,8]=(sal*des).sum((1,2))
 rec[:,9]=s.routing_active.sum((1,2));rec[:,10]=hot.sum((1,2));rec[:,11]=des.sum((1,2));rec[:,12]=step_started
 s.rowlog.write(rec.tobytes());s.rowlog.flush()
Runtime.log_rows=_log_rows
RT=Runtime()
