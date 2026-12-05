"""Ergo port of nestquant sm120/serve/nq_lmpf_engine.py (origin/main 06fe27f): ERGO_LMPFW windowed layer-major prefill,
EngineCore side, full mode only (every prefill >= ERGO_LMPFW_MIN_NEW tokens; no budgeted mode). Original docstring:
NQ_LMPF (windowed layer-major 4-bit prefill), EngineCore side. Loaded by sitecustomize.py when NQ_LMPF=1 (chained
from nq_pb_engine.patch_scheduler when NQ_PREFILL_BORROW=1, so this wrapper is the INNER one and prefill-borrow sees
out.ergo_lmpfw). Patches vllm.v1.core.sched.scheduler.Scheduler.schedule.

Per schedule() call:
  pre   when the step will prefill exactly one text request with more than max_num_batched_tokens (mnbt) tokens left
        and at least ERGO_LMPFW_BUD_MIN of them: grant a window of w tokens by setting max_num_scheduled_tokens = w for
        this call (nwin = ceil(left / W), w = ceil(left / nwin), W = min(ERGO_LMPFW_WINDOW, every rank's ready-file W)) and
        max_num_running_reqs = max(1, len(running)) (no other request is admitted next to it). Restored after the call.
  post  annotates out.ergo_lmpfw = dict(m, rid, start, n, last, new, end, budget_s, mnbt) when one request is scheduled and it
        is prefilling: m = full (its uncached new tokens >= ERGO_LMPFW_MIN_NEW), bud (>= ERGO_LMPFW_BUD_MIN, budget > 0),
        plain (neither, but n > mnbt: the worker runs it as normal sub-chunks). Mode, new and budget are fixed at the
        request's first prefill step (new = prompt - cached). Otherwise out.ergo_lmpfw = None.
Every rank gets the same annotation, so every TP/DCP rank runs the same order.
Workers write /dev/shm/ergo_lmpfw_ready_<enginepid>_<starttime>_r<rank>.json (W, C, mnbt) once their ring and buffers fit;
until all ranks have, nothing is granted or annotated (bud single-step prompts need it too: all ranks agree).
Runtime knobs (re-read when the file's mtime changes): /dev/shm/ergo_lmpfw_min_new, /dev/shm/ergo_lmpfw_bud_min,
/dev/shm/ergo_lmpfw_budget_s; /dev/shm/ergo_lmpfw_off = off (no new grants or annotations).

HOLD (ERGO_LMPFW_HOLD=1, /dev/shm/ergo_lmpfw_hold): a window is also granted while other requests are RUNNING in decode
  (before: any second running request = no window, mixed ~790 tok/s chunks for the whole prefill). The decoding requests
  are skipped for that one schedule() call through vLLM's own per-request skip (Request.next_decode_eligible_step, the
  PP cadence gate: `current_step < next_decode_eligible_step` -> `continue`), restored right after the call. Waiting
  requests are already held during a grant (the window takes the whole token budget). A request is held for at most
  ERGO_LMPFW_HOLD_MAX_S (default 120 s) per long prefill; after that this prefill runs mixed (no window) to its end.
  Two prefilling requests at once -> no window (as before).

LOOKBACK (ERGO_PC_LOOKBACK, default 256 tokens, 0 = off): patches vllm.v1.core.kv_cache_coordinator.replay_boundaries.
  vLLM retains sliding-window (SWA 512) prefix-cache blocks only as 512-token tails ending at the replay boundaries
  (prompt end, prompt end - 1 - lookahead) and the request's shared-prefix junction (prefix_cache_retention_interval 0 =
  the default). The next turn hits at floor(d / 64) * 64 only if a tail ends exactly there (d = first token that
  differs from this prompt); when the next turn diverges a few tokens BEFORE this prompt's end (Anthropic clients: the
  volatile <total_tokens> line moved to the last message + the template tail = 24 tokens), it hits only if
  P mod 64 >= 24 (62.5%), else it falls back to the previous junction (the turn before). The patch adds boundaries
  P - 32, P - 64, ..., P - LOOKBACK, i.e. tails for every 64-aligned point in the prompt's last LOOKBACK tokens
  (extra cached SWA blocks per request: LOOKBACK / 32 = 8, evictable, not pinned)."""
import os,sys,json,time,logging,functools
ON=os.environ.get('ERGO_LMPFW','0')=='1'
OFF=os.environ.get('ERGO_LMPFW_OFF','/dev/shm/ergo_lmpfw_off')
WINDOW=int(os.environ.get('ERGO_LMPFW_WINDOW','65536'))
LOOKBACK=int(os.environ.get('ERGO_PC_LOOKBACK','256'))
LOOKBACK_STEP=int(os.environ.get('ERGO_PC_LOOKBACK_STEP','32'))
HOLD_MAX_S=float(os.environ.get('ERGO_LMPFW_HOLD_MAX_S','120'))
log=logging.getLogger('vllm.ergonq.lmpfw')   # child of vllm's logger; no vllm import at site time

class Knob:
    """env default, overridden by the first token of a /dev/shm file while it exists (re-parsed on mtime change)"""
    def __init__(s,env,dflt,path,typ):
        s.typ=typ;s.path=path;s.mt=None;s.fv=None
        try:s.dflt=typ(os.environ.get(env,'') or dflt)
        except ValueError:s.dflt=typ(dflt)
    def __call__(s):
        try:m=os.stat(s.path).st_mtime_ns
        except OSError:return s.dflt
        if m!=s.mt:
            try:s.fv=s.typ(open(s.path).read().split()[0]);s.mt=m
            except Exception:return s.dflt
        return s.fv
MIN_NEW=Knob('ERGO_LMPFW_MIN_NEW',2048,'/dev/shm/ergo_lmpfw_min_new',int)
HOLD=Knob('ERGO_LMPFW_HOLD','0','/dev/shm/ergo_lmpfw_hold',int)
BUD_MIN=Knob('ERGO_LMPFW_BUD_MIN',1<<40,'/dev/shm/ergo_lmpfw_bud_min',int)
BUDGET_S=Knob('ERGO_LMPFW_BUDGET_S',0.0,'/dev/shm/ergo_lmpfw_budget_s',float)

def boot_key(pid=None):
    """/dev/shm key of this boot: the engine-core pid + its start time (workers: their parent's), so a stale file of a
    previous boot with a reused pid never matches"""
    pid=os.getpid() if pid is None else pid
    st=open(f'/proc/{pid}/stat').read().rsplit(')',1)[1].split()[19]
    return f'{pid}_{st}'
def ready_path(key,rank):return f'/dev/shm/ergo_lmpfw_ready_{key}_r{rank}.json'

def windows(left,W,q=1):
    """(nwin, w): left tokens in nwin windows of <= W tokens, as even as possible, w rounded up to a multiple of q
    (q = mnbt: every window then splits into full mnbt chunks, so only the prompt's last chunk is short, as in prod
    chunked prefill; short chunks miss VLLM_GLM_RAW_KV_GATHER and take the per-layer NCCL path, ~3 s per deep window)"""
    nwin=max(1,-(-left//max(1,W)));w=-(-left//nwin)
    if q>1 and W%q==0:w=min(W,-(-w//q)*q)
    return nwin,w

def decide(new,min_new,bud_min,budget_s):
    """mode of a prefill with `new` uncached prompt tokens"""
    if new>=min_new:return 'full'
    if new>=bud_min and budget_s>0:return 'bud'
    return None

class State:
    def __init__(s,sched,key=None):
        s.dead=False;s.req={};s.saved=None;s.n=dict(grants=0,full=0,bud=0,plain=0,steps=0);s.warned=0
        s.mnbt=int(sched.max_num_scheduled_tokens)
        try:s.world=int(sched.vllm_config.parallel_config.world_size)
        except Exception:s.world=1
        try:s.key=key or boot_key()
        except Exception as e:log.warning('Ergo LMPFW: no boot key (%s), off',e);s.dead=True;s.key=''
        s.rd=None;s.rd_t=0.;s.held=[];s.hold_t={};s.nohold=None
        log.info('Ergo LMPFW: scheduler hook on (mnbt %d, world %d, window %d, min_new %d, bud_min %d, budget %.2f s, key %s)',
                 s.mnbt,s.world,WINDOW,MIN_NEW(),BUD_MIN(),BUDGET_S(),s.key)
    def ready(s):
        """min W over all ranks' ready files, or None while any rank is missing (re-checked at most every 2 s until all
        are there, then every 30 s: a rank that turns LMPF off removes its file)"""
        t=time.time()
        if s.rd is not None and t-s.rd_t<30.:return s.rd
        if s.rd is None and t-s.rd_t<2.:return None
        s.rd_t=t;W=WINDOW
        for r in range(s.world):
            try:d=json.load(open(ready_path(s.key,r)))
            except (OSError,ValueError):s.rd=None;return None
            W=min(W,int(d.get('W',W)))
        s.rd=W;return W
    def candidate(s,sched):
        """(request, tokens left, decoding running requests to hold) the next schedule() will prefill alone, or None"""
        rs=sched.running
        pf=[r for r in rs if r.num_computed_tokens<r.num_prompt_tokens]
        if len(pf)>1:return None
        hold=bool(HOLD())
        if pf:
            r=pf[0];held=[x for x in rs if x is not r]
        else:
            r=None;held=list(rs)
        if held and not hold:return None
        if r is None:
            if not (sched.waiting or getattr(sched,'skipped_waiting',None)):return None
            try:q=sched._select_waiting_queue_for_scheduling()
            except Exception:q=sched.waiting or None
            if q is None:return None
            r=q.peek_request()
            if getattr(r.status,'name','') not in ('WAITING','PREEMPTED'):return None
        if r.has_encoder_inputs or getattr(r,'lora_request',None) is not None:return None
        if getattr(r,'pooling_params',None) is not None:return None
        if held:
            if any(not hasattr(x,'next_decode_eligible_step') for x in held):return None
            if s.nohold==r.request_id:return None
            t=time.time()
            for x in held:
                if t-s.hold_t.setdefault(x.request_id,t)>HOLD_MAX_S:
                    s.nohold=r.request_id;s.n['hold_expired']=s.n.get('hold_expired',0)+1
                    log.info('Ergo LMPFW: %s held > %.0f s, %s prefills mixed from here',x.request_id,HOLD_MAX_S,r.request_id)
                    return None
        return r,r.num_tokens-r.num_computed_tokens,held
    def pre(s,sched):
        s.saved=None
        if s.dead or not ON or os.path.exists(OFF):return
        c=s.candidate(sched)
        if c is None:s.hold_t.clear();return
        r,left,held=c
        if left<=s.mnbt:return                       # (the port had "or left<BUD_MIN()": BUD_MIN = 2^40 with bud off -> no grant ever)
        st=s.req.get(r.request_id)
        if st is not None and st['m'] not in ('full','bud'):return
        if st is None and decide(r.num_tokens-r.num_computed_tokens,MIN_NEW(),BUD_MIN(),BUDGET_S()) is None:return
        W=s.ready()
        if W is None:
            if s.warned<3:s.warned+=1;log.warning('Ergo LMPFW: worker ready files missing (%s), no window',s.key)
            return
        _,w=windows(left,max(W,s.mnbt),s.mnbt)
        if w<=s.mnbt:return
        w=s.kv_cap(sched,r,w)
        if w<=s.mnbt:return
        # this vLLM also caps a step by input_budget = scheduler_config.max_num_batched_tokens - draft slots
        sc=sched.scheduler_config;spec=sched.vllm_config.speculative_config
        ds=int(getattr(spec,'max_num_new_slots_for_drafting',0) or 0) if spec is not None else 0
        s.saved=(sched.max_num_scheduled_tokens,sched.max_num_running_reqs,sc.max_num_batched_tokens)
        # room for exactly the running requests (+ r itself when it is still waiting: it may sit next to held decodes)
        nrun=len(sched.running)+(0 if any(x is r for x in sched.running) else 1)
        sched.max_num_scheduled_tokens=w;sched.max_num_running_reqs=max(1,nrun);s.n['grants']+=1
        sc.max_num_batched_tokens=max(sc.max_num_batched_tokens,w+ds)
        if held:
            # skip the decoding requests for this call only (schedule() increments current_step first)
            s.held=[(x,x.next_decode_eligible_step) for x in held]
            for x in held:x.next_decode_eligible_step=max(x.next_decode_eligible_step,sched.current_step+2)
            s.n['held_steps']=s.n.get('held_steps',0)+1
        else:s.hold_t.clear()
    def kv_cap(s,sched,r,w):
        """largest w' <= w (steps of mnbt) whose KV slots fit the free blocks of every pool: sliding-window layers (Ergo
        SWA 512) and the DSpark draft's SWA layers hold KV for every token of the step, so a window needs w tokens of
        their blocks (prod chunks need mnbt); near 1M the shared pool has only ~mnbt of slack and a too-large grant
        would self-preempt the request (= recompute from scratch). A running request's out-of-window blocks are freed
        first (what allocate_slots does anyway); a waiting one is probed under a dummy id (no prefix hits assumed:
        conservative). Any error -> mnbt (no window)."""
        km=sched.kv_cache_manager;co=km.coordinator;probe='__ergo_lmpfw_probe__'
        run=r.request_id in co.single_type_managers[0].req_to_blocks
        rid=r.request_id if run else probe;comp=r.num_computed_tokens
        la=int(getattr(sched,'num_lookahead_tokens',0) or 0)
        try:
            if run:co.remove_skipped_blocks(rid,max(0,comp-int(getattr(r,'num_in_flight_tokens',0) or 0)),num_prompt_tokens=r.num_prompt_tokens)
            def fits(x):
                nm=comp+x
                need=co.get_num_blocks_to_allocate_by_pool(request_id=rid,num_tokens=min(nm+la,km.max_model_len),
                    new_computed_blocks=km.empty_kv_cache_blocks.blocks,num_encoder_tokens=0,total_computed_tokens=comp,
                    num_local_computed_tokens=comp,num_tokens_main_model=nm,prefill_end=max(r.num_prompt_tokens,r.num_tokens-1))
                return km._fits_free_blocks(need,False)
            w0=w
            while w>s.mnbt and not fits(w):w-=s.mnbt
            if w<w0:
                s.n['kv_capped']=s.n.get('kv_capped',0)+1
                if s.n['kv_capped']<=5 or s.n['kv_capped']%100==0:log.info('Ergo LMPFW: window %d -> %d (KV blocks, %s at %d)',w0,w,r.request_id,comp)
            return w
        except Exception:
            if s.warned<6:s.warned+=1;log.exception('Ergo LMPFW: KV capacity check failed, no window')
            return s.mnbt
        finally:
            if not run:
                for m in co.single_type_managers:
                    d=getattr(m,'req_to_blocks',None)
                    if d is not None:d.pop(probe,None)
    def restore(s,sched):
        for x,v in s.held:x.next_decode_eligible_step=v
        s.held=[]
        if s.saved is not None:
            sched.max_num_scheduled_tokens,sched.max_num_running_reqs,sched.scheduler_config.max_num_batched_tokens=s.saved;s.saved=None
    def post(s,sched,out):
        out.ergo_lmpfw=None
        nst=out.num_scheduled_tokens
        if len(nst)!=1:return
        (rid,ns),=nst.items()
        if ns<=0:return
        r=sched.requests.get(rid)
        if r is None:return
        before=r.num_computed_tokens-ns
        if before>=r.num_prompt_tokens:return
        if out.scheduled_spec_decode_tokens:return
        st=s.req.get(rid)
        if st is None:
            if s.dead or not ON or os.path.exists(OFF) or r.has_encoder_inputs or s.ready() is None:m=None
            else:m=decide(r.num_prompt_tokens-before,MIN_NEW(),BUD_MIN(),BUDGET_S())
            st=s.req[rid]=dict(m=m,new=r.num_prompt_tokens-before,b=BUDGET_S(),t=time.time())
            if len(s.req)>256:
                for k in sorted(s.req,key=lambda k:s.req[k]['t'])[:128]:s.req.pop(k,None)
        m=st['m']
        if m is None or r.has_encoder_inputs:
            if ns<=s.mnbt:return
            m='plain'
        s.n['steps']+=1;s.n[m]+=1
        out.ergo_lmpfw=dict(m=m,rid=rid,start=before,n=ns,last=before+ns>=r.num_prompt_tokens,new=st['new'],end=r.num_prompt_tokens,budget_s=st['b'],mnbt=s.mnbt)

_ST={}
def _state(sched):
    st=_ST.get(id(sched))
    if st is None:st=_ST[id(sched)]=State(sched)
    return st

def patch_scheduler(mod):
    C=mod.Scheduler
    if getattr(C,'_nq_lmpf',False):return
    s0=C.schedule
    @functools.wraps(s0)
    def schedule(self,*a,**k):
        st=None
        try:st=_state(self);st.pre(self)
        except Exception:
            log.exception('Ergo LMPFW: scheduler pre hook failed, off')
            if st is not None:st.restore(self);st.dead=True
        try:out=s0(self,*a,**k)
        finally:
            if st is not None:st.restore(self)
        try:
            if st is not None:st.post(self,out)
            else:out.ergo_lmpfw=None
        except Exception:
            log.exception('Ergo LMPFW: scheduler post hook failed, off')
            if st is not None:st.dead=True
            n=max(out.num_scheduled_tokens.values(),default=0)
            out.ergo_lmpfw=dict(m='plain',rid=next(iter(out.num_scheduled_tokens)),start=-1,n=n,last=False,new=0,end=0,budget_s=0.,mnbt=st.mnbt if st else n) \
                if st is not None and n>st.mnbt and len(out.num_scheduled_tokens)==1 else None
        return out
    C.schedule=schedule;C._nq_lmpf=True
    log.info('Ergo LMPFW: Scheduler.schedule patched')

def lookback_boundaries(f0,R=None,step=None):
    """replay_boundaries wrapper: the stock boundaries + P - step, P - 2 step, ... >= P - R (see LOOKBACK above)"""
    R=LOOKBACK if R is None else R;step=LOOKBACK_STEP if step is None else step
    @functools.wraps(f0)
    def replay_boundaries(num_prompt_tokens,num_hash_lookahead_tokens=0,*a,**k):
        b=tuple(f0(num_prompt_tokens,num_hash_lookahead_tokens,*a,**k))
        lo=max(step,num_prompt_tokens-R)
        return b+tuple(range(num_prompt_tokens-step,lo-1,-step))
    replay_boundaries._ergo_lookback=(R,step)
    return replay_boundaries

def patch_coordinator(mod):
    if LOOKBACK<=0 or getattr(mod.replay_boundaries,'_ergo_lookback',None):return
    mod.replay_boundaries=lookback_boundaries(mod.replay_boundaries)
    log.info('Ergo pcache: SWA replay-boundary lookback %d tokens (step %d)',LOOKBACK,LOOKBACK_STEP)

_TARGETS={'vllm.v1.core.sched.scheduler':patch_scheduler,'vllm.v1.core.kv_cache_coordinator':patch_coordinator}

class _Finder:
    """meta-path hook: run the patch right after the target module executes (no early vllm import)"""
    def find_spec(self,name,path=None,target=None):
        if name not in _TARGETS:return None
        for f in sys.meta_path:
            if f is self or not hasattr(f,'find_spec'):continue
            spec=f.find_spec(name,path,target)
            if spec is not None:break
        else:return None
        ld=spec.loader;ex0=ld.exec_module
        def exec_module(m,_ex0=ex0,_n=name):
            _ex0(m)
            try:_TARGETS[_n](m)
            except Exception:log.exception('Ergo LMPFW: patch of %s failed',_n)
        try:ld.exec_module=exec_module
        except Exception:return None
        return spec

def install():
    """standalone install (prefill-borrow off); with NQ_PREFILL_BORROW=1 nq_pb_engine.patch_scheduler chains us"""
    if not ON:return
    if LOOKBACK<=0:_TARGETS.pop('vllm.v1.core.kv_cache_coordinator',None)
    for n,f in _TARGETS.items():
        if n in sys.modules:f(sys.modules[n])
    if not any(isinstance(f,_Finder) for f in sys.meta_path):sys.meta_path.insert(0,_Finder())
