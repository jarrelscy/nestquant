"""NestQuant 1.75/4 experts for Inkling-2-Small in vLLM (TP2, SM120). Imported by the patched inkling2/moe.py when
INK2_NQ is set (= artifact root, e.g. /nqart).

Per worker process (one TP rank, rank r owns half of every expert's intermediate dim, all 384 experts):
  - every expert resident at L2: base + var + d4 + scales + low-rank planes, built at load time from the rank's
    layers/L{L}/tp{r}.safetensors (base planes read with pread, repacked on the GPU by nqrepack.cu)
  - a slot pool of level-4 residual planes (gu.p4 | dn.p4); a hot expert's table row points into its slot
  - hot set: INK2_HOT=static (top-64 of the routing prior) or float (serving/predictor HotSetPredictor, refreshed every
    16 tokens per stream); swaps run on a host thread + side stream, table rows change only through the Mailbox
  - forward: router in torch (sigmoid + bias top-8, renormalised x route_scale), NQ kernel (<= 8 tokens per call,
    >= INK2_PF_MIN tokens the grouped prefill path), bf16 combine, all-reduce
Both ranks see the same routing, so they make the same hot-set decisions without talking to each other.
Env: INK2_NQ (artifact root), INK2_HOT (float | static, default float), INK2_NHOT (64), INK2_SPARE (slots beyond
NHOT*48, default 48), INK2_PF_MIN (384), INK2_IO_THREADS (8), NQ_HOME (repo, default /nq), NQ_PRED (net | ema: salience EMA half-life 4, no network)."""
import os,types,sys,json,time,struct,threading,queue,logging
import numpy as np,torch
NQ_HOME=os.environ.get('NQ_HOME','/nq')
for _p in (NQ_HOME+'/sm120',NQ_HOME+'/threads/12-reference-encoder'):
    if _p not in sys.path:sys.path.insert(0,_p)
try:
    from vllm.logger import init_logger;log=init_logger('vllm.ink2nq')
except Exception:log=logging.getLogger('ink2nq')

NL,NE,TOPK,BMAX,BLOCK=48,384,8,8,16
CFG_GU=[None,[1,8,4],[1,8,6],[1,8,6],[1,8,6],[1,8,6],[1,8,6],[1,8,12],[1,8,12]]
# down K = I = 1152 = 9 x 128 per rank, so nst must divide 9 (gate/up K = 4608 = 36 x 128)
CFG_DN=[None]+[[1,8,3]]*8
PF_MIN=int(os.environ.get('INK2_PF_MIN','384'))
PROJ=('gate','up','down')

def _stack_limit(need=2048):
    """the NQ decode kernels use > 1 KB stack per thread; raise the limit before vLLM fills the GPU"""
    import ctypes,glob
    lib=None
    for n in ('libcudart.so.13','libcudart.so.12','libcudart.so'):
        try:lib=ctypes.CDLL(n);break
        except OSError:pass
    if lib is None:lib=ctypes.CDLL(glob.glob(os.path.dirname(torch.__file__)+'/../nvidia/cu*/lib/libcudart.so*')[0])
    v=ctypes.c_size_t();lib.cudaDeviceGetLimit(ctypes.byref(v),0)
    if v.value<need:assert lib.cudaDeviceSetLimit(0,ctypes.c_size_t(need))==0

class STFile:
    """tensor index of one tp{r}.safetensors: name -> (absolute offset, bytes, dtype, shape)"""
    DT={'U8':np.uint8,'I32':np.int32,'F16':np.float16}
    def __init__(s,path):
        s.path=path
        with open(path,'rb') as f:n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
        h.pop('__metadata__',None);base=8+n
        s.t={k:(base+v['data_offsets'][0],v['data_offsets'][1]-v['data_offsets'][0],v['dtype'],v['shape']) for k,v in h.items()}
        s.fd=os.open(path,os.O_RDONLY)
    def read_into(s,name,buf):
        """pread tensor `name` into the uint8 numpy view `buf` (exact size)"""
        o,n,_,_=s.t[name];mv=memoryview(buf);k=0
        while k<n:
            r=os.preadv(s.fd,[mv[k:n]],o+k);assert r>0,(s.path,name);k+=r
    def get(s,name):
        o,n,dt,sh=s.t[name];b=np.empty(n,np.uint8);s.read_into(name,b);return torch.from_numpy(b.view(s.DT[dt]).reshape(sh))

def _inv(m,dev):
    """kernel record order: source unit of kernel unit j (nqload.repack)"""
    import nq_decode as D
    order,_=D.unit_order(m['tk'],m['tn'],m['shard_axis'],'cpu',m.get('nsh'))
    a,c=order//m['tn'],order%m['tn'];rec=torch.empty_like(order);rec[:]=c*m['tk']+a
    return torch.argsort(rec).to(torch.int32).to(dev)

class Layer:
    """All 384 experts of one layer at L2 for this rank + the moe.MoELayer table and Mailbox."""
    def __init__(s,root,L,rank,dev,pool):
        from moe import MoELayer,Mailbox,RK_OF,rbits
        import nqload as NQ
        s.L,s.dev=L,dev;d=NQ.layer_dir(root,L);man=json.load(open(f'{d}/manifest.json'));tp=NQ.nshards(man)
        assert tp==2 and NQ.had_width(man)==128,(tp,NQ.had_width(man))
        s.f=STFile(f'{d}/tp{rank}.safetensors')
        pm={}
        for pn in PROJ:
            m=dict(man['proj_meta'][pn])
            if pn=='down':m.update(k=m['k']//tp,tk=m['tk']//tp)
            else:m.update(n=m['n']//tp,tn=m['tn']//tp)
            m['nsh']=1                                    # one TP shard: unit order = (strip, chunk)
            assert m['res_rule']['kind']=='uniform' and m['base_var']=='sign' and m.get('lr',{'r':0})['r']<=4,m   # some layers have no down low-rank
            pm[pn]=m
        s.H,s.I=pm['down']['n'],pm['down']['k']
        rk={pn:RK_OF[float(pm[pn]['res_rule']['K'])] for pn in PROJ};bk={pn:RK_OF[float(pm[pn]['base_K'])] for pn in PROJ}
        assert rk['gate']==rk['up'] and bk['gate']==bk['up']
        s.rk_gu,s.rk_dn,s.bk_gu,s.bk_dn=rk['gate'],rk['down'],bk['gate'],bk['down']
        s.U=pm['gate']['tk']*pm['gate']['tn'];assert s.U==pm['down']['tk']*pm['down']['tn']
        s.nrec=s.U*32;s.bb_gu,s.bb_dn=rbits(s.bk_gu),rbits(s.bk_dn);s.rb_gu,s.rb_dn=rbits(s.rk_gu),rbits(s.rk_dn)
        s.inv={'gate':_inv(pm['gate'],dev),'down':_inv(pm['down'],dev)};s.inv['up']=s.inv['gate']
        s.pm=pm;s.M=MoELayer(NE,s.H,s.I,Bmax=BMAX,dev=dev);s.MB=Mailbox(s.M);s.pool=pool
        s.build(pool.rp)
        s.slot=[None]*NE                                  # slot index of a level-4 expert
    def build(s,RP):
        """resident L2 planes of all experts; RP = pinned staging [3, NE, base bytes] uint8"""
        f,dev,U,E=s.f,s.dev,s.U,NE
        nb=s.nrec*s.bb_gu//8;assert RP.shape[2]>=nb
        rp=RP[:,:,:nb];rpn=rp.numpy()
        jobs=[(f'E{e}.{pn}.base',rpn[i,e]) for i,pn in enumerate(PROJ) for e in range(E)]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(int(os.environ.get('INK2_IO_THREADS','8'))) as ex:list(ex.map(lambda j:f.read_into(*j),jobs))
        R=nqr()
        s.gu_base=torch.zeros(E,R.packed_bytes(2*s.nrec,s.bb_gu),dtype=torch.uint8,device=dev)
        s.dn_base=torch.zeros(E,R.packed_bytes(s.nrec,s.bb_dn),dtype=torch.uint8,device=dev)
        for i,pn in enumerate(PROJ):
            src=rp[i].to(dev,non_blocking=False)
            if pn=='down':R.repack(src,s.inv[pn],s.nrec,s.bb_dn,s.dn_base,s.nrec,0)
            else:R.repack(src,s.inv[pn],s.nrec,s.bb_gu,s.gu_base,2*s.nrec,0 if pn=='gate' else s.nrec)
            del src
        g=lambda n:torch.stack([f.get(f'E{e}.{n}') for e in range(E)])
        var=lambda pn:((g(f'{pn}.var').to(dev).long().view(E,U,8)[:,s.inv[pn].long()]&1)<<torch.arange(8,device=dev)).sum(2).to(torch.uint8)
        s.gu_var=torch.cat([var('gate'),var('up')],1).contiguous();s.dn_var=var('down').contiguous()
        d4=lambda pn:(g(f'{pn}.word').to(dev).long()[:,s.inv[pn].long()]&0xFFFF).to(torch.int32)
        s.gu_d4=torch.cat([d4('gate'),d4('up')],1).contiguous();s.dn_d4=d4('down').contiguous()
        h=lambda n:g(n).reshape(E,-1).half()
        s.sc={lv:torch.cat([h(f'gate.suh{lv}'),h(f'gate.svh{lv}'),h(f'up.svh{lv}'),h(f'down.suh{lv}'),h(f'down.svh{lv}'),
                            h(f'up.suh{lv}')],1).contiguous().to(dev) for lv in (2,4)}
        # low-rank planes: the rank r (0-4) differs per expert and projection, so lr / lr4 are ragged (flat + offsets)
        r=lambda e,pn:f.t[f'E{e}.{pn}.lrV'][3][0] if f'E{e}.{pn}.lrV' in f.t else 0
        s.rg=torch.tensor([r(e,'gate') for e in range(E)]);s.rd=torch.tensor([r(e,'down') for e in range(E)])
        assert int(s.rg.max())<=4 and int(s.rd.max())<=4 and all(f'E{e}.up.lrV' not in f.t for e in range(E))
        L2,L4=[],[]
        for e in range(E):
            t=lambda n:f.get(f'E{e}.{n}').reshape(-1).half()
            a2,a4=[],[]
            if s.rg[e]:a2+=[t('gate.lrV'),t('gate.lrU2'),t('up.lrU2')];a4+=[t('gate.lrU4'),t('up.lrU4')]
            if s.rd[e]:a2+=[t('down.lrV'),t('down.lrU2')];a4+=[t('down.lrU4')]
            L2.append(torch.cat(a2) if a2 else torch.zeros(0,dtype=torch.half));L4.append(torch.cat(a4) if a4 else torch.zeros(0,dtype=torch.half))
            assert L2[-1].numel()==s.rg[e]*(s.H+2*s.I)+s.rd[e]*(s.I+s.H) and L4[-1].numel()==s.rg[e]*2*s.I+s.rd[e]*s.H
        off=lambda Ls:torch.tensor([0]+[x.numel() for x in Ls]).cumsum(0)[:-1]
        s.lr_off,s.lr4_off=off(L2),off(L4)
        s.lr=torch.cat(L2+[torch.zeros(8,dtype=torch.half)]).to(dev);s.lr4=torch.cat(L4+[torch.zeros(8,dtype=torch.half)]).to(dev)
        # raw p4 locations for streaming (pread order gate, up, down into one staging buffer)
        s.p4src=[[f.t[f'E{e}.{pn}.p4'][:2] for pn in PROJ] for e in range(E)]
        s.rows2=s.rows(2);M=s.M;M.table.copy_(s.rows2.to(dev))
        torch.cuda.synchronize(dev)
    def rows(s,level,slot_ptr=None,e=None):
        """table rows [NE or 1, TBL_W] int64 (moe.entry layout)"""
        from moe import TBL_W
        es=torch.arange(NE) if e is None else torch.tensor([e]);n=len(es)
        r=torch.zeros(n,TBL_W,dtype=torch.int64)
        p=lambda t:t.data_ptr()+es*t.stride(0)*t.element_size()
        r[:,0]=level;r[:,1]=p(s.gu_base);r[:,5]=p(s.dn_base)
        r[:,9]=p(s.sc[level]);r[:,10]=s.rk_gu;r[:,11]=s.rk_dn;r[:,12]=p(s.gu_var);r[:,13]=p(s.dn_var)
        r[:,14]=s.lr.data_ptr()+2*s.lr_off[es];r[:,15]=s.lr4.data_ptr()+2*s.lr4_off[es];r[:,16]=s.rg[es];r[:,17]=s.rd[es];r[:,18]=0;r[:,19]=s.bk_gu|s.bk_dn<<8
        if level==4:
            r[:,2]=slot_ptr;r[:,3]=p(s.gu_d4);r[:,6]=slot_ptr+SlotPool.DN_OFF;r[:,7]=p(s.dn_d4)
        return r

_R=[None]
def nqr():
    if _R[0] is None:
        from build import get_repack;_R[0]=get_repack()
    return _R[0]

class SlotPool:
    """level-4 slots: gu.p4 (2*nrec records at rbits(rk_gu)) | dn.p4 (nrec at rbits(rk_dn)), 256 B aligned"""
    GU=2985984;DN_OFF=2985984;DN=1700356;BYTES=(2985984+1700356+255)//256*256
    RAW=1492992*2+1700352
    def __init__(s,n,dev):
        s.n,s.dev=n,dev
        s.buf=torch.empty(n,s.BYTES,dtype=torch.uint8,device=dev);s.free=list(range(n))
        s.rp=None
    def ptr(s,i):return s.buf.data_ptr()+i*s.BYTES

class Streamer:
    """host thread: promote (pread raw p4 -> pinned -> H2D -> repack -> mailbox L4 row) and demote (mailbox L2 row,
    slot back to the pool once the layer has applied it)"""
    def __init__(s,rt,nbuf=8):
        s.rt=rt;dev=rt.dev;s.q=queue.Queue();s.st=torch.cuda.Stream(dev)
        s.hb=[torch.empty(SlotPool.RAW,dtype=torch.uint8,device='cpu').pin_memory() for _ in range(nbuf)]
        s.gb=[torch.empty(SlotPool.RAW,dtype=torch.uint8,device=dev) for _ in range(nbuf)]
        s.ev=[None]*nbuf;s.pend=[];s.busy=False;s.stats=dict(ups=0,downs=0,bytes=0,t=0.)
        from concurrent.futures import ThreadPoolExecutor
        s.io=ThreadPoolExecutor(int(os.environ.get('INK2_IO_THREADS','8')))
        s.th=threading.Thread(target=s.loop,name='ink2-stream',daemon=True);s.th.start()
    def submit(s,ups,downs):s.q.put((ups,downs))
    def idle(s):return s.q.empty() and not s.busy
    def _reap(s):
        """slots of applied demotions back to the pool"""
        P=s.rt.pool;keep=[]
        for L,e,i in s.pend:
            if s.rt.lay[L].MB.done(e):P.free.append(i)
            else:keep.append((L,e,i))
        s.pend=keep
    def loop(s):
        torch.cuda.set_device(s.rt.dev)
        while True:
            ups,downs=s.q.get();s.busy=True
            while _WARM[0]:time.sleep(0.05)               # no CUDA work from this thread while vLLM captures graphs
            t=time.time()
            try:s.run(ups,downs)
            except Exception:log.exception('ink2 streamer failed')
            s.stats['t']+=time.time()-t;s.busy=False
    def run(s,ups,downs):
        rt=s.rt;P=rt.pool
        for L,e in downs:
            ly=rt.lay[L];i=ly.slot[e]
            if i is None:continue
            while not ly.MB.done(e):time.sleep(0.0005)
            ly.MB.post(e,ly.rows2[e],s.st);ly.slot[e]=None;s.pend.append((L,e,i));s.stats['downs']+=1
        s.st.synchronize()
        ups=[(L,e) for L,e in ups if rt.lay[L].slot[e] is None]
        nb=len(s.hb);R=nqr()
        def fetch(k,L,e):
            ly=rt.lay[L];hb=s.hb[k].numpy();o=0
            for off,n in ly.p4src[e]:
                mv=memoryview(hb)[o:o+n];r=0
                while r<n:
                    m=os.preadv(ly.f.fd,[mv[r:]],off+r);assert m>0;r+=m
                o+=n
        for b0 in range(0,len(ups),nb):
            grp=ups[b0:b0+nb]
            for k in range(len(grp)):
                if s.ev[k] is not None:s.ev[k].synchronize()   # staging buffer k free again
            list(s.io.map(lambda a:fetch(*a),[(k,L,e) for k,(L,e) in enumerate(grp)]))
            for k,(L,e) in enumerate(grp):
                while not P.free:
                    s._reap()
                    if not P.free:time.sleep(0.001)
                i=P.free.pop();ly=rt.lay[L]
                while not ly.MB.done(e):time.sleep(0.0005)
                slot=P.buf[i];g=s.gb[k]
                with torch.cuda.stream(s.st):
                    g.copy_(s.hb[k],non_blocking=True)
                    slot[SlotPool.DN_OFF:SlotPool.DN_OFF+SlotPool.DN].zero_()
                    G=1492992;n2=ly.nrec
                    R.repack(g[:G],ly.inv['gate'],n2,ly.rb_gu,slot[:SlotPool.GU],2*n2,0)
                    R.repack(g[G:2*G],ly.inv['up'],n2,ly.rb_gu,slot[:SlotPool.GU],2*n2,n2)
                    R.repack(g[2*G:],ly.inv['down'],n2,ly.rb_dn,slot[SlotPool.DN_OFF:SlotPool.DN_OFF+SlotPool.DN],n2,0)
                    ev=torch.cuda.Event();ev.record(s.st);s.ev[k]=ev
                ly.MB.post(e,ly.rows(4,P.ptr(i),e)[0],s.st);ly.slot[e]=i
                s.stats['ups']+=1;s.stats['bytes']+=SlotPool.RAW
        s.st.synchronize();s._reap()
        for ly in rt.lay.values():ly.MB.pins.clear()

class Runtime:
    def __init__(s):
        s.lay={};s.dev=None;s.pool=None;s.X=None;s.P=None;s.mode=os.environ.get('INK2_HOT','float')
        s.nhot=int(os.environ.get('INK2_NHOT','64'));s.lock=threading.Lock()
        s.tok=0.;s.started=False;s.nblk=0;s.hot=None;s.swaps=0
    def add_layer(s,L,rank,dev):
        with torch.device('cpu'):s._add_layer(L,rank,dev)   # model init runs under a cuda default device; NQ code
                                                             # gives devices explicitly and pins bare host tensors
    def _add_layer(s,L,rank,dev):
        if not s.lay:
            _stack_limit();s.dev=dev;s.rank=rank
            nslot=s.nhot*NL+int(os.environ.get('INK2_SPARE','48'))
            s.pool=SlotPool(nslot,dev)
            s.pool.rp=torch.empty(3,NE,1161216,dtype=torch.uint8,device='cpu').pin_memory()
            s.cnt=torch.zeros(NL,NE,dtype=torch.float32,device=dev);s.sal=torch.zeros(NL,NE,dtype=torch.float32,device=dev)
            s.ones=torch.ones(2*BMAX*TOPK,dtype=torch.float32,device=dev)
            s.pfb=torch.zeros(2,NL,64,NE,dtype=torch.float32,device=dev);s.pfn=0
            log.info('ink2 NQ rank %d: %d slots (%.1f GiB)',rank,nslot,nslot*SlotPool.BYTES/2**30)
        t=time.time();s.lay[L]=Layer(os.environ['INK2_NQ'],L,rank,dev,s.pool)
        log.info('ink2 NQ L%d rank %d: L2 resident in %.1fs',L,rank,time.time()-t)
        if len(s.lay)==NL:s.start()
    def start(s):
        s.pool.rp=None
        sys.path.insert(0,os.environ['INK2_NQ']+'/serving/predictor')
        import predictor as PRD
        s.P=PRD.HotSetPredictor(os.environ['INK2_NQ']+'/serving/predictor',H=s.nhot,device=s.dev)
        if os.environ.get('NQ_PRED','net')=='ema':s.P.end_block=types.MethodType(_ema_end_block,s.P)
        s.X=Streamer(s);hot=s.P.hot.cpu().numpy();s.hot=hot.copy();s.hot0=hot.copy()
        s.hit=np.zeros(4)                                  # decode activations: total, in current hot set, static-64, oracle
        t=time.time();s.X.run([(L,int(e)) for L in range(NL) for e in np.nonzero(hot[L])[0]],[])
        log.info('ink2 NQ rank %d: initial hot set (%s, %d/layer) at L4 in %.1fs',s.rank,s.mode,s.nhot,time.time()-t)
        torch.cuda.synchronize(s.dev)
    # ---- predictor (host side, called after every engine step) ----
    def on_step(s,ntok,nreq,new_req):
        if s.P is None:return
        if new_req and s.mode=='float' and os.environ.get('INK2_PRED_RESET','1')=='1':
            hot=s.P.hot;s.P.reset();s.P.hot=hot
        if s.pfn:                                          # prefill blocks recorded by the forward
            for b in range(s.pfn):s._end(s.pfb[0,:,b],s.pfb[1,:,b],1.,dec=False)
            s.pfn=0;s.cnt.zero_();s.sal.zero_();s.tok=0.;return
        s.tok+=ntok/max(nreq,1)
        if s.tok>=BLOCK:
            f=BLOCK/(s.tok*max(nreq,1));s._end(s.cnt,s.sal,f);s.cnt.zero_();s.sal.zero_();s.tok=0.
    def _end(s,cnt,sal,f,dec=True):
        if dec:
            c=cnt.cpu().numpy();s.hit+=[c.sum(),(c*s.hot).sum(),(c*s.hot0).sum(),np.sort(c,1)[:,-s.nhot:].sum()]
            if s.nblk%50==0 and s.hit[0]:
                h=100*s.hit/s.hit[0];log.info('ink2 hot-hit %% of decode activations: float %.1f static %.1f oracle %.1f (%d blk, %d swaps)',h[1],h[2],h[3],s.nblk,s.swaps)
        s.nblk+=1
        if s.mode!='float':return                         # static: hit tally only
        hot=s.P.end_block(cnt*f,sal*f).cpu().numpy()
        ups=[(L,int(e)) for L,e in zip(*np.nonzero(hot&~s.hot))];downs=[(L,int(e)) for L,e in zip(*np.nonzero(~hot&s.hot))]
        s.hot=hot
        if ups or downs:s.X.submit(ups,downs);s.swaps+=len(ups)

@torch.no_grad()
def _ema_end_block(P,cnt=None,sal=None):
    """NQ_PRED=ema: rank by the salience EMA at half-life 4 blocks (no network); same hysteresis bonus as the
    network, prior x 1e-6 only breaks ties among experts with no history"""
    sal=(P.sal if sal is None else sal.float())/P.mL[:,None];a=0.5**0.25
    P.em_s[1]=a*P.em_s[1]+(1-a)*sal
    S=(P.em_s[1]+1e-6*P.prior.exp())*torch.where(P.hot,1.0+P.hm,1.0)
    P.hot=torch.zeros_like(P.hot);P.hot.scatter_(1,torch.topk(S,P.H,dim=1).indices,True)
    P.pos+=1;P.cnt.zero_();P.sal.zero_()
    return P.hot

RT=Runtime()

def router(x,weight,bias,route_scale):
    """x bf16 [T,H] -> ids int64 [T,8], weights fp32 [T,8] (ops/moe.py routing: sigmoid + bias selection, ties to the
    lower id, weights renormalised over the selected sigmoids x route_scale)"""
    try:logits=torch.mm(x,weight.t(),out_dtype=torch.float32)
    except (TypeError,RuntimeError):logits=torch.nn.functional.linear(x.float(),weight.float())
    sel=torch.sigmoid(logits)+bias
    ids=torch.topk(sel,TOPK,dim=1,sorted=False).indices
    ls=torch.nn.functional.logsigmoid(logits.gather(1,ids))
    return ids,torch.softmax(ls,1)*route_scale

_WARM=[False]                                         # True while vLLM warms up / captures graphs
def forward(L,x,weight,bias,route_scale):
    """bf16 [T,H] -> this rank's fp32 partial [T,H] of the MoE output"""
    ly=RT.lay[L];M=ly.M;T=x.shape[0]
    ids,w=router(x,weight,bias,route_scale)
    xh=x.half();wh=w.half();cap=torch.cuda.is_current_stream_capturing()
    ly.MB.apply()
    # routing stats for the predictor (float) and the hit tally (both modes)
    if T<=BMAX*2:
        xn=xh.float().square().sum(-1,keepdim=True)
        RT.cnt[L].index_add_(0,ids.reshape(-1),RT.ones[:ids.numel()])
        RT.sal[L].index_add_(0,ids.reshape(-1),(w.square()*xn).reshape(-1))
    elif not cap:
        nb=min(64,T//BLOCK)
        if nb:
            a=T-nb*BLOCK;xn=xh[a:].float().square().sum(-1,keepdim=True)
            bi=(torch.arange(nb*BLOCK,device=x.device)//BLOCK)[:,None].expand(-1,TOPK)
            fl=(bi*NE+ids[a:]).reshape(-1)
            c=RT.pfb[0,L,:nb].reshape(-1);c.zero_();c.index_add_(0,fl,torch.ones_like(fl,dtype=torch.float32))
            sv=RT.pfb[1,L,:nb].reshape(-1);sv.zero_();sv.index_add_(0,fl,(w[a:].square()*xn).reshape(-1))
            RT.pfn=nb
    if T<=BMAX:return M(xh,ids,wh,cfg_gu=CFG_GU[T],cfg_dn=CFG_DN[T])
    if T>=PF_MIN and not cap:return M.prefill(xh,ids,wh)
    out=torch.empty(T,x.shape[1],dtype=torch.float32,device=x.device)
    for i in range(0,T,BMAX):
        j=min(T,i+BMAX);M(xh[i:j],ids[i:j],wh[i:j],out=out[i:j],cfg_gu=CFG_GU[j-i],cfg_dn=CFG_DN[j-i])
    return out

def hook_worker():
    """Worker.execute_model -> RT.on_step after each step (token count, request count, new request?)"""
    from vllm.v1.worker import gpu_worker as GW
    W=GW.Worker
    if getattr(W,'_ink2',False):return
    ex0=W.execute_model
    def execute_model(self,so,*a,**k):
        n=int(getattr(so,'total_num_scheduled_tokens',0) or 0)
        if n and not RT.started and not _WARM[0]:      # drop what the profile run / graph warmup accumulated
            RT.started=True;RT.cnt.zero_();RT.sal.zero_();RT.pfn=0;RT.tok=0.
        if os.environ.get('INK2_DBG_MM') and n:
            log.warning('ZBDBG step n=%s sched=%s enc=%s free=%s',n,dict(getattr(so,'num_scheduled_tokens',{}) or {}),dict(getattr(so,'scheduled_encoder_inputs',{}) or {}),[h[:8] for h in (getattr(so,'free_encoder_mm_hashes',None) or [])])
        r=ex0(self,so,*a,**k)
        try:
            if n:
                nreq=len(getattr(so,'num_scheduled_tokens',{}) or {}) or 1
                RT.on_step(n,nreq,bool(getattr(so,'scheduled_new_reqs',None)))
        except Exception:log.exception('ink2 predictor step failed')
        return r
    W.execute_model=execute_model;W._ink2=True
    wu0=W.compile_or_warm_up_model
    def compile_or_warm_up_model(self,*a,**k):
        _WARM[0]=True
        while RT.X is not None and not RT.X.idle():time.sleep(0.01)
        try:return wu0(self,*a,**k)
        finally:_WARM[0]=False
    W.compile_or_warm_up_model=compile_or_warm_up_model
    if os.environ.get('INK2_SM120')=='1':
        # vllm _C has no sm_120 code: its fused TP vocab-embedding kernel fails to launch (unchecked) -> unfused torch path
        from vllm.model_executor.layers import vocab_parallel_embedding as VPE
        f0=VPE.VocabParallelEmbedding.forward
        def vfwd(self,*a,**k):self.use_fused_embedding=False;return f0(self,*a,**k)
        VPE.VocabParallelEmbedding.forward=vfwd
    if os.environ.get('INK2_DEBUG'):_debug_hooks()

def _debug_hooks():
    """INK2_DEBUG=1: sync + log around each embed/encoder stage to find a failing kernel"""
    from vllm.v1.worker.gpu.mm import encoder_runner as ER
    def wrap(cls,name):
        f=getattr(cls,name)
        def g(*a,**k):
            try:torch.cuda.synchronize()
            except Exception as e:log.error('ink2 dbg: pending error before %s.%s: %s',cls.__name__,name,e);raise
            r=f(*a,**k)
            try:torch.cuda.synchronize()
            except Exception as e:log.error('ink2 dbg: error in %s.%s: %s',cls.__name__,name,e);raise
            log.info('ink2 dbg: %s.%s ok',cls.__name__,name);return r
        setattr(cls,name,g)
    def gie(self,input_ids,mm_embeds,is_mm_embed):
        m=self.model.model if hasattr(self.model,'model') else self.model
        for nm,fn in (('embed_tokens',lambda:m.embed_tokens(input_ids)),):
            y=fn();torch.cuda.synchronize();log.info('ink2 dbg: %s ok %s %s',nm,y.dtype,tuple(y.shape))
        y2=m.embed_norm(y);torch.cuda.synchronize();log.info('ink2 dbg: embed_norm ok %s',y2.dtype)
        x=self.model.embed_input_ids(input_ids,multimodal_embeddings=mm_embeds,is_multimodal=is_mm_embed)
        torch.cuda.synchronize();log.info('ink2 dbg: embed_input_ids ok x %s %s %s buf %s %s',x.dtype,x.device,x.stride(),self.inputs_embeds.dtype,self.inputs_embeds.device)
        log.info('ink2 dbg: buf contig %s shape %s stride %s arch %s',self.inputs_embeds.is_contiguous(),tuple(self.inputs_embeds.shape),self.inputs_embeds.stride(),torch.cuda.get_arch_list())
        for nm,fn in (('clone',lambda:x.clone()),('zeros',lambda:torch.zeros(4,device=x.device)),('fill',lambda:self.inputs_embeds[:1].fill_(0)),('copy_empty',lambda:torch.empty_like(x).copy_(x)),('slice_copy',lambda:self.inputs_embeds[:x.shape[0]].copy_(x))):
            try:fn();torch.cuda.synchronize();log.info('ink2 dbg: %s ok',nm)
            except Exception as e:log.error('ink2 dbg: %s FAIL %s',nm,str(e)[:80])
        self.inputs_embeds[:x.shape[0]]=x;return self.inputs_embeds
    ER.EncoderRunner.get_inputs_embeds=torch.inference_mode()(gie)
    import ctypes
    lib=[l.split()[-1] for l in open('/proc/self/maps') if 'libcudart.so' in l][0];rt=ctypes.CDLL(lib);log.info('ink2 dbg: cudart %s',lib)
    def chk(tag):
        e=rt.cudaPeekAtLastError()
        if e:rt.cudaGetLastError();log.error('ink2 dbg: STALE cuda error %d after %s',e,tag)
    def pre(m,a):chk('pre '+type(m).__name__)
    def post(m,a,o):chk(type(m).__name__)
    torch.nn.modules.module.register_module_forward_pre_hook(pre)
    torch.nn.modules.module.register_module_forward_hook(post)
    from vllm.v1.worker import gpu_worker as GW
    for n in ('execute_model','sample_tokens'):
        f=getattr(GW.Worker,n,None)
        if f is None:continue
        def g(*a,_f=f,_n=n,**k):
            chk('pre '+_n);r=_f(*a,**k);chk(_n);return r
        setattr(GW.Worker,n,g)
    for n in dir(ER.EncoderRunner):
        if not n.startswith('_') and callable(getattr(ER.EncoderRunner,n)):wrap(ER.EncoderRunner,n)
