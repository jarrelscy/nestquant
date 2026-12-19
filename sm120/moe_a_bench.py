"""moe-a: Flash routed-expert decode microbenchmark + correctness on real repack-tp1 layers (GB10).
  python sm120/moe_a_bench.py bench  [L,L,..] [Bs]       per-layer us of gate-up / down / both, old vs NQ_MOE_KERNEL=a
  python sm120/moe_a_bench.py check  [L,L,..]            old / new vs fp32 reference from dense-decoded weights
Hot experts (level 4) read their P4 record from host-mapped pinned slots (as the unified-memory executor does);
the hot set is the most popular experts of a synthetic Zipf popularity, sized so ~55% of selections are hot.
Rows of a verify pass reuse each expert of the previous row with p = 0.4 (bench_real.py)."""
import os,sys,json,types,time,torch,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,HERE+'/../streaming',HERE+'/../spark/flash']
from nq_flash_layout import FLASH_DEFS
os.environ.setdefault('NQ_DEFS',FLASH_DEFS)
os.environ['NQ_MOE_KERNEL']='a'   # allocates the moe-a workspaces; each call picks the kernel through m.kern
import moe
from moe import MoELayer,entry,dense_W,proj_sizes,H128,had_dn
import p4rec as PR
from resident import load
REPACK=os.environ.get('NQ_REPACK','/data/repack-tp1')
NE=288;TOPK=8;HOT_SHARE=float(os.environ.get('HOT_SHARE','0.55'))

def popularity(L):
    r=np.random.default_rng(1000+L);p=1.0/(np.arange(NE)+8.0)**0.9;p=p[r.permutation(NE)];return p/p.sum()
def hot_set(p):
    o=np.argsort(-p);c=np.cumsum(p[o]);n=int(np.searchsorted(c,HOT_SHARE))+1;return [int(e) for e in o[:n]]

POOL=None;POOL_NEXT=0
def pool_slots(n,rb):
    """SLOT_POOL_GB > 0: one big pinned pool (like the server's ~26 GB slot pool), layers' slots spread over it with
    stride SLOT_STRIDE; else a compact pinned buffer per layer."""
    global POOL,POOL_NEXT
    gb=float(os.environ.get('SLOT_POOL_GB','0'))
    if gb<=0:return torch.empty(n,rb,dtype=torch.uint8,pin_memory=True)
    if POOL is None:POOL=torch.empty(int(gb*2**30)//rb,rb,dtype=torch.uint8,pin_memory=True)
    st=int(os.environ.get('SLOT_STRIDE','8'));idx=[(POOL_NEXT+i*st)%POOL.shape[0] for i in range(n)];POOL_NEXT+=1
    return [POOL[i] for i in idx]

class Layer:
    def __init__(s,L,dev='cuda'):
        s.L=L;idx=json.load(open(f'{REPACK}/rank0.json'));s.rb=idx['rec_bytes'];s.lay=dict(seg=idx['seg'],rec_bytes=s.rb)
        s.ex,H,I=load(f'{REPACK}/res/rank0/L{L}.pt',dev);s.H,s.I=H,I
        s.m=MoELayer(NE,H,I,Bmax=8,dev=dev);s.m.cfg_gu=[1,8,2];s.m.cfg_dn=[1,8,2]
        for E,x in s.ex.items():s.m.set(E,x,2)
        s.p=popularity(L);s.hot=hot_set(s.p);s.level={E:2 for E in range(NE)}
        s.slots=pool_slots(len(s.hot),s.rb)     # host-mapped (UVA) like alloc_slots
        rec0=(L-idx['L0'])*idx['NE']
        with open(f'{REPACK}/rank0.bin','rb') as f:
            for i,E in enumerate(s.hot):
                f.seek((rec0+E)*s.rb);f.readinto(memoryview(s.slots[i].numpy()))
        s.slot_of={}
        for i,E in enumerate(s.hot):
            x=s.ex[E];r=PR.row(x,s.lay,s.slots[i].data_ptr(),entry)
            s.m.table[E].copy_(r.to(s.m.table.device));s.level[E]=4;s.slot_of[E]=i
        torch.cuda.synchronize()
    def routing(s,B,rng):
        rows=[]
        for t in range(B):
            r=[e for e in rows[-1] if rng.random()<0.4] if t else []
            while len(r)<TOPK:
                e=int(rng.choice(NE,p=s.p))
                if e not in r:r.append(e)
            rows.append(r)
        w=rng.random((B,TOPK))+0.1;w=w/w.sum(1,keepdims=True)
        return torch.tensor(rows,device='cuda'),torch.tensor(w,device='cuda').half()
    # ---- fp32 reference (Expert.ref math on dense_W of the real planes) ----
    def proj(s,E,which,level):
        x=s.ex[E];p=x.gu if which=='gu' else x.dn;N,K=(2*s.I,s.H) if which=='gu' else (s.H,s.I)
        o=types.SimpleNamespace(z=proj_sizes(N,K,None,p.rk,p.bk),N=N,K=K,base=p.base,bk=p.bk,var=p.var,rk=p.rk,fl=None)
        if level==4:
            sl=s.slots[s.slot_of[E]]
            a,n=s.lay['seg'][which+'.p4'];o.p4=sl[a:a+n].to('cuda').view(torch.int32)
            a,n=s.lay['seg'][which+'.d4'];d4=sl[a:a+n].to('cuda').view(torch.int32).long();o.Mb=d4&255;o.Nn=(d4>>8)&255
        return o
    def expert_ref(s,E,xf):
        x=s.ex[E];lv=s.level[E];H,I=s.H,s.I
        Hm=H128(xf.device);wht=lambda v,M=Hm:(v.view(*v.shape[:-1],-1,M.shape[0])@M).view(v.shape);Hd=H128(xf.device,had_dn(x))
        sg=x.sc[lv].float();su,svg,svu,sud,svo,suu=sg[:H],sg[H:H+I],sg[H+I:H+2*I],sg[H+2*I:H+3*I],sg[H+3*I:2*H+3*I],sg[2*H+3*I:]
        Wg=dense_W(s.proj(E,'gu',lv),lv);Wd=dense_W(s.proj(E,'dn',lv),lv)
        xg=wht(xf*su).half().float();xu=wht(xf*suu).half().float();a=torch.cat([xg@Wg[:I].T,xu@Wg[I:].T],1)
        g=wht(a[:,:I])*svg;u=wht(a[:,I:])*svu
        rg,rd=x.rg,x.rd
        if rg+rd:
            lr=x.lr.float();o=0
            Vg=lr[o:o+rg*H].view(rg,H);o+=rg*H;U2g=lr[o:o+rg*I].view(rg,I);o+=rg*I;U2u=lr[o:o+rg*I].view(rg,I);o+=rg*I
            Vd=lr[o:o+rd*I].view(rd,I);o+=rd*I;U2d=lr[o:o+rd*H].view(rd,H)
            if lv==4:
                a0,_=s.lay['seg']['lr4'];l4=s.slots[s.slot_of[E]][a0:a0+2*(2*rg*I+rd*H)].to('cuda').view(torch.float16).float();o=0
                U4g=l4[o:o+rg*I].view(rg,I);o+=rg*I;U4u=l4[o:o+rg*I].view(rg,I);o+=rg*I;U4d=l4[o:o+rd*H].view(rd,H)
            z=xf@Vg.T;g=g+z@U2g;u=u+z@U2u
            if lv==4:g=g+z@U4g;u=u+z@U4u
        lim=moe.M.swiglu_limit()
        if lim:g=g.clamp(max=lim);u=u.clamp(min=-lim,max=lim)
        sw=torch.nn.functional.silu(g)*u
        h=wht(sw*sud,Hd).half().float();y=wht(h@Wd.T)*svo
        if rd:
            z=sw@Vd.T;y=y+z@U2d
            if lv==4:y=y+z@U4d
        return y
    def ref(s,x,sel,rw):
        xf=x.float();y=torch.zeros(x.shape[0],s.H,device=x.device)
        for E in sorted(set(sel.flatten().tolist())):
            yy=s.expert_ref(E,xf)
            for b in range(x.shape[0]):
                for k in range(sel.shape[1]):
                    if int(sel[b,k])==E:y[b]+=float(rw[b,k])*yy[b]
        return y

def run(lay,x,sel,rw,kern,which=3):
    os.environ['NQ_MOE_KERNEL']=kern
    return lay.m(x,sel,rw,which=which)

def gbench(fns,blocks=10,warm=3,during=None):
    """timing.bench (repeats=1) with a hook: capture every graph first, then call during() (e.g. start side traffic),
    then replay in shuffled order; returns median us per call."""
    import random,statistics
    graphs={};s=torch.cuda.Stream()
    for name,f in fns.items():
        with torch.cuda.stream(s):
            for _ in range(warm):f()
        torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):f()
        graphs[name]=g
    torch.cuda.synchronize();h=during() if during else None
    rows={k:[] for k in fns}
    for seed in range(blocks):
        order=list(fns);random.Random(seed).shuffle(order)
        for name in order:
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            graphs[name].replay();a.record();graphs[name].replay();b.record();b.synchronize()
            rows[name].append(a.elapsed_time(b)*1000)
    return {k:statistics.median(v) for k,v in rows.items()},h

def traffic(kind,stop,MB=8):
    """side-stream copy load (TRAFFIC=h2d|d2d): back-to-back 8 MB record copies, as the residual loader issues"""
    import threading
    def loop():
        st=torch.cuda.Stream();n=MB<<20
        src=torch.empty(n,dtype=torch.uint8,pin_memory=True) if kind=='h2d' else torch.empty(n,dtype=torch.uint8,device='cuda')
        dst=[torch.empty(n,dtype=torch.uint8,device='cuda') for _ in range(4)]
        with torch.cuda.stream(st):
            while not stop.is_set():
                for d in dst:d.copy_(src,non_blocking=True)
                st.synchronize()
    t=threading.Thread(target=loop,daemon=True);t.start();return t

def bench_cmd(Ls,Bs,cfgs):
    from timing import bench,warmup
    lays=[Layer(L) for L in Ls]
    for l in lays:print(json.dumps(dict(L=l.L,hot=len(l.hot),hot_share=round(float(l.p[l.hot].sum()),3))),flush=True)
    warmup();R=4;res=[]
    for B in Bs:
        rng=np.random.default_rng(B);rts=[[l.routing(B,rng) for l in lays] for _ in range(R)]
        nu=np.mean([len(set(s.flatten().tolist())) for r in rts for s,_ in r]);nh=np.mean([sum(l.level[e]==4 for e in set(s.flatten().tolist())) for r in rts for l,(s,_) in zip(lays,r)])
        x=(torch.randn(B,lays[0].H,device='cuda')*0.05).half()
        fns={}
        def call(l,s,w,kern,wh,cg,cd):
            l.m.kern=kern;return l.m(x,s,w,which=wh,cfg_gu=cg,cfg_dn=cd)
        for name,(kern,cg,cd) in cfgs.items():
            for wh in (1,2,3):
                fns[(name,wh)]=(lambda kern=kern,cg=cg,cd=cd,wh=wh:[call(l,s,w,kern,wh,cg,cd) for r in rts for l,(s,w) in zip(lays,r)])
        import threading;stop=threading.Event();tk=os.environ.get('TRAFFIC','').replace('none','')
        med,th=gbench(fns,blocks=10,during=(lambda:traffic(tk,stop)) if tk else None)
        if th:stop.set();th.join()
        n=R*len(lays)
        for name in cfgs:
            r=dict(B=B,cfg=name,traffic=os.environ.get('TRAFFIC',''),uniq=round(nu,1),hot_uniq=round(nh,1),gu_us=round(med[(name,1)]/n,1),dn_us=round(med[(name,2)]/n,1),both_us=round(med[(name,3)]/n,1))
            res.append(r);print(json.dumps(r),flush=True)
    return res

if __name__=='__main__':
    cmd=sys.argv[1];Ls=[int(v) for v in (sys.argv[2] if len(sys.argv)>2 else '10,25,40').split(',')]
    Bs=[int(v) for v in (sys.argv[3] if len(sys.argv)>3 else '1,6').split(',')]
    if cmd=='bench':
        cfgs=json.loads(os.environ.get('CFGS','{"old":["",[1,8,2],[1,8,2]],"a":["a",[1,8,8],[1,8,8]]}'))
        bench_cmd(Ls,Bs,{k:tuple(v) for k,v in cfgs.items()})
    if cmd=='check':
        torch.manual_seed(0);rows=[]
        for L in Ls:
            l=Layer(L)
            for B in Bs:
                for rep in range(int(os.environ.get('REPS','3'))):
                    rng=np.random.default_rng(100*L+10*B+rep);s,w=l.routing(B,rng)
                    x=(torch.randn(B,l.H,device='cuda')*float(os.environ.get('XSCALE','1.0'))).half()   # real MoE inputs are O(1) after norm
                    l.m.kern='';yo=l.m(x,s,w).clone();yo2=l.m(x,s,w).clone()
                    l.m.kern='a';cg,cd=json.loads(os.environ.get('ACFG','[[1,8,8],[1,8,8]]'));ya=l.m(x,s,w,cfg_gu=cg,cfg_dn=cd).clone()
                    yr=l.ref(x,s,w);sc=yr.abs().max().item()
                    er=lambda y:dict(max_abs=(y-yr).abs().max().item(),max_rel=(y-yr).abs().max().item()/sc,rel_l2=((y-yr).norm()/yr.norm()).item())
                    nh=sum(l.level[e]==4 for e in set(s.flatten().tolist()))
                    r=dict(L=L,B=B,rep=rep,uniq=len(set(s.flatten().tolist())),hot=nh,old=er(yo),a=er(ya),bitident_a_vs_old=(ya==yo).float().mean().item(),bitident_old_vs_old=(yo2==yo).float().mean().item())
                    rows.append(r);print(json.dumps(r),flush=True)
            del l;torch.cuda.empty_cache()
        summ={}
        for B in Bs:
            rr=[r for r in rows if r['B']==B];m=lambda k,q:float(np.mean([r[k][q] for r in rr]));mx=lambda k,q:max(r[k][q] for r in rr)
            summ[B]=dict(cases=len(rr),old_mean_rel_l2=m('old','rel_l2'),a_mean_rel_l2=m('a','rel_l2'),old_max_abs=mx('old','max_abs'),a_max_abs=mx('a','max_abs'),
                         old_max_rel=mx('old','max_rel'),a_max_rel=mx('a','max_rel'),bitident_a_vs_old=float(np.mean([r['bitident_a_vs_old'] for r in rr])),
                         bitident_old_vs_old=float(np.mean([r['bitident_old_vs_old'] for r in rr])),a_worse_cases=sum(r['a']['rel_l2']>r['old']['rel_l2'] for r in rr))
        print(json.dumps(dict(summary=summ),indent=1))
    if cmd=='prof':   # one call per layer/kind for ncu (eager)
        lays=[Layer(L) for L in Ls];B=Bs[0];rng=np.random.default_rng(B)
        x=(torch.randn(B,lays[0].H,device='cuda')*0.05).half()
        for l in lays:
            s,w=l.routing(B,rng);l.m(x,s,w);torch.cuda.synchronize()
        print('moe',moe.__file__,moe.M.__file__)
    if cmd=='bw':   # achievable DRAM read bandwidth (calibrates the floor)
        from timing import bench,warmup
        t=torch.randint(0,100,(1<<28,),dtype=torch.int32,device='cuda')   # 1 GiB
        warmup();med,_=bench({'sum':lambda:t.sum(dtype=torch.int64),'cp':lambda:t[:1<<27].clone()},blocks=10,repeats=3)
        print(json.dumps(dict(read_GiBps=round(4*(1<<28)/med['sum']/1e-6/2**30,1),copy_GiBps=round(2*4*(1<<27)/med['cp']/1e-6/2**30,1))))
    if cmd=='ablate':   # mean rel-L2 vs the fp32 reference per (kernel, tiles), same cases for all
        cf=json.loads(os.environ['ACFGS']);acc={k:{B:[] for B in Bs} for k in cf}
        for L in Ls:
            l=Layer(L)
            for B in Bs:
                for rep in range(int(os.environ.get('REPS','3'))):
                    rng=np.random.default_rng(100*L+10*B+rep);s,w=l.routing(B,rng)
                    x=torch.randn(B,l.H,device='cuda').half();yr=l.ref(x,s,w)
                    for k,(kern,cg,cd) in cf.items():
                        l.m.kern=kern;y=l.m(x,s,w,cfg_gu=cg,cfg_dn=cd).clone();acc[k][B].append(((y-yr).norm()/yr.norm()).item())
            del l;torch.cuda.empty_cache()
        for k in cf:print(json.dumps(dict(cfg=k,**{f'B{B}_mean_rel_l2':float(np.mean(v)) for B,v in acc[k].items()})),flush=True)
