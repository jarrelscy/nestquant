"""moe-b test/bench harness on real Flash weights (repack-tp1): layer setup with hot experts in pinned slots (as
NQ_UNIFIED serving), synthetic routing with controlled overlap/hot share, fp64 reference from the dequantized weights."""
import os,sys,json,types,math
import numpy as np,torch
sys.path[:0]=['/work/sm120','/work/streaming','/work/sm120/moeb']
import moe as MO
import resident,p4rec as PR
REPACK=os.environ.get('NQ_REPACK','/data/repack-tp1')
IDX=json.load(open(f'{REPACK}/rank0.json'));RB=IDX['rec_bytes'];SEG={k:tuple(v) for k,v in IDX['seg'].items()};LAY={'seg':SEG}

_POOL={}
def _pool(n):
    """NQB_POOL_GB of cudaHostAlloc(Mapped|Portable) memory (like stream_engine alloc_slots), slots handed out in random order"""
    if 'buf' not in _POOL:
        gb=float(os.environ.get('NQB_POOL_GB','8'));ns=int(gb*2**30)//RB
        t=torch.empty(ns,RB,dtype=torch.uint8).pin_memory()
        _POOL['buf']=t;_POOL['free']=list(np.random.default_rng(3).permutation(ns))
    return _POOL['buf']

class Layer:
    """MoELayer of layer L with every expert at level 2 and `hot` experts at level 4 (records in pinned or device slots)."""
    def __init__(s,L,hot,dev='cuda',pinned=True):
        s.L=L;s.ex,H,I=resident.load(f'{REPACK}/res/rank0/L{L}.pt',dev);s.H,s.I=H,I
        s.m=MO.MoELayer(288,H,I,Bmax=8,dev=dev);s.m.cfg_gu=[1,8,2];s.m.cfg_dn=[1,8,2]   # == nq_flash_layout.tile_config
        for E,x in s.ex.items():s.m.set(E,x,2)
        s.hot=sorted(int(e) for e in hot)
        n=len(s.hot)
        pool=_pool(n) if pinned=='pool' else None
        if pool is not None:                    # records scattered over one big host-mapped pool (serving: ~3169 slots)
            idx=_POOL['free'][:n];del _POOL['free'][:n]
            s.slots=[pool[i] for i in idx]
        else:s.slots=torch.empty(n,RB,dtype=torch.uint8).pin_memory() if pinned else torch.empty(n,RB,dtype=torch.uint8,device=dev)
        f=open(f'{REPACK}/rank0.bin','rb')
        for i,E in enumerate(s.hot):
            f.seek(((L-IDX['L0'])*IDX['NE']+E)*RB);b=np.frombuffer(f.read(RB),dtype=np.uint8)
            s.slots[i].copy_(torch.from_numpy(b.copy()))
        s.slot_of={E:i for i,E in enumerate(s.hot)}
        for E in s.hot:
            r=PR.row(s.ex[E],LAY,s.slots[s.slot_of[E]].data_ptr(),MO.entry);s.m.table[E].copy_(r.to(dev))
        s.level={E:(4 if E in s.slot_of else 2) for E in range(288)}
        torch.cuda.synchronize()

    # ---- fp64 reference
    def _proj(s,E,which,level):
        x=s.ex[E];p=getattr(x,which);N,K=(2*s.I,s.H) if which=='gu' else (s.H,s.I)
        S_,C=N//16,K//128
        q=types.SimpleNamespace(z=dict(S=S_,C=C,nm=None),base=p.base,bk=p.bk,var=p.var,rk=p.rk,N=N,K=K,fl=None)
        if level==4:
            sl=s.slots[s.slot_of[E]].to(p.base.device)
            o,n=SEG[which+'.p4'];q.p4=sl[o:o+n].view(torch.int32)
            o,n=SEG[which+'.d4'];d4=sl[o:o+n].view(torch.int32).long();q.Mb=d4&255;q.Nn=(d4>>8)&255
        return MO.dense_W(q,level,4,torch.float32)
    def dense(s,E):
        lv=s.level[E];k=(E,lv)
        if not hasattr(s,'_dc'):s._dc={}
        if k not in s._dc:
            if len(s._dc)>8:s._dc.clear()
            s._dc[k]=(s._proj(E,'gu',lv).double(),s._proj(E,'dn',lv).double())
        return s._dc[k]
    def ref_expert(s,E,x):
        """x [T,H] fp64 -> [T,H] fp64 through the dequantized weights (no intermediate fp16 rounding)."""
        ex=s.ex[E];lv=s.level[E];H,I=s.H,s.I;dev=x.device
        Wgu,Wd=s.dense(E)
        sg=ex.sc[lv].double();su,svg,svu,sud,svo,suu=sg[:H],sg[H:H+I],sg[H+I:H+2*I],sg[H+2*I:H+3*I],sg[H+3*I:2*H+3*I],sg[2*H+3*I:]
        Hm=MO.H128(dev).double();wht=lambda v,M=Hm:(v.reshape(*v.shape[:-1],-1,M.shape[0])@M).reshape(v.shape)
        hw=MO.had_dn(ex);Hd=MO.H128(dev,hw).double()
        a_g=wht(x*su)@Wgu[:I].T;a_u=wht(x*suu)@Wgu[I:].T
        g=wht(a_g)*svg;u=wht(a_u)*svu
        rg,rd=ex.rg,ex.rd
        if rg+rd:
            lr=ex.lr.double();o=0
            Vg=lr[o:o+rg*H].view(rg,H);o+=rg*H;U2g=lr[o:o+rg*I].view(rg,I);o+=rg*I;U2u=lr[o:o+rg*I].view(rg,I);o+=rg*I
            Vd=lr[o:o+rd*I].view(rd,I);o+=rd*I;U2d=lr[o:o+rd*H].view(rd,H)
            if lv==4:
                sl=s.slots[s.slot_of[E]].to(dev);o0,_=SEG['lr4'];l4=sl[o0:o0+2*(2*rg*I+rd*H)].view(torch.float16).double()
                U4g=l4[:rg*I].view(rg,I);U4u=l4[rg*I:2*rg*I].view(rg,I);U4d=l4[2*rg*I:2*rg*I+rd*H].view(rd,H)
            else:U4g=U2g*0;U4u=U2u*0;U4d=U2d*0
            z=x@Vg.T;g=g+z@U2g+z@U4g;u=u+z@U2u+z@U4u
        g=g.clamp(max=10);u=u.clamp(-10,10)
        sw=torch.nn.functional.silu(g)*u
        h=wht(sw*sud,Hd);y=wht(h@Wd.T)*svo
        if rg+rd and rd:zd=sw@Vd.T;y=y+zd@U2d+zd@U4d
        return y
    def ref(s,x,sel,rw):
        xf=x.double();y=torch.zeros_like(xf)
        for E in sorted(set(sel.flatten().tolist())):
            rows,ks=(sel==E).nonzero(as_tuple=True)
            w=rw[rows,ks].double();keep=w!=0
            if not keep.any():continue
            yy=s.ref_expert(E,xf[rows[keep]])
            y.index_add_(0,rows[keep],yy*w[keep,None])
        return y

def routing(B,hot,gen,p_ov=0.5,p_hot=0.55,E=288,topk=8):
    """B rows x top-8 distinct experts. Each pick reuses an expert of an earlier row with prob p_ov, else a fresh hot
    expert with prob p_hot, else a fresh cold one."""
    hot=list(hot);cold=[e for e in range(E) if e not in set(hot)];sel=[];seen=[]
    for b in range(B):
        row=[]
        while len(row)<topk:
            r=gen.random()
            cand=[e for e in seen if e not in row]
            if b>0 and cand and r<p_ov:e=cand[int(gen.integers(len(cand)))]
            else:
                pool=hot if gen.random()<p_hot else cold
                e=pool[int(gen.integers(len(pool)))]
                if e in row:continue
            row.append(e)
            if e not in seen:seen.append(e)
        sel.append(row)
    sel=torch.tensor(sel,dtype=torch.int64)
    w=torch.from_numpy(gen.random((B,topk))+0.05);w=(w/w.sum(1,keepdim=True)*2.5).half()
    return sel,w

def activations(B,H,gen):
    ch=torch.from_numpy(np.exp(gen.normal(0,0.6,H))).float()
    x=torch.from_numpy(gen.normal(0,1,(B,H))).float()*ch
    return x.half()

BW_DEV=221*2**30;BW_PIN=190*2**30    # measured streaming read GiB/s on the GB10 (prof.py): device / host-mapped pinned
def bytes_moved(L,sel,rw,split=False):
    """bytes the layer must read (unique experts): base + var + (hot) P4 + d4; gate|up and down separately.
    split=True: seconds instead, device bytes at BW_DEV and slot (pinned) bytes at BW_PIN"""
    gu=dn=0;H,I=L.H,L.I;fd,fp=(1/BW_DEV,1/BW_PIN) if split else (1,1)
    for E in set(sel[rw!=0].tolist()):
        gu+=(2*I*H*1.5/8+2*I*H//2048)*fd;dn+=(H*I*1.5/8+H*I//2048)*fd
        if L.level[E]==4:gu+=(SEG['gu.p4'][1]+SEG['gu.d4'][1])*fp;dn+=(SEG['dn.p4'][1]+SEG['dn.d4'][1])*fp
    return gu,dn
