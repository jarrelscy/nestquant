"""ink2_nq.Layer kernel vs dense reference (nq_decode.decode_expert on nqload.group_art of this rank's shard), SiTU activation.
Levels: every expert at L2, then a few experts promoted to L4 the way the Streamer does (repack into a slot + table row).
usage (in the serve image, one GPU): check_layer.py L [rank=0]   env INK2_NQ = artifact root"""
import os,sys,types,random,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import ink2_nq as K
import nqload as NQ,nq_decode as D
# nq15 = base_K-aware ring_levels; it imports the encoder, which wants exllamav3 (not needed to decode): stub it
from moe import H128
Q=types.ModuleType('exllamav3.modules.quant.exl3_lib.quantize');Q.LDLQ_DRIFT={}
def _hl(w,n):k,m=w.shape;return (H128(w.device,n).to(w.dtype)@w.reshape(-1,n,m)).reshape(k,m)
def _hr(w,n):k,m=w.shape;return (w.reshape(k,-1,n)@H128(w.device,n).to(w.dtype)).reshape(k,m)
Q.preapply_had_l,Q.preapply_had_r=_hl,_hr
for n in ('exllamav3','exllamav3.modules','exllamav3.modules.quant','exllamav3.modules.quant.exl3_lib'):sys.modules[n]=types.ModuleType(n)
sys.modules['exllamav3.modules.quant.exl3_lib'].quantize=Q;sys.modules[Q.__name__]=Q
sys.path.insert(0,K.NQ_HOME+"/threads/35-nq15");import nq15
L=int(sys.argv[1]);rank=int(sys.argv[2]) if len(sys.argv)>2 else 0
dev=torch.device('cuda',0);torch.cuda.set_device(dev);torch.backends.cuda.matmul.allow_tf32=False
root=os.environ['INK2_NQ'];K._stack_limit()
pool=K.SlotPool(8,dev);pool.rp=torch.empty(3,K.NE,1161216,dtype=torch.uint8).pin_memory()
ly=K.Layer(root,L,rank,dev,pool);M=ly.M;H,I=ly.H,ly.I
d=NQ.layer_dir(root,L);import json;man=json.load(open(f'{d}/manifest.json'))
parts={rank:NQ.load_part(d,rank)}
lv=[2]*K.NE
cache={}
def dense(E):
    if (E,lv[E]) not in cache:cache[E,lv[E]]=[w.float() for w in D.decode_expert(NQ.group_art(parts,man,E,[rank]),lv[E],dev)]
    return cache[E,lv[E]]
sc=lambda x,c:c*torch.tanh(x/c)
def run(tag,B,rng,pick=None):
    ids=torch.tensor([rng.sample(pick or range(K.NE),8) for _ in range(B)],device=dev)
    w=torch.softmax(torch.randn(B,8,device=dev),1)*8
    x=torch.randn(B,H,device=dev).half()                     # mlp input after RMSNorm: unit RMS
    y=(M(x,ids,w.half(),cfg_gu=K.CFG_GU[B],cfg_dn=K.CFG_DN[B]) if B<=K.BMAX else M.prefill(x,ids,w.half())).float()
    ref=torch.zeros(B,H,device=dev);xf=x.float();wh=w.half().float()
    for b in range(min(B,16)):
        for k in range(8):
            Wg,Wu,Wd=dense(int(ids[b,k]));g=xf[b]@Wg.T;u=xf[b]@Wu.T
            ref[b]+=wh[b,k]*((sc(g,4.)*torch.sigmoid(g)*sc(u,25.))@Wd.T)
    y=y[:16];ref=ref[:16];rel=((y-ref).norm()/ref.norm()).item()
    print(f'L{L} r{rank} {tag} B{B}: rel err {rel:.2e}  |ref| {ref.norm().item():.3g} |y| {y.norm().item():.3g}',flush=True)
    return rel
rng=random.Random(L);worst=0
print('shapes',[tuple(t.shape) for t in dense(0)],'H I',H,I,flush=True)
for B in (1,2,4,8):worst=max(worst,run('L2',B,rng))
worst=max(worst,run('L2 prefill',512,rng))
# promote 8 experts to L4 (Streamer.run, synchronous)
up=rng.sample(range(K.NE),8);R=K.nqr()
for i,e in enumerate(up):
    raw=torch.empty(K.SlotPool.RAW,dtype=torch.uint8);hb=raw.numpy();o=0
    for off,n in ly.p4src[e]:
        mv=memoryview(hb)[o:o+n];r=0
        while r<n:m=os.preadv(ly.f.fd,[mv[r:]],off+r);r+=m
        o+=n
    g=raw.to(dev);slot=pool.buf[i];slot.zero_();G=1492992;n2=ly.nrec
    R.repack(g[:G],ly.inv['gate'],n2,ly.rb_gu,slot[:K.SlotPool.GU],2*n2,0)
    R.repack(g[G:2*G],ly.inv['up'],n2,ly.rb_gu,slot[:K.SlotPool.GU],2*n2,n2)
    R.repack(g[2*G:],ly.inv['down'],n2,ly.rb_dn,slot[K.SlotPool.DN_OFF:K.SlotPool.DN_OFF+K.SlotPool.DN],n2,0)
    M.table[e].copy_(ly.rows(4,pool.ptr(i),e)[0].to(dev));lv[e]=4
torch.cuda.synchronize()
for B in (1,2,4,8):worst=max(worst,run('L4',B,rng,pick=up))
for B in (1,4):worst=max(worst,run('mixed',B,rng,pick=up+rng.sample([e for e in range(K.NE) if e not in up],8)))
worst=max(worst,run('mixed prefill',512,rng,pick=up+rng.sample([e for e in range(K.NE) if e not in up],8)))
print(f'L{L} r{rank} worst {worst:.2e}',('PASS' if worst<5e-3 else 'FAIL'))
