"""Unit test + microbenchmark of the NQ_CPP_HOOK Triton kernel (dflash2/runtime.py) vs the torch reference.
Run in the image with a GPU:  python test_hook.py /path/to/dflash2/runtime.py"""
import sys,types,importlib.util,torch,time,json
# runtime.py imports serving modules at top level; stub them (only _hook_kernel is under test).
for n in ('nq_flash_layout','nq_flash_pool','jt_runtime','nq_flash_metrics','nq_flash_prefetch'):
    m=types.ModuleType(n);m.validate_repack=m.tile_config=m.Pool=m.RowLedger=m.CommittedPredictor=m.RoutingMetrics=m.ThroughputPrefetch=(lambda *a,**k:None);sys.modules[n]=m
spec=importlib.util.spec_from_file_location('rt',sys.argv[1]);rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt)
k=rt._hook_kernel();dev='cuda';torch.manual_seed(0);res=[]
def ref(x,w,ids,tab):
    xh=x.half().contiguous();rw=w.half().contiguous();sel=ids.long().contiguous()
    row=torch.cat((ids.float(),w.float(),x.float().square().sum(-1,keepdim=True),(tab[sel,0]==4).float(),(rw!=0).float()),-1)
    return xh,rw,sel,row
def fused(x,w,ids,tab,buf):
    n=len(x);r=buf[:,7];xh=torch.empty(8,4096,dtype=torch.float16,device=dev);rw=torch.empty(8,8,dtype=torch.float16,device=dev);sel=torch.empty(8,8,dtype=torch.int64,device=dev)
    k[(n,)](x,x.stride(0),w,w.stride(0),ids,ids.stride(0),tab,tab.stride(0),xh,rw,sel,r,r.stride(0),H=4096,K=8,BH=1024)
    return xh[:n],rw[:n],sel[:n],r[:n]
for trial in range(200):
    n=[1,6,8,3][trial%4];wdt=[torch.float32,torch.bfloat16][trial%2];idt=[torch.int32,torch.int64][(trial//2)%2]
    big=torch.randn(n,4096*2,device=dev,dtype=torch.float32)*(10**torch.empty(n,1,device=dev).uniform_(-3,2))
    x=(big[:,:4096] if trial%3==0 else big[:,:4096].contiguous()).to(torch.bfloat16)  # also strided rows
    w=torch.rand(n,8,device=dev).to(wdt);w[0,0]=1e-9;w[:,7]=w[:,7]*(trial%5==0)       # fp16 underflow + zeros -> inactive
    ids=torch.stack([torch.randperm(288,device=dev)[:8] for _ in range(n)]).to(idt)
    tab=torch.randint(0,1<<40,(288,24),device=dev,dtype=torch.int64);tab[:,0]=torch.where(torch.rand(288,device=dev)<.4,4,2)
    buf=torch.full((8,42,33),float('nan'),device=dev)
    a=ref(x,w,ids,tab);b=fused(x,w,ids,tab,buf)
    eq=[bool(torch.equal(a[0],b[0])),bool(torch.equal(a[1],b[1])),bool(torch.equal(a[2],b[2])),bool(torch.equal(a[3][:,:16],b[3][:,:16])),bool(torch.equal(a[3][:,17:],b[3][:,17:]))]
    rel=float(((a[3][:,16]-b[3][:,16]).abs()/a[3][:,16].abs()).max());bit=float((a[3][:,16]==b[3][:,16]).float().mean())
    res.append((all(eq),rel,bit))
print(json.dumps(dict(trials=len(res),all_exact_fields=all(r[0] for r in res),xn_max_rel=max(r[1] for r in res),xn_bitwise_fraction=sum(r[2] for r in res)/len(res))))
# timing at the serving shape (6 rows), 42 layers per pass
n=6;x=torch.randn(n,4096,device=dev).to(torch.bfloat16);w=torch.rand(n,8,device=dev);ids=torch.randint(0,288,(n,8),device=dev,dtype=torch.int32)
tab=torch.zeros(288,24,dtype=torch.int64,device=dev);buf=torch.empty(8,42,33,device=dev)
def t(f,it=2000):
    for _ in range(50):f()
    torch.cuda.synchronize();e0=torch.cuda.Event(True);e1=torch.cuda.Event(True);h0=time.perf_counter();e0.record()
    for _ in range(it):f()
    e1.record();torch.cuda.synchronize();return e0.elapsed_time(e1)/it*1e3,(time.perf_counter()-h0)/it*1e6
print(json.dumps(dict(torch_us_per_layer=t(lambda:ref(x,w,ids,tab)),fused_us_per_layer=t(lambda:fused(x,w,ids,tab,buf)),note='(gpu-event us, host us) per layer; x42 layers per verify pass')))
