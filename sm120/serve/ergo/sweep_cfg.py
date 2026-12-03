import os,sys,itertools
sys.path.insert(0,'/data/Jarrel/ergo-nq/nq/sm120/serve/ergo');os.environ.setdefault("NQ_HOME","/data/Jarrel/ergo-nq/nq")
import torch,numpy as np,ergo_nq as EN
EN.stack_limit();dev='cuda:0'
ly=EN.Layer('/pool/jarrelscy/models/Ergo-NQ-serve',33,0,dev)
slots=torch.zeros(8,EN.SLOT_B,dtype=torch.uint8,device=dev);rb=torch.empty(EN.RAW_B,dtype=torch.uint8).pin_memory()
sel=[3,17,40,77,101,150,200,250]
for j,e in enumerate(sel[:6]):
    ly.read_raw(e,rb.numpy());EN.Layer.fill_slot(rb.to(dev),slots[j],ly.inv);ly.table[e]=ly.rows(4,slots[j].data_ptr(),e)[0].to(dev)
W=EN.Work(dev);x=torch.randn(1,EN.H,device=dev).half();ids=torch.tensor([sel],device=dev);o=torch.empty(8,EN.H,device=dev)
def t(cg,cd,n=40):
    EN.CFG_GU[1]=cg;EN.CFG_DN[1]=cd
    try:
        for _ in range(5):EN.decode(ly.table,W,x,ids,out=o)
    except Exception as ex:return None
    torch.cuda.synchronize();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record()
    for _ in range(n):EN.decode(ly.table,W,x,ids,out=o)
    b.record();torch.cuda.synchronize();return a.elapsed_time(b)/n*1000
ref=None
for rep in range(2):
  res=[]
  for cg in ([1,8,8],[1,4,8],[1,2,8],[1,8,4],[1,8,16],[2,8,4],[2,4,4],[1,8,8,1],[1,4,8,2],[1,2,16]):
    for cd in ([1,8,2],[1,4,2],[1,8,1],[2,8,1],[1,2,2],[1,8,2,1],[1,4,4]):
        r=t(cg,cd);res.append((r if r else 1e9,cg,cd))
  res.sort(key=lambda z:z[0]);print('rep',rep,[(round(a),b,c) for a,b,c in res[:6]], 'default',[round(a) for a,b,c in res if b==[1,8,8] and c==[1,8,2]])
