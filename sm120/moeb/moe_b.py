"""Drop-in decode path for MoELayer using the moe-b kernel (nqmoe_b.cu). Enabled by NQ_MOE_KERNEL=b (moe.py).
Workspace is allocated per MoELayer on first use (fixed size for Bmax rows: graph-safe, no host syncs).
Requirements (checked once per layer at first call, host side, from the table snapshot): Flash codes only
(bk 5/5, rk 2/10), dense P4 (no chunk flags), G = 4. Anything else falls back to the old kernel."""
import os,torch
from build_b import get

KSG=int(os.environ.get('NQB_KSG','4'))   # gate|up K split (H/128 must be divisible)
# '5': prep | gu | mid | dn | combine (fastest for verify rows, B >= 2); '2': fused 2-launch (fastest for B = 1);
# 'auto' (default): '2' when B == 1 else '5'. Each variant is deterministic; they differ from each other by fp rounding.
VARIANT=os.environ.get('NQB_VARIANT','auto')

def _ws(layer,B,dev):
    w=getattr(layer,'_wsb',None)
    if w is None:
        M=get();S=layer.out.shape[0]*8;H,I=layer.H,layer.I     # Bmax * topk
        f32,f16=torch.float32,torch.float16
        w=dict(wk=torch.zeros(M.ws_ints(),dtype=torch.int32,device=dev),xr=torch.zeros(S,2,H,dtype=f16,device=dev),
               zg=torch.zeros(S,4,dtype=f32,device=dev),pg=torch.zeros(KSG,S,2*I,dtype=f32,device=dev),
               h=torch.zeros(S,I,dtype=f16,device=dev),zd=torch.zeros(S,4,dtype=f32,device=dev),pd=torch.zeros(S,H,dtype=f32,device=dev),
               zdp=torch.zeros(S,I//128,4,dtype=f32,device=dev),cnt_g=torch.zeros(64,I//128,dtype=torch.int32,device=dev),
               cnt_d=torch.zeros(H//128,dtype=torch.int32,device=dev))
        layer._wsb=w
    return w

def supported(layer):
    """Flash layout check on the current table (codes / flags / G): rows are rewritten by the mailbox, but the codes
    and flags of an expert never change (p4rec.row keeps them), so a one-time check is enough."""
    ok=getattr(layer,'_okb',None)
    if ok is None:
        t=layer.table.cpu()
        lv=t[:,0];live=lv>0
        ok=bool(layer.G==4 and (t[live,10]==2).all() and (t[live,11]==10).all() and (t[live,19]==(5|5<<8)).all()
                and (t[live,4]==0).all() and (t[live,8]==0).all() and ((t[live,18]==0)|(t[live,18]==128)).all()
                and layer.H%1024==0 and layer.I%1024==0)
        layer._okb=ok
    return ok

def forward(layer,x,sel,rw,out=None,force_level=0,which=3,table=None):
    assert x.dtype==torch.float16 and rw.dtype==torch.float16 and sel.dtype==torch.int64
    out=layer.out[:x.shape[0]] if out is None else out
    w=_ws(layer,x.shape[0],x.device)
    v=VARIANT if VARIANT!='auto' else ('2' if x.shape[0]==1 else '5')
    if v=='2':
        get().forward2(x.contiguous(),sel.contiguous(),rw.contiguous(),layer.table if table is None else table,out,
                       w['pg'],w['h'],w['zdp'],w['pd'],w['cnt_g'],w['cnt_d'],layer.I,KSG,force_level,layer.hits_ptr,which)
        return out
    get().forward(x.contiguous(),sel.contiguous(),rw.contiguous(),layer.table if table is None else table,out,
                  w['wk'],w['xr'],w['zg'],w['pg'],w['h'],w['zd'],w['pd'],layer.I,KSG,force_level,layer.hits_ptr,which)
    return out
