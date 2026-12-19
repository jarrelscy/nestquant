"""JIT build of nqmoe_b.cu (agent moe-b kernel), own module name / build dir."""
import os,sys,glob
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import build as _b   # sets CUDA env like the main build
from torch.utils.cpp_extension import load
D=os.path.dirname(os.path.abspath(__file__))
_M=None
def get(defs=None):
    global _M
    if _M is None:
        defs=defs or [d for d in os.environ.get('NQB_DEFS','').split(',') if d]
        tag=('_'+'_'.join(d.replace('=','') for d in defs)) if defs else ''
        b=os.environ.get('NQ_BUILD','/data/Jarrel/nq-build')+'/moeb'+tag;os.makedirs(b,exist_ok=True)
        _M=load('nqmoeb'+tag,[os.path.join(D,'nqmoe_b.cu')],extra_cflags=_b.CUDA_HEADER_FLAGS,
                extra_cuda_cflags=_b.CUDA_HEADER_FLAGS+['-O3','--use_fast_math','-lineinfo','-Xptxas=-v']+['-D'+d for d in defs],build_directory=b,verbose=False)
    return _M
if __name__=='__main__':get();print('built')
