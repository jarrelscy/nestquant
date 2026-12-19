# Raw DRAM read ceiling on GB10: streaming 16-byte loads, xor-reduce (no math), various grid sizes.
import torch
from torch.utils.cpp_extension import load_inline
src=r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void rd(const uint4* __restrict__ p, long n, unsigned* out){
  unsigned a=0; long i=blockIdx.x*(long)blockDim.x+threadIdx.x, st=(long)gridDim.x*blockDim.x;
  #pragma unroll 4
  for(;i<n;i+=st){uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p+i)); a^=v.x^v.y^v.z^v.w;}
  if(a==0x12345678u) out[0]=a;
}
void run(torch::Tensor t, torch::Tensor o, int64_t g, int64_t b){rd<<<g,b,0,at::cuda::getCurrentCUDAStream()>>>((const uint4*)t.data_ptr(), t.numel()/16, (unsigned*)o.data_ptr());}
'''
m=load_inline('bwrd',cpp_sources='void run(torch::Tensor t, torch::Tensor o, int64_t g, int64_t b);',cuda_sources=src,functions=['run'],build_directory='/w/.build/bw' if __import__('os').makedirs('/w/.build/bw',exist_ok=True) is None else None,extra_cuda_cflags=['-O3'])
t=torch.empty(1<<30,dtype=torch.uint8,device='cuda');o=torch.zeros(4,dtype=torch.int32,device='cuda')
for g,b in [(48,1024),(96,1024),(192,512),(384,256),(1536,256),(4096,256)]:
  for _ in range(3):m.run(t,o,g,b)
  torch.cuda.synchronize();e0=torch.cuda.Event(True);e1=torch.cuda.Event(True);e0.record()
  for _ in range(10):m.run(t,o,g,b)
  e1.record();torch.cuda.synchronize();ms=e0.elapsed_time(e1)/10
  print(g,b,f'{t.numel()/ms/1e6:.1f} GB/s = {t.numel()/ms/1e3/2**30*1e3/1e3:.1f} GiB/s')
