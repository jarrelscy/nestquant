// Copy-engine reduce-scatter for the prefill route rows (ERGO_PF_CE=1, experimental): every rank writes its chunk for
// peer p into p's IPC receive slab with cudaMemcpyAsync (DMA copy engines, no SMs) in a one-peer-per-phase schedule
// (shift s = 1..3), then a 1-thread kernel stores an epoch flag into the peer (stream-ordered after the copy). The
// receiver spins on the 3 flags and sums the 4 chunks in fixed rank order (fp32, then bf16): identical on all ranks.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

__global__ void ce_store_flag(int* peer_flag, int v)
{   // flag write after the preceding copies on this stream (stream order); system-scope fence for the peer
    __threadfence_system();
    *(volatile int*)peer_flag = v;
    __threadfence_system();
}

__global__ void ce_spin(const int* flags, int n, int v, int* timeouts)
{   // wait until flags[0..n) >= v (peers' copies landed); bounded (~10 s) so a bug cannot hang the GPU forever
    long long t0 = clock64();
    for (int i = 0; i < n; ++i)
        while (*(volatile const int*)(flags + i) < v)
        {
            if (clock64() - t0 > 20000000000LL) { atomicAdd(timeouts, 1); return; }
        }
    __threadfence_system();
}

// out[i] = bf16( sum_{q=0..3} chunk_q[i] ), chunk_q = own (q == me) or recv slab of sender q; fp32 sum in rank order
__global__ void ce_reduce4(const __nv_bfloat16* own, const __nv_bfloat16* r0, const __nv_bfloat16* r1, const __nv_bfloat16* r2,
                           const __nv_bfloat16* r3, int me, long long n, __nv_bfloat16* out)
{
    const __nv_bfloat16* src[4] = {r0, r1, r2, r3};
    src[me] = own;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n / 2; i += (long long)gridDim.x * blockDim.x)
    {
        float a = 0.f, b = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            __nv_bfloat162 v = ((const __nv_bfloat162*)src[q])[i];
            a += __bfloat162float(v.x); b += __bfloat162float(v.y);
        }
        ((__nv_bfloat162*)out)[i] = __floats2bfloat162_rn(a, b);
    }
}

void store_flag(int64_t peer_flag, int64_t v)
{
    ce_store_flag<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((int*)peer_flag, (int)v);
}

void spin(int64_t flags, int64_t n, int64_t v, torch::Tensor timeouts)
{
    ce_spin<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((const int*)flags, (int)n, (int)v, (int*)timeouts.data_ptr());
}

void copy(int64_t dst, int64_t src, int64_t bytes)
{
    TORCH_CHECK(cudaMemcpyAsync((void*)dst, (const void*)src, (size_t)bytes, cudaMemcpyDefault,
                                at::cuda::getCurrentCUDAStream()) == cudaSuccess, "ce copy");
}

void reduce4(int64_t own, std::vector<int64_t> recv, int64_t me, int64_t n, torch::Tensor out)
{
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && n % 2 == 0 && out.numel() >= n, "reduce4 out");
    ce_reduce4<<<512, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)own, (const __nv_bfloat16*)recv[0],
        (const __nv_bfloat16*)recv[1], (const __nv_bfloat16*)recv[2], (const __nv_bfloat16*)recv[3], (int)me, (long long)n,
        (__nv_bfloat16*)out.data_ptr());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("store_flag", &store_flag); m.def("spin", &spin); m.def("copy", &copy); m.def("reduce4", &reduce4);
}
