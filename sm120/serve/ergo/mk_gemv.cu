// Small-M block-FP8 GEMM ("GEMV") for the decode dense linears (ERGO_MK_GEMV=1): out[M,N] bf16 = A[M,K] fp8 x B[N,K]^T fp8
// with 1x128 activation scales and per-128-K-group weight scales (DeepGEMM UE8M0 packed layouts or plain fp32), M <= 16.
// Replaces DeepGEMM's sm120 fp8 GEMM + separate split-K reduce launch for decode-sized M: K is split over S slices and the
// LAST-arriving block of each N tile sums the S fp32 partial planes in slice order (deterministic, no float atomics, no
// second launch). Per 128-K group: fp32 dot of the group, times sa[m,g] * sb[n,g], accumulated in fp32 (DeepGEMM's
// promotion order up to summation order inside a group).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>

#define GV_ROWS 4          // N rows per warp
#define GV_WARPS 8         // warps per block -> 32 N rows per block
#define GV_CHUNK 512       // K elements of A staged in smem per pass (4 groups)

struct GvArgs {
    const uint8_t* A; int64_t lda;                 // fp8 e4m3 [M, K]
    const void* As; int64_t as0, as1; int as_mode; // 1: int32 packed ue8m0 [M, ceil(G/4)] (strides as0, as1); 0: fp32 [M, G]
    const uint8_t* B; int64_t ldb;                 // fp8 e4m3 [N, K]
    const void* Bs; int64_t bs0, bs1; int bs_mode; // 1: int32 packed ue8m0 rows; 0: fp32; bs_rowdiv: 1 per-row, 128 per-block
    int bs_rowdiv;
    __nv_bfloat16* out; int64_t ldo;               // bf16 [M, N]
    float* part;                                    // [S, M, N] fp32 partials (S > 1)
    int* cnt;                                       // [ceil(N / 32)] arrival counters (zero on entry and exit)
    int M, N, K, S;
};

__device__ __forceinline__ float ue8m0(uint32_t byte) { return __int_as_float((int)(byte << 23)); }

__device__ __forceinline__ float a_scale(const GvArgs& a, int m, int g)
{
    if (a.as_mode == 1) {
        const uint32_t w = ((const uint32_t*)a.As)[m * a.as0 + (g >> 2) * a.as1];
        return ue8m0((w >> (8 * (g & 3))) & 0xffu);
    }
    return ((const float*)a.As)[m * a.as0 + g * a.as1];
}
__device__ __forceinline__ float b_scale(const GvArgs& a, int n, int g)
{
    const int r = n / a.bs_rowdiv;
    if (a.bs_mode == 1) {
        const uint32_t w = __ldg((const uint32_t*)a.Bs + r * a.bs0 + (g >> 2) * a.bs1);
        return ue8m0((w >> (8 * (g & 3))) & 0xffu);
    }
    return __ldg((const float*)a.Bs + r * a.bs0 + g * a.bs1);
}

__device__ __forceinline__ void fp8x4_to_f32(uint32_t v, float* f)
{
    const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3);
    const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v >> 16), __NV_E4M3);
    const float2 a = __half22float2(*(const __half2*)&lo), b = __half22float2(*(const __half2*)&hi);
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}

template <int MT>
__global__ void __launch_bounds__(GV_WARPS * 32) gv_kernel(GvArgs a)
{
    __shared__ float sA[MT][GV_CHUNK];             // dequantised-to-float A chunk (unscaled fp8 values)
    __shared__ float sS[MT][GV_CHUNK / 128];       // activation scales of the chunk's groups
    __shared__ int last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * (GV_ROWS * GV_WARPS) + warp * GV_ROWS;
    const int s = blockIdx.y, Ks = a.K / a.S, k0 = s * Ks;
    const int M = a.M;
    float acc[GV_ROWS][MT];
    #pragma unroll
    for (int r = 0; r < GV_ROWS; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;

    for (int kc = k0; kc < k0 + Ks; kc += GV_CHUNK) {
        __syncthreads();
        for (int i = threadIdx.x; i < MT * (GV_CHUNK / 4); i += blockDim.x) {
            const int m = i / (GV_CHUNK / 4), c4 = i % (GV_CHUNK / 4);
            float f[4] = {0.f, 0.f, 0.f, 0.f};
            if (m < M) fp8x4_to_f32(*(const uint32_t*)(a.A + m * a.lda + kc + c4 * 4), f);
            *(float4*)&sA[m][c4 * 4] = make_float4(f[0], f[1], f[2], f[3]);
        }
        if (threadIdx.x < MT * (GV_CHUNK / 128)) {
            const int m = threadIdx.x / (GV_CHUNK / 128), gg = threadIdx.x % (GV_CHUNK / 128);
            sS[m][gg] = m < M ? a_scale(a, m, kc / 128 + gg) : 0.f;
        }
        __syncthreads();
        {   // lane covers 16 consecutive K of the 512-chunk (group kc/128 + lane/8)
            const int kk = lane * 16, g = kc / 128 + (lane >> 3);
            float bf[GV_ROWS][16], sb[GV_ROWS];
            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                const int n = n0 + r;
                uint4 w = make_uint4(0, 0, 0, 0); sb[r] = 0.f;
                if (n < a.N) { w = __ldg((const uint4*)(a.B + (int64_t)n * a.ldb + kc + kk)); sb[r] = b_scale(a, n, g); }
                fp8x4_to_f32(w.x, &bf[r][0]); fp8x4_to_f32(w.y, &bf[r][4]); fp8x4_to_f32(w.z, &bf[r][8]); fp8x4_to_f32(w.w, &bf[r][12]);
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                float av[16];
                #pragma unroll
                for (int q = 0; q < 4; ++q) { const float4 t = *(const float4*)&sA[m][kk + 4 * q]; av[4 * q] = t.x; av[4 * q + 1] = t.y; av[4 * q + 2] = t.z; av[4 * q + 3] = t.w; }
                const float sa = sS[m][lane >> 3];
                #pragma unroll
                for (int r = 0; r < GV_ROWS; ++r) {
                    float d = 0.f;
                    #pragma unroll
                    for (int q = 0; q < 16; ++q) d += av[q] * bf[r][q];
                    acc[r][m] += d * (sa * sb[r]);
                }
            }
        }
    }
    // warp reduce each (row, token)
    #pragma unroll
    for (int r = 0; r < GV_ROWS; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[r][m];
            #pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][m] = v;
        }
    if (a.S == 1) {
        if (lane < GV_ROWS * MT) {
            const int r = lane / MT, m = lane % MT, n = n0 + r;
            float v = 0.f;
            #pragma unroll
            for (int rr = 0; rr < GV_ROWS; ++rr)
                #pragma unroll
                for (int mm = 0; mm < MT; ++mm) if (rr == r && mm == m) v = acc[rr][mm];
            if (m < M && n < a.N) a.out[m * a.ldo + n] = __float2bfloat16(v);
        }
        return;
    }
    // split-K: store this slice's plane, last block of the N tile sums the planes in slice order
    if (lane < GV_ROWS * MT) {
        const int r = lane / MT, m = lane % MT, n = n0 + r;
        float v = 0.f;
        #pragma unroll
        for (int rr = 0; rr < GV_ROWS; ++rr)
            #pragma unroll
            for (int mm = 0; mm < MT; ++mm) if (rr == r && mm == m) v = acc[rr][mm];
        if (m < M && n < a.N) __stcg(a.part + ((int64_t)s * M + m) * a.N + n, v);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        int prev;
        asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(a.cnt + blockIdx.x) : "memory");
        last = (prev == a.S - 1);
        if (last) a.cnt[blockIdx.x] = 0;
    }
    __syncthreads();
    if (!last) return;
    const int nb = blockIdx.x * (GV_ROWS * GV_WARPS);
    for (int i = threadIdx.x; i < M * GV_ROWS * GV_WARPS; i += blockDim.x) {
        const int m = i / (GV_ROWS * GV_WARPS), n = nb + i % (GV_ROWS * GV_WARPS);
        if (n >= a.N) continue;
        float v = 0.f;
        for (int ss = 0; ss < a.S; ++ss) v += __ldcg(a.part + ((int64_t)ss * M + m) * a.N + n);
        a.out[m * a.ldo + n] = __float2bfloat16(v);
    }
}

void gemv(torch::Tensor A, torch::Tensor As, torch::Tensor B, torch::Tensor Bs, torch::Tensor out,
          torch::Tensor part, torch::Tensor cnt, int64_t S, int64_t bs_rowdiv)
{
    const int M = A.size(0), K = A.size(1), N = B.size(0);
    TORCH_CHECK(M >= 1 && M <= 16 && K % (128 * S) == 0 && (K / S) % GV_CHUNK == 0, "gemv shape/S");
    TORCH_CHECK(A.stride(1) == 1 && B.stride(1) == 1 && out.stride(1) == 1 && out.scalar_type() == at::kBFloat16, "gemv layout");
    GvArgs a;
    a.A = (const uint8_t*)A.data_ptr(); a.lda = A.stride(0);
    a.As = As.data_ptr(); a.as0 = As.stride(0); a.as1 = As.dim() > 1 ? As.stride(1) : 0; a.as_mode = As.scalar_type() == at::kInt;
    a.B = (const uint8_t*)B.data_ptr(); a.ldb = B.stride(0);
    a.Bs = Bs.data_ptr(); a.bs0 = Bs.stride(0); a.bs1 = Bs.dim() > 1 ? Bs.stride(1) : 0; a.bs_mode = Bs.scalar_type() == at::kInt;
    a.bs_rowdiv = (int)bs_rowdiv;
    a.out = (__nv_bfloat16*)out.data_ptr(); a.ldo = out.stride(0);
    a.part = S > 1 ? part.data_ptr<float>() : nullptr; a.cnt = S > 1 ? cnt.data_ptr<int>() : nullptr;
    a.M = M; a.N = N; a.K = K; a.S = (int)S;
    TORCH_CHECK(S == 1 || (part.numel() >= (int64_t)S * M * N && cnt.numel() >= (N + 31) / 32), "gemv workspace");
    dim3 grid((N + GV_ROWS * GV_WARPS - 1) / (GV_ROWS * GV_WARPS), S);
    auto st = c10::cuda::getCurrentCUDAStream();
    if (M <= 1) gv_kernel<1><<<grid, GV_WARPS * 32, 0, st>>>(a);
    else if (M <= 2) gv_kernel<2><<<grid, GV_WARPS * 32, 0, st>>>(a);
    else if (M <= 4) gv_kernel<4><<<grid, GV_WARPS * 32, 0, st>>>(a);
    else if (M <= 8) gv_kernel<8><<<grid, GV_WARPS * 32, 0, st>>>(a);
    else gv_kernel<16><<<grid, GV_WARPS * 32, 0, st>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemv", &gemv); }
