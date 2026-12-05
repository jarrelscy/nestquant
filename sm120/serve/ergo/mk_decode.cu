// Ergo NQ decode "megakernel" pieces (TP4, PCIe P2P, CUDA-graph safe, no host syncs).
//
//  mk_fin    : MoE finalize for decode/verify batches (T <= MK_TMAX tokens). Replaces the per-layer
//              reduce-scatter of the fp32 route rows + shared rows, the row sum-of-squares all-reduce, the per-route
//              RMSNorm * scale -> bf16, the fp32 k-ordered weighted sum, and the all-gather, with ONE kernel that
//              pushes its column chunks straight into the owning peer's IPC buffer over P2P and synchronises with
//              per-row / per-token flags (epoch-valued, graph-replayable).
//  mk_ar     : one-shot all-reduce of a bf16 [n] tensor (attention wo partials), fp32 sum in rank order.
//  mk_route  : sigmoid + bias top-8 (renormalised * scaling) + junk-id sanitiser + routing counts + fp16 cast of x.
//
// Every rank computes bit-identical results (fixed summation orders, no float atomics on reduced values).
// Buffers: one cudaMalloc'd IPC region per rank (layout identical on all ranks), opened by the peers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define TP 4
#define MK_TMAX 16
#define MK_RMAX (9 * MK_TMAX)
#define MK_NPMAX 8
#define AR_NBMAX 256

// ---------------- IPC region layout (bytes, all offsets 256-aligned) ----------------
struct Lay
{
    int64_t recv, flagd, ss, gr, gs, flagg, ar, flaga, end;
};
static __host__ __device__ inline Lay lay_of(int Hc, int H)
{
    Lay l; int64_t o = 0;
    auto take = [&](int64_t b) { int64_t r = o; o += (b + 255) / 256 * 256; return r; };
    l.recv = take((int64_t)TP * MK_RMAX * Hc * 4);          // [src][row][Hc] fp32 (bf16 wire uses the first half)
    l.flagd = take((int64_t)TP * 64 * 128);                 // [src][block] u32, 128 B stride (PCIe false sharing)
    l.ss = take((int64_t)TP * 8 * MK_TMAX * 8);             // [src][route row] {f32 ss, u32 epoch}
    l.gr = take((int64_t)TP * MK_TMAX * Hc * 2);            // [src][t][Hc] bf16 routed (finalised)
    l.gs = take((int64_t)TP * MK_TMAX * Hc * 4);            // [src][t][Hc] fp32 shared (reduced, pre-norm)
    l.flagg = take((int64_t)TP * 64 * 128);                 // [src][block] u32, 128 B stride
    l.ar = take((int64_t)2 * TP * MK_TMAX * H * 2);         // [parity][src][T*H] bf16
    l.flaga = take((int64_t)TP * AR_NBMAX * 128);           // [src][block] u32, 128 B stride
    l.end = o;
    return l;
}

struct Peers { char* p[TP]; };
static Peers peers_of(std::vector<int64_t> p) { Peers P; for (int i = 0; i < TP; ++i) P.p[i] = (char*)p[i]; return P; }

__device__ __forceinline__ void st_rel_sys(uint32_t* a, uint32_t v) { asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(a), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* a) { uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
__device__ __forceinline__ void st_rel_sys64(uint64_t* a, uint64_t v) { asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(a), "l"(v) : "memory"); }
__device__ __forceinline__ uint64_t ld_acq_sys64(const uint64_t* a) { uint64_t v; asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory"); return v; }
// bounded spins (nq_decwait.cu pattern): a peer that never arrives bumps g_mk_timeouts after MK_SPIN_NS instead of a hang
__device__ int g_mk_timeouts;
#define MK_SPIN_NS 5000000000ull
__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void spin_eq(const uint32_t* a, uint32_t e)
{
    if (ld_acq_sys(a) == e) return;
    const uint64_t t0 = gtime();
    while (ld_acq_sys(a) != e) if (gtime() - t0 > MK_SPIN_NS) { atomicAdd(&g_mk_timeouts, 1); return; }
}
__device__ __forceinline__ uint64_t spin_ep64(const uint64_t* a, uint32_t e)
{
    uint64_t v = ld_acq_sys64(a);
    if ((uint32_t)(v >> 32) == e) return v;
    const uint64_t t0 = gtime();
    while ((uint32_t)((v = ld_acq_sys64(a)) >> 32) != e) if (gtime() - t0 > MK_SPIN_NS) { atomicAdd(&g_mk_timeouts, 1); break; }
    return v;
}

// deterministic block sum (256 threads)
__device__ __forceinline__ float block_sum(float v, float* sh)
{
    #pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += sh[i];
    return s;
}

struct FinArgs
{
    Peers peer;                 // IPC bases (peer.p[me] = own)
    int me, T, H, Hc;
    const float* rows;          // [8T, H] fp32 route partials (this rank), route row = t*8+k
    const __nv_bfloat16* shared;// [T, H] bf16 shared partial (this rank)
    const int64_t* ids;         // [T, 8]
    const float* w;             // [T, 8] route weights
    const float* scale;         // [NE, H] fp32 per-expert norm scale
    float eps;
    float* out;                 // [2, T, H] fp32: routed (bf16-exact) | shared reduced
    float* Y;                   // local scratch [RMAX, Hc] reduced own-chunk rows
    float* SS;                  // local scratch [8 TMAX] own-chunk row sums of squares
    int* ctl;                   // [0] epoch, [1] barrier count, [2] barrier generation, [3] exit count
    int psync;                  // grid barrier between the one-destination phases (off for tiny T)
};
#define MK_GMAX 64

// grid-wide barrier (all blocks co-resident: grid <= MK_GMAX)
__device__ __forceinline__ void gbar(int* ctl)
{
    __syncthreads();
    if (threadIdx.x == 0)
    {
        volatile int* gen = ctl + 2;
        const int g = *gen;
        __threadfence();
        if (atomicAdd(ctl + 1, 1) == (int)gridDim.x - 1) { ctl[1] = 0; __threadfence(); atomicAdd(ctl + 2, 1); }
        else
        {   // bounded like the cross-GPU spins: a block that never arrives (non-co-resident grid, corrupted count) bumps
            // g_mk_timeouts after MK_SPIN_NS instead of hanging the server (state is then broken: logged as ERROR)
            const uint64_t t0 = gtime();
            while (*gen == g) if (gtime() - t0 > MK_SPIN_NS) { atomicAdd(&g_mk_timeouts, 1); break; }
        }
        __threadfence();
    }
    __syncthreads();
}

// fp32 [n4 float4] slab copy (src local) -> dst (peer), optional bf16 wire
template <bool WIRE16>
__device__ __forceinline__ void push_rows(const FinArgs& a, int d, char* dst, int R8, int R, int G)
{
    // dst slab = recv[me] : [R][Hc] of chunk d
    const int Hc4 = a.Hc / 4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < R * Hc4; i += G * blockDim.x)
    {
        const int j = i / Hc4, o = (i % Hc4) * 4, col = d * a.Hc + o;
        float4 v;
        if (j < R8) v = __ldg((const float4*)(a.rows + (size_t)j * a.H + col));
        else
        {
            const __nv_bfloat162* s2 = (const __nv_bfloat162*)(a.shared + (size_t)(j - R8) * a.H + col);
            float2 x0 = __bfloat1622float2(s2[0]), x1 = __bfloat1622float2(s2[1]);
            v = make_float4(x0.x, x0.y, x1.x, x1.y);
        }
        if (WIRE16)
        {
            __nv_bfloat162* q = (__nv_bfloat162*)((__nv_bfloat16*)dst + (size_t)j * a.Hc + o);
            q[0] = __floats2bfloat162_rn(v.x, v.y); q[1] = __floats2bfloat162_rn(v.z, v.w);
        }
        else *(float4*)((float*)dst + (size_t)j * a.Hc + o) = v;
    }
}

__device__ __forceinline__ void flag_block(char* peerbase, int64_t off, int me, uint32_t e)
{   // after this block's writes to that peer: system fence, release-store of the block's flag
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence_system(); st_rel_sys((uint32_t*)(peerbase + off) + ((size_t)me * MK_GMAX + blockIdx.x) * 32, e); }
}
__device__ __forceinline__ void wait_all(const char* my, int64_t off, int me, uint32_t e, int G)
{   // every block of every peer has flagged this rank
    for (int i = threadIdx.x; i < TP * G; i += blockDim.x)
    {
        const int s = i / G, b = i % G;
        if (s != me) spin_eq((const uint32_t*)(my + off) + ((size_t)s * MK_GMAX + b) * 32, e);
    }
    __syncthreads();
}

// persistent grid G (<= 64) x 256. Phases: 3 x push (one destination per phase: (me+s)%4) | reduce rows + ss |
// ss exchange | per-token norm + weighted sum | 3 x all-gather push | assemble.
template <bool WIRE16>
__global__ void __launch_bounds__(256) mk_fin(FinArgs a)
{
    __shared__ float sh[8];
    __shared__ float rs[8];
    const int me = a.me, T = a.T, Hc = a.Hc, R8 = 8 * T, R = 9 * T, G = gridDim.x;
    const uint32_t e = (uint32_t)(*(volatile int*)&a.ctl[0]) + 1u;
    const Lay L = lay_of(Hc, a.H);
    char* my = a.peer.p[me];
    const size_t slab = (size_t)MK_RMAX * Hc * (WIRE16 ? 2 : 4);
    // ---- 1. reduce-scatter pushes, one destination per phase ----
    for (int s = 1; s < TP; ++s)
    {
        const int d = (me + s) % TP;
        push_rows<WIRE16>(a, d, a.peer.p[d] + L.recv + (size_t)me * slab, R8, R, G);
        flag_block(a.peer.p[d], L.flagd, me, e);
        if (a.psync && s < TP - 1) gbar(a.ctl);
    }
    wait_all(my, L.flagd, me, e, G);
    // ---- 2. reduce own chunk rows (rank order), row sums of squares ----
    for (int j = blockIdx.x; j < R; j += G)
    {
        float ssl = 0.f;
        for (int i = threadIdx.x; i < Hc / 4; i += blockDim.x)
        {
            const int o = i * 4, col = me * Hc + o;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int s = 0; s < TP; ++s)
            {
                float4 v;
                if (s == me)
                {
                    if (j < R8) v = __ldg((const float4*)(a.rows + (size_t)j * a.H + col));
                    else
                    {
                        const __nv_bfloat162* s2 = (const __nv_bfloat162*)(a.shared + (size_t)(j - R8) * a.H + col);
                        float2 x0 = __bfloat1622float2(s2[0]), x1 = __bfloat1622float2(s2[1]);
                        v = make_float4(x0.x, x0.y, x1.x, x1.y);
                    }
                    if (WIRE16)
                    {
                        v.x = __bfloat162float(__float2bfloat16_rn(v.x)); v.y = __bfloat162float(__float2bfloat16_rn(v.y));
                        v.z = __bfloat162float(__float2bfloat16_rn(v.z)); v.w = __bfloat162float(__float2bfloat16_rn(v.w));
                    }
                }
                else if (WIRE16)
                {
                    const __nv_bfloat162* r = (const __nv_bfloat162*)((const __nv_bfloat16*)(my + L.recv + (size_t)s * slab) + (size_t)j * Hc + o);
                    float2 x0 = __bfloat1622float2(__ldcg(r)), x1 = __bfloat1622float2(__ldcg(r + 1));
                    v = make_float4(x0.x, x0.y, x1.x, x1.y);
                }
                else v = __ldcg((const float4*)((const float*)(my + L.recv + (size_t)s * slab) + (size_t)j * Hc + o));
                acc[0] += v.x; acc[1] += v.y; acc[2] += v.z; acc[3] += v.w;
            }
            __stcg((float4*)(a.Y + (size_t)j * Hc + o), make_float4(acc[0], acc[1], acc[2], acc[3]));
            ssl += acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2] + acc[3] * acc[3];
        }
        ssl = block_sum(ssl, sh);
        if (j < R8 && threadIdx.x == 0) a.SS[j] = ssl;
    }
    gbar(a.ctl);
    // ---- 3. row ss exchange: block 0 writes {ss, epoch} to every rank (one destination at a time) ----
    if (blockIdx.x == 0)
        for (int s = 0; s < TP; ++s)
        {
            const int d = (me + s) % TP;
            for (int j = threadIdx.x; j < R8; j += blockDim.x)
                st_rel_sys64((uint64_t*)(a.peer.p[d] + L.ss) + (size_t)me * 8 * MK_TMAX + j,
                             ((uint64_t)e << 32) | (uint64_t)__float_as_uint(__ldcg(a.SS + j)));
            __syncthreads();
        }
    // ---- 4. per-token: rstd of its 8 rows, normalised bf16 rows, k-ordered fp32 weighted sum -> bf16 ----
    for (int t = blockIdx.x; t < T; t += G)
    {
        if (threadIdx.x < 8 * TP)
        {
            const int k = threadIdx.x / TP, s = threadIdx.x % TP;
            const uint64_t* sp = (const uint64_t*)(my + L.ss) + (size_t)s * 8 * MK_TMAX + t * 8 + k;
            const uint64_t v = spin_ep64(sp, e);
            float x = __uint_as_float((uint32_t)v);
            // rank-order sum within the 4 lanes of route k (lanes k*4 .. k*4+3)
            const float x1 = __shfl_down_sync(0xffffffffu, x, 1), x2 = __shfl_down_sync(0xffffffffu, x, 2), x3 = __shfl_down_sync(0xffffffffu, x, 3);
            if (s == 0) rs[k] = rsqrtf((((x + x1) + x2) + x3) / (float)a.H + a.eps);
        }
        __syncthreads();
        float wk[8]; const float* sc[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { wk[k] = a.w[t * 8 + k]; sc[k] = a.scale + (size_t)a.ids[t * 8 + k] * a.H + me * Hc; }
        __nv_bfloat16* gr = (__nv_bfloat16*)(my + L.gr) + ((size_t)me * MK_TMAX + t) * Hc;
        for (int i = threadIdx.x; i < Hc / 2; i += blockDim.x)
        {
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                const float2 y = __ldcg((const float2*)(a.Y + (size_t)(t * 8 + k) * Hc) + i);
                const float2 c = __ldg((const float2*)sc[k] + i);
                const float2 n = __bfloat1622float2(__floats2bfloat162_rn(y.x * rs[k] * c.x, y.y * rs[k] * c.y));
                s0 += n.x * wk[k]; s1 += n.y * wk[k];
            }
            ((__nv_bfloat162*)gr)[i] = __floats2bfloat162_rn(s0, s1);
        }
        float* gs = (float*)(my + L.gs) + ((size_t)me * MK_TMAX + t) * Hc;
        for (int i = threadIdx.x; i < Hc / 4; i += blockDim.x)
            ((float4*)gs)[i] = __ldcg((const float4*)(a.Y + (size_t)(R8 + t) * Hc) + i);
        __syncthreads();
    }
    gbar(a.ctl);
    // ---- 5. all-gather pushes of [T, Hc] bf16 routed + [T, Hc] fp32 shared, one destination per phase ----
    {
        const __nv_bfloat16* gr0 = (const __nv_bfloat16*)(my + L.gr) + (size_t)me * MK_TMAX * Hc;
        const float* gs0 = (const float*)(my + L.gs) + (size_t)me * MK_TMAX * Hc;
        const int nr16 = T * Hc / 8, ns16 = T * Hc / 4;   // uint4 units
        for (int s = 1; s < TP; ++s)
        {
            const int d = (me + s) % TP;
            uint4* dr = (uint4*)((__nv_bfloat16*)(a.peer.p[d] + L.gr) + (size_t)me * MK_TMAX * Hc);
            uint4* ds = (uint4*)((float*)(a.peer.p[d] + L.gs) + (size_t)me * MK_TMAX * Hc);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nr16 + ns16; i += G * blockDim.x)
            {
                if (i < nr16) dr[i] = __ldcg((const uint4*)gr0 + i);
                else ds[i - nr16] = __ldcg((const uint4*)gs0 + (i - nr16));
            }
            flag_block(a.peer.p[d], L.flagg, me, e);
            if (a.psync && s < TP - 1) gbar(a.ctl);
        }
    }
    wait_all(my, L.flagg, me, e, G);
    // ---- 6. assemble [2, T, H] ----
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * a.H / 4; i += G * blockDim.x)
    {
        const int t = (i * 4) / a.H, c = (i * 4) % a.H, s = c / Hc, o = c % Hc;
        const __nv_bfloat162* r = (const __nv_bfloat162*)((const __nv_bfloat16*)(my + L.gr) + ((size_t)s * MK_TMAX + t) * Hc + o);
        const float2 r0 = __bfloat1622float2(__ldcg(r)), r1 = __bfloat1622float2(__ldcg(r + 1));
        ((float4*)a.out)[i] = make_float4(r0.x, r0.y, r1.x, r1.y);
        ((float4*)(a.out + (size_t)T * a.H))[i] = __ldcg((const float4*)((const float*)(my + L.gs) + ((size_t)s * MK_TMAX + t) * Hc + o));
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        if (atomicAdd(a.ctl + 3, 1) == (int)gridDim.x - 1) { a.ctl[3] = 0; __threadfence(); atomicExch(a.ctl, (int)e); }
    }
}


// ---------------- small-T finalize: all-gather of the FULL partial rows, then every rank reduces + normalises locally ----------------
// For T <= 4 (R = 9T rows): 3 one-destination push phases of [R, H] (fp32 or bf16), one wait, then local work only. No ss
// round trip and no output all-gather (3 cross-GPU waits -> 1). All ranks sum the same 4 partials in rank order with the
// same code, so the outputs stay bit-identical across ranks.
template <bool WIRE16>
__global__ void __launch_bounds__(256) mk_fin_agf(FinArgs a, float* Yf, float* SSP)
{
    __shared__ float sh[8];
    __shared__ float rs[8];
    const int me = a.me, T = a.T, H = a.H, R8 = 8 * T, R = 9 * T, G = gridDim.x;
    const uint32_t e = (uint32_t)(*(volatile int*)&a.ctl[0]) + 1u;
    const Lay L = lay_of(a.Hc, H);
    char* my = a.peer.p[me];
    const size_t slab = (size_t)MK_RMAX * a.Hc * 4;       // bytes per source slot (R * H * 4 <= slab for T <= 4)
    const int H4 = H / 4;
    auto src4 = [&](int j, int c4) -> float4 {
        if (j < R8) return __ldg((const float4*)(a.rows + (size_t)j * H) + c4);
        const __nv_bfloat162* s2 = (const __nv_bfloat162*)(a.shared + (size_t)(j - R8) * H) + 2 * c4;
        const float2 x0 = __bfloat1622float2(s2[0]), x1 = __bfloat1622float2(s2[1]);
        return make_float4(x0.x, x0.y, x1.x, x1.y);
    };
    for (int s = 1; s < TP; ++s)
    {
        const int d = (me + s) % TP;
        char* dst = a.peer.p[d] + L.recv + (size_t)me * slab;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < R * H4; i += G * blockDim.x)
        {
            const float4 v = src4(i / H4, i % H4);
            if (WIRE16)
            {
                __nv_bfloat162* q = (__nv_bfloat162*)dst + 2 * (size_t)i;
                q[0] = __floats2bfloat162_rn(v.x, v.y); q[1] = __floats2bfloat162_rn(v.z, v.w);
            }
            else ((float4*)dst)[i] = v;
        }
        flag_block(a.peer.p[d], L.flagd, me, e);
        if (s < TP - 1) gbar(a.ctl);
    }
    wait_all(my, L.flagd, me, e, G);
    // reduce: item (row j, chunk q of 8 x 1024 columns); partial ss per (row, chunk)
    for (int it = blockIdx.x; it < R * 8; it += G)
    {
        const int j = it / 8, q = it % 8;
        float ssl = 0.f;
        for (int c4 = q * 256 + threadIdx.x; c4 < (q + 1) * 256; c4 += blockDim.x)
        {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int s = 0; s < TP; ++s)
            {
                float4 v;
                if (s == me)
                {
                    v = src4(j, c4);
                    if (WIRE16)
                    {
                        v.x = __bfloat162float(__float2bfloat16_rn(v.x)); v.y = __bfloat162float(__float2bfloat16_rn(v.y));
                        v.z = __bfloat162float(__float2bfloat16_rn(v.z)); v.w = __bfloat162float(__float2bfloat16_rn(v.w));
                    }
                }
                else if (WIRE16)
                {
                    const __nv_bfloat162* r = (const __nv_bfloat162*)(my + L.recv + (size_t)s * slab) + 2 * ((size_t)j * H4 + c4);
                    const float2 x0 = __bfloat1622float2(__ldcg(r)), x1 = __bfloat1622float2(__ldcg(r + 1));
                    v = make_float4(x0.x, x0.y, x1.x, x1.y);
                }
                else v = __ldcg((const float4*)(my + L.recv + (size_t)s * slab) + (size_t)j * H4 + c4);
                acc[0] += v.x; acc[1] += v.y; acc[2] += v.z; acc[3] += v.w;
            }
            __stcg((float4*)(Yf + (size_t)j * H) + c4, make_float4(acc[0], acc[1], acc[2], acc[3]));
            ssl += acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2] + acc[3] * acc[3];
        }
        ssl = block_sum(ssl, sh);
        if (threadIdx.x == 0) SSP[it] = ssl;
    }
    gbar(a.ctl);
    // normalise + weighted sum: item (token t, chunk q)
    for (int it = blockIdx.x; it < T * 8; it += G)
    {
        const int t = it / 8, q = it % 8;
        if (threadIdx.x < 8)
        {
            const int j = t * 8 + threadIdx.x; float s2 = 0.f;
            for (int p = 0; p < 8; ++p) s2 += __ldcg(SSP + j * 8 + p);
            rs[threadIdx.x] = rsqrtf(s2 / (float)H + a.eps);
        }
        __syncthreads();
        for (int c2 = q * 512 + threadIdx.x; c2 < (q + 1) * 512; c2 += blockDim.x)
        {
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                const float2 y = __ldcg((const float2*)(Yf + (size_t)(t * 8 + k) * H) + c2);
                const float2 c = __ldg((const float2*)(a.scale + (size_t)a.ids[t * 8 + k] * H) + c2);
                const float wk = a.w[t * 8 + k];
                const float2 n = __bfloat1622float2(__floats2bfloat162_rn(y.x * rs[k] * c.x, y.y * rs[k] * c.y));
                s0 += n.x * wk; s1 += n.y * wk;
            }
            const float2 o = __bfloat1622float2(__floats2bfloat162_rn(s0, s1));
            ((float2*)(a.out + (size_t)t * H))[c2] = o;
            ((float2*)(a.out + ((size_t)T + t) * H))[c2] = __ldcg((const float2*)(Yf + (size_t)(R8 + t) * H) + c2);
        }
        __syncthreads();
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        if (atomicAdd(a.ctl + 3, 1) == (int)gridDim.x - 1) { a.ctl[3] = 0; __threadfence(); atomicExch(a.ctl, (int)e); }
    }
}
void fin_agf(std::vector<int64_t> peer, int64_t me, torch::Tensor rows, torch::Tensor shared, torch::Tensor ids, torch::Tensor w,
             torch::Tensor scale, double eps, torch::Tensor out, torch::Tensor Yf, torch::Tensor SSP, torch::Tensor ctl, int64_t G, int64_t wire16)
{
    const int T = shared.size(0), H = shared.size(1);
    TORCH_CHECK(T >= 1 && T <= 4 && H == 8192 && G >= 1 && G <= MK_GMAX, "mk_fin_agf: T <= 4, H 8192");
    TORCH_CHECK(Yf.numel() >= (int64_t)9 * T * H && SSP.numel() >= (int64_t)9 * T * 8, "agf scratch");
    TORCH_CHECK(rows.scalar_type() == at::kFloat && rows.is_contiguous() && shared.scalar_type() == at::kBFloat16 && shared.is_contiguous(), "agf in");
    FinArgs a{};
    a.peer = peers_of(peer); a.me = me; a.T = T; a.H = H; a.Hc = H / TP;
    a.rows = (const float*)rows.data_ptr(); a.shared = (const __nv_bfloat16*)shared.data_ptr();
    a.ids = (const int64_t*)ids.data_ptr(); a.w = (const float*)w.data_ptr(); a.scale = (const float*)scale.data_ptr();
    a.eps = (float)eps; a.out = (float*)out.data_ptr(); a.ctl = (int*)ctl.data_ptr(); a.psync = 1;
    auto st = at::cuda::getCurrentCUDAStream();
    if (wire16) mk_fin_agf<true><<<G, 256, 0, st>>>(a, (float*)Yf.data_ptr(), (float*)SSP.data_ptr());
    else mk_fin_agf<false><<<G, 256, 0, st>>>(a, (float*)Yf.data_ptr(), (float*)SSP.data_ptr());
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "mk_fin_agf: ", cudaGetErrorString(e));
}

// one-shot bf16 all-reduce: grid NB blocks over n elements (n % 8 == 0); fp32 sum in rank order -> bf16
struct ArArgs { Peers peer; int me, n, H, Hc, mode; const __nv_bfloat16* in; __nv_bfloat16* out; int* ctl; };
__global__ void __launch_bounds__(256) mk_ar(ArArgs a)
{
    const uint32_t e = (uint32_t)(*(volatile int*)&a.ctl[0]) + 1u;
    const Lay L = lay_of(a.Hc, a.H);
    const int me = a.me, par = e & 1;
    const int n8 = a.n / 8, per = (n8 + gridDim.x - 1) / gridDim.x, b0 = blockIdx.x * per, b1 = min(n8, b0 + per);
    const size_t slot = (size_t)MK_TMAX * a.H;   // elements per [src]
    for (int sft = 1; sft < TP; ++sft)          // one destination per phase (multi-peer PCIe writes collapse)
    {
        const int d = (me + sft) % TP;
        uint4* dst = (uint4*)((__nv_bfloat16*)(a.peer.p[d] + L.ar) + ((size_t)par * TP + me) * slot);
        for (int i = b0 + threadIdx.x; i < b1; i += blockDim.x) dst[i] = __ldg((const uint4*)a.in + i);
        __syncthreads();
        if (threadIdx.x == 0)
        {
            uint32_t* f = (uint32_t*)(a.peer.p[d] + L.flaga) + ((size_t)me * AR_NBMAX + blockIdx.x) * 32;
            if (!(a.mode & 1)) __threadfence_system();
            st_rel_sys(f, e);
        }
        if ((a.mode & 8) && sft < TP - 1) gbar(a.ctl + 1);
    }
    if (threadIdx.x < TP && threadIdx.x != me)
        spin_eq((const uint32_t*)(a.peer.p[me] + L.flaga) + ((size_t)threadIdx.x * AR_NBMAX + blockIdx.x) * 32, e);
    __syncthreads();
    const char* my = a.peer.p[me];
    for (int i = b0 + threadIdx.x; i < b1; i += blockDim.x)
    {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int s = 0; s < TP; ++s)
        {
            uint4 v = s == me ? __ldg((const uint4*)a.in + i)
                              : __ldcg((const uint4*)((const __nv_bfloat16*)(my + L.ar) + ((size_t)par * TP + s) * slot) + i);
            const __nv_bfloat162* h = (const __nv_bfloat162*)&v;
            #pragma unroll
            for (int k = 0; k < 4; ++k) { float2 f = __bfloat1622float2(h[k]); acc[2 * k] += f.x; acc[2 * k + 1] += f.y; }
        }
        uint4 o; __nv_bfloat162* oh = (__nv_bfloat162*)&o;
        #pragma unroll
        for (int k = 0; k < 4; ++k) oh[k] = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
        ((uint4*)a.out)[i] = o;
    }
    if (threadIdx.x == 0)
    {
        __threadfence();
        if (atomicAdd(a.ctl + 1, 1) == (int)gridDim.x - 1) { a.ctl[1] = 0; __threadfence(); atomicExch(a.ctl, (int)e); }
    }
}



// ---------------- attention boundary: phased bf16 all-reduce of the wo partials fused with Ergo residual_norm ----------------
// out rows identical on every rank: fp32 sum of the 4 bf16 partials in rank order -> bf16 (= the all-reduced wo output),
// then residual_norm (no shared term): b = rmsnorm(branch) * post_w; res = bcoef * b + rcoef * res; next = bf16(rmsnorm(res) * next_w)
struct ArRnArgs
{
    Peers peer; int me, T, H, Hc;
    const __nv_bfloat16* in; const float* residual; const float* post_w; const float* bcoef; const float* rcoef; const float* next_w;
    float eps; float* res_out; __nv_bfloat16* next_in; int* ctl;
};
#define RN_PT 32   // H / 256 elements per thread (H = 8192)
__global__ void __launch_bounds__(256) mk_arrn(ArRnArgs a)
{
    __shared__ float sh[8];
    const uint32_t e = (uint32_t)(*(volatile int*)&a.ctl[0]) + 1u;
    const Lay L = lay_of(a.Hc, a.H);
    const int me = a.me, par = e & 1, G = gridDim.x;
    const size_t slot = (size_t)MK_TMAX * a.H;
    const int n8 = a.T * a.H / 8, per = (n8 + G - 1) / G, b0 = blockIdx.x * per, b1 = min(n8, b0 + per);
    for (int sft = 1; sft < TP; ++sft)
    {
        const int d = (me + sft) % TP;
        uint4* dst = (uint4*)((__nv_bfloat16*)(a.peer.p[d] + L.ar) + ((size_t)par * TP + me) * slot);
        for (int i = b0 + threadIdx.x; i < b1; i += blockDim.x) dst[i] = __ldg((const uint4*)a.in + i);
        __syncthreads();
        if (threadIdx.x == 0) { __threadfence_system(); st_rel_sys((uint32_t*)(a.peer.p[d] + L.flaga) + ((size_t)me * AR_NBMAX + blockIdx.x) * 32, e); }
        if (sft < TP - 1) gbar(a.ctl + 1);
    }
    // every row needs every block's piece from every peer
    for (int i = threadIdx.x; i < TP * G; i += blockDim.x)
    {
        const int s = i / G, b = i % G;
        if (s != me) spin_eq((const uint32_t*)(a.peer.p[me] + L.flaga) + ((size_t)s * AR_NBMAX + b) * 32, e);
    }
    __syncthreads();
    const char* my = a.peer.p[me];
    for (int t = blockIdx.x; t < a.T; t += G)
    {
        float v[RN_PT]; float ss = 0.f;
        #pragma unroll
        for (int u = 0; u < RN_PT / 8; ++u)
        {
            const int i8 = t * (a.H / 8) + u * 256 + threadIdx.x;   // uint4 index
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int s = 0; s < TP; ++s)
            {
                const uint4 q = s == me ? __ldg((const uint4*)a.in + i8)
                                        : __ldcg((const uint4*)((const __nv_bfloat16*)(my + L.ar) + ((size_t)par * TP + s) * slot) + i8);
                const __nv_bfloat162* h = (const __nv_bfloat162*)&q;
                #pragma unroll
                for (int k = 0; k < 4; ++k) { const float2 f = __bfloat1622float2(h[k]); acc[2 * k] += f.x; acc[2 * k + 1] += f.y; }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) { const float b = __bfloat162float(__float2bfloat16_rn(acc[k])); v[u * 8 + k] = b; ss += b * b; }
        }
        float rstd = rsqrtf(block_sum(ss, sh) / (float)a.H + a.eps);
        float ss2 = 0.f;
        #pragma unroll
        for (int u = 0; u < RN_PT / 8; ++u)
        {
            const int c0 = (u * 256 + threadIdx.x) * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                const int c = c0 + k;
                const float b = v[u * 8 + k] * rstd * a.post_w[c];
                const float r = a.bcoef[c] * b + a.rcoef[c] * a.residual[(size_t)t * a.H + c];
                v[u * 8 + k] = r; ss2 += r * r;
                a.res_out[(size_t)t * a.H + c] = r;
            }
        }
        rstd = rsqrtf(block_sum(ss2, sh) / (float)a.H + a.eps);
        #pragma unroll
        for (int u = 0; u < RN_PT / 8; ++u)
        {
            const int c0 = (u * 256 + threadIdx.x) * 8;
            uint4 o; __nv_bfloat162* oh = (__nv_bfloat162*)&o;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                oh[k] = __floats2bfloat162_rn(v[u * 8 + 2 * k] * rstd * a.next_w[c0 + 2 * k], v[u * 8 + 2 * k + 1] * rstd * a.next_w[c0 + 2 * k + 1]);
            *(uint4*)(a.next_in + (size_t)t * a.H + c0) = o;
        }
    }
    if (threadIdx.x == 0)
    {
        __threadfence();
        if (atomicAdd(a.ctl + 1, 1) == (int)gridDim.x - 1) { a.ctl[1] = 0; __threadfence(); atomicExch(a.ctl, (int)e); }
    }
}
void arrn(std::vector<int64_t> peer, int64_t me, torch::Tensor in, torch::Tensor residual, torch::Tensor post_w, torch::Tensor bcoef,
          torch::Tensor rcoef, torch::Tensor next_w, double eps, torch::Tensor res_out, torch::Tensor next_in, torch::Tensor ctl, int64_t G)
{
    const int T = in.size(0), H = in.size(1);
    TORCH_CHECK(H == 256 * RN_PT && T >= 1 && T <= MK_TMAX && G >= 1 && G <= AR_NBMAX, "arrn: H 8192, T <= 16");
    TORCH_CHECK(in.scalar_type() == at::kBFloat16 && in.is_contiguous() && residual.scalar_type() == at::kFloat && residual.is_contiguous(), "arrn in bf16, residual f32");
    TORCH_CHECK(post_w.scalar_type() == at::kFloat && bcoef.scalar_type() == at::kFloat && rcoef.scalar_type() == at::kFloat && next_w.scalar_type() == at::kFloat, "arrn weights f32");
    TORCH_CHECK(res_out.scalar_type() == at::kFloat && next_in.scalar_type() == at::kBFloat16 && res_out.is_contiguous() && next_in.is_contiguous(), "arrn outs");
    ArRnArgs a{}; a.peer = peers_of(peer); a.me = me; a.T = T; a.H = H; a.Hc = H / TP;
    a.in = (const __nv_bfloat16*)in.data_ptr(); a.residual = (const float*)residual.data_ptr(); a.post_w = (const float*)post_w.data_ptr();
    a.bcoef = (const float*)bcoef.data_ptr(); a.rcoef = (const float*)rcoef.data_ptr(); a.next_w = (const float*)next_w.data_ptr();
    a.eps = (float)eps; a.res_out = (float*)res_out.data_ptr(); a.next_in = (__nv_bfloat16*)next_in.data_ptr(); a.ctl = (int*)ctl.data_ptr();
    mk_arrn<<<G, 256, 0, at::cuda::getCurrentCUDAStream()>>>(a);
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "mk_arrn: ", cudaGetErrorString(e));
}


// ---------------- Ergo residual_norm for decode rows: 4-CTA cluster per row (DSMEM reductions) ----------------
// = vllm/models/ergo/ops._residual_norm_kernel (fp32 per row): optional shared term bf16(bf16(shared / rms(shared) *
// shared_scale) + branch); branch = rmsnorm(branch) * post_w; res = bcoef * branch + rcoef * res; next = bf16(rmsnorm(res) * next_w)
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
template <bool SH, typename TB>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256) mk_resnorm(const TB* branch, const float* shared, const float* sscale,
    const float* post_w, const float* bcoef, const float* rcoef, const float* residual, const float* next_w, float* res_out,
    __nv_bfloat16* next_in, int H, float eps)
{
    cg::cluster_group cl = cg::this_cluster();
    __shared__ float red[3][8];
    __shared__ float part[3];
    const int row = blockIdx.x / 4, q = cl.block_rank(), W = H / 4, c0 = q * W;   // this CTA: cols [c0, c0 + W)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int PT = 8;                                   // W = 2048 = 256 threads x 8
    float b[PT], sh[PT];
    const size_t ro = (size_t)row * H + c0 + tid * PT;
    #pragma unroll
    for (int i = 0; i < PT; ++i) b[i] = to_f(branch[ro + i]);
    auto cl_sum = [&](float v, int slot) -> float {
        #pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[slot][warp] = v;
        __syncthreads();
        if (tid == 0) { float s = 0.f; for (int i = 0; i < 8; ++i) s += red[slot][i]; part[slot] = s; }
        cl.sync();
        float tot = 0.f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) tot += *cl.map_shared_rank(&part[slot], r);   // same order on every CTA
        return tot;
    };
    if constexpr (SH)
    {
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < PT; ++i) { sh[i] = shared[ro + i]; ss += sh[i] * sh[i]; }
        const float rms = sqrtf(cl_sum(ss, 0) / (float)H + eps);
        #pragma unroll
        for (int i = 0; i < PT; ++i)
        {
            const float sv = __bfloat162float(__float2bfloat16_rn(sh[i] / rms * sscale[c0 + tid * PT + i]));
            b[i] = __bfloat162float(__float2bfloat16_rn(b[i] + sv));
        }
    }
    float ssb = 0.f;
    #pragma unroll
    for (int i = 0; i < PT; ++i) ssb += b[i] * b[i];
    const float rstd = rsqrtf(cl_sum(ssb, 1) / (float)H + eps);
    float ssr = 0.f;
    #pragma unroll
    for (int i = 0; i < PT; ++i)
    {
        const int c = c0 + tid * PT + i;
        const float x = b[i] * rstd * post_w[c];
        const float r = bcoef[c] * x + rcoef[c] * residual[ro + i];
        b[i] = r; ssr += r * r; res_out[ro + i] = r;
    }
    const float rstd2 = rsqrtf(cl_sum(ssr, 2) / (float)H + eps);
    #pragma unroll
    for (int i = 0; i < PT; i += 2)
    {
        const int c = c0 + tid * PT + i;
        *(__nv_bfloat162*)(next_in + ro + i) = __floats2bfloat162_rn(b[i] * rstd2 * next_w[c], b[i + 1] * rstd2 * next_w[c + 1]);
    }
    cl.sync();   // keep this CTA's smem alive until every peer read it
}
void resnorm(torch::Tensor branch, c10::optional<torch::Tensor> shared, c10::optional<torch::Tensor> sscale, torch::Tensor post_w,
             torch::Tensor bcoef, torch::Tensor rcoef, torch::Tensor residual, torch::Tensor next_w, double eps,
             torch::Tensor res_out, torch::Tensor next_in)
{
    const int T = residual.size(0), H = residual.size(1);
    TORCH_CHECK(H == 4 * 256 * 8 && next_in.scalar_type() == at::kBFloat16 && residual.scalar_type() == at::kFloat, "resnorm: H 8192");
    auto st = at::cuda::getCurrentCUDAStream();
    const bool sh = shared.has_value() && shared->defined();
#define RN(SHV, TBT) mk_resnorm<SHV, TBT><<<T * 4, 256, 0, st>>>((const TBT*)branch.data_ptr(), SHV ? (const float*)shared->data_ptr() : nullptr, \
        SHV ? (const float*)sscale->data_ptr() : nullptr, (const float*)post_w.data_ptr(), (const float*)bcoef.data_ptr(), (const float*)rcoef.data_ptr(), \
        (const float*)residual.data_ptr(), (const float*)next_w.data_ptr(), (float*)res_out.data_ptr(), (__nv_bfloat16*)next_in.data_ptr(), H, (float)eps)
    if (branch.scalar_type() == at::kBFloat16) { if (sh) RN(true, __nv_bfloat16); else RN(false, __nv_bfloat16); }
    else { TORCH_CHECK(branch.scalar_type() == at::kFloat); if (sh) RN(true, float); else RN(false, float); }
#undef RN
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "mk_resnorm: ", cudaGetErrorString(e));
}

// ---------------- router epilogue: sigmoid + bias top-8, sanitiser, routing counts, fp16 x ----------------
// grid T blocks x 256 threads. warp 0: top-8 of token t (selection by sigmoid(l) + bias, ties -> lower id; weight =
// sigmoid(l), renormalised by the k-ordered sum, times rsf). Rows with a non-finite / duplicate pick get ids 0..7
// (= ergo_nq's junk-id clamp) and count weight 0; padding rows (pad != nullptr) count weight 0.
__device__ __forceinline__ void topk_token(const float* logits, const float* bias, float rsf, int renorm_mode, int t,
                                           int64_t* ids, float* w, float* cnt, const bool* pad, int lane)
{
    float s[8], c[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const int e = i * 32 + lane;
        const float l = logits[t * 256 + e];
        s[i] = 1.f / (1.f + expf(-l));
        c[i] = s[i] + bias[e];
    }
    int pick[8]; float ws[8]; bool bad = false;
    #pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        float bv = -INFINITY; int bi = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { const int e = i * 32 + lane; if (c[i] > bv || (c[i] == bv && e < bi)) { bv = c[i]; bi = e; } }
        #pragma unroll
        for (int o = 16; o; o >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi < 0 || bi >= 256) { bad = true; bi = 0; }
        pick[k] = bi;
        ws[k] = __shfl_sync(0xffffffffu, s[(bi >> 5) & 7], bi & 31);
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (i * 32 + lane == bi) c[i] = -INFINITY;
    }
    for (int k = 0; k < 8; ++k) for (int m = 0; m < k; ++m) bad |= pick[k] == pick[m];
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += ws[k];
    if (lane < 8)
    {
        const int k = lane; float v = ws[k];
        if (renorm_mode == 0) v = v / sum * rsf;
        else if (renorm_mode == 1) v = v * (rsf / sum);
        else v = (v / sum) * rsf;
        w[t * 8 + k] = v;
        const int e = bad ? k : pick[k];
        ids[t * 8 + k] = e;
        if (cnt) { const float cw = (bad || (pad && pad[t])) ? 0.f : 1.f; if (cw != 0.f) atomicAdd(cnt + e, cw); }
    }
}

__global__ void __launch_bounds__(256) mk_route(const float* logits, const float* bias, float rsf, int renorm_mode,
                                                const __nv_bfloat16* x, __half* xh, int H, int64_t* ids, float* w,
                                                float* cnt, const bool* pad)
{
    // grid (T, NC): block (t, c) casts chunk c of row t (uint4 = 8 values per thread); warp 0 of block (t, 0) runs top-8
    const int t = blockIdx.x, NC = gridDim.y, n8 = H / 8, per = (n8 + NC - 1) / NC, i0 = blockIdx.y * per;
    if (blockIdx.y == 0 && threadIdx.x < 32) topk_token(logits, bias, rsf, renorm_mode, t, ids, w, cnt, pad, threadIdx.x);
    for (int i = i0 + threadIdx.x; i < min(n8, i0 + per); i += blockDim.x)
    {
        const uint4 q = __ldg((const uint4*)(x + (size_t)t * H) + i);
        const __nv_bfloat162* b = (const __nv_bfloat162*)&q; uint4 o; __half2* h = (__half2*)&o;
        #pragma unroll
        for (int k = 0; k < 4; ++k) h[k] = __float22half2_rn(__bfloat1622float2(b[k]));
        ((uint4*)(xh + (size_t)t * H))[i] = o;
    }
}

// router GEMV + top-8 in one launch: 128 blocks x 64 threads, warp = one expert, all T (<= 16) tokens; logits fp32
// (lane-sequential partial sums + fixed xor tree: deterministic); the last block to finish runs top-8 for every token.
template <int TT>
__global__ void __launch_bounds__(64) mk_router(const __nv_bfloat16* x, const __nv_bfloat16* Wg, int T, int H, float* logits,
                                                const float* bias, float rsf, int renorm_mode, __half* xh, int64_t* ids,
                                                float* w, float* cnt, const bool* pad, int* done)
{
    __shared__ int last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, e = blockIdx.x * 2 + warp;
    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    const uint4* wr = (const uint4*)(Wg + (size_t)e * H);
    for (int k = lane; k < H / 8; k += 32)
    {
        const uint4 q = __ldg(wr + k);
        const __nv_bfloat162* qh = (const __nv_bfloat162*)&q;
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(qh[i]); wf[2 * i] = f.x; wf[2 * i + 1] = f.y; }
        #pragma unroll
        for (int t = 0; t < TT; ++t)
            if (t < T)
            {
                const uint4 xq = __ldg((const uint4*)(x + (size_t)t * H) + k);
                const __nv_bfloat162* xh2 = (const __nv_bfloat162*)&xq;
                float d = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(xh2[i]); d = fmaf(f.x, wf[2 * i], d); d = fmaf(f.y, wf[2 * i + 1], d); }
                acc[t] += d;
            }
    }
    #pragma unroll
    for (int t = 0; t < TT; ++t)
        if (t < T)
        {
            float v = acc[t];
            #pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) logits[t * 256 + e] = v;
        }
    // fp16 copy of x (decode kernel input): spread over the grid
    for (int i = blockIdx.x * 64 + threadIdx.x; i < T * H / 2; i += gridDim.x * 64)
        ((__half2*)xh)[i] = __float22half2_rn(__bfloat1622float2(((const __nv_bfloat162*)x)[i]));
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); last = atomicAdd(done, 1) == (int)gridDim.x - 1; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int t = warp; t < T; t += 2) topk_token(logits, bias, rsf, renorm_mode, t, ids, w, cnt, pad, lane);
    if (threadIdx.x == 0) *done = 0;
}


// router GEMV v2: 64 blocks x 4 warps (warp = expert), x staged per 1024-column chunk in smem and shared by the block's
// 4 experts; lane-sequential fp32 partials + fixed xor tree (deterministic); last block: top-8 per token; the fp16 cast of
// x is spread over the grid.
template <int TT>
__global__ void __launch_bounds__(128) mk_router2(const __nv_bfloat16* x, const __nv_bfloat16* Wg, int T, int H, float* logits,
                                                  const float* bias, float rsf, int renorm_mode, __half* xh, int64_t* ids,
                                                  float* w, float* cnt, const bool* pad, int* done)
{
    __shared__ __align__(16) __nv_bfloat16 xs[TT * 1024];
    __shared__ int last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, e = blockIdx.x * 4 + warp;
    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    for (int k0 = 0; k0 < H; k0 += 1024)
    {
        __syncthreads();
        for (int i = threadIdx.x; i < T * 128; i += 128)        // T rows x 128 uint4
        {
            const int t = i / 128, c = i % 128;
            ((uint4*)xs)[t * 128 + c] = __ldg((const uint4*)(x + (size_t)t * H + k0) + c);
        }
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 4; ++u)                             // lane: uint4 index lane + 32u of the chunk
        {
            const int c = lane + 32 * u;
            const uint4 q = __ldg((const uint4*)(Wg + (size_t)e * H + k0) + c);
            const __nv_bfloat162* qh = (const __nv_bfloat162*)&q;
            float wf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(qh[i]); wf[2 * i] = f.x; wf[2 * i + 1] = f.y; }
            #pragma unroll
            for (int t = 0; t < TT; ++t)
                if (t < T)
                {
                    const uint4 xq = ((const uint4*)xs)[t * 128 + c];
                    const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xq;
                    float d = 0.f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(x2[i]); d = fmaf(f.x, wf[2 * i], d); d = fmaf(f.y, wf[2 * i + 1], d); }
                    acc[t] += d;
                }
        }
    }
    #pragma unroll
    for (int t = 0; t < TT; ++t)
        if (t < T)
        {
            float v = acc[t];
            #pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) logits[t * 256 + e] = v;
        }
    for (int i = blockIdx.x * 128 + threadIdx.x; i < T * H / 8; i += gridDim.x * 128)
    {
        const uint4 q = __ldg((const uint4*)x + i);
        const __nv_bfloat162* b = (const __nv_bfloat162*)&q; uint4 o; __half2* h = (__half2*)&o;
        #pragma unroll
        for (int k = 0; k < 4; ++k) h[k] = __float22half2_rn(__bfloat1622float2(b[k]));
        ((uint4*)xh)[i] = o;
    }
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); last = atomicAdd(done, 1) == (int)gridDim.x - 1; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int t = warp; t < T; t += 4) topk_token(logits, bias, rsf, renorm_mode, t, ids, w, cnt, pad, lane);
    if (threadIdx.x == 0) *done = 0;
}

void router(torch::Tensor x, torch::Tensor Wg, torch::Tensor logits, torch::Tensor bias, double rsf, int64_t renorm_mode,
            torch::Tensor xh, torch::Tensor ids, torch::Tensor w, int64_t cnt_ptr, int64_t pad_ptr, torch::Tensor done, int64_t version)
{
    const int T = x.size(0), H = x.size(1);
    TORCH_CHECK(T >= 1 && T <= 16 && H % 1024 == 0 && Wg.size(0) == 256 && Wg.size(1) == H && H % 256 == 0, "router: T <= 16, Wg [256, H]");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && Wg.scalar_type() == at::kBFloat16 && x.is_contiguous() && Wg.is_contiguous(), "router bf16");
    auto st = at::cuda::getCurrentCUDAStream();
#define RL(TT) mk_router<TT><<<128, 64, 0, st>>>((const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)Wg.data_ptr(), T, H, \
        (float*)logits.data_ptr(), (const float*)bias.data_ptr(), (float)rsf, (int)renorm_mode, (__half*)xh.data_ptr(), \
        (int64_t*)ids.data_ptr(), (float*)w.data_ptr(), (float*)cnt_ptr, (const bool*)pad_ptr, (int*)done.data_ptr())
#define RL2(TT) mk_router2<TT><<<64, 128, 0, st>>>((const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)Wg.data_ptr(), T, H, \
        (float*)logits.data_ptr(), (const float*)bias.data_ptr(), (float)rsf, (int)renorm_mode, (__half*)xh.data_ptr(), \
        (int64_t*)ids.data_ptr(), (float*)w.data_ptr(), (float*)cnt_ptr, (const bool*)pad_ptr, (int*)done.data_ptr())
    if (version == 2) { if (T <= 1) RL2(1); else if (T <= 2) RL2(2); else if (T <= 4) RL2(4); else if (T <= 8) RL2(8); else RL2(16); }
    else { if (T <= 1) RL(1); else if (T <= 2) RL(2); else if (T <= 4) RL(4); else if (T <= 8) RL(8); else RL(16); }
#undef RL
#undef RL2
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "mk_router: ", cudaGetErrorString(e));
}

void route(torch::Tensor logits, torch::Tensor bias, double rsf, int64_t renorm_mode, torch::Tensor x, torch::Tensor xh,
           torch::Tensor ids, torch::Tensor w, int64_t cnt_ptr, int64_t pad_ptr)
{
    const int T = x.size(0), H = x.size(1);
    TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.is_contiguous() && logits.size(1) == 256 && bias.scalar_type() == at::kFloat, "logits [T,256] f32");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && xh.scalar_type() == at::kHalf && ids.scalar_type() == at::kLong && w.scalar_type() == at::kFloat, "route dtypes");
    mk_route<<<dim3(T, 4), 256, 0, at::cuda::getCurrentCUDAStream()>>>((const float*)logits.data_ptr(), (const float*)bias.data_ptr(), (float)rsf,
        (int)renorm_mode, (const __nv_bfloat16*)x.data_ptr(), (__half*)xh.data_ptr(), H, (int64_t*)ids.data_ptr(), (float*)w.data_ptr(),
        (float*)cnt_ptr, (const bool*)pad_ptr);
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "mk_route: ", cudaGetErrorString(e));
}


__global__ void mk_push(const uint4* src, uint4* dst, int64_t n16)
{
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n16; i += (int64_t)gridDim.x * blockDim.x) dst[i] = src[i];
}
void push(int64_t src, int64_t dst, int64_t bytes, int64_t nb)
{
    mk_push<<<nb, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src, (uint4*)dst, bytes / 16);
}


__global__ void mk_pingpong(uint32_t* peer_flag, uint32_t* own_flag, int iters, int initiator, uint32_t base)
{
    if (threadIdx.x) return;
    for (int i = 1; i <= iters; ++i)
    {
        if (initiator) { st_rel_sys(peer_flag, base + i); while (ld_acq_sys(own_flag) != base + i) {} }
        else { while (ld_acq_sys(own_flag) != base + i) {} st_rel_sys(peer_flag, base + i); }
    }
}
void pingpong(int64_t peer_flag, int64_t own_flag, int64_t iters, int64_t initiator, int64_t base)
{
    mk_pingpong<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>((uint32_t*)peer_flag, (uint32_t*)own_flag, iters, initiator, (uint32_t)base);
}

// ---------------- host side ----------------

int64_t region_bytes(int64_t H) { return lay_of((int)H / TP, (int)H).end; }
int64_t timeouts() { int v = 0; cudaMemcpyFromSymbol(&v, g_mk_timeouts, sizeof(int)); return v; }

std::vector<int64_t> ipc_alloc(int64_t bytes)
{   // -> [ptr, handle bytes as 8 x int64]
    void* p = nullptr;
    TORCH_CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "ipc cudaMalloc");
    TORCH_CHECK(cudaMemset(p, 0, bytes) == cudaSuccess, "ipc memset");
    cudaIpcMemHandle_t h; TORCH_CHECK(cudaIpcGetMemHandle(&h, p) == cudaSuccess, "ipc handle");
    static_assert(sizeof(h) == 64, "handle");
    std::vector<int64_t> r(9); r[0] = (int64_t)p; memcpy(&r[1], &h, 64);
    return r;
}

int64_t ipc_open(std::vector<int64_t> hv)
{
    cudaIpcMemHandle_t h; memcpy(&h, hv.data(), 64);
    void* p = nullptr;
    cudaError_t e = cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess);
    TORCH_CHECK(e == cudaSuccess, "ipc open: ", cudaGetErrorString(e));
    return (int64_t)p;
}

void fin(std::vector<int64_t> peer, int64_t me, torch::Tensor rows, torch::Tensor shared, torch::Tensor ids, torch::Tensor w,
         torch::Tensor scale, double eps, torch::Tensor out, torch::Tensor Y, torch::Tensor SS, torch::Tensor ctl, int64_t G, int64_t wire16, int64_t psync)
{
    const int T = shared.size(0), H = shared.size(1);
    TORCH_CHECK(T >= 1 && T <= MK_TMAX && H % (TP * 8) == 0 && G >= 1 && G <= MK_GMAX, "mk_fin: T <= 16, G <= 64");
    TORCH_CHECK(rows.scalar_type() == at::kFloat && rows.is_contiguous() && rows.size(0) >= 8 * T && rows.size(1) == H, "rows [8T, H] f32");
    TORCH_CHECK(shared.scalar_type() == at::kBFloat16 && shared.is_contiguous(), "shared [T, H] bf16");
    TORCH_CHECK(ids.scalar_type() == at::kLong && ids.is_contiguous() && w.scalar_type() == at::kFloat && w.is_contiguous(), "ids i64 / w f32");
    TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.is_contiguous() && out.scalar_type() == at::kFloat && out.is_contiguous(), "scale/out f32");
    FinArgs a{};
    a.peer = peers_of(peer); a.me = me; a.T = T; a.H = H; a.Hc = H / TP;
    a.rows = (const float*)rows.data_ptr(); a.shared = (const __nv_bfloat16*)shared.data_ptr();
    a.ids = (const int64_t*)ids.data_ptr(); a.w = (const float*)w.data_ptr(); a.scale = (const float*)scale.data_ptr();
    a.eps = (float)eps; a.out = (float*)out.data_ptr(); a.Y = (float*)Y.data_ptr(); a.SS = (float*)SS.data_ptr(); a.ctl = (int*)ctl.data_ptr(); a.psync = (int)psync;
    auto st = at::cuda::getCurrentCUDAStream();
    if (wire16) mk_fin<true><<<G, 256, 0, st>>>(a);
    else mk_fin<false><<<G, 256, 0, st>>>(a);
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "mk_fin: ", cudaGetErrorString(e));
}

void ar(std::vector<int64_t> peer, int64_t me, torch::Tensor in, torch::Tensor out, torch::Tensor ctl, int64_t nb, int64_t H, int64_t mode)
{
    TORCH_CHECK(in.scalar_type() == at::kBFloat16 && in.is_contiguous() && out.is_contiguous() && in.numel() == out.numel(), "ar bf16");
    TORCH_CHECK(in.numel() % 8 == 0 && in.numel() <= (int64_t)MK_TMAX * H && nb <= AR_NBMAX, "ar size");
    ArArgs a{}; a.peer = peers_of(peer); a.me = me; a.mode = mode; a.n = in.numel(); a.H = H; a.Hc = H / TP;
    a.in = (const __nv_bfloat16*)in.data_ptr(); a.out = (__nv_bfloat16*)out.data_ptr(); a.ctl = (int*)ctl.data_ptr();
    mk_ar<<<nb, 256, 0, at::cuda::getCurrentCUDAStream()>>>(a);
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "mk_ar: ", cudaGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("region_bytes", &region_bytes); m.def("timeouts", &timeouts); m.def("ipc_alloc", &ipc_alloc); m.def("ipc_open", &ipc_open);
    m.def("fin", &fin); m.def("fin_agf", &fin_agf); m.def("ar", &ar); m.def("route", &route); m.def("router", &router); m.def("push", &push); m.def("pingpong", &pingpong); m.def("arrn", &arrn); m.def("resnorm", &resnorm);
}
