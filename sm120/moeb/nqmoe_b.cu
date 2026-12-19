// nq_moe_b: NestQuant routed-expert decode for GLM-5.3-Flash on the GB10 (agent moe-b, written from scratch for the
// Spark decode shapes: B = 1..8 rows, top-8 of 288, H = 4096, I = 2048, base bk = 5 (K=1.5, 96-bit records), gate|up
// residual rk = 2 (K=2.5, 160 bits), down residual rk = 10 (K=2.8125, 180 bits), hot = level 4, cold = level 2).
//
// Same table / plane / slot format as nqmoe.cu (sm120/NQ_RES_V2.md); the arithmetic of one decoded weight is the
// nqdec spec (bit-exact fp16 weights). What differs is the schedule. Five launches per layer, no float atomics, every
// reduction in a fixed order (bitwise deterministic run to run):
//   P  prep   grid S = B*topk pairs: block 0 dedups the routing into a run table (one run = one distinct expert + the
//             <= 8 pairs that picked it; hot runs first, then first occurrence); every block rotates its pair's input
//             once, xr[s] = fp16(WHT128(x * su_g)) | fp16(WHT128(x * su_u)), and z_g[s] = x V_gu^T (lr plane).
//   G  gate|up grid (I/128 * KSG, S): item = (run, 128 gate rows + the matching 128 up rows, K slice). 8 warps, warp w
//             owns gate strip w and up strip w of the group; each unit (16x128) is decoded ONCE and multiplied with all
//             of the run's tokens (tensor-core m16n8k16, tokens = N). Register-pipelined loads (depth D units / warp).
//             Partial sums -> pg[ks][s][2I] fp32 (plain stores).
//   M  mid    grid S: sum the KSG partials in order, WHT128, * sv, + lr, SwiGLU (clamp), lr-down z, * su_d, WHT128
//             (+ Sylvester to in_had_down) -> h[s] fp16, zd[s].
//   D  down   grid (H/128, S): item = (run, 128 output rows), full K = I. Same unit engine. -> pd[s][H] fp32.
//   C  combine grid (B, H/128/4): out[b] = sum_k rw * (WHT128(pd[s]) * sv_o + lr), k in order.
#include <cuda_fp16.h>
#include <stdint.h>
#ifndef NQB_NO_TORCH
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#endif

#ifndef NQB_SWIGLU_LIMIT
#define NQB_SWIGLU_LIMIT 10
#endif
#define TBL_W 20
#ifndef NQB_D
#define NQB_D 4      // units in flight per warp (register pipeline depth)
#endif
#ifndef NQB_MINB
#define NQB_MINB 2   // resident GEMV blocks per SM (register cap)
#endif
#define MAXS 64     // B * topk
#define MAXT 8      // tokens per run (= B max)

namespace nqb {
constexpr uint32_t HC = 0x83DCD12Du;

__host__ __device__ constexpr int popc16(int m) { int c = 0; for (int i = 0; i < 16; ++i) c += (m >> i) & 1; return c; }
__host__ __device__ constexpr int soff(int j, int KA, int MASK)
{
    int s = (j >> 4) * (16 * KA + popc16(MASK));
    for (int i = 0; i < (j & 15); ++i) s += KA + ((MASK >> i) & 1);
    return s;
}
__host__ __device__ constexpr bool aligned_win(int o) { return (o & 31) == 0 || (o & 31) == 8 || (o & 31) == 16; }
// windows sharing a residue mod 8 can reuse one 32-bit funnel result (byte selects): greedy cover of the plane's offsets
__host__ __device__ constexpr int funnel_start(int O, int KA, int MASK)
{
    int cov = -1, F = O;
    for (int j = 0; j < 64; ++j)
    {
        int o = soff(j, KA, MASK);
        if ((o & 7) != (O & 7) || aligned_win(o)) continue;
        if (o > cov) { F = o; cov = o + 16; }
        if (o == O) return F;
    }
    return O;
}
// 16-bit window starting at bit O of the (extended) ring stream w
template <int O, int KA, int MASK>
__device__ __forceinline__ uint32_t win(const uint32_t* w)
{
    constexpr int i = O >> 5, s = O & 31;
    if constexpr (s == 0) return w[i] & 0xFFFFu;
    else if constexpr (s == 16) return w[i] >> 16;
    else if constexpr (s == 8) return __byte_perm(w[i], 0u, 0x4421);
    else
    {
        constexpr int F = funnel_start(O, KA, MASK), t = (O - F) / 8, fi = F >> 5, fs = F & 31;
        uint32_t y;
        if constexpr (fs == 0) y = w[fi]; else y = __funnelshift_r(w[fi], w[fi + 1], fs);
        if constexpr (t == 0) return y & 0xFFFFu;
        else if constexpr (t == 1) return __byte_perm(y, 0u, 0x4421);
        else return y >> 16;
    }
}
__device__ __forceinline__ uint32_t dp4(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t s, uint32_t b)
{
    half2 r = __hfma2(*(half2*)&a, *(half2*)&s, *(half2*)&b);
    return *(uint32_t*)&r;
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Flash formats
constexpr int BKA = 1, BMASK = 0xAAAA;                 // base bk 5: K = 1.5, 96 bits / record (uint2 | uint)
template <int MODE> struct Res;
template <> struct Res<0> { static constexpr int KA = 2, M = 0xAAAA, NW = 5; };   // rk 2: 160 bits (uint4 | uint)
template <> struct Res<1> { static constexpr int KA = 2, M = 0xFBDE, NW = 6; };   // rk 10: 180 bits (uint4 | uint | ushort | 4-bit tail)

// one lane's share of one 16x128 unit
template <int MODE, bool HOT>
struct Unit { uint32_t b[3]; uint32_t r[HOT ? Res<MODE>::NW : 1]; uint32_t dl; uint32_t sg; };

struct Proj { const uint8_t* base; const uint8_t* p4; const uint32_t* d4; const uint8_t* var; size_t nrec; };

template <int MODE, bool HOT>
__device__ __forceinline__ void load_unit(Unit<MODE, HOT>& U, const Proj& P, int unit, int lane)
{
    const size_t rec = (size_t)unit * 32 + lane;
    const uint2 v = __ldg((const uint2*)P.base + rec);
    U.b[0] = v.x; U.b[1] = v.y; U.b[2] = __ldg((const uint32_t*)(P.base + P.nrec * 8) + rec);
    U.sg = P.var ? (uint32_t)__ldg(P.var + unit) : 0u;
    if constexpr (HOT)
    {
        const uint4 q = __ldg((const uint4*)P.p4 + rec);
        U.r[0] = q.x; U.r[1] = q.y; U.r[2] = q.z; U.r[3] = q.w;
        const uint8_t* p = P.p4 + P.nrec * 16;
        U.r[4] = __ldg((const uint32_t*)p + rec);
        if constexpr (MODE == 1)
        {
            p += P.nrec * 4;
            uint32_t hw = __ldg((const unsigned short*)p + rec);
            p += P.nrec * 2;
            const uint32_t t = (__ldg((const uint32_t*)p + (rec >> 3)) >> ((rec & 7) * 4)) & 15u;
            U.r[5] = hw | (t << 16);
        }
        U.dl = __ldg(P.d4 + unit);
    }
}

// decode one unit into A fragments and multiply with the B fragments of up to 8 tokens (xs rows, stride KSTR halves)
template <int MODE, bool HOT>
__device__ __forceinline__ void unit_mma(const Unit<MODE, HOT>& U, float* acc, const half* xs, int KSTR, int kc, int lane, int ntok)
{
    const int g = lane >> 2, t4 = lane & 3;
    const int src = (lane & ~3) | ((lane + 1) & 3);
    uint32_t w[5];
    w[0] = U.b[0]; w[1] = U.b[1]; w[2] = U.b[2];
    w[3] = __shfl_sync(0xffffffffu, U.b[0], src); w[4] = 0;
    const uint32_t sgm = ((U.sg >> (lane >> 2)) & 1u) * 0x80008000u;
    constexpr int NW = HOT ? Res<MODE>::NW : 1;
    uint32_t r[NW + 2];
    uint32_t Ah, Ch, Mrep = 0, Nrep = 0;
    if constexpr (HOT)
    {
        #pragma unroll
        for (int i = 0; i < NW; ++i) r[i] = U.r[i];
        const uint32_t nb = __shfl_sync(0xffffffffu, U.r[0], src);
        if constexpr (MODE == 0) { r[5] = nb; r[6] = 0; }
        else { r[5] = (r[5] & 0xFFFFFu) | (nb << 20); r[6] = nb >> 12; r[7] = 0; }
        const uint32_t Mb = U.dl & 0xFF, N = (U.dl >> 8) & 0xFF;
        Mrep = Mb * 0x01010101u; Nrep = N * 0x01010101u;
        const float rc = Mb ? __frcp_rn((float)Mb) : 0.f;
        const half ah = __float2half_rn(__fmul_rn(1.732421875f, rc));
        const float C = __fsub_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)N, rc), -3.453125f), -3.453125f), __fmul_rn(1024.f, __half2float(ah)));
        half2 a2 = __half2half2(ah), c2 = __half2half2(__float2half_rn(C));
        Ah = *(uint32_t*)&a2 ^ sgm; Ch = *(uint32_t*)&c2 ^ sgm;
    }
    else { Ah = 0x1eee1eeeu ^ sgm; Ch = 0xc931c931u ^ sgm; }
    const bool tok_ok = g < ntok;
    const half* xr = xs + g * KSTR + kc + t4 * 2;
#define PAIR(P, OUT)                                                                                                   \
    {                                                                                                                  \
        constexpr int b0 = soff(2 * (P), BKA, BMASK), b1 = soff(2 * (P) + 1, BKA, BMASK);                              \
        const uint32_t xb0 = win<b0, BKA, BMASK>(w) * HC, xb1 = win<b1, BKA, BMASK>(w) * HC;                           \
        if constexpr (!HOT) OUT = hfma2(__byte_perm(dp4(xb0, 0x01010101u, 0x6400u), dp4(xb1, 0x01010101u, 0x6400u), 0x5410), Ah, Ch); \
        else                                                                                                           \
        {                                                                                                              \
            constexpr int KA = Res<MODE>::KA, M = Res<MODE>::M, o0 = soff(2 * (P), KA, M), o1 = soff(2 * (P) + 1, KA, M); \
            uint32_t t0 = dp4(xb0, Mrep, 0x640080u), t1 = dp4(xb1, Mrep, 0x640080u);                                   \
            t0 = dp4(win<o0, KA, M>(r) * HC, Nrep, t0); t1 = dp4(win<o1, KA, M>(r) * HC, Nrep, t1);                    \
            OUT = hfma2(__byte_perm(t0, t1, 0x6521), Ah, Ch);                                                          \
        }                                                                                                              \
    }
#define KB(T)                                                                                                          \
    {                                                                                                                  \
        uint32_t a[4];                                                                                                 \
        PAIR(4 * T, a[0]) PAIR(4 * T + 1, a[1]) PAIR(4 * T + 2, a[2]) PAIR(4 * T + 3, a[3])                            \
        uint32_t b0 = 0, b1 = 0;                                                                                       \
        if (tok_ok) { b0 = *(const uint32_t*)(xr + T * 16); b1 = *(const uint32_t*)(xr + T * 16 + 8); }                \
        mma(cu, a, b0, b1);                                                                                            \
    }
    // short tensor-core accumulation chains (one 128-col unit), then exact fp32 adds: lower error than long MMA chains
    float cu[4] = {0.f, 0.f, 0.f, 0.f};
    KB(0) KB(1) KB(2) KB(3) KB(4) KB(5) KB(6) KB(7)
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += cu[i];
#undef KB
#undef PAIR
}

__device__ __forceinline__ void wht128(float* v, int lane)
{
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float o = __shfl_xor_sync(0xffffffffu, v[i], m); v[i] = (lane & m) ? (o - v[i]) : (v[i] + o); }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764f;
}
__device__ __forceinline__ void ld4h(const half* p, float* f)
{
    uint2 u = *(const uint2*)p; half2 a = *(half2*)&u.x, b = *(half2*)&u.y;
    f[0] = __low2float(a); f[1] = __high2float(a); f[2] = __low2float(b); f[3] = __high2float(b);
}
__device__ __forceinline__ void st4h(half* p, const float* v)
{
    half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
    uint2 u; u.x = *(uint32_t*)&h0; u.y = *(uint32_t*)&h1; *(uint2*)p = u;
}
__device__ __forceinline__ float swiglu(float g, float u)
{
    g = fminf(g, float(NQB_SWIGLU_LIMIT));
    u = fminf(fmaxf(u, -float(NQB_SWIGLU_LIMIT)), float(NQB_SWIGLU_LIMIT));
    return g / (1.f + __expf(-g)) * u;
}
}  // namespace nqb
using namespace nqb;

// run table (int32): [0] nruns, then per run (RUN_W ints): e, level, ntok, pad, slot[8]; then slot level [MAXS]
#define RUN_W 12
#define WK_LV (4 + MAXS * RUN_W)
#define WK_INTS (WK_LV + MAXS)

struct Args
{
    const half* x; const int64_t* sel; const half* rw; const int64_t* table;
    int B, topk, S, H, I, force_level;
    int* wk; half* xr; float* zg; float* pg; half* h; float* zd; float* pd; float* out; int* hits;
    int* cnt_g; int* cnt_d; float* zdp;   // fused path: arrival counters [MAXS][I/128] and [H/128] (zero on entry/exit), zd partials [S][I/128][4]
};

// ---------------------------------------------------------------------------------------------------------- prep
__global__ void __launch_bounds__(512) k_prep(Args a)
{
    __shared__ int64_t es[MAXS]; __shared__ int act[MAXS], lvs[MAXS], first[MAXS], rnk[MAXS];
    const int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int S = a.S;
    if (tid < S)
    {
        const int64_t e = a.sel[tid]; int lv = (int)__ldg(a.table + e * TBL_W);
        const bool on = __half2float(a.rw[tid]) != 0.f && lv > 0;
        if (a.force_level && lv > 0) lv = a.force_level;
        es[tid] = e; act[tid] = on; lvs[tid] = lv;
        if (blockIdx.x == 0 && a.hits && __half2float(a.rw[tid]) != 0.f) atomicAdd(a.hits + e, 1);
    }
    __syncthreads();
    if (blockIdx.x == 0)
    {
        if (tid < S)
        {
            int f = -1;
            if (act[tid]) { f = tid; for (int t = 0; t < tid; ++t) if (act[t] && es[t] == es[tid]) { f = t; break; } }
            first[tid] = f;
        }
        __syncthreads();
        if (tid < S && first[tid] == tid)   // leader: rank = hot runs first, then first occurrence
        {
            const int key = (lvs[tid] == 4 ? 0 : MAXS) + tid; int r = 0;
            for (int t = 0; t < S; ++t) if (first[t] == t && ((lvs[t] == 4 ? 0 : MAXS) + t) < key) ++r;
            rnk[tid] = r;
        }
        __syncthreads();
        if (tid < S)
        {
            const int f = first[tid];
            a.wk[WK_LV + tid] = f >= 0 ? lvs[tid] : 0;
            if (f >= 0)
            {
                int* R = a.wk + 4 + rnk[f] * RUN_W;
                int pos = 0, n = 0;
                for (int t = 0; t < S; ++t) if (first[t] == f) { if (t < tid) ++pos; ++n; }
                R[4 + pos] = tid;
                if (f == tid) { R[0] = (int)es[tid]; R[1] = lvs[tid]; R[2] = n; R[3] = 0; }
            }
        }
        if (tid == 0) { int n = 0; for (int t = 0; t < S; ++t) n += first[t] == t; a.wk[0] = n; }
    }
    // rotated inputs of pair s
    if (!act[s]) return;
    const int64_t* ent = a.table + es[s] * TBL_W;
    const half* signs = (const half*)ent[9];
    const half* xrow = a.x + (size_t)(s / a.topk) * a.H;
    const int ng = a.H / 128, NWp = blockDim.x >> 5;
    #pragma unroll 4
    for (int task = warp; task < 2 * ng; task += NWp)
    {
        const int up = task / ng, k = (task % ng) * 128 + lane * 4;
        const half* su = up ? signs + 2 * a.H + 3 * a.I : signs;
        float f[4], sg[4]; ld4h(xrow + k, f); ld4h(su + k, sg);
        float v[4] = {f[0] * sg[0], f[1] * sg[1], f[2] * sg[2], f[3] * sg[3]};
        wht128(v, lane);
        st4h(a.xr + ((size_t)s * 2 + up) * a.H + k, v);
    }
    const half* lrp = (const half*)ent[14];
    const int rg = lrp ? (int)ent[16] : 0;
    __shared__ float zp[16][4];
    {   // z_g = x V_gu^T: warp w sums its H/NWp slice, then a fixed-order sum over warps
        const int span = a.H / NWp, k0 = warp * span;
        for (int r = 0; r < 4; ++r)
        {
            float d = 0.f;
            if (r < rg)
            {
                #pragma unroll 2
                for (int k = k0 + lane * 4; k < k0 + span; k += 128)
                {
                    float f[4], v[4]; ld4h(xrow + k, f); ld4h(lrp + (size_t)r * a.H + k, v);
                    d += f[0] * v[0] + f[1] * v[1] + f[2] * v[2] + f[3] * v[3];
                }
                #pragma unroll
                for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            }
            if (lane == 0) zp[warp][r] = d;
        }
        __syncthreads();
        if (tid < 4) { float z = 0.f; for (int w = 0; w < NWp; ++w) z += zp[w][tid]; a.zg[s * 4 + tid] = z; }
    }
}

// ---------------------------------------------------------------------------------------------------------- GEMV
// MODE 0: item (gi = blockIdx.x / KS, ks), 16 strips = gate strips gi*8+w and up strips I/16 + gi*8+w, K slice ks.
// MODE 1: item gi = blockIdx.x, 8 strips gi*8+w, full K (KS = 1).
// Unit engine of one warp: NSW strips x CK chunks starting at chunk c0; D units in flight. stage() runs after the first D
// loads are issued (it fills xs and must end with __syncthreads). acc[q][4] = m16n8 C fragment of strip q.
template <int MODE, bool HOT, int D, int NSW, typename F>
__device__ __forceinline__ void gemv_core(const Proj& P, const int* strip, int C, int c0, int CK, const half* xs, int KSTR, int qstride,
                                          int ntok, float (*acc)[4], F stage)
{
    const int lane = threadIdx.x & 31;
    const int NU = CK * NSW;                                // unit u -> chunk c0 + u / NSW, strip u % NSW
    Unit<MODE, HOT> st[D];
    #pragma unroll
    for (int d = 0; d < D; ++d) load_unit<MODE, HOT>(st[d], P, strip[d % NSW] * C + c0 + d / NSW, lane);
    stage();
    // NU % D == 0 (host-checked): no per-unit bounds test, so the decode's shuffles stay warp-uniform (no collective fixups)
    for (int u0 = 0; u0 < NU; u0 += D)
    {
        const bool more = u0 + D < NU;
        #pragma unroll
        for (int d = 0; d < D; ++d)
        {
            const int u = u0 + d, q = d % NSW;   // D is a multiple of NSW (constant after unrolling)
            unit_mma<MODE, HOT>(st[d], acc[q], xs + (size_t)q * qstride, KSTR, (u / NSW) * 128, lane, ntok);
            if (more) load_unit<MODE, HOT>(st[d], P, strip[q] * C + c0 + (u + D) / NSW, lane);
        }
    }
}
__device__ __forceinline__ Proj proj_of(const int64_t* ent, int MODE, int NS, int C)
{
    Proj P; const int off = MODE == 0 ? 1 : 5;
    P.base = (const uint8_t*)ent[off]; P.p4 = (const uint8_t*)ent[off + 1]; P.d4 = (const uint32_t*)ent[off + 2];
    P.var = (const uint8_t*)ent[MODE == 0 ? 12 : 13]; P.nrec = (size_t)NS * C * 32;
    return P;
}
// MODE 0: item (gi = blockIdx.x / KS, ks), 16 strips = gate strips gi*8+w and up strips I/16 + gi*8+w, K slice ks.
// MODE 1: item gi = blockIdx.x, 8 strips gi*8+w, full K (KS = 1).
template <int MODE, bool HOT, int D>
__device__ __forceinline__ void gemv_run(const Args& a, const int* R, const int64_t* ent, int gi, int ks, int KS, half* xs, int KSTR)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int N = MODE == 0 ? 2 * a.I : a.H, K = MODE == 0 ? a.H : a.I, C = K / 128, NS = N / 16;
    const int CK = C / KS, c0 = ks * CK;
    const int ntok = R[2];
    const Proj P = proj_of(ent, MODE, NS, C);
    constexpr int NSW = MODE == 0 ? 2 : 1;                 // strips per warp
    int strip[NSW];
    strip[0] = gi * 8 + warp; if constexpr (NSW == 2) strip[NSW - 1] = a.I / 16 + gi * 8 + warp;
    float acc[NSW][4] = {};
    gemv_core<MODE, HOT, D, NSW>(P, strip, C, c0, CK, xs, KSTR, MAXT * KSTR, ntok, acc, [&]() {
        const int rowh = CK * 128;
        const int nv = rowh / 8;   // uint4 per row
        for (int i = threadIdx.x; i < ntok * NSW * nv; i += blockDim.x)
        {
            const int j = i / (NSW * nv), rem = i % (NSW * nv), q = rem / nv, kk = rem % nv;
            const int s = R[4 + j];
            const uint4* src = MODE == 0 ? (const uint4*)(a.xr + ((size_t)s * 2 + q) * a.H + c0 * 128) : (const uint4*)(a.h + (size_t)s * a.I);
            *(uint4*)(xs + (size_t)(q * MAXT + j) * KSTR + kk * 8) = src[kk];
        }
        __syncthreads();
    });
    // partial sums: MODE 0 -> pg[ks][s][2I]; MODE 1 -> pd[s][H]
    const int g = lane >> 2, t4 = lane & 3;
    float* dst = MODE == 0 ? a.pg + (size_t)ks * a.S * N : a.pd;
    #pragma unroll
    for (int q = 0; q < NSW; ++q)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int tok = t4 * 2 + (i & 1), row = strip[q] * 16 + g + (i >> 1) * 8;
            if (tok < ntok) dst[(size_t)R[4 + tok] * N + row] = acc[q][i];
        }
}

template <int MODE, int D>
__global__ void __launch_bounds__(256, NQB_MINB) k_gemv(Args a, int KS)
{
    extern __shared__ __align__(16) half xs[];
    const int nr = a.wk[0];
    const int z = blockIdx.y;
    if (z >= nr) return;
    const int* R = a.wk + 4 + z * RUN_W;
    const int e = R[0], lv = R[1];
    const int64_t* ent = a.table + (int64_t)e * TBL_W;
    const int gi = blockIdx.x / KS, ks = blockIdx.x % KS;
    const int K = MODE == 0 ? a.H : a.I;
    const int KSTR = K / KS + 8;
    if (lv == 4) gemv_run<MODE, true, D>(a, R, ent, gi, ks, KS, xs, KSTR);
    else gemv_run<MODE, false, D>(a, R, ent, gi, ks, KS, xs, KSTR);
}

// ---------------------------------------------------------------------------------------------------------- mid
// grid S, 512 threads (16 warps x 128 columns), dynamic smem I floats (in_had_down > 128 staging)
__global__ void __launch_bounds__(512) k_mid(Args a, int KS)
{
    extern __shared__ float swb[];
    __shared__ float zp[64][4];
    const int s = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NWp = blockDim.x >> 5;
    const int lv = a.wk[WK_LV + s];
    if (lv <= 0) return;
    const int I = a.I, H = a.H, N = 2 * I, ng = I / 128;
    const int64_t* ent = a.table + a.sel[s] * TBL_W;
    const half* signs = (const half*)ent[9];
    const half* sv_g = signs + H; const half* sv_u = sv_g + I; const half* su_d = sv_u + I;
    const half* lrp = (const half*)ent[14];
    const int rg = lrp ? (int)ent[16] : 0, rd = lrp ? (int)ent[17] : 0;
    const half* U4 = lv == 4 ? (const half*)ent[15] : nullptr;
    const int hw = (int)ent[18];
    float zs[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) zs[r] = a.zg[s * 4 + r];
    for (int grp = warp; grp < ng; grp += NWp)
    {
        const int col = grp * 128 + lane * 4;
        float gu[2][4];
        #pragma unroll
        for (int up = 0; up < 2; ++up)
        {
            float v[4] = {0, 0, 0, 0};
            for (int ks = 0; ks < KS; ++ks)
            {
                const float4 f = __ldcg((const float4*)(a.pg + ((size_t)ks * a.S + s) * N + up * I + col));
                v[0] += f.x; v[1] += f.y; v[2] += f.z; v[3] += f.w;
            }
            float sg[4];
            wht128(v, lane);
            ld4h((up ? sv_u : sv_g) + col, sg);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= sg[i];
            for (int r = 0; r < rg; ++r)
            {
                const float z = zs[r]; float u2[4], u4[4] = {0, 0, 0, 0};
                const size_t o = (size_t)rg * H + (size_t)(up * rg + r) * I + col;
                ld4h(lrp + o, u2); if (U4) ld4h(U4 + (o - (size_t)rg * H), u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] += z * u2[i] + z * u4[i];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) gu[up][i] = v[i];
        }
        float v[4], sd[4]; ld4h(su_d + col, sd);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = swiglu(gu[0][i], gu[1][i]);
        for (int r = 0; r < rd; ++r)
        {
            float vd[4]; ld4h(lrp + (size_t)rg * H + 2 * (size_t)rg * I + (size_t)r * I + col, vd);
            float d = v[0] * vd[0] + v[1] * vd[1] + v[2] * vd[2] + v[3] * vd[3];
            #pragma unroll
            for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) zp[grp][r] = d;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= sd[i];
        wht128(v, lane);
        if (hw <= 128) st4h(a.h + (size_t)s * I + col, v);
        else *(float4*)(swb + col) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    if (threadIdx.x < 4)
    {
        float z = 0.f;
        if ((int)threadIdx.x < rd) for (int gq = 0; gq < ng; ++gq) z += zp[gq][threadIdx.x];
        a.zd[s * 4 + threadIdx.x] = z;
    }
    if (hw > 128)
    {
        const int nb = hw / 128; const float rs = rsqrtf((float)nb);
        for (int oa = warp; oa < ng; oa += NWp)
        {
            const int b0 = oa / nb * nb, ob = oa % nb;
            float o[4] = {0, 0, 0, 0};
            for (int b = 0; b < nb; ++b)
            {
                const float4 f = *(const float4*)(swb + (b0 + b) * 128 + lane * 4);
                const float sgn = (__popc(ob & b) & 1) ? -1.f : 1.f;
                o[0] += sgn * f.x; o[1] += sgn * f.y; o[2] += sgn * f.z; o[3] += sgn * f.w;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] *= rs;
            st4h(a.h + (size_t)s * I + (b0 + ob) * 128 + lane * 4, o);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------- combine
// grid (B, H/128), 32 * topk threads: warp k = pick k of row b on one 128-column group; fixed-order sum over k
__global__ void __launch_bounds__(256) k_combine(Args a)
{
    __shared__ float part[8][128]; __shared__ float wsm[8];
    const int b = blockIdx.x, lane = threadIdx.x & 31, k = threadIdx.x >> 5, grp = blockIdx.y;
    const int H = a.H, I = a.I, col = grp * 128 + lane * 4;
    const int s = b * a.topk + k, lv = a.wk[WK_LV + s];
    float v[4] = {0, 0, 0, 0};
    if (lv > 0)
    {
        const float w = __half2float(a.rw[s]);
        const int64_t* ent = a.table + a.sel[s] * TBL_W;
        const half* sv_o = (const half*)ent[9] + H + 3 * I;
        const float4 f = __ldcg((const float4*)(a.pd + (size_t)s * H + col));
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w; float sg[4];
        wht128(v, lane);
        ld4h(sv_o + col, sg);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= sg[i];
        const half* lrp = (const half*)ent[14];
        const int rd = lrp ? (int)ent[17] : 0;
        if (rd)
        {
            const int rg = (int)ent[16];
            const size_t ou = (size_t)rg * H + 2 * (size_t)rg * I + (size_t)rd * I;
            const half* U4 = lv == 4 ? (const half*)ent[15] : nullptr;
            for (int r = 0; r < rd; ++r)
            {
                const float z = a.zd[s * 4 + r];
                float u2[4], u4[4] = {0, 0, 0, 0}; const size_t oo = (size_t)r * H + col;
                ld4h(lrp + ou + oo, u2); if (U4) ld4h(U4 + 2 * (size_t)rg * I + oo, u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] += z * u2[i] + z * u4[i];
            }
        }
        if (lane == 0) wsm[k] = w;
    }
    else if (lane == 0) wsm[k] = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) part[k][lane * 4 + i] = v[i];
    __syncthreads();
    if (k == 0)
    {
        float o[4] = {0, 0, 0, 0};
        for (int kk = 0; kk < a.topk; ++kk)
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = fmaf(wsm[kk], part[kk][lane * 4 + i], o[i]);
        *(float4*)(a.out + (size_t)b * H + col) = make_float4(o[0], o[1], o[2], o[3]);
    }
}


// ================================================== fused path (2 launches per layer) ==================================
// G2: grid (I/128 * KS, S). Each block dedups the routing itself (same deterministic run order as k_prep), rotates its
//     tokens' inputs for its K slice into smem, runs the unit engine, stores partials pg[ks]; the last of the KS blocks of
//     a (run, 128-col group) sums the partials in ks order and finishes: WHT, *sv, + lr, SwiGLU, lr-down partial
//     zdp[s][gi], *su_d, WHT -> h[s] (fp16). in_had_down must be 128 (host checks).
// D2: grid (H/128, S). Same routing; h -> smem; unit engine over full K -> pd[s][rows]; the last block of a 128-row output
//     group (over all runs) combines: out[b] = sum_k rw * (WHT128(pd[s]) * sv_o + zd (U2 [+U4])), k in order.
struct RouteSm { int e[MAXS]; int lv[MAXS]; int first[MAXS]; int rnk[MAXS]; int nruns, re, rlv, rntok; int slot[MAXT]; int last; };
__device__ __forceinline__ void route_block(const Args& a, int z, RouteSm& R)
{
    const int tid = threadIdx.x, S = a.S;
    if (tid < S)
    {
        const int e = (int)a.sel[tid]; int lv = (int)__ldg(a.table + (int64_t)e * TBL_W);
        const bool on = __half2float(a.rw[tid]) != 0.f && lv > 0;
        if (a.force_level && lv > 0) lv = a.force_level;
        R.e[tid] = e; R.lv[tid] = on ? lv : 0;
    }
    __syncthreads();
    if (tid < S)
    {
        int f = -1;
        if (R.lv[tid]) { f = tid; for (int t = 0; t < tid; ++t) if (R.lv[t] && R.e[t] == R.e[tid]) { f = t; break; } }
        R.first[tid] = f;
    }
    __syncthreads();
    if (tid < S && R.first[tid] == tid)
    {
        const int key = (R.lv[tid] == 4 ? 0 : MAXS) + tid; int r = 0;
        for (int t = 0; t < S; ++t) if (R.first[t] == t && ((R.lv[t] == 4 ? 0 : MAXS) + t) < key) ++r;
        R.rnk[tid] = r;
        if (r == z) { R.re = R.e[tid]; R.rlv = R.lv[tid]; }
    }
    if (tid == 32) { int n = 0; for (int t = 0; t < S; ++t) n += R.first[t] == t; R.nruns = n; }
    __syncthreads();
    if (tid < S)
    {
        const int f = R.first[tid];
        if (f >= 0 && R.rnk[f] == z)
        {
            int pos = 0, n = 0;
            for (int t = 0; t < S; ++t) if (R.first[t] == f) { if (t < tid) ++pos; ++n; }
            R.slot[pos] = tid;
            if (f == tid) R.rntok = n;
        }
    }
    __syncthreads();
}
__device__ __forceinline__ bool arrive(int* cnt, int expect, int& last_s)
{
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
    {
        int prev; asm volatile ("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(cnt) : "memory");
        last_s = prev == expect - 1;
        if (last_s) *cnt = 0;   // self-resetting (graph-replayable)
    }
    __syncthreads();
    return last_s;
}

template <bool HOT, int D>
__device__ __forceinline__ void gu2_run(const Args& a, RouteSm& R, const int64_t* ent, int z, int gi, int ks, int KS, half* xs, int KSTR)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int H = a.H, I = a.I, N = 2 * I, C = H / 128, NS = N / 16, CK = C / KS, c0 = ks * CK, ntok = R.rntok;
    const Proj P = proj_of(ent, 0, NS, C);
    const half* signs = (const half*)ent[9];
    int strip[2] = {gi * 8 + warp, I / 16 + gi * 8 + warp};
    float acc[2][4] = {};
    const int qstride = a.B * KSTR;
    gemv_core<0, HOT, D, 2>(P, strip, C, c0, CK, xs, KSTR, qstride, ntok, acc, [&]() {
        // rotated inputs of this K slice: xs[q][j][:] = fp16(WHT128(x[tok_j] * su_q)), q = 0 gate (su_g), 1 up (su_u)
        #pragma unroll 4
        for (int task = warp; task < ntok * 2 * CK; task += 8)
        {
            const int j = task / (2 * CK), r = task % (2 * CK), q = r / CK, gg = r % CK;
            const int k = (c0 + gg) * 128 + lane * 4;
            const half* su = q ? signs + 2 * H + 3 * I : signs;
            float f[4], sg[4]; ld4h(a.x + (size_t)(R.slot[j] / a.topk) * H + k, f); ld4h(su + k, sg);
            float v[4] = {f[0] * sg[0], f[1] * sg[1], f[2] * sg[2], f[3] * sg[3]};
            wht128(v, lane);
            st4h(xs + (size_t)q * qstride + (size_t)j * KSTR + gg * 128 + lane * 4, v);
        }
        __syncthreads();
    });
    const int g = lane >> 2, t4 = lane & 3;
    float* dst = a.pg + (size_t)ks * a.S * N;
    #pragma unroll
    for (int q = 0; q < 2; ++q)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int tok = t4 * 2 + (i & 1), row = strip[q] * 16 + g + (i >> 1) * 8;
            if (tok < ntok) __stcg(dst + (size_t)R.slot[tok] * N + row, acc[q][i]);
        }
    if (!arrive(a.cnt_g + z * (I / 128) + gi, KS, R.last)) return;
    // ---- finisher for (run z, columns gi*128 .. +128): block-uniform from here
    const half* sv_g = signs + H; const half* sv_u = sv_g + I; const half* su_d = sv_u + I;
    const half* lrp = (const half*)ent[14];
    const int lv = R.rlv, rg = lrp ? (int)ent[16] : 0, rd = lrp ? (int)ent[17] : 0;
    const half* U4 = lv == 4 ? (const half*)ent[15] : nullptr;
    float* sgu = (float*)xs;   // [ntok][2][128] (xs is dead: every warp passed the arrival barrier)
    __shared__ float zs[MAXT * 4];
    for (int task = warp; task < ntok * rg; task += 8)   // z_g = x V_gu^T (unrotated x)
    {
        const int j = task / rg, r = task % rg; const half* xrow = a.x + (size_t)(R.slot[j] / a.topk) * H; float d = 0.f;
        #pragma unroll 8
        for (int k = lane * 4; k < H; k += 128)
        {
            float f[4], v[4]; ld4h(xrow + k, f); ld4h(lrp + (size_t)r * H + k, v);
            d += f[0] * v[0] + f[1] * v[1] + f[2] * v[2] + f[3] * v[3];
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (lane == 0) zs[j * 4 + r] = d;
    }
    if (rg) __syncthreads();
    const int col = gi * 128 + lane * 4;
    for (int task = warp; task < 2 * ntok; task += 8)
    {
        const int j = task >> 1, up = task & 1, s = R.slot[j];
        float v[4] = {0, 0, 0, 0};
        for (int k2 = 0; k2 < KS; ++k2)
        {
            const float4 f = __ldcg((const float4*)(a.pg + ((size_t)k2 * a.S + s) * N + up * I + col));
            v[0] += f.x; v[1] += f.y; v[2] += f.z; v[3] += f.w;
        }
        float sg[4];
        wht128(v, lane);
        ld4h((up ? sv_u : sv_g) + col, sg);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= sg[i];
        for (int r = 0; r < rg; ++r)
        {
            const float zz = zs[j * 4 + r]; float u2[4], u4[4] = {0, 0, 0, 0};
            const size_t o = (size_t)rg * H + (size_t)(up * rg + r) * I + col;
            ld4h(lrp + o, u2); if (U4) ld4h(U4 + (o - (size_t)rg * H), u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += zz * u2[i] + zz * u4[i];
        }
        *(float4*)(sgu + (j * 2 + up) * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    for (int j = warp; j < ntok; j += 8)
    {
        const int s = R.slot[j];
        float v[4], sd[4]; ld4h(su_d + col, sd);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = swiglu(sgu[(j * 2) * 128 + lane * 4 + i], sgu[(j * 2 + 1) * 128 + lane * 4 + i]);
        for (int r = 0; r < rd; ++r)
        {
            float vd[4]; ld4h(lrp + (size_t)rg * H + 2 * (size_t)rg * I + (size_t)r * I + col, vd);
            float d = v[0] * vd[0] + v[1] * vd[1] + v[2] * vd[2] + v[3] * vd[3];
            #pragma unroll
            for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) a.zdp[((size_t)s * (I / 128) + gi) * 4 + r] = d;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= sd[i];
        wht128(v, lane);
        st4h(a.h + (size_t)s * I + col, v);
    }
}
template <int D>
__global__ void __launch_bounds__(256, NQB_MINB) k_gu2(Args a, int KS)
{
    extern __shared__ __align__(16) half xs[];
    __shared__ RouteSm R;
    const int z = blockIdx.y;
    if (a.hits && blockIdx.x == 0 && z == 0 && threadIdx.x < a.S && __half2float(a.rw[threadIdx.x]) != 0.f) atomicAdd(a.hits + a.sel[threadIdx.x], 1);
    route_block(a, z, R);
    if (z >= R.nruns) return;
    const int64_t* ent = a.table + (int64_t)R.re * TBL_W;
    const int gi = blockIdx.x / KS, ks = blockIdx.x % KS, KSTR = a.H / KS + 8;
    if (R.rlv == 4) gu2_run<true, D>(a, R, ent, z, gi, ks, KS, xs, KSTR);
    else gu2_run<false, D>(a, R, ent, z, gi, ks, KS, xs, KSTR);
}

template <bool HOT, int D>
__device__ __forceinline__ void dn2_run(const Args& a, RouteSm& R, const int64_t* ent, int gi, half* xs, int KSTR)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int H = a.H, I = a.I, C = I / 128, NS = H / 16, ntok = R.rntok;
    const Proj P = proj_of(ent, 1, NS, C);
    int strip[1] = {gi * 8 + warp};
    float acc[1][4] = {};
    gemv_core<1, HOT, D, 1>(P, strip, C, 0, C, xs, KSTR, 0, ntok, acc, [&]() {
        const int nv = I / 8;
        for (int i = threadIdx.x; i < ntok * nv; i += blockDim.x)
        {
            const int j = i / nv, kk = i % nv;
            *(uint4*)(xs + (size_t)j * KSTR + kk * 8) = __ldcg((const uint4*)(a.h + (size_t)R.slot[j] * I) + kk);
        }
        __syncthreads();
    });
    const int g = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const int tok = t4 * 2 + (i & 1), row = strip[0] * 16 + g + (i >> 1) * 8;
        if (tok < ntok) __stcg(a.pd + (size_t)R.slot[tok] * H + row, acc[0][i]);
    }
}
template <int D>
__global__ void __launch_bounds__(256, NQB_MINB) k_dn2(Args a)
{
    extern __shared__ __align__(16) half xs[];
    __shared__ RouteSm R;
    const int z = blockIdx.y, gi = blockIdx.x;
    route_block(a, z, R);
    if (z >= R.nruns) return;
    const int64_t* ent = a.table + (int64_t)R.re * TBL_W;
    const int KSTR = a.I + 8;
    if (R.rlv == 4) dn2_run<true, D>(a, R, ent, gi, xs, KSTR);
    else dn2_run<false, D>(a, R, ent, gi, xs, KSTR);
    if (!arrive(a.cnt_d + gi, R.nruns, R.last)) return;
    // ---- combine rows gi*128 .. +128 for every token row: warp per (b), k in order
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, H = a.H, I = a.I, ng = I / 128, col = gi * 128 + lane * 4;
    for (int b = warp; b < a.B; b += 8)
    {
        float o[4] = {0, 0, 0, 0};
        for (int k = 0; k < a.topk; ++k)
        {
            const int s = b * a.topk + k, lv = R.lv[s];
            if (lv <= 0) continue;
            const float w = __half2float(a.rw[s]);
            const int64_t* en = a.table + (int64_t)R.e[s] * TBL_W;
            const half* sv_o = (const half*)en[9] + H + 3 * I;
            const float4 f = __ldcg((const float4*)(a.pd + (size_t)s * H + col));
            float v[4] = {f.x, f.y, f.z, f.w}, sg[4];
            wht128(v, lane);
            ld4h(sv_o + col, sg);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= sg[i];
            const half* lrp = (const half*)en[14];
            const int rd = lrp ? (int)en[17] : 0;
            if (rd)
            {
                const int rg = (int)en[16];
                const size_t ou = (size_t)rg * H + 2 * (size_t)rg * I + (size_t)rd * I;
                const half* U4 = lv == 4 ? (const half*)en[15] : nullptr;
                for (int r = 0; r < rd; ++r)
                {
                    float zz = 0.f;
                    for (int q = 0; q < ng; ++q) zz += __ldcg(a.zdp + ((size_t)s * ng + q) * 4 + r);
                    float u2[4], u4[4] = {0, 0, 0, 0}; const size_t oo = (size_t)r * H + col;
                    ld4h(lrp + ou + oo, u2); if (U4) ld4h(U4 + 2 * (size_t)rg * I + oo, u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] += zz * u2[i] + zz * u4[i];
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = fmaf(w, v[i], o[i]);
        }
        *(float4*)(a.out + (size_t)b * H + col) = make_float4(o[0], o[1], o[2], o[3]);
    }
}

#ifndef NQB_NO_TORCH
// ---------------------------------------------------------------------------------------------------------- host
template <typename F> static void set_smem(F f, int shm)
{
    if (shm > 48 * 1024) cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, shm);
}
// ws: int32 wk [WK_INTS]; xr fp16 [S][2][H]; zg f32 [S][4]; pg f32 [KSG][S][2I]; h fp16 [S][I]; zd f32 [S][4]; pd f32 [S][H]
void forward(torch::Tensor x, torch::Tensor sel, torch::Tensor rw, torch::Tensor table, torch::Tensor out,
             torch::Tensor wk, torch::Tensor xr, torch::Tensor zg, torch::Tensor pg, torch::Tensor h, torch::Tensor zd,
             torch::Tensor pd, int64_t I, int64_t ksg, int64_t force_level, int64_t hits_ptr, int64_t which)
{
    Args a{};
    a.x = (const half*)x.data_ptr(); a.sel = (const int64_t*)sel.data_ptr(); a.rw = (const half*)rw.data_ptr();
    a.table = (const int64_t*)table.data_ptr(); a.B = x.size(0); a.topk = sel.size(1); a.S = a.B * a.topk; a.H = x.size(1); a.I = I;
    a.force_level = force_level; a.wk = (int*)wk.data_ptr(); a.xr = (half*)xr.data_ptr(); a.zg = (float*)zg.data_ptr();
    a.pg = (float*)pg.data_ptr(); a.h = (half*)h.data_ptr(); a.zd = (float*)zd.data_ptr(); a.pd = (float*)pd.data_ptr();
    a.out = (float*)out.data_ptr(); a.hits = (int*)hits_ptr;
    TORCH_CHECK(a.S <= MAXS && a.B <= MAXT && a.topk <= 8, "B*topk <= 64, B <= 8, topk <= 8");
    TORCH_CHECK(x.scalar_type() == at::kHalf && rw.scalar_type() == at::kHalf && sel.scalar_type() == at::kLong && table.scalar_type() == at::kLong);
    TORCH_CHECK(x.is_contiguous() && sel.is_contiguous() && rw.is_contiguous() && out.is_contiguous() && out.scalar_type() == at::kFloat);
    TORCH_CHECK(a.H % 1024 == 0 && I % 1024 == 0 && (a.H / 128) % ksg == 0, "shape");
    TORCH_CHECK((a.H / 128 / ksg * 2) % NQB_D == 0 && (I / 128) % NQB_D == 0, "units per warp must be a multiple of NQB_D");
    TORCH_CHECK(wk.numel() >= WK_INTS && xr.numel() >= (int64_t)a.S * 2 * a.H && pg.numel() >= ksg * a.S * 2 * I && h.numel() >= (int64_t)a.S * I &&
                pd.numel() >= (int64_t)a.S * a.H && zg.numel() >= a.S * 4 && zd.numel() >= a.S * 4, "workspace");
    auto st = at::cuda::getCurrentCUDAStream();
    constexpr int D = NQB_D;
    if (which & 1)
    {
        k_prep<<<a.S, 512, 0, st>>>(a);
        const int KSTR = a.H / ksg + 8, shm = 2 * MAXT * KSTR * 2;
        auto f = k_gemv<0, D>; set_smem(f, shm);
        f<<<dim3(a.I / 128 * ksg, a.S), 256, shm, st>>>(a, (int)ksg);
        k_mid<<<a.S, 512, I * 4, st>>>(a, (int)ksg);
    }
    if (which & 2)
    {
        const int KSTR = a.I + 8, shm = MAXT * KSTR * 2;
        auto f = k_gemv<1, D>; set_smem(f, shm);
        f<<<dim3(a.H / 128, a.S), 256, shm, st>>>(a, 1);
        k_combine<<<dim3(a.B, a.H / 128), 32 * a.topk, 0, st>>>(a);
    }
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "nq_moe_b: ", cudaGetErrorString(e));
}
void forward2(torch::Tensor x, torch::Tensor sel, torch::Tensor rw, torch::Tensor table, torch::Tensor out,
              torch::Tensor pg, torch::Tensor h, torch::Tensor zdp, torch::Tensor pd, torch::Tensor cnt_g, torch::Tensor cnt_d,
              int64_t I, int64_t ksg, int64_t force_level, int64_t hits_ptr, int64_t which)
{
    Args a{};
    a.x = (const half*)x.data_ptr(); a.sel = (const int64_t*)sel.data_ptr(); a.rw = (const half*)rw.data_ptr();
    a.table = (const int64_t*)table.data_ptr(); a.B = x.size(0); a.topk = sel.size(1); a.S = a.B * a.topk; a.H = x.size(1); a.I = I;
    a.force_level = force_level; a.pg = (float*)pg.data_ptr(); a.h = (half*)h.data_ptr(); a.zdp = (float*)zdp.data_ptr();
    a.pd = (float*)pd.data_ptr(); a.out = (float*)out.data_ptr(); a.hits = (int*)hits_ptr;
    a.cnt_g = (int*)cnt_g.data_ptr(); a.cnt_d = (int*)cnt_d.data_ptr();
    TORCH_CHECK(a.S <= MAXS && a.B <= MAXT && a.topk <= 8, "B*topk <= 64, B <= 8, topk <= 8");
    TORCH_CHECK(x.scalar_type() == at::kHalf && rw.scalar_type() == at::kHalf && sel.scalar_type() == at::kLong && table.scalar_type() == at::kLong);
    TORCH_CHECK(x.is_contiguous() && sel.is_contiguous() && rw.is_contiguous() && out.is_contiguous() && out.scalar_type() == at::kFloat);
    TORCH_CHECK(a.H % 1024 == 0 && I % 1024 == 0 && (a.H / 128) % ksg == 0 && I / 128 <= 64, "shape");
    TORCH_CHECK((a.H / 128 / ksg * 2) % NQB_D == 0 && (I / 128) % NQB_D == 0, "units per warp must be a multiple of NQB_D");
    TORCH_CHECK(pg.numel() >= ksg * a.S * 2 * I && h.numel() >= (int64_t)a.S * I && pd.numel() >= (int64_t)a.S * a.H &&
                zdp.numel() >= (int64_t)a.S * (I / 128) * 4 && cnt_g.numel() >= MAXS * (I / 128) && cnt_d.numel() >= a.H / 128, "workspace");
    auto st = at::cuda::getCurrentCUDAStream();
    constexpr int D = NQB_D;
    if (which & 1)
    {
        const int KSTR = a.H / ksg + 8, shm = 2 * a.B * KSTR * 2;
        auto f = k_gu2<D>; set_smem(f, shm);
        f<<<dim3(I / 128 * ksg, a.S), 256, shm, st>>>(a, (int)ksg);
    }
    if (which & 2)
    {
        const int KSTR = I + 8, shm = a.B * KSTR * 2;
        auto f = k_dn2<D>; set_smem(f, shm);
        f<<<dim3(a.H / 128, a.S), 256, shm, st>>>(a);
    }
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "nq_moe_b2: ", cudaGetErrorString(e));
}
int64_t ws_ints() { return WK_INTS; }
// calibration: streaming read bandwidth of [ptr, ptr + n) (device or host-mapped), result folded into out[0]
__global__ void k_bw(const uint4* p, size_t n4, unsigned* out)
{
    unsigned acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x)
    { const uint4 v = __ldg(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) out[0] = acc;
}
void bw_read(int64_t ptr, int64_t nbytes, torch::Tensor out, int64_t blocks)
{
    k_bw<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)ptr, (size_t)nbytes / 16, (unsigned*)out.data_ptr());
}
std::vector<int64_t> attrs()
{
    std::vector<int64_t> r;
    for (const void* f : {(const void*)k_prep, (const void*)k_gemv<0, NQB_D>, (const void*)k_mid, (const void*)k_gemv<1, NQB_D>, (const void*)k_combine, (const void*)k_gu2<NQB_D>, (const void*)k_dn2<NQB_D>})
    { cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, f); r.push_back(fa.numRegs); r.push_back(fa.localSizeBytes); }
    return r;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); m.def("ws_ints", &ws_ints); m.def("forward2", &forward2); m.def("bw_read", &bw_read); m.def("attrs", &attrs); }
#else
template __global__ void k_gu2<NQB_D>(Args, int);
template __global__ void k_dn2<NQB_D>(Args);
template __global__ void k_gemv<0, NQB_D>(Args, int);
#endif
