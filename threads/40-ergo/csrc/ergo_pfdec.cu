// T40 Ergo: dense decode of NestQuant experts for the local trace decoder (ergo_nqdec.py).
// Extracted from sm120/nqmoe.cu (md5 2a1effc7dee2925c958cb4bce0e98ed5): the nqdec decoder namespace (lines 106-284) and
// the prefill dense-decode kernel (lines 1011-1149), with three changes for Ergo:
//   * residual code 10 = K 2.8125 (2, bres(13) = 0xB6DA... see RK<10>) (Ergo down residual); NQ_RK_CODES default covers
//     codes 0, 2 (K 2.5, Ergo up residual) and 10;
//   * base code 5 = K 1.5 (1, 0xAAAA) pattern-rate base (96-bit records, P4 sub-array layout); ext_words uses the
//     record's real word count (BITS+31)/32 (the original hard-coded 4 words, right for the 128 / 112-bit bases only);
//   * the first projection has NU rows (Ergo up: I rows, no gate) instead of 2I: pf_decode(..., nu) with nu = 1 or 2.
// Output values are the bit-exact fp16 nqdec values in the rotated domain, [N out][K in] row-major per expert.
#include <cuda_fp16.h>
#include <stdint.h>
#include <torch/extension.h>
#ifndef NQ_RK_CODES
#define NQ_RK_CODES 0x405
#endif
#define NQ_RK_GU NQ_RK_CODES
#define NQ_RK_DN NQ_RK_CODES
#ifndef NQ_BK_CODES
#define NQ_BK_CODES 0x23
#endif
#define NQ_BK_GU NQ_BK_CODES
#define NQ_BK_DN NQ_BK_CODES
#include <ATen/cuda/CUDAContext.h>
namespace nqdec {
#define MUL1_A 0x1eee1eeeu
#define MUL1_B 0xc931c931u
#define HC 0x83DCD12Du
__device__ __constant__ float c_rcp[256] = {0.0f, 0x1.0000000000000p+0f, 0x1.0000000000000p-1f, 0x1.5555560000000p-2f, 0x1.0000000000000p-2f, 0x1.99999a0000000p-3f, 0x1.5555560000000p-3f, 0x1.24924a0000000p-3f, 0x1.0000000000000p-3f, 0x1.c71c720000000p-4f, 0x1.99999a0000000p-4f, 0x1.745d180000000p-4f, 0x1.5555560000000p-4f, 0x1.3b13b20000000p-4f, 0x1.24924a0000000p-4f, 0x1.1111120000000p-4f, 0x1.0000000000000p-4f, 0x1.e1e1e20000000p-5f, 0x1.c71c720000000p-5f, 0x1.af286c0000000p-5f, 0x1.99999a0000000p-5f, 0x1.8618620000000p-5f, 0x1.745d180000000p-5f, 0x1.642c860000000p-5f, 0x1.5555560000000p-5f, 0x1.47ae140000000p-5f, 0x1.3b13b20000000p-5f, 0x1.2f684c0000000p-5f, 0x1.24924a0000000p-5f, 0x1.1a7b960000000p-5f, 0x1.1111120000000p-5f, 0x1.0842100000000p-5f, 0x1.0000000000000p-5f, 0x1.f07c200000000p-6f, 0x1.e1e1e20000000p-6f, 0x1.d41d420000000p-6f, 0x1.c71c720000000p-6f, 0x1.bacf920000000p-6f, 0x1.af286c0000000p-6f, 0x1.a41a420000000p-6f, 0x1.99999a0000000p-6f, 0x1.8f9c180000000p-6f, 0x1.8618620000000p-6f, 0x1.7d05f40000000p-6f, 0x1.745d180000000p-6f, 0x1.6c16c20000000p-6f, 0x1.642c860000000p-6f, 0x1.5c98820000000p-6f, 0x1.5555560000000p-6f, 0x1.4e5e0a0000000p-6f, 0x1.47ae140000000p-6f, 0x1.4141420000000p-6f, 0x1.3b13b20000000p-6f, 0x1.3521d00000000p-6f, 0x1.2f684c0000000p-6f, 0x1.29e4120000000p-6f, 0x1.24924a0000000p-6f, 0x1.1f70480000000p-6f, 0x1.1a7b960000000p-6f, 0x1.15b1e60000000p-6f, 0x1.1111120000000p-6f, 0x1.0c97140000000p-6f, 0x1.0842100000000p-6f, 0x1.0410420000000p-6f, 0x1.0000000000000p-6f, 0x1.f81f820000000p-7f, 0x1.f07c200000000p-7f, 0x1.e9131a0000000p-7f, 0x1.e1e1e20000000p-7f, 0x1.dae6080000000p-7f, 0x1.d41d420000000p-7f, 0x1.cd85680000000p-7f, 0x1.c71c720000000p-7f, 0x1.c0e0700000000p-7f, 0x1.bacf920000000p-7f, 0x1.b4e81c0000000p-7f, 0x1.af286c0000000p-7f, 0x1.a98ef60000000p-7f, 0x1.a41a420000000p-7f, 0x1.9ec8ea0000000p-7f, 0x1.99999a0000000p-7f, 0x1.948b100000000p-7f, 0x1.8f9c180000000p-7f, 0x1.8acb900000000p-7f, 0x1.8618620000000p-7f, 0x1.8181820000000p-7f, 0x1.7d05f40000000p-7f, 0x1.78a4c80000000p-7f, 0x1.745d180000000p-7f, 0x1.702e060000000p-7f, 0x1.6c16c20000000p-7f, 0x1.6816820000000p-7f, 0x1.642c860000000p-7f, 0x1.6058160000000p-7f, 0x1.5c98820000000p-7f, 0x1.58ed240000000p-7f, 0x1.5555560000000p-7f, 0x1.51d07e0000000p-7f, 0x1.4e5e0a0000000p-7f, 0x1.4afd6a0000000p-7f, 0x1.47ae140000000p-7f, 0x1.446f860000000p-7f, 0x1.4141420000000p-7f, 0x1.3e22cc0000000p-7f, 0x1.3b13b20000000p-7f, 0x1.3813820000000p-7f, 0x1.3521d00000000p-7f, 0x1.323e340000000p-7f, 0x1.2f684c0000000p-7f, 0x1.2c9fb40000000p-7f, 0x1.29e4120000000p-7f, 0x1.27350c0000000p-7f, 0x1.24924a0000000p-7f, 0x1.21fb780000000p-7f, 0x1.1f70480000000p-7f, 0x1.1cf06a0000000p-7f, 0x1.1a7b960000000p-7f, 0x1.1811820000000p-7f, 0x1.15b1e60000000p-7f, 0x1.135c820000000p-7f, 0x1.1111120000000p-7f, 0x1.0ecf560000000p-7f, 0x1.0c97140000000p-7f, 0x1.0a68100000000p-7f, 0x1.0842100000000p-7f, 0x1.0624de0000000p-7f, 0x1.0410420000000p-7f, 0x1.0204080000000p-7f, 0x1.0000000000000p-7f, 0x1.fc07f00000000p-8f, 0x1.f81f820000000p-8f, 0x1.f4465a0000000p-8f, 0x1.f07c200000000p-8f, 0x1.ecc07c0000000p-8f, 0x1.e9131a0000000p-8f, 0x1.e573ac0000000p-8f, 0x1.e1e1e20000000p-8f, 0x1.de5d6e0000000p-8f, 0x1.dae6080000000p-8f, 0x1.d77b660000000p-8f, 0x1.d41d420000000p-8f, 0x1.d0cb580000000p-8f, 0x1.cd85680000000p-8f, 0x1.ca4b300000000p-8f, 0x1.c71c720000000p-8f, 0x1.c3f8f00000000p-8f, 0x1.c0e0700000000p-8f, 0x1.bdd2b80000000p-8f, 0x1.bacf920000000p-8f, 0x1.b7d6c40000000p-8f, 0x1.b4e81c0000000p-8f, 0x1.b203640000000p-8f, 0x1.af286c0000000p-8f, 0x1.ac57020000000p-8f, 0x1.a98ef60000000p-8f, 0x1.a6d01a0000000p-8f, 0x1.a41a420000000p-8f, 0x1.a16d400000000p-8f, 0x1.9ec8ea0000000p-8f, 0x1.9c2d140000000p-8f, 0x1.99999a0000000p-8f, 0x1.970e500000000p-8f, 0x1.948b100000000p-8f, 0x1.920fb40000000p-8f, 0x1.8f9c180000000p-8f, 0x1.8d30180000000p-8f, 0x1.8acb900000000p-8f, 0x1.886e600000000p-8f, 0x1.8618620000000p-8f, 0x1.83c9780000000p-8f, 0x1.8181820000000p-8f, 0x1.7f40600000000p-8f, 0x1.7d05f40000000p-8f, 0x1.7ad2200000000p-8f, 0x1.78a4c80000000p-8f, 0x1.767dce0000000p-8f, 0x1.745d180000000p-8f, 0x1.7242880000000p-8f, 0x1.702e060000000p-8f, 0x1.6e1f760000000p-8f, 0x1.6c16c20000000p-8f, 0x1.6a13ce0000000p-8f, 0x1.6816820000000p-8f, 0x1.661ec60000000p-8f, 0x1.642c860000000p-8f, 0x1.623fa80000000p-8f, 0x1.6058160000000p-8f, 0x1.5e75bc0000000p-8f, 0x1.5c98820000000p-8f, 0x1.5ac0560000000p-8f, 0x1.58ed240000000p-8f, 0x1.571ed40000000p-8f, 0x1.5555560000000p-8f, 0x1.5390940000000p-8f, 0x1.51d07e0000000p-8f, 0x1.5015020000000p-8f, 0x1.4e5e0a0000000p-8f, 0x1.4cab880000000p-8f, 0x1.4afd6a0000000p-8f, 0x1.49539e0000000p-8f, 0x1.47ae140000000p-8f, 0x1.460cbc0000000p-8f, 0x1.446f860000000p-8f, 0x1.42d6620000000p-8f, 0x1.4141420000000p-8f, 0x1.3fb0140000000p-8f, 0x1.3e22cc0000000p-8f, 0x1.3c995a0000000p-8f, 0x1.3b13b20000000p-8f, 0x1.3991c20000000p-8f, 0x1.3813820000000p-8f, 0x1.3698e00000000p-8f, 0x1.3521d00000000p-8f, 0x1.33ae460000000p-8f, 0x1.323e340000000p-8f, 0x1.30d1900000000p-8f, 0x1.2f684c0000000p-8f, 0x1.2e025c0000000p-8f, 0x1.2c9fb40000000p-8f, 0x1.2b404a0000000p-8f, 0x1.29e4120000000p-8f, 0x1.288b020000000p-8f, 0x1.27350c0000000p-8f, 0x1.25e2280000000p-8f, 0x1.24924a0000000p-8f, 0x1.2345680000000p-8f, 0x1.21fb780000000p-8f, 0x1.20b4700000000p-8f, 0x1.1f70480000000p-8f, 0x1.1e2ef40000000p-8f, 0x1.1cf06a0000000p-8f, 0x1.1bb4a40000000p-8f, 0x1.1a7b960000000p-8f, 0x1.1945380000000p-8f, 0x1.1811820000000p-8f, 0x1.16e0680000000p-8f, 0x1.15b1e60000000p-8f, 0x1.1485f00000000p-8f, 0x1.135c820000000p-8f, 0x1.12358e0000000p-8f, 0x1.1111120000000p-8f, 0x1.0fef020000000p-8f, 0x1.0ecf560000000p-8f, 0x1.0db20a0000000p-8f, 0x1.0c97140000000p-8f, 0x1.0b7e6e0000000p-8f, 0x1.0a68100000000p-8f, 0x1.0953f40000000p-8f, 0x1.0842100000000p-8f, 0x1.0732600000000p-8f, 0x1.0624de0000000p-8f, 0x1.0519800000000p-8f, 0x1.0410420000000p-8f, 0x1.03091c0000000p-8f, 0x1.0204080000000p-8f, 0x1.0101020000000p-8f};   // IEEE 1.0f / i

__host__ __device__ constexpr int popc16(int m) { int c = 0; for (int i = 0; i < 16; ++i) c += (m >> i) & 1; return c; }
__host__ __device__ constexpr int step_off(int j, int KA, int MASK)
{
    int s = (j >> 4) * (16 * KA + popc16(MASK));
    for (int i = 0; i < (j & 15); ++i) s += KA + ((MASK >> i) & 1);
    return s;
}
__host__ __device__ constexpr bool direct_win(int o) { return (o & 31) == 0 || (o & 31) == 8 || (o & 31) == 16; }
// greedy funnel grouping per residue class (mod 8) over the plane's window offsets; returns the funnel start serving O
__host__ __device__ constexpr int funnel_greedy(int O, int KA, int MASK, int NS)
{
    int cov = -1, F = O;
    for (int j = 0; j < NS; ++j)
    {
        int o = step_off(j, KA, MASK);
        if ((o & 7) != (O & 7) || direct_win(o)) continue;
        if (o > cov) { F = o; cov = o + 16; }
        if (o == O) return F;
    }
    return O;
}
template <int O, int KA, int MASK>
__device__ __forceinline__ uint32_t wv(const uint32_t* w)
{
    constexpr int i = O >> 5, s = O & 31;
    if constexpr (s == 0) return w[i] & 0xFFFFu;
    else if constexpr (s == 16) return w[i] >> 16;
    else if constexpr (s == 8) return __byte_perm(w[i], 0u, 0x4421);
    else
    {
        constexpr int F = funnel_greedy(O, KA, MASK, 64), t = (O - F) / 8, fi = F >> 5, fs = F & 31;
        uint32_t y;
        if constexpr (fs == 0) y = w[fi]; else y = __funnelshift_r(w[fi], w[fi + 1], fs);
        if constexpr (t == 0) return y & 0xFFFFu;
        else if constexpr (t == 1) return __byte_perm(y, 0u, 0x4421);
        else return y >> 16;
    }
}
__device__ __forceinline__ uint32_t dp4u(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t s, uint32_t b)
{
    half2 r = __hfma2(*(half2*)&a, *(half2*)&s, *(half2*)&b);
    return *(uint32_t*)&r;
}

// residual code -> window pattern
template <int RC> struct RK;
template <> struct RK<0> { static constexpr int KA = 2, M = 0x0000; };
template <> struct RK<1> { static constexpr int KA = 1, M = 0xEEEE; };
template <> struct RK<2> { static constexpr int KA = 2, M = 0xAAAA; };
template <> struct RK<3> { static constexpr int KA = 2, M = 0x8888; };
template <> struct RK<4> { static constexpr int KA = 3, M = 0x0000; };
template <> struct RK<5> { static constexpr int KA = 1, M = 0xAAAA; };
template <> struct RK<6> { static constexpr int KA = 1, M = 0xFFFE; };   // K = 1.9375 (T14 pattern-rate, gate|up)
template <> struct RK<7> { static constexpr int KA = 2, M = 0x9248; };   // K = 2.3125 (T14 pattern-rate, down)
template <> struct RK<8> { static constexpr int KA = 1, M = 0xFEFE; };   // K = 1.875 (T14 pattern-rate)
template <> struct RK<9> { static constexpr int KA = 2, M = 0xD5AA; };   // K = 2.5625 (threads/35 b1.75 down residual, bres(9))
template <> struct RK<10> { static constexpr int KA = 2, M = 0xFBDE; };  // K = 2.8125 (threads/35 nq15.NEW, bres(13); Ergo down residual)
// residual record bits of template code RC (low 4 bits); BKB = base record bits (high bits: 0 -> 128, 1 -> 112)
template <int RC> struct RKB { static constexpr int BITS = 4 * (16 * RK<(RC & 15)>::KA + popc16(RK<(RC & 15)>::M)), NW = (BITS + 31) / 32; };
template <int RC> struct BKB { static constexpr int KA = RK<(RC >> 4)>::KA, M = RK<(RC >> 4)>::M, BITS = RKB<(RC >> 4)>::BITS; };

// Planes of one projection of one expert. p4/d4 are indexed densely (every chunk refined) when flags == nullptr,
// otherwise compactly over the flagged chunks of each strip (mask mode, nm flagged chunks per strip).
// base: uint4 per record. p4: sub-arrays (uint4 x n4 | uint2 | uint | ushort) each contiguous over the nrec records.
struct Planes { const uint4* base; const uint8_t* p4; const uint32_t* d4; const uint64_t* flags; const uint8_t* var; };
struct Ctx { int strip, C, nm; uint64_t fl; size_t nrec_r, nrec_b; };   // nrec_b: base records (S*C*32), bk != 0 only

template <int BITS>
__device__ __forceinline__ void load_plane(uint32_t* w, const uint8_t* __restrict__ p, size_t rec, size_t nrec)
{
    constexpr int n4 = BITS / 128, r1 = BITS % 128, n2 = r1 / 64, r2 = r1 % 64, n1 = r2 / 32, nh = (r2 % 32) / 16;
    int k = 0;
    #pragma unroll
    for (int i = 0; i < n4; ++i) { uint4 v = __ldg((const uint4*)p + rec * n4 + i); w[k++] = v.x; w[k++] = v.y; w[k++] = v.z; w[k++] = v.w; }
    p += nrec * 16 * n4;
    if constexpr (n2) { uint2 v = __ldg((const uint2*)p + rec); w[k++] = v.x; w[k++] = v.y; p += nrec * 8; }
    if constexpr (n1) { w[k++] = __ldg((const uint32_t*)p + rec); p += nrec * 4; }
    if constexpr (nh) { w[k++] = __ldg((const unsigned short*)p + rec); p += nrec * 2; }
    // tail: BITS % 16 bits (multiple of 4) per record, bit-packed over records (record rec at bit rec*T)
    constexpr int T = BITS % 16;
    if constexpr (T)
    {
        const size_t b = rec * T; const uint32_t* q = (const uint32_t*)p + (b >> 5); const int sh = b & 31;
#ifdef NQ_TAIL_BR
        uint32_t v = __ldg(q) >> sh;
        if constexpr (32 % T) { if (sh + T > 32) v |= __ldg(q + 1) << (32 - sh); }
#else
        uint32_t v;
        if constexpr (32 % T) v = __funnelshift_r(__ldg(q), __ldg(q + 1), sh);   // branch-free; q + 1 stays inside the 4 B pad
        else v = __ldg(q) >> sh;
#endif
        v &= (1u << T) - 1u;
        if constexpr (((BITS - T) & 31) == 16) w[k - 1] |= v << 16; else w[k++] = v;
    }
}
// ring wrap: stream bits [BITS, BITS+32) = ring neighbour's first word
template <int BITS, int NW>
__device__ __forceinline__ void ext_words(uint32_t* w, uint32_t nb)
{
    constexpr int T = BITS % 32;
    if constexpr (T == 0) { w[NW] = nb; w[NW + 1] = 0; }
    else { w[NW - 1] = (w[NW - 1] & ((1u << T) - 1u)) | (nb << T); w[NW] = nb >> (32 - T); w[NW + 1] = 0; }
}

// LV: 2 = base only, 4 = base + P4 on every chunk, 5 = base + P4 on flagged chunks (mask mode)
template <int LV, int CPW, int RC>
struct Stage { uint32_t wb[CPW][4]; uint32_t wr[CPW][LV >= 4 ? RKB<RC>::NW : 1]; uint32_t dl[CPW]; uint32_t on; };

template <int LV, int CPW, int RC>
__device__ __forceinline__ void load_stage(Stage<LV, CPW, RC>& S, const Planes& P, const Ctx& X, int ch0, int lane)
{
    S.on = 0;
    #pragma unroll
    for (int c = 0; c < CPW; ++c)
    {
        const int ch = ch0 + c;
        const size_t rec = (size_t)X.strip * X.C + ch;
        if constexpr ((RC >> 4) == 0)
        {
            uint4 v = P.base[rec * 32 + lane];
            S.wb[c][0] = v.x; S.wb[c][1] = v.y; S.wb[c][2] = v.z; S.wb[c][3] = v.w;
        }
        else load_plane<BKB<RC>::BITS>(S.wb[c], (const uint8_t*)P.base, rec * 32 + lane, X.nrec_b);   // sub-array layout
        if (P.var) S.on |= ((uint32_t)(__ldg(P.var + rec) >> (lane >> 2)) & 1u) << (16 + c);   // base variant sign of this lane's ring
        if constexpr (LV >= 4)
        {
            size_t ri = rec; bool on = true;
            if constexpr (LV == 5)
            {
                on = (X.fl >> ch) & 1;
                ri = (size_t)X.strip * X.nm + __popcll(X.fl & ((1ull << ch) - 1ull));
            }
            if (on)
            {
                load_plane<RKB<RC>::BITS>(S.wr[c], P.p4, ri * 32 + lane, X.nrec_r);
                S.dl[c] = __ldg(P.d4 + ri);
                S.on |= 1u << c;
            }
        }
    }
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int G> __device__ __forceinline__ int ring_src(int lane)
{
    if constexpr (G == 1) return lane;
    else if constexpr (G == 2) return lane ^ 1;
    else return (lane & ~3) | ((lane + 1) & 3);
}
struct Consts { uint32_t Mrep, Nrep, Ah, Ch; };
// lane pair P (lane weights 2P, 2P+1) -> fp16x2 A-fragment register
template <bool RES, int RC, int P>
__device__ __forceinline__ uint32_t dec_pair(const uint32_t* w, const uint32_t* r, const Consts& k)
{
    // base windows (code 0: offsets 4P, 4P + 2 as before)
    constexpr int BKA = BKB<RC>::KA, BM = BKB<RC>::M, b0 = step_off(2 * P, BKA, BM), b1 = step_off(2 * P + 1, BKA, BM);
    const uint32_t xb0 = wv<b0, BKA, BM>(w) * HC, xb1 = wv<b1, BKA, BM>(w) * HC;
    if constexpr (!RES)
        return hfma2u(__byte_perm(dp4u(xb0, 0x01010101u, 0x6400u), dp4u(xb1, 0x01010101u, 0x6400u), 0x5410), k.Ah, k.Ch);
    else
    {
        constexpr int KA = RK<(RC & 15)>::KA, M = RK<(RC & 15)>::M;
        constexpr int o0 = step_off(2 * P, KA, M), o1 = step_off(2 * P + 1, KA, M);
        uint32_t t0 = dp4u(xb0, k.Mrep, 0x640080u), t1 = dp4u(xb1, k.Mrep, 0x640080u);
        t0 = dp4u(wv<o0, KA, M>(r) * HC, k.Nrep, t0); t1 = dp4u(wv<o1, KA, M>(r) * HC, k.Nrep, t1);
        return hfma2u(__byte_perm(t0, t1, 0x6521), k.Ah, k.Ch);
    }
}
}  // namespace nqdec
using namespace nqdec;
#define TBL_W 20
__device__ __forceinline__ Planes planes_of(const int64_t* ent, int off)
{
    Planes P;
    P.base = (const uint4*)ent[off]; P.p4 = (const uint8_t*)ent[off + 1];
    P.d4 = (const uint32_t*)ent[off + 2]; P.flags = (const uint64_t*)ent[off + 3];
    P.var = (const uint8_t*)ent[off == 1 ? 12 : 13];
    return P;
}
#define PF_TS 68   // smem tile row stride in 32-bit words (64 + 4 pad: conflict-free fragment stores, 16 B aligned rows)
template <bool RES, int RC>
__device__ __forceinline__ void chunk_dec(const uint32_t* w, const uint32_t* r, uint32_t dl, uint32_t sgm, uint32_t* tile, int lane)
{
    const int g = lane >> 2, t4 = lane & 3;
    Consts k{};
    if constexpr (RES)
    {
        const uint32_t Mb = dl & 0xFF, N = (dl >> 8) & 0xFF;
        k.Mrep = Mb * 0x01010101u; k.Nrep = N * 0x01010101u;
        const float rc = c_rcp[Mb];
        const half Ah = __float2half_rn(__fmul_rn(1.732421875f, rc));
        const float C = __fsub_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)N, rc), -3.453125f), -3.453125f), __fmul_rn(1024.f, __half2float(Ah)));
        half2 a2 = __half2half2(Ah), c2 = __half2half2(__float2half_rn(C));
        k.Ah = *(uint32_t*)&a2 ^ sgm; k.Ch = *(uint32_t*)&c2 ^ sgm;
    }
    else { k.Ah = MUL1_A ^ sgm; k.Ch = MUL1_B ^ sgm; }
    #pragma unroll
    for (int t = 0; t < 8; ++t)
    {
        uint32_t a[4];
        switch (t)
        {
#define KT(T) case T: a[0] = dec_pair<RES, RC, 4 * T>(w, r, k); a[1] = dec_pair<RES, RC, 4 * T + 1>(w, r, k); \
                      a[2] = dec_pair<RES, RC, 4 * T + 2>(w, r, k); a[3] = dec_pair<RES, RC, 4 * T + 3>(w, r, k); break;
            KT(0) KT(1) KT(2) KT(3) KT(4) KT(5) KT(6) default: KT(7)
#undef KT
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) tile[(g + (q & 1) * 8) * PF_TS + (t * 16 + t4 * 2 + (q >> 1) * 8) / 2] = a[q];
    }
}
// one 16x128 unit (strip, ch) of one projection -> smem tile (fp16 pairs, row stride PF_TS words)
template <int LV, int RC>
__device__ __forceinline__ void unit_dec(const Planes& P, int strip, int ch, int C, int NS, int nm, uint32_t* tile, int lane)
{
    Ctx X; X.strip = strip; X.C = C; X.nm = nm; X.fl = 0;
    X.nrec_r = (size_t)NS * (LV == 5 ? nm : C) * 32; X.nrec_b = (size_t)NS * C * 32;
    if constexpr (LV == 5) X.fl = __ldg((const unsigned long long*)P.flags + strip);
    Stage<LV, 1, RC> S;
    load_stage<LV, 1, RC>(S, P, X, ch, lane);
    const int src = ring_src<4>(lane);
    constexpr int NWR = RKB<RC>::NW;
    uint32_t w[6], r[NWR + 2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = S.wb[0][i];
    ext_words<BKB<RC>::BITS, (BKB<RC>::BITS + 31) / 32>(w, __shfl_sync(0xffffffffu, w[0], src));
    const uint32_t sgm = ((S.on >> 16) & 1u) * 0x80008000u;
    if constexpr (LV == 2) chunk_dec<false, RC>(w, r, 0, sgm, tile, lane);
    else
    {
        const bool on = LV == 4 || (S.on & 1u);
        #pragma unroll
        for (int i = 0; i < NWR; ++i) r[i] = S.wr[0][i];
        ext_words<RKB<RC>::BITS, NWR>(r, __shfl_sync(0xffffffffu, r[0], src));   // whole warp (on is warp-uniform)
        if (on) chunk_dec<true, RC>(w, r, S.dl[0], sgm, tile, lane);
        else chunk_dec<false, RC>(w, r, 0, sgm, tile, lane);
    }
}
// grid (ceil(units/8), G, 2 = gate|up, down), 256 threads; warp = one unit. W_gu [G][2I][H], W_dn [G][H][I] fp16.
__global__ void __launch_bounds__(256) nq_pf_decode(const int64_t* table, const int* experts, half* Wgu, half* Wdn, int H, int I,
                                                    int nm_gu, int nm_dn, int nu)
{
    __shared__ __align__(16) uint32_t tiles[8][16 * PF_TS];
    const int MODE = blockIdx.z, gi = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int N = MODE == 0 ? nu * I : H, K = MODE == 0 ? H : I, C = K / 128, NS = N / 16;
    const int unit = blockIdx.x * 8 + warp;
    if (unit >= NS * C) return;   // warp-uniform
    const int strip = unit / C, ch = unit % C;
    const int64_t* ent = table + (int64_t)experts[gi] * TBL_W;
    const int lv = (int)ent[0];
    uint32_t* tile = tiles[warp];
    half* Wout = (MODE == 0 ? Wgu : Wdn) + (size_t)gi * N * K + (size_t)strip * 16 * K + (size_t)ch * 128;
    if (lv <= 0)
    {
        for (int i = lane; i < 256; i += 32) *(uint4*)(Wout + (size_t)(i >> 4) * K + (i & 15) * 8) = make_uint4(0, 0, 0, 0);
        return;
    }
    const Planes P = planes_of(ent, MODE == 0 ? 1 : 5);
    const int nm = MODE == 0 ? nm_gu : nm_dn, rc = (int)ent[10 + MODE];
    const unsigned BKM = ((MODE == 0 ? NQ_BK_GU : NQ_BK_DN) & NQ_BK_CODES) | 1;
    const int bk = (int)(ent[19] >> (8 * MODE)) & 0xFF, bkm = bk < 16 && ((BKM >> bk) & 1) ? bk : 0;
#if NQ_BK_CODES & 2
#define UD(LVv, RCv) do { if (bkm == 1) UD1(LVv, (RCv) | 16); else if (bkm == 5) UD1(LVv, (RCv) | 80); else UD1(LVv, RCv); } while (0)
#else
#define UD(LVv, RCv) UD1(LVv, RCv)
#endif
#define UD1(LVv, RCv) unit_dec<LVv, RCv>(P, strip, ch, C, NS, nm, tile, lane)
#ifdef NQ_NO_MASK
#define UD45(RCv) UD(4, RCv)
#else
#define UD45(RCv) { if (P.flags) UD(5, RCv); else UD(4, RCv); }
#endif
    // same compiled code set as the decode kernels (a code outside the kernel's mask decodes as code 0 there too)
    const unsigned RKM = ((MODE == 0 ? NQ_RK_GU : NQ_RK_DN) & NQ_RK_CODES) | 1;
    const int rcm = (RKM >> rc) & 1 ? rc : 0;
    if (lv == 2) UD(2, 0);
    else switch (rcm)
    {
#if NQ_RK_CODES & 2
        case 1: UD45(1); break;
#endif
#if NQ_RK_CODES & 4
        case 2: UD45(2); break;
#endif
#if NQ_RK_CODES & 8
        case 3: UD45(3); break;
#endif
#if NQ_RK_CODES & 16
        case 4: UD45(4); break;
#endif
#if NQ_RK_CODES & 32
        case 5: UD45(5); break;
#endif
#if NQ_RK_CODES & 64
        case 6: UD45(6); break;
#endif
#if NQ_RK_CODES & 128
        case 7: UD45(7); break;
#endif
#if NQ_RK_CODES & 256
        case 8: UD45(8); break;
#endif
#if NQ_RK_CODES & 512
        case 9: UD45(9); break;
#endif
#if NQ_RK_CODES & 1024
        case 10: UD45(10); break;
#endif
        default: UD45(0); break;
    }
#undef UD
#undef UD1
#undef UD45
    __syncwarp();
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int i = lane + 32 * j, row = i >> 4, c8 = i & 15;   // 16 rows x 16 uint4
        *(uint4*)(Wout + (size_t)row * K + c8 * 8) = *(const uint4*)(tile + row * PF_TS + c8 * 4);
    }
}

// experts [G] int32 (device); Wa [>= G*nu*I*H] fp16 (first projection, [nu*I][H] per expert), Wd [>= G*H*I] fp16 ([H][I])
void pf_decode(torch::Tensor table, torch::Tensor experts, torch::Tensor Wa, torch::Tensor Wd, int64_t H, int64_t I, int64_t nu)
{
    const int G = experts.numel();
    TORCH_CHECK(experts.scalar_type() == at::kInt && Wa.scalar_type() == at::kHalf && Wd.scalar_type() == at::kHalf && table.scalar_type() == at::kLong);
    TORCH_CHECK(Wa.numel() >= (int64_t)G * nu * I * H && Wd.numel() >= (int64_t)G * H * I && H % 128 == 0 && I % 128 == 0 && (nu == 1 || nu == 2), "pf_decode sizes");
    if (!G) return;
    const int units = std::max((int)(nu * I / 16 * (H / 128)), (int)(H / 16 * (I / 128)));
    nq_pf_decode<<<dim3((units + 7) / 8, G, 2), 256, 0, at::cuda::getCurrentCUDAStream()>>>((const int64_t*)table.data_ptr(),
        (const int*)experts.data_ptr(), (half*)Wa.data_ptr(), (half*)Wd.data_ptr(), H, I, 0, 0, (int)nu);
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "pf_decode: ", cudaGetErrorString(e));
}
std::vector<int64_t> codes() { return {NQ_RK_CODES | 1, NQ_BK_CODES | 1}; }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("pf_decode", &pf_decode); m.def("codes", &codes); }
