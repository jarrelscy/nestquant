"""Turn the copied decode part of sm120/nqmoe.cu into sm120/serve/ergo/ergo_moe.cu (Ergo NQ decode kernels).

Changes (each an exact, asserted-unique replacement):
  * decoder: residual code 10 (K 2.8125), base code 5 (K 1.5, 96-bit records) with the real base word count;
  * K1 (MODE 0): one projection `up` with N = I rows (no gate), table [9] scales half[H su_u | I sv_u | I su_d | H sv_o];
    finisher: WHT, *sv_u, + z U_u (lr), relu^2, down lr partial zd, *su_d, WHT -> h32 [S][I] fp32 + per-slot max |h|
    (atomicMax on the float bits) instead of an fp16 h (relu^2 activations exceed the fp16 range);
  * K2 (MODE 1): stages h32 / sc with sc = 2^(floor(log2 max|h|) - 14) per slot (exact power of two, values < 2^15),
    and its finisher writes the PER-ROUTE output out[s] = sc * (WHT(acc) * sv_o) + z_d U_d (no router weight, no sum:
    Ergo RMS-normalises each route after the TP all-reduce); the last of the H/128 finishers clears hmax.
"""
import sys

SRC = sys.argv[1]
s = open(SRC).read()


def rep(old, new, n=1):
    global s
    c = s.count(old)
    assert c == n, (c, old[:80])
    s = s.replace(old, new)


rep("// NestQuant grouped MoE decode layer (thread 13).\n",
    "// Ergo NestQuant 1.5/4 MoE decode layer (T40 serve). Generated from sm120/nqmoe.cu by patch_ergo_moe.py; see that\n"
    "// script for the Ergo changes (up-only relu^2, fp32 h + per-slot power-of-two scale, per-route output).\n"
    "// Original header follows.\n//\n// NestQuant grouped MoE decode layer (thread 13).\n")
# decoder
rep("template <> struct RK<9> { static constexpr int KA = 2, M = 0xD5AA; };   // K = 2.5625 (threads/35 b1.75 down residual, bres(9))\n",
    "template <> struct RK<9> { static constexpr int KA = 2, M = 0xD5AA; };   // K = 2.5625 (threads/35 b1.75 down residual, bres(9))\n"
    "template <> struct RK<10> { static constexpr int KA = 2, M = 0xFBDE; };  // K = 2.8125 (Ergo down residual)\n")
rep("ext_words<BKB<RC>::BITS, 4>(w, __shfl_sync(0xffffffffu, w[0], src));",
    "ext_words<BKB<RC>::BITS, (BKB<RC>::BITS + 31) / 32>(w, __shfl_sync(0xffffffffu, w[0], src));")
rep("""#if NQ_BK_CODES & 2
#define BODY(LVv, RCv) do { if constexpr ((BKM & 2) != 0) { if (bkm == 1) BODY1(LVv, (RCv) | 16); else BODY1(LVv, RCv); } else BODY1(LVv, RCv); } while (0)
#else""", """#if NQ_BK_CODES & 32
#define BODY(LVv, RCv) do { if constexpr ((BKM & 32) != 0) { if (bkm == 5) BODY1(LVv, (RCv) | 80); else BODY1(LVv, RCv); } else BODY1(LVv, RCv); } while (0)
#else""")
rep("""        case 9: if constexpr (RKM & 512) LV45(9); break;
#endif
""", """        case 9: if constexpr (RKM & 512) LV45(9); break;
#endif
#if NQ_RK_CODES & 1024
        case 10: if constexpr (RKM & 1024) LV45(10); break;
#endif
""")
# args
rep("""    int* cnt_h;        // [S*I/128] i32 down-input Hadamard block counters (in_had_down > 128; zero on entry/exit)
""", """    int* cnt_h;        // [S*I/128] i32 down-input Hadamard block counters (in_had_down > 128; zero on entry/exit)
    float* h32;        // Ergo: [S][I] fp32 down input (relu^2 path), written by K1's finishers
    int* hmax;         // Ergo: [S] float bits of max |h32[s]| (zero on entry/exit)
    int* cnt_all;      // Ergo: [1] K2 finisher counter (zero on entry/exit)
""")
# K1 geometry: up only
rep("const int N = MODE == 0 ? 2 * a.I : a.H, K = MODE == 0 ? a.H : a.I;\n    const int strip",
    "const int N = MODE == 0 ? a.I : a.H, K = MODE == 0 ? a.H : a.I;\n    const int strip")
rep("const half* su = bx * SB * 16 >= a.I ? signs + 2 * a.H + 3 * a.I : signs;   // gate rows: su_g, up rows: su_u",
    "const half* su = signs;   // Ergo: su_u")
# K2 staging: fp32 h / per-slot power-of-two scale -> fp16
rep("""        for (int i = threadIdx.x; i < ntok * kslice / 8; i += blockDim.x)
        {
            int j = i / (kslice / 8), kk = i % (kslice / 8);
            ((uint4*)(xs + j * kslice))[kk] = ((const uint4*)(a.h + (size_t)R.slot[j] * a.I + k0))[kk];
        }""", """        for (int i = threadIdx.x; i < ntok * kslice / 4; i += blockDim.x)
        {
            int j = i / (kslice / 4), kk = i % (kslice / 4);
            const float m = __int_as_float(__ldcg(a.hmax + R.slot[j]));
            const float inv = m > 0.f ? exp2f(14.f - floorf(log2f(m))) : 1.f;
            const float4 f = __ldcg((const float4*)(a.h32 + (size_t)R.slot[j] * a.I + k0) + kk);
            const float v[4] = {f.x * inv, f.y * inv, f.z * inv, f.w * inv};
            st4h(xs + j * kslice + kk * 4, v);
        }""")
rep("const int expect = (MODE == 0 ? 2 : nruns) * NY * (128 / (SB * 16));",
    "const int expect = (MODE == 0 ? 1 : nruns) * NY * (128 / (SB * 16));")
# K1 finisher: replace from 'if constexpr (MODE == 0)\n    {\n        const half* sv_g' up to the K2 combine 'else' block end
a = s.index("    if constexpr (MODE == 0)\n    {\n        const half* sv_g = signs + a.H;")
b = s.index("    if (threadIdx.x == 0) *cnt = 0;\n}\n")
s = s[:a] + r"""    if constexpr (MODE == 0)
    {
        // Ergo K1 finisher for the run's 128 up columns [grp*128, +128)
        const half* sv_u = signs + a.H; const half* su_d = sv_u + a.I;
        __shared__ float zs[8 * 4];
        const half* lrp = (const half*)R.ent[14];
        const int ru = lrp ? (int)R.ent[16] : 0, rd = lrp ? (int)R.ent[17] : 0;
        const half* U4 = lv == 4 ? (const half*)R.ent[15] : nullptr;
        for (int task = warp; task < ntok * ru; task += SB)   // z_u = x V_u^T (unrotated x)
        {
            int j = task / ru, r = task % ru, tok = R.slot[j] / a.topk; float d = 0.f;
            for (int k = lane * 4; k < a.H; k += 128)
            {
                float f[4], v[4]; ld4h(a.x + (size_t)tok * a.H + k, f); ld4h(lrp + (size_t)r * a.H + k, v);
                d += f[0] * v[0] + f[1] * v[1] + f[2] * v[2] + f[3] * v[3];
            }
            #pragma unroll
            for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) zs[j * 4 + r] = d;
        }
        if (ru) __syncthreads();
        for (int j = warp; j < ntok; j += SB)
        {
            const int col = grp * 128 + lane * 4;
            float* p = a.acc_gu + (size_t)R.slot[j] * N + col;
            float4 f = __ldcg((const float4*)p); __stcg((float4*)p, make_float4(0, 0, 0, 0));
            float v[4] = {f.x, f.y, f.z, f.w}, s[4];
            wht128_warp(v, lane);
            ld4h(sv_u + col, s);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= s[i];
            for (int r = 0; r < ru; ++r)
            {
                const float z = zs[j * 4 + r]; float u2[4], u4[4] = {0, 0, 0, 0};
                const size_t o = (size_t)ru * a.H + (size_t)r * a.I + col;
                ld4h(lrp + o, u2); if (U4) ld4h(U4 + (o - (size_t)ru * a.H), u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] += z * u2[i] + z * u4[i];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) { const float t = fmaxf(v[i], 0.f); v[i] = t * t; }   // relu^2
            for (int r = 0; r < rd; ++r)   // down lr partial over these 128 columns
            {
                float vd[4]; ld4h(lrp + (size_t)ru * a.H + (size_t)ru * a.I + (size_t)r * a.I + col, vd);
                float d = v[0] * vd[0] + v[1] * vd[1] + v[2] * vd[2] + v[3] * vd[3];
                #pragma unroll
                for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                if (lane == 0) a.zd[((size_t)R.slot[j] * (a.I / 128) + grp) * 4 + r] = d;
            }
            ld4h(su_d + col, s);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= s[i];
            wht128_warp(v, lane);
            __stcg((float4*)(a.h32 + (size_t)R.slot[j] * a.I + col), make_float4(v[0], v[1], v[2], v[3]));
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            #pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (lane == 0) atomicMax(a.hmax + R.slot[j], __float_as_int(m));
        }
    }
    else
    {
        // Ergo K2 finisher: per-route output rows [grp*128, +128) of every active slot (no router weight, no sum)
        const int S = a.B * a.topk;
        for (int s = warp; s < S; s += SB)
        {
            float* po = a.out + (size_t)s * a.H + grp * 128 + lane * 4;
            int64_t e = a.sel[s]; float w = __half2float(a.rw[s]);
            const int64_t* ent = a.table + e * TBL_W;
            if (w == 0.f || ent[0] <= 0) { *(float4*)po = make_float4(0, 0, 0, 0); continue; }
            const half* sv_o = (const half*)ent[9] + a.H + 2 * a.I;
            float* p = a.acc_d + (size_t)s * a.H + grp * 128 + lane * 4;
            float4 f = __ldcg((const float4*)p); __stcg((float4*)p, make_float4(0, 0, 0, 0));
            float v[4] = {f.x, f.y, f.z, f.w}, sg[4];
            wht128_warp(v, lane);
            ld4h(sv_o + grp * 128 + lane * 4, sg);
            const float m = __int_as_float(__ldcg(a.hmax + s));
            const float sc = m > 0.f ? exp2f(floorf(log2f(m)) - 14.f) : 1.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= sg[i] * sc;
            const half* lrp = (const half*)ent[14];
            const int rd = lrp ? (int)ent[17] : 0;
            if (rd)
            {
                const int ru = (int)ent[16], lvk = a.force_level ? a.force_level : (int)ent[0], ng = a.I / 128;
                const size_t ou = (size_t)ru * a.H + (size_t)ru * a.I + (size_t)rd * a.I;
                const half* U4 = lvk == 4 ? (const half*)ent[15] : nullptr;
                for (int r = 0; r < rd; ++r)
                {
                    float z = 0.f;
                    for (int gq = 0; gq < ng; ++gq) z += a.zd[((size_t)s * ng + gq) * 4 + r];
                    float u2[4], u4[4] = {0, 0, 0, 0}; const size_t o = (size_t)r * a.H + grp * 128 + lane * 4;
                    ld4h(lrp + ou + o, u2); if (U4) ld4h(U4 + (size_t)ru * a.I + o, u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] += z * u2[i] + z * u4[i];
                }
            }
            *(float4*)po = make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            __threadfence();
            int prev;
            asm volatile ("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(a.cnt_all) : "memory");
            if (prev == a.H / 128 - 1) { for (int q = 0; q < S; ++q) a.hmax[q] = 0; *a.cnt_all = 0; __threadfence(); }
        }
    }
""" + s[b:]
# host wrapper
rep("int N = mode == 0 ? 2 * I : a.H, K = mode == 0 ? a.H : I;", "int N = mode == 0 ? I : a.H, K = mode == 0 ? a.H : I;")
rep("""                 torch::Tensor cnt_h)
{""", """                 torch::Tensor cnt_h, torch::Tensor h32, torch::Tensor hmax, torch::Tensor cnt_all)
{""")
rep("""    a.cnt_h = (int*)cnt_h.data_ptr();
""", """    a.cnt_h = (int*)cnt_h.data_ptr();
    a.h32 = (float*)h32.data_ptr(); a.hmax = (int*)hmax.data_ptr(); a.cnt_all = (int*)cnt_all.data_ptr();
    TORCH_CHECK(h32.scalar_type() == at::kFloat && h32.numel() >= (int64_t)x.size(0) * sel.size(1) * I && hmax.scalar_type() == at::kInt
                && hmax.numel() >= (int64_t)x.size(0) * sel.size(1) && cnt_all.scalar_type() == at::kInt, "Ergo h32 [S*I] f32, hmax [S] i32, cnt_all i32");
""")
rep("out.numel() >= (int64_t)a.B * a.H, \"workspace too small\"", "out.numel() >= (int64_t)S * a.H, \"workspace too small (out = [B*topk, H])\"")
s = s.replace("#if NQ_BK_CODES & 2\n#define UD(", "#if NQ_BK_CODES & 34\n#define UD(")   # pf_decode: base code 5 too
open(SRC, "w").write(s)
print("patched", SRC)
