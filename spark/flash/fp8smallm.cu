// Small-M (M <= 8) block-FP8 linear for GB10 (sm_121): Y[M,N] = X[M,K] (bf16) * W[N,K]^T (e4m3, 128x128 block scales).
//
// Weights stream from DRAM exactly once. Activations stay BF16 (no per-token-group FP8 quantisation), so the
// result is closer to the fp32 reference than the DeepGEMM path, which quantises X to e4m3 with UE8M0 scales.
// Each e4m3 weight converts exactly to bf16; products are formed by mma.sync m16n8k16 (bf16 in, fp32 accumulate)
// over one 128-wide K block, then scaled by that block's fp32 scale and added to an fp32 accumulator.
// Split-K across the warps of a block is reduced in shared memory in a fixed order (deterministic).
//
// Tile: a warp owns MT*16 output rows; the KW warps of a block own the same rows and take interleaved 128-wide
// K blocks (warp w: kb = w, w+KW, ...). Within a K block lane (gid=lane>>2, t=lane&3) loads 32 contiguous bytes
// of rows gid and gid+8 at k = 32t..32t+31; the MMA k-order is permuted consistently for A (weights) and
// B (activations): logical mma-k {2t,2t+1,2t+8,2t+9} of mma j <-> physical k 32t+4j+{0,1,2,3}.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_keep(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// 4 e4m3 bytes -> lo = bf16x2(b0,b1), hi = bf16x2(b2,b3). Exact (every e4m3 value is a bf16 value).
__device__ __forceinline__ void e4m3x4_to_bf16(uint32_t v, uint32_t& lo, uint32_t& hi) {
  uint32_t h0, h1;
  asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\t"
      "cvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n\t}"
      : "=r"(h0), "=r"(h1) : "r"(v));
  __half2 f0 = *reinterpret_cast<__half2*>(&h0), f1 = *reinterpret_cast<__half2*>(&h1);
  float2 a = __half22float2(f0), b = __half22float2(f1);
  __nv_bfloat162 r0 = __floats2bfloat162_rn(a.x, a.y), r1 = __floats2bfloat162_rn(b.x, b.y);
  lo = *reinterpret_cast<uint32_t*>(&r0);
  hi = *reinterpret_cast<uint32_t*>(&r1);
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int MT, int KW>
__global__ void __launch_bounds__(32 * KW) fp8_smallm_kernel(
    const __nv_bfloat16* __restrict__ X, int64_t ldx, const uint8_t* __restrict__ W,
    const float* __restrict__ S, __nv_bfloat16* __restrict__ Y, int64_t ldy, int M, int N, int K) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gid = lane >> 2, t = lane & 3;
  const int row0 = blockIdx.x * (MT * 16);
  const int KB = K >> 7;
  const int ldS = KB;
  const float* srow = S + (int64_t)(row0 >> 7) * ldS;
  const bool tok_ok = gid < M;
  const __nv_bfloat16* xrow = X + (int64_t)(tok_ok ? gid : 0) * ldx + 32 * t;
  const uint8_t* wbase = W + (int64_t)(row0 + gid) * K + 32 * t;

  float acc[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[m][i] = 0.f;

  // Register double buffer: weights for the next K block are in flight while this one is multiplied.
  uint4 wcur[MT][2][2], wnxt[MT][2][2];  // [mtile][row gid / gid+8][16-byte half]
  auto load_w = [&](uint4 (&dst)[MT][2][2], int kb) {
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint8_t* p = wbase + (int64_t)(m * 16 + h * 8) * K + (kb << 7);
        dst[m][h][0] = ldg_stream(p);
        dst[m][h][1] = ldg_stream(p + 16);
      }
  };

  int kb = warp;
  // Weights and scales never depend on the previous kernel: start streaming them before the PDL wait, so this
  // kernel's ramp-up overlaps the previous kernel's tail. X (and Y) are touched only after the wait.
  if (kb < KB) load_w(wcur, kb);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  for (; kb < KB; kb += KW) {
    const int kn = kb + KW;
    if (kn < KB) load_w(wnxt, kn);
    // Activations: 32 bf16 of token gid at k = 128kb + 32t .. +31 (L1-resident; shared by all blocks on the SM).
    uint4 xa[4];
    if (tok_ok) {
      const __nv_bfloat16* xp = xrow + (kb << 7);
#pragma unroll
      for (int i = 0; i < 4; ++i) xa[i] = ldg_keep(xp + 8 * i);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) xa[i] = make_uint4(0, 0, 0, 0);
    }
    const uint32_t* xb = reinterpret_cast<const uint32_t*>(xa);  // 16 words: word 2j = k 4j..4j+1, 2j+1 = 4j+2..4j+3
    const float sc = __ldg(srow + kb);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t* w0 = reinterpret_cast<const uint32_t*>(&wcur[m][0][0]);  // row gid: 8 words (32 bytes)
      const uint32_t* w1 = reinterpret_cast<const uint32_t*>(&wcur[m][1][0]);  // row gid+8
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t a0, a2, a1, a3;
        e4m3x4_to_bf16(w0[j], a0, a2);  // row gid:   k 4j+{0,1} -> a0 ; 4j+{2,3} -> a2
        e4m3x4_to_bf16(w1[j], a1, a3);  // row gid+8: same
        mma_bf16(d, a0, a1, a2, a3, xb[2 * j], xb[2 * j + 1]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][i] = fmaf(d[i], sc, acc[m][i]);
    }
    if (kn < KB) {
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          wcur[m][h][0] = wnxt[m][h][0];
          wcur[m][h][1] = wnxt[m][h][1];
        }
    }
  }

  asm volatile("griddepcontrol.launch_dependents;");
  // Deterministic split-K reduction over the KW warps (fixed order 0..KW-1).
  if constexpr (KW > 1) {
    __shared__ float red[KW][MT][4][32];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][m][i][lane] = acc[m][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float s = red[0][m][i][lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) s += red[w][m][i][lane];
        acc[m][i] = s;
      }
  }
  // C fragment: c0,c1 -> row gid, tokens 2t,2t+1 ; c2,c3 -> row gid+8, tokens 2t,2t+1.
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int r = row0 + m * 16 + gid;
    const int t0 = 2 * t, t1 = 2 * t + 1;
    if (t0 < M) {
      Y[(int64_t)t0 * ldy + r] = __float2bfloat16_rn(acc[m][0]);
      Y[(int64_t)t0 * ldy + r + 8] = __float2bfloat16_rn(acc[m][2]);
    }
    if (t1 < M) {
      Y[(int64_t)t1 * ldy + r] = __float2bfloat16_rn(acc[m][1]);
      Y[(int64_t)t1 * ldy + r + 8] = __float2bfloat16_rn(acc[m][3]);
    }
  }
}

template <int MT, int KW>
void launch(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& s, torch::Tensor& y, bool pdl) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  dim3 grid(N / (MT * 16)), block(32 * KW);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fp8_smallm_kernel<MT, KW>,
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int64_t)x.stride(0),
      reinterpret_cast<const uint8_t*>(w.data_ptr()), (const float*)s.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), (int64_t)y.stride(0), M, N, K));
}

}  // namespace

// x: [M,K] bf16 (row stride arbitrary, unit column stride), w: [N,K] e4m3 contiguous, s: [ceil(N/128), K/128] fp32.
// Returns y: [M,N] bf16. mt/kw select the tile (0 = default). pdl: launch with programmatic dependent launch.
torch::Tensor fp8_smallm(torch::Tensor x, torch::Tensor w, torch::Tensor s, int64_t mt, int64_t kw, bool pdl) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && s.is_cuda());
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1);
  TORCH_CHECK(w.dim() == 2 && w.scalar_type() == at::kFloat8_e4m3fn && w.is_contiguous());
  TORCH_CHECK(s.scalar_type() == at::kFloat && s.is_contiguous() && s.dim() == 2);
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= 8, "fp8_smallm: M must be 1..8");
  TORCH_CHECK(w.size(1) == K && K % 128 == 0, "fp8_smallm: K must be a multiple of 128");
  TORCH_CHECK(s.size(0) == (N + 127) / 128 && s.size(1) == K / 128, "fp8_smallm: scale shape");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (x.stride(0) % 8) == 0,
              "fp8_smallm: x must be 16-byte aligned");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty({M, N}, x.options());
  // Default 16-row x 8-warp blocks: 94-99% of the 237 GB/s read ceiling on GB10 for every backbone shape.
  if (mt == 0) mt = 1;
  if (kw == 0) kw = 8;
  TORCH_CHECK(N % (16 * mt) == 0, "fp8_smallm: N must be a multiple of 16*mt");
#define L(A, B) if (mt == A && kw == B) { launch<A, B>(x, w, s, y, pdl); return y; }
  L(1, 2) L(1, 4) L(1, 8) L(2, 2) L(2, 4) L(2, 8) L(4, 2) L(4, 4) L(4, 1) L(2, 1) L(1, 1)
#undef L
  TORCH_CHECK(false, "fp8_smallm: unsupported tile");
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("fp8_smallm", &fp8_smallm); }
