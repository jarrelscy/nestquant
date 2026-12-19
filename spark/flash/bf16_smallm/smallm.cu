// Small-M (M <= 16) weight-streaming GEMMs for decode on GB10 (sm_121).
//
//   nk:  y[m, n] = sum_k x[m, k] * W[n, k]      (nn.Linear layout, K contiguous; bf16 W, bf16 x)
//   kn:  y[b, m, n] = sum_k x[b, m, k] * W[b, k, n]   (N contiguous; bf16 or fp32 W, bf16/fp32 x)
//
// Both read every weight byte exactly once, use 128-bit loads, accumulate in fp32 and
// optionally split K across blocks. Split-K partials go to an fp32 workspace and the
// last-arriving block of each output tile sums them in a fixed order (s = 0..S-1), so the
// result is deterministic and independent of block scheduling. The per-tile arrival
// counters live in a per-stream buffer and are reset by the last block, so consecutive
// calls on one stream need no memset.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <unordered_map>
#include <mutex>

namespace {

__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ld_keep(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ float2 bf2f(uint32_t v) {
  // bf16x2 -> float2 exactly (bf16 is the top half of fp32)
  return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}
template <typename A>
__device__ __forceinline__ A dot8(A a, float2 x0, float2 x1, float2 x2, float2 x3, float2 w0, float2 w1, float2 w2, float2 w3) {
  if constexpr (sizeof(A) == 4) {
    a = fmaf(x0.x, w0.x, a); a = fmaf(x0.y, w0.y, a); a = fmaf(x1.x, w1.x, a); a = fmaf(x1.y, w1.y, a);
    a = fmaf(x2.x, w2.x, a); a = fmaf(x2.y, w2.y, a); a = fmaf(x3.x, w3.x, a); a = fmaf(x3.y, w3.y, a);
  } else {  // bf16 x bf16 products are exact in fp32; sum in fp64
    a += (double)(x0.x * w0.x); a += (double)(x0.y * w0.y); a += (double)(x1.x * w1.x); a += (double)(x1.y * w1.y);
    a += (double)(x2.x * w2.x); a += (double)(x2.y * w2.y); a += (double)(x3.x * w3.x); a += (double)(x3.y * w3.y);
  }
  return a;
}
template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <typename T> __device__ __forceinline__ T cvt_out(double v) { return (T)v; }
template <typename T> struct AccOf { using type = float; };
template <> struct AccOf<float> { using type = double; };  // fp32-out path: exact bf16 products, fp64 sums
template <typename T> __device__ __forceinline__ float ld_scalar(const T* p);
template <> __device__ __forceinline__ float ld_scalar<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(__ldg(p)); }
template <> __device__ __forceinline__ float ld_scalar<float>(const float* p) { return __ldg(p); }

// ---------------------------------------------------------------------------------------
// NK kernel. Block = 8 warps; each warp owns R consecutive output rows n and streams them
// over the block's K range with lane-strided 16-byte loads (8 bf16 per lane, 256 per warp
// step), U steps in flight. x is re-read from L1/L2 (it is tiny and shared by all warps).
// ---------------------------------------------------------------------------------------
template <int M, int R, int U, typename OutT>
__global__ void __launch_bounds__(256) nk_kernel(
    const __nv_bfloat16* __restrict__ x, long ldx, const __nv_bfloat16* __restrict__ W, int K, int N,
    OutT* __restrict__ y, long ldy, typename AccOf<OutT>::type* __restrict__ ws, int* __restrict__ cnt, int S, int kchunk) {
  using A = typename AccOf<OutT>::type;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * 8 + warp) * R;
  const int s = blockIdx.y;
  const int k0 = s * kchunk, k1 = min(K, k0 + kchunk);
  A acc[R][M];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[r][m] = 0;
  const __nv_bfloat16* wrow[R];
#pragma unroll
  for (int r = 0; r < R; ++r) wrow[r] = W + (long)min(n0 + r, N - 1) * K;  // clamp: tail rows recompute row N-1, never stored

  int k = k0 + lane * 8;
  // main loop: U*256 elements per iteration
  for (; k + (U - 1) * 256 < k1; k += U * 256) {
    uint4 wv[U][R];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int r = 0; r < R; ++r) wv[u][r] = ld_stream(wrow[r] + k + u * 256);
#pragma unroll
    for (int u = 0; u < U; ++u) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        uint4 xv = ld_keep(x + m * ldx + k + u * 256);
        float2 x0 = bf2f(xv.x), x1 = bf2f(xv.y), x2 = bf2f(xv.z), x3 = bf2f(xv.w);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float2 w0 = bf2f(wv[u][r].x), w1 = bf2f(wv[u][r].y), w2 = bf2f(wv[u][r].z), w3 = bf2f(wv[u][r].w);
          acc[r][m] = dot8<A>(acc[r][m], x0, x1, x2, x3, w0, w1, w2, w3);
        }
      }
    }
  }
  // remainder (fewer than U steps)
  for (; k < k1; k += 256) {
    uint4 wv[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wv[r] = ld_stream(wrow[r] + k);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      uint4 xv = ld_keep(x + m * ldx + k);
      float2 x0 = bf2f(xv.x), x1 = bf2f(xv.y), x2 = bf2f(xv.z), x3 = bf2f(xv.w);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float2 w0 = bf2f(wv[r].x), w1 = bf2f(wv[r].y), w2 = bf2f(wv[r].z), w3 = bf2f(wv[r].w);
        acc[r][m] = dot8<A>(acc[r][m], x0, x1, x2, x3, w0, w1, w2, w3);
      }
    }
  }
  // warp reduction (butterfly: every lane ends with the full sums, fixed order)
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) {
      A v = acc[r][m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      acc[r][m] = v;
    }
  if (S == 1) {
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int m = 0; m < M; ++m)
        if (lane == ((r * M + m) & 31) && n0 + r < N) y[m * ldy + n0 + r] = cvt_out<OutT>(acc[r][m]);
    return;
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m)
      if (lane == ((r * M + m) & 31) && n0 + r < N) ws[((long)s * M + m) * N + n0 + r] = acc[r][m];
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = (atomicAdd(&cnt[blockIdx.x], 1) == S - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int nb = blockIdx.x * 8 * R, rows = min(8 * R, N - nb);
  for (int i = threadIdx.x; i < rows * M; i += 256) {
    const int m = i / rows, n = nb + i % rows;
    A v = 0;
    for (int t = 0; t < S; ++t) v += __ldcg(ws + ((long)t * M + m) * N + n);
    y[m * ldy + n] = cvt_out<OutT>(v);
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

// ---------------------------------------------------------------------------------------
// KN kernel (W[b][k][n], n contiguous). Block = 256 threads = CT column threads x G k-groups;
// a column thread owns V consecutive n (one 16-byte load per k row). Group g takes rows
// k0+g, k0+g+G, ... of the block's K range. Groups are reduced in shared memory in a fixed
// order, then split-K partials as in the NK kernel. grid = (ceil(N / (CT*V)), S, B).
// ---------------------------------------------------------------------------------------
template <typename TW> struct VecOf;
template <> struct VecOf<__nv_bfloat16> { static constexpr int V = 8; };
template <> struct VecOf<float> { static constexpr int V = 4; };

template <int M, int CT, typename TW, typename TX, typename OutT>
__global__ void __launch_bounds__(256) kn_kernel(
    const TX* __restrict__ x, long sxb, long sxm, long sxk,
    const TW* __restrict__ W, long swb, long swk, int K, int N,
    OutT* __restrict__ y, long syb, long sym,
    float* __restrict__ ws, int* __restrict__ cnt, int S, int kchunk) {
  constexpr int V = VecOf<TW>::V;
  constexpr int G = 256 / CT;
  const int ct = threadIdx.x % CT, g = threadIdx.x / CT;
  const int b = blockIdx.z, s = blockIdx.y;
  const int n = (blockIdx.x * CT + ct) * V;
  const bool valid = n < N;  // N % V == 0 is required by the host
  const int k0 = s * kchunk, k1 = min(K, k0 + kchunk);
  const TX* xb = x + b * sxb;
  const TW* wb = W + b * swb + (valid ? n : 0);
  float acc[M][V];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int v = 0; v < V; ++v) acc[m][v] = 0.f;
#pragma unroll 4
  for (int k = k0 + g; k < k1; k += G) {
    uint4 wv = ld_stream(wb + (long)k * swk);
    float w[V];
    if constexpr (V == 8) {
      float2 a = bf2f(wv.x), c = bf2f(wv.y), d = bf2f(wv.z), e = bf2f(wv.w);
      w[0] = a.x; w[1] = a.y; w[2] = c.x; w[3] = c.y; w[4] = d.x; w[5] = d.y; w[6] = e.x; w[7] = e.y;
    } else {
      w[0] = __uint_as_float(wv.x); w[1] = __uint_as_float(wv.y); w[2] = __uint_as_float(wv.z); w[3] = __uint_as_float(wv.w);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float xv = ld_scalar<TX>(xb + m * sxm + (long)k * sxk);
#pragma unroll
      for (int v = 0; v < V; ++v) acc[m][v] = fmaf(xv, w[v], acc[m][v]);
    }
  }
  // reduce the G k-groups in shared memory, one m at a time (fixed order g = 0..G-1)
  __shared__ float red[256 * V];
  __shared__ float outv[M][CT * V];
#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int v = 0; v < V; ++v) red[(g * CT + ct) * V + v] = acc[m][v];
    __syncthreads();
    for (int i = threadIdx.x; i < CT * V; i += 256) {
      float t = 0.f;
      for (int gg = 0; gg < G; ++gg) t += red[gg * CT * V + i];
      outv[m][i] = t;
    }
    __syncthreads();
  }
  const int nb = blockIdx.x * CT * V, cols = min(CT * V, N - nb);
  if (S == 1) {
    for (int i = threadIdx.x; i < M * cols; i += 256) {
      const int m = i / cols, c = i % cols;
      y[b * syb + m * sym + nb + c] = cvt_out<OutT>(outv[m][c]);
    }
    return;
  }
  const int B = gridDim.z;
  for (int i = threadIdx.x; i < M * cols; i += 256) {
    const int m = i / cols, c = i % cols;
    ws[(((long)s * B + b) * M + m) * N + nb + c] = outv[m][c];
  }
  __threadfence();
  __syncthreads();
  __shared__ int last;
  const int tile = b * gridDim.x + blockIdx.x;
  if (threadIdx.x == 0) last = (atomicAdd(&cnt[tile], 1) == S - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int i = threadIdx.x; i < M * cols; i += 256) {
    const int m = i / cols, c = i % cols;
    float t = 0.f;
    for (int ss = 0; ss < S; ++ss) t += __ldcg(ws + (((long)ss * B + b) * M + m) * N + nb + c);
    y[b * syb + m * sym + nb + c] = cvt_out<OutT>(t);
  }
  if (threadIdx.x == 0) cnt[tile] = 0;
}

// per-stream zeroed arrival counters
constexpr int kCnt = 1 << 16;
int* counters(cudaStream_t st) {
  static std::mutex mu;
  static std::unordered_map<cudaStream_t, int*> m;
  std::lock_guard<std::mutex> g(mu);
  auto it = m.find(st);
  if (it != m.end()) return it->second;
  int* p = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&p, kCnt * sizeof(int)));
  C10_CUDA_CHECK(cudaMemsetAsync(p, 0, kCnt * sizeof(int), st));
  m[st] = p;
  return p;
}

template <int M, typename OutT>
void launch_nk_m(const at::Tensor& x, const at::Tensor& w, at::Tensor& y, int R, int S, cudaStream_t st) {
  const int K = w.size(1), N = w.size(0);
  int kchunk = K;
  if (S > 1) { kchunk = ((K + S - 1) / S + 255) / 256 * 256; S = (K + kchunk - 1) / kchunk; }
  const int rows_per_block = 8 * R;
  dim3 grid((N + rows_per_block - 1) / rows_per_block, S);
  at::Tensor ws;
  int* cnt = nullptr;
  using A = typename AccOf<OutT>::type;
  if (S > 1) {
    ws = at::empty({(long)S * M * N}, x.options().dtype(sizeof(A) == 8 ? at::kDouble : at::kFloat));
    cnt = counters(st);
    TORCH_CHECK(grid.x <= kCnt, "too many tiles");
  }
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto yp = reinterpret_cast<OutT*>(y.data_ptr());
  A* wsp = S > 1 ? reinterpret_cast<A*>(ws.data_ptr()) : nullptr;
  const long ldx = x.stride(0), ldy = y.stride(0);
#define NK_LAUNCH(RR) nk_kernel<M, RR, 4, OutT><<<grid, 256, 0, st>>>(xp, ldx, wp, K, N, yp, ldy, wsp, cnt, S, kchunk)
  switch (R) {
    case 1: NK_LAUNCH(1); break;
    case 2: NK_LAUNCH(2); break;
    case 4: NK_LAUNCH(4); break;
    default: TORCH_CHECK(false, "R must be 1, 2 or 4");
  }
#undef NK_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename OutT>
void launch_nk(const at::Tensor& x, const at::Tensor& w, at::Tensor& y, int R, int S) {
  auto st = at::cuda::getCurrentCUDAStream();
  switch (x.size(0)) {
#define C(MM) case MM: launch_nk_m<MM, OutT>(x, w, y, R, S, st); break;
    C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16)
#undef C
    default: TORCH_CHECK(false, "nk: M must be 1..16");
  }
}

// y = x @ w.T ; x [M, K] bf16 (K contiguous, row stride % 8 == 0, 16B aligned), w [N, K] bf16 contiguous.
// out_fp32: return fp32 instead of bf16 (exact products, fp32 accumulation).
at::Tensor nk(const at::Tensor& x, const at::Tensor& w, int64_t R, int64_t S, bool out_fp32) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.dim() == 2 && w.dim() == 2);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16);
  TORCH_CHECK(w.is_contiguous() && x.stride(1) == 1 && x.stride(0) % 8 == 0 && x.size(1) == w.size(1));
  TORCH_CHECK(w.size(1) % 8 == 0 && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0);
  c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty({x.size(0), w.size(0)}, x.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
  if (out_fp32) launch_nk<float>(x, w, y, (int)R, (int)S);
  else launch_nk<__nv_bfloat16>(x, w, y, (int)R, (int)S);
  return y;
}

template <int M, int CT, typename TW, typename TX, typename OutT>
void launch_kn_t(const at::Tensor& x, const at::Tensor& w, at::Tensor& y, int S, cudaStream_t st) {
  constexpr int V = VecOf<TW>::V;
  const int B = w.size(0), K = w.size(1), N = w.size(2);
  int kchunk = K;
  if (S > 1) { kchunk = (K + S - 1) / S; S = (K + kchunk - 1) / kchunk; }
  dim3 grid((N + CT * V - 1) / (CT * V), S, B);
  at::Tensor ws;
  int* cnt = nullptr;
  if (S > 1) {
    ws = at::empty({(long)S * B * M * N}, x.options().dtype(at::kFloat));
    cnt = counters(st);
    TORCH_CHECK((long)grid.x * B <= kCnt, "too many tiles");
  }
  kn_kernel<M, CT, TW, TX, OutT><<<grid, 256, 0, st>>>(
      reinterpret_cast<const TX*>(x.data_ptr()), x.stride(0), x.stride(1), x.stride(2),
      reinterpret_cast<const TW*>(w.data_ptr()), w.stride(0), w.stride(1), K, N,
      reinterpret_cast<OutT*>(y.data_ptr()), y.stride(0), y.stride(1),
      S > 1 ? ws.data_ptr<float>() : nullptr, cnt, S, kchunk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int CT, typename TW, typename TX, typename OutT>
void launch_kn_ct(const at::Tensor& x, const at::Tensor& w, at::Tensor& y, int S, cudaStream_t st) {
  switch (x.size(1)) {
#define C(MM) case MM: launch_kn_t<MM, CT, TW, TX, OutT>(x, w, y, S, st); break;
    C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8)
#undef C
    default: TORCH_CHECK(false, "kn: M must be 1..8");
  }
}

template <typename TW, typename TX, typename OutT>
void launch_kn(const at::Tensor& x, const at::Tensor& w, at::Tensor& y, int CT, int S) {
  auto st = at::cuda::getCurrentCUDAStream();
  switch (CT) {
    case 8: launch_kn_ct<8, TW, TX, OutT>(x, w, y, S, st); break;
    case 16: launch_kn_ct<16, TW, TX, OutT>(x, w, y, S, st); break;
    case 32: launch_kn_ct<32, TW, TX, OutT>(x, w, y, S, st); break;
    case 64: launch_kn_ct<64, TW, TX, OutT>(x, w, y, S, st); break;
    default: TORCH_CHECK(false, "CT must be 8, 16, 32 or 64");
  }
}

// out[b, m, n] = sum_k x[b, m, k] * w[b, k, n].  x: [B, M, K] any strides (bf16 or fp32);
// w: [B, K, N] with n stride 1, 16B-aligned rows; out: [B, M, N] with n stride 1 (written in place).
void kn_out(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int64_t CT, int64_t S) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && out.is_cuda() && x.dim() == 3 && w.dim() == 3 && out.dim() == 3);
  TORCH_CHECK(w.stride(2) == 1 && out.stride(2) == 1);
  TORCH_CHECK(x.size(0) == w.size(0) && x.size(2) == w.size(1) && out.size(0) == w.size(0) &&
              out.size(1) == x.size(1) && out.size(2) == w.size(2));
  const int V = w.scalar_type() == at::kFloat ? 4 : 8;
  TORCH_CHECK(w.size(2) % V == 0 && w.stride(1) % V == 0 && w.stride(0) % V == 0 &&
              (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0);
  c10::cuda::CUDAGuard guard(x.device());
  const auto tw = w.scalar_type(), tx = x.scalar_type(), to = out.scalar_type();
  if (tw == at::kBFloat16 && tx == at::kBFloat16 && to == at::kBFloat16)
    launch_kn<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(x, w, out, (int)CT, (int)S);
  else if (tw == at::kFloat && tx == at::kFloat && to == at::kFloat)
    launch_kn<float, float, float>(x, w, out, (int)CT, (int)S);
  else
    TORCH_CHECK(false, "kn: unsupported dtype combination");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nk", &nk, "y = x @ w.T for small M (bf16)");
  m.def("kn_out", &kn_out, "batched out = x @ w for small M, w n-contiguous");
}
