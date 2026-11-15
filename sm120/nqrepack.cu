// On-device repack of raw nestquant-v1 bit planes into the kernel's sub-array layout (= nqload.repack + moe.pack_words).
// Source: one projection's raw plane, U units of 32 records at `bits` bits each, LSB-first bitstream, unit-major in
// encoder order. Record jj of the projection (kernel order) = source unit inv[jj/32], lane jj%32.
// Destination: sub-array layout over Ntot records (uint4 x n4 | uint2 x n2 | uint x n1 | ushort x nh | T-bit tail,
// bit-packed, + 4 B pad); this projection's records land at r0 .. r0+nrec-1 (gate|up share one layout).
// The tail region must be zeroed before the first call that writes into it (atomicOr).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

__global__ void repack_k(const uint8_t* __restrict__ src, long long src_bytes, const int* __restrict__ inv, int nrec,
                         int bits, uint8_t* __restrict__ dst, long long Ntot, long long r0,
                         long long src_stride, long long dst_stride)
{
    int jj = blockIdx.x * blockDim.x + threadIdx.x;
    if (jj >= nrec) return;
    src += blockIdx.y * src_stride; dst += blockIdx.y * dst_stride;
    const long long off = ((long long)inv[jj >> 5] * 32 + (jj & 31)) * bits;
    uint32_t w[6];
    const int nw = (bits + 31) / 32;
    for (int i = 0; i < nw; i++) {
        long long p = off + 32LL * i, b = p >> 3;
        int sh = p & 7;
        unsigned long long v = 0;
        for (int k = 0; k < 5; k++)
            if (b + k < src_bytes) v |= (unsigned long long)src[b + k] << (8 * k);
        uint32_t x = (uint32_t)(v >> sh);
        int left = bits - 32 * i;
        if (left < 32) x &= (1u << left) - 1u;
        w[i] = x;
    }
    const int n4 = bits / 128, r = bits % 128, n2 = r / 64, n1 = (r % 64) / 32, nh = (r % 32) / 16, T = bits % 16;
    const long long rec = r0 + jj;
    long long o = 0;
    int k = 0;
    if (n4) {
        uint32_t* d = (uint32_t*)(dst + o) + rec * 4 * n4;
        for (int i = 0; i < 4 * n4; i++) d[i] = w[i];
        o += Ntot * 16 * n4; k = 4 * n4;
    }
    if (n2) { uint32_t* d = (uint32_t*)(dst + o) + rec * 2; d[0] = w[k]; d[1] = w[k + 1]; o += Ntot * 8; k += 2; }
    if (n1) { ((uint32_t*)(dst + o))[rec] = w[k]; o += Ntot * 4; k += 1; }
    if (nh) { ((uint16_t*)(dst + o))[rec] = (uint16_t)(w[k] & 0xFFFF); o += Ntot * 2; }
    if (T) {
        const int A = bits - T;
        uint32_t t = (w[A / 32] >> (A % 32)) & ((1u << T) - 1u);
        long long bp = rec * T;
        uint32_t* d = (uint32_t*)(dst + o);
        atomicOr(d + (bp >> 5), t << (bp & 31));
        if ((bp & 31) + T > 32) atomicOr(d + (bp >> 5) + 1, t >> (32 - (bp & 31)));
    }
}

// src: uint8 [B, src_stride] (or flat), inv: int32 [U], dst: uint8 [B, dst_stride] (or flat); B = src.size(0) if 2-D
void repack(torch::Tensor src, torch::Tensor inv, int64_t nrec, int64_t bits, torch::Tensor dst, int64_t Ntot, int64_t r0)
{
    TORCH_CHECK(src.is_cuda() && dst.is_cuda() && inv.is_cuda() && inv.scalar_type() == torch::kInt32);
    TORCH_CHECK(src.scalar_type() == torch::kUInt8 && dst.scalar_type() == torch::kUInt8);
    TORCH_CHECK(nrec % 32 == 0 && inv.numel() * 32 == nrec && bits <= 192);
    int B = src.dim() == 2 ? src.size(0) : 1;
    long long ss = src.dim() == 2 ? src.stride(0) : 0, ds = dst.dim() == 2 ? dst.stride(0) : 0;
    long long sb = src.dim() == 2 ? src.size(1) : src.numel();
    TORCH_CHECK(sb * 8 >= nrec * bits);
    TORCH_CHECK(dst.dim() == src.dim() && (B == 1 || dst.size(0) == B));
    dim3 g((nrec + 255) / 256, B);
    repack_k<<<g, 256, 0, at::cuda::getCurrentCUDAStream()>>>(src.data_ptr<uint8_t>(), sb, inv.data_ptr<int>(), nrec, bits,
                                                              dst.data_ptr<uint8_t>(), Ntot, r0, ss, ds);
}

// bytes of the sub-array layout of Ntot records at `bits` bits (= moe.pack_words output size)
int64_t packed_bytes(int64_t Ntot, int64_t bits)
{
    int64_t T = bits % 16, b = Ntot * (bits - T) / 8;
    if (T) b += (Ntot * T + 7) / 8 / 4 * 4 + 4;
    return b;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("repack", &repack);
    m.def("packed_bytes", &packed_bytes);
}
