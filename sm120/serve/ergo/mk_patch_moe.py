"""ergo_moe.cu -> mk_moe.cu: the Ergo NQ decode kernels with a precomputed run table (decode megakernel, ERGO_MK_RUNS).

  python mk_patch_moe.py ergo_moe.cu mk_moe.cu

ncu (T=8, L33): K2 spends 48% of its stall cycles at a CTA barrier: every block (16,384 at T=8, ~45% of them exit
immediately since z >= nruns) has warp 0 redo the whole route dedup while 7 warps wait. Changes (exact, asserted-unique):
  * MoeArgs.Rg: global RunInfo[64] written once per call by mk_mbruns (mailbox apply + route in one 1-block kernel);
    nq_moe / nq_moe_p copy their run(s) from it instead of calling route();
  * mk_mbruns + moe_forward2(..., Rg) / mbruns(...) host entry points (module ergo_mk_moe).
Kernel math is unchanged (same do_item), so outputs are bit-identical to ergo_moe.cu up to the fp32 atomic order.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, n=1):
    global s
    c = s.count(old)
    assert c == n, (c, old[:100])
    s = s.replace(old, new)


rep("    int* cnt_all;      // Ergo: [1] K2 finisher counter (zero on entry/exit)\n};",
    "    int* cnt_all;      // Ergo: [1] K2 finisher counter (zero on entry/exit)\n"
    "    const void* Rg;    // mk: precomputed RunInfo[64] (mk_mbruns); nullptr = per-block route()\n};")
rep("""    if (threadIdx.x < 32) { route(a, blockIdx.z, &R, threadIdx.x); if (threadIdx.x == 0) nr = R.nruns; }""",
    """    if (a.Rg)
    {
        const RunInfo* Gr = (const RunInfo*)a.Rg;
        if (threadIdx.x == 0) nr = __ldcg(&Gr[0].nruns);
        if (threadIdx.x < (int)(sizeof(RunInfo) / 4)) ((int*)&R)[threadIdx.x] = __ldcg((const int*)(Gr + blockIdx.z) + threadIdx.x);
    }
    else if (threadIdx.x < 32) { route(a, blockIdx.z, &R, threadIdx.x); if (threadIdx.x == 0) nr = R.nruns; }""")
rep("""    if (threadIdx.x < 32)
    {
        route(a, -1, R, threadIdx.x);
        __syncwarp();
        if (threadIdx.x == 0) nr = R[0].nruns;
    }
    __syncthreads();
    const int total = nr * NX * NY;""", """    if (a.Rg)
    {
        const RunInfo* Gr = (const RunInfo*)a.Rg;
        const int n = __ldcg(&Gr[0].nruns);
        if (threadIdx.x == 0) nr = n;
        for (int i = threadIdx.x; i < n * (int)(sizeof(RunInfo) / 4); i += blockDim.x) ((int*)R)[i] = __ldcg((const int*)Gr + i);
    }
    else if (threadIdx.x < 32)
    {
        route(a, -1, R, threadIdx.x);
        __syncwarp();
        if (threadIdx.x == 0) nr = R[0].nruns;
    }
    __syncthreads();
    const int total = nr * NX * NY;""")
# mailbox + route kernel and host entry points, before the pybind block
rep("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {", r'''// mk: mailbox apply (all E rows) then one warp writes the deduplicated run table for this call into a.Rg
__global__ void __launch_bounds__(256) mk_mbruns(MoeArgs a, int64_t* table, const int64_t* stage, const int* seq, int* applied,
                                                 int* applied_host, int E)
{
    for (int e = threadIdx.x; e < E; e += blockDim.x)
    {
        const int sq = __ldcv(seq + e);
        if (sq == applied[e]) continue;
        #pragma unroll
        for (int i = 0; i < TBL_W; ++i) table[(size_t)e * TBL_W + i] = __ldcv((const long long*)stage + (size_t)e * TBL_W + i);
        __threadfence();
        applied[e] = sq; if (applied_host) applied_host[e] = sq;
    }
    __syncthreads();
    __threadfence();
    if (threadIdx.x < 32) route(a, -1, (RunInfo*)a.Rg, threadIdx.x);
}
static MoeArgs mk_args(torch::Tensor x, torch::Tensor sel, torch::Tensor rw, torch::Tensor table, torch::Tensor out,
                       torch::Tensor acc_gu, torch::Tensor h, torch::Tensor acc_d, torch::Tensor cnt_gu, torch::Tensor cnt_d,
                       int64_t I, torch::Tensor zd, torch::Tensor cnt_h, torch::Tensor h32, torch::Tensor hmax, torch::Tensor cnt_all,
                       torch::Tensor Rg)
{
    MoeArgs a{};
    a.x = (const half*)x.data_ptr(); a.sel = (const int64_t*)sel.data_ptr(); a.rw = (const half*)rw.data_ptr();
    a.B = x.size(0); a.topk = sel.size(1); a.table = (const int64_t*)table.data_ptr(); a.H = x.size(1); a.I = I;
    a.acc_gu = (float*)acc_gu.data_ptr(); a.h = (half*)h.data_ptr(); a.acc_d = (float*)acc_d.data_ptr(); a.out = (float*)out.data_ptr();
    a.cnt_gu = (int*)cnt_gu.data_ptr(); a.cnt_d = (int*)cnt_d.data_ptr(); a.zd = (float*)zd.data_ptr(); a.cnt_h = (int*)cnt_h.data_ptr();
    a.h32 = (float*)h32.data_ptr(); a.hmax = (int*)hmax.data_ptr(); a.cnt_all = (int*)cnt_all.data_ptr(); a.Rg = Rg.data_ptr();
    TORCH_CHECK(Rg.numel() * Rg.element_size() >= (int64_t)sizeof(RunInfo) * 64, "Rg too small");
    TORCH_CHECK(a.B <= 8 && a.B * a.topk <= 64 && x.scalar_type() == at::kHalf && sel.scalar_type() == at::kLong, "mk moe args");
    return a;
}
void mbruns(torch::Tensor x, torch::Tensor sel, torch::Tensor rw, torch::Tensor table, torch::Tensor out, torch::Tensor acc_gu,
            torch::Tensor h, torch::Tensor acc_d, torch::Tensor cnt_gu, torch::Tensor cnt_d, int64_t I, torch::Tensor zd,
            torch::Tensor cnt_h, torch::Tensor h32, torch::Tensor hmax, torch::Tensor cnt_all, torch::Tensor Rg,
            torch::Tensor stage, torch::Tensor seq, torch::Tensor applied, int64_t applied_host)
{
    MoeArgs a = mk_args(x, sel, rw, table, out, acc_gu, h, acc_d, cnt_gu, cnt_d, I, zd, cnt_h, h32, hmax, cnt_all, Rg);
    mk_mbruns<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(a, (int64_t*)table.data_ptr(), (const int64_t*)stage.data_ptr(),
        (const int*)seq.data_ptr(), (int*)applied.data_ptr(), (int*)applied_host, table.size(0));
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "mk_mbruns: ", cudaGetErrorString(e));
}
// moe_forward with a.Rg (written by mbruns earlier on the same stream)
void moe_forward2(torch::Tensor x, torch::Tensor sel, torch::Tensor rw, torch::Tensor table, torch::Tensor out,
                  torch::Tensor acc_gu, torch::Tensor h, torch::Tensor acc_d, torch::Tensor cnt_gu, torch::Tensor cnt_d,
                  torch::Tensor wq, int64_t I, std::vector<int64_t> cfg_gu, std::vector<int64_t> cfg_dn, int64_t G,
                  torch::Tensor zd, torch::Tensor cnt_h, torch::Tensor h32, torch::Tensor hmax, torch::Tensor cnt_all, torch::Tensor Rg)
{
    MoeArgs a = mk_args(x, sel, rw, table, out, acc_gu, h, acc_d, cnt_gu, cnt_d, I, zd, cnt_h, h32, hmax, cnt_all, Rg);
    a.wdump[0] = nullptr; a.wdump[1] = nullptr; a.dump_e = -1;
    const int S = a.B * a.topk;
    auto st = at::cuda::getCurrentCUDAStream();
    for (int mode = 0; mode < 2; ++mode)
    {
        auto& cf = mode == 0 ? cfg_gu : cfg_dn;
        int cpw = cf[0], sb = cf[1], nst = cf[2], pers = cf.size() > 3 ? cf[3] : 0;
        int N = mode == 0 ? I : a.H, K = mode == 0 ? a.H : I;
        int kslice = cpw * nst * 128;
        TORCH_CHECK(K % kslice == 0 && (N / 16) % sb == 0 && sb <= 8 && 128 % (sb * 16) == 0, "bad cfg");
        a.NST = nst;
        int shm = std::max(8 * kslice * 2, std::max(8 * 2 * 128 * 4, sb * 128 * 4));
        int NX = N / 16 / sb, NY = K / kslice;
        if (!pers)
        {
            kfn f = mode == 0 ? pick<0>(G, cpw) : pick<1>(G, cpw);
            TORCH_CHECK(f, "no kernel");
            resident_blocks((const void*)f, 32 * sb, shm);
            f<<<dim3(NX, NY, S), 32 * sb, shm, st>>>(a);
        }
        else
        {
            kfp f = mode == 0 ? pickp<0>(G, cpw) : pickp<1>(G, cpw);
            TORCH_CHECK(f, "no kernel");
            int nb = std::min(resident_blocks((const void*)f, 32 * sb, shm) * (int)pers / 100, NX * NY * S);
            f<<<std::max(nb, 1), 32 * sb, shm, st>>>(a, NX, NY, (int*)wq.data_ptr() + 2 * mode);
        }
        cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "moe_forward2: ", cudaGetErrorString(e));
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("mbruns", &mbruns); m.def("moe_forward2", &moe_forward2);''')
open(dst, "w").write(s)
print("written", dst)
