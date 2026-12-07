"""LMPF ring loader: double-buffered staging (ERGO_LMPF_IMPL=fast, the default), O_DIRECT reads (ERGO_LMPF_DIO=1,
default) and an optional pinned host-RAM tier for the ring residuals (ERGO_RING_RAM_GB = GB per rank, default 0).

ergo_nq.LMPF._load reads a batch of 16 residuals (buffered pread -> pinned), issues their H2D + repack, then
synchronises the loader stream before reading the next batch into the same pinned buffers: reads and copies never
overlap. Here two staging sets alternate (per-set events instead of a stream sync), so batch i+1 is read while batch
i is copied/repacked.

O_DIRECT: the p4 tensors are not 4 KiB aligned in the shard files, so each of an expert's two residual ranges (up.p4,
down.p4) is read as its aligned span into a padded, page-aligned pinned row [UPS | DNS] (RAW_B + 8 KiB) and the H2D
copies take the payload at the file offset's in-page delta. Bypasses the page cache (the 4-rank ring set, ~135 GB, does
not stay cached: buffered misses ran at ~2.8 GB/s/rank in-server; O_DIRECT measured 26-35 GB/s aggregate over the 4
drives for the layer-major pattern, bench_nvme.py).

RAM tier: one pinned [n, ROW] buffer per rank, n = GB / ROW, split evenly over the 63 MoE layers (every layer is
visited once per prefill chunk, so every ring row is worth the same per byte). Filled lazily: the first time a layer's
ring load misses and the layer still has quota, the residual is read straight into its tier row and later visits H2D
from it (~49 GB/s measured). Ring pick = top-n non-hot by prior, stable per layer: hit rate after the first pass =
quota / ring (2x96 ring, 25 GB/rank: 71/96 = 74%). Same bytes, same slots, same table rows as LMPF (bit-identical).
"""
import os
import numpy as np
import torch

AL = 4096


_CRT = []
_IO = []
_IO_SRC = r"""
#include <torch/extension.h>
#include <thread>
#include <atomic>
#include <unistd.h>
#include <errno.h>
// all reads of one loader batch in native threads, GIL released: jobs (fd, file offset, bytes, dst address)
int64_t pread_batch(std::vector<int64_t> fd, std::vector<int64_t> off, std::vector<int64_t> len,
                    std::vector<int64_t> dst, int64_t nthreads) {
    py::gil_scoped_release nogil;
    const int64_t n = (int64_t)fd.size();
    std::atomic<int64_t> next(0), bad(0);
    auto work = [&]() {
        for (int64_t j; (j = next.fetch_add(1)) < n;) {
            int64_t k = 0;
            while (k < len[j]) {
                ssize_t r = pread((int)fd[j], (char*)dst[j] + k, (size_t)(len[j] - k), (off_t)(off[j] + k));
                if (r < 0 && errno == EINTR) continue;
                if (r == 0) break;                       // aligned span past EOF: payload already complete
                if (r < 0) { bad.fetch_add(1); break; }
                k += r;
            }
        }
    };
    std::vector<std::thread> th;
    for (int64_t t = 0; t < std::min(nthreads, n); ++t) th.emplace_back(work);
    for (auto& t : th) t.join();
    return bad.load();
}
// ---- per-drive read queues (ERGO_LMPF_DQ=1): persistent worker threads per drive, each pulling from its own drive's
// queue, so a fast drive runs ahead instead of idling at batch ends; completion is reported per tag (= expert) ----
#include <mutex>
#include <condition_variable>
#include <deque>
#include <unordered_map>
#include <memory>
#include <unistd.h>
#include <errno.h>
struct DQJob { int64_t fh, base, boff, off, len, tag; int mode; };
struct DQ {
    std::vector<std::deque<DQJob>> q; std::vector<std::thread> th; std::mutex m;
    std::vector<std::unique_ptr<std::condition_variable>> cj; std::condition_variable cd;
    std::vector<int64_t> done; std::unordered_map<int64_t, int> rem; int64_t bad = 0; bool stop = false; int dev = 0;
};
static std::vector<std::unique_ptr<DQ>> g_dq;
static void dq_work(DQ* d, int qi) {
    for (;;) {
        DQJob j;
        {
            std::unique_lock<std::mutex> lk(d->m);
            d->cj[qi]->wait(lk, [&] { return d->stop || !d->q[qi].empty(); });
            if (d->stop && d->q[qi].empty()) return;
            j = d->q[qi].front(); d->q[qi].pop_front();
        }
        int64_t k = 0; bool ok = true;
        while (k < j.len) {
            ssize_t r;
            r = pread((int)j.fh, (char*)(j.base + j.boff) + k, (size_t)(j.len - k), (off_t)(j.off + k));
            if (r < 0 && errno == EINTR) continue;
            if (r == 0) break;
            if (r < 0) { ok = false; break; }
            k += r;
        }
        std::lock_guard<std::mutex> lk(d->m);
        if (!ok) d->bad++;
        if (--d->rem[j.tag] == 0) { d->rem.erase(j.tag); d->done.push_back(j.tag); d->cd.notify_all(); }
    }
}
// threads[i] workers on queue i; returns the engine id
int64_t dq_create(std::vector<int64_t> threads, int64_t dev) {
    auto d = std::make_unique<DQ>(); d->dev = (int)dev; d->q.resize(threads.size());
    for (size_t i = 0; i < threads.size(); ++i) d->cj.emplace_back(new std::condition_variable());
    DQ* p = d.get();
    for (size_t i = 0; i < threads.size(); ++i) for (int64_t t = 0; t < threads[i]; ++t) p->th.emplace_back(dq_work, p, (int)i);
    g_dq.push_back(std::move(d)); return (int64_t)g_dq.size() - 1;
}
// jobs: queue index, mode (1 cuFileRead into registered base + boff, 0 pread into base + boff), fh/fd, file off, len, tag
void dq_submit(int64_t id, std::vector<int64_t> qi, std::vector<int64_t> mode, std::vector<int64_t> fh, std::vector<int64_t> base,
               std::vector<int64_t> boff, std::vector<int64_t> off, std::vector<int64_t> len, std::vector<int64_t> tag) {
    DQ* d = g_dq[id].get();
    std::lock_guard<std::mutex> lk(d->m);
    for (size_t i = 0; i < qi.size(); ++i) {
        d->rem[tag[i]]++;
        d->q[qi[i]].push_back(DQJob{fh[i], base[i], boff[i], off[i], len[i], tag[i], (int)mode[i]});
    }
    for (auto& c : d->cj) c->notify_all();
}
// block (GIL released) until >= min_n tags completed; returns them; a leading -1 entry = read errors happened
std::vector<int64_t> dq_wait(int64_t id, int64_t min_n) {
    py::gil_scoped_release nogil;
    DQ* d = g_dq[id].get();
    std::unique_lock<std::mutex> lk(d->m);
    d->cd.wait(lk, [&] { return (int64_t)d->done.size() >= min_n || d->bad > 0; });
    std::vector<int64_t> out;
    if (d->bad) { out.push_back(-1); d->bad = 0; }
    out.insert(out.end(), d->done.begin(), d->done.end()); d->done.clear();
    return out;
}
#include <cuda_runtime_api.h>
// all H2D copies of one loader batch in one call (no per-copy python / GIL round trip)
int64_t h2d_batch(std::vector<int64_t> dst, std::vector<int64_t> src, std::vector<int64_t> len, int64_t stream) {
    for (size_t i = 0; i < dst.size(); ++i)
        if (cudaMemcpyAsync((void*)dst[i], (const void*)src[i], (size_t)len[i], cudaMemcpyHostToDevice,
                            (cudaStream_t)stream) != cudaSuccess) return (int64_t)i + 1;
    return 0;
}
"""


_GDS = []
_GDS_SRC = r"""
#include <torch/extension.h>
#include <thread>
#include <atomic>
#include <string>
#include <cuda_runtime_api.h>
#include <cufile.h>
// GPUDirect Storage (cuFile) reads of one loader batch, NVMe -> GPU memory with no host bounce. cuFileRead is
// synchronous: when gds_batch returns the bytes are in GPU memory (ordering vs. the loader stream is the caller's
// staging-set events, exactly as for the pinned rows of the pread path).
static std::string err(CUfileError_t e) { return std::to_string((int)e.err) + "/" + std::to_string((int)e.cu_err); }
std::string gds_open() { auto e = cuFileDriverOpen(); return e.err == CU_FILE_SUCCESS ? "" : "cuFileDriverOpen " + err(e); }
// fd must be O_DIRECT; returns handle as int64 (0 on failure, message in msg)
std::vector<std::string> gds_handle(int64_t fd) {
    CUfileDescr_t d; memset(&d, 0, sizeof(d));
    d.handle.fd = (int)fd; d.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    CUfileHandle_t h;
    auto e = cuFileHandleRegister(&h, &d);
    if (e.err != CU_FILE_SUCCESS) return {"", "cuFileHandleRegister " + err(e)};
    return {std::to_string((int64_t)h), ""};
}
std::string gds_bufreg(int64_t ptr, int64_t len) {
    auto e = cuFileBufRegister((void*)ptr, (size_t)len, 0);
    return e.err == CU_FILE_SUCCESS ? "" : "cuFileBufRegister " + err(e);
}
// jobs: (handle, registered GPU base, offset into it, file offset, bytes); returns #failed jobs.
// Short reads at EOF are fine (aligned span past EOF; the payload itself is complete).
int64_t gds_batch(std::vector<int64_t> fh, std::vector<int64_t> base, std::vector<int64_t> boff,
                  std::vector<int64_t> off, std::vector<int64_t> len, int64_t dev, int64_t nthreads) {
    py::gil_scoped_release nogil;
    const int64_t n = (int64_t)fh.size();
    std::atomic<int64_t> next(0), bad(0);
    auto work = [&]() {
        cudaSetDevice((int)dev);
        for (int64_t j; (j = next.fetch_add(1)) < n;) {
            int64_t k = 0;
            while (k < len[j]) {
                ssize_t r = cuFileRead((CUfileHandle_t)fh[j], (void*)base[j], (size_t)(len[j] - k),
                                       (off_t)(off[j] + k), (off_t)(boff[j] + k));
                if (r == 0) break;
                if (r < 0) { bad.fetch_add(1); break; }
                k += r;
            }
        }
    };
    std::vector<std::thread> th;
    for (int64_t t = 0; t < std::min(nthreads, n); ++t) th.emplace_back(work);
    for (auto& t : th) t.join();
    return bad.load();
}
// ---- per-drive read queues (ERGO_LMPF_DQ=1): persistent worker threads per drive, each pulling from its own drive's
// queue, so a fast drive runs ahead instead of idling at batch ends; completion is reported per tag (= expert) ----
#include <mutex>
#include <condition_variable>
#include <deque>
#include <unordered_map>
#include <memory>
#include <unistd.h>
#include <errno.h>
struct DQJob { int64_t fh, base, boff, off, len, tag; int mode; };
struct DQ {
    std::vector<std::deque<DQJob>> q; std::vector<std::thread> th; std::mutex m;
    std::vector<std::unique_ptr<std::condition_variable>> cj; std::condition_variable cd;
    std::vector<int64_t> done; std::unordered_map<int64_t, int> rem; int64_t bad = 0; bool stop = false; int dev = 0;
};
static std::vector<std::unique_ptr<DQ>> g_dq;
static void dq_work(DQ* d, int qi) {
    cudaSetDevice(d->dev);
    for (;;) {
        DQJob j;
        {
            std::unique_lock<std::mutex> lk(d->m);
            d->cj[qi]->wait(lk, [&] { return d->stop || !d->q[qi].empty(); });
            if (d->stop && d->q[qi].empty()) return;
            j = d->q[qi].front(); d->q[qi].pop_front();
        }
        int64_t k = 0; bool ok = true;
        while (k < j.len) {
            ssize_t r;
            if (j.mode == 1) r = cuFileRead((CUfileHandle_t)j.fh, (void*)j.base, (size_t)(j.len - k), (off_t)(j.off + k), (off_t)(j.boff + k));
            else { r = pread((int)j.fh, (char*)(j.base + j.boff) + k, (size_t)(j.len - k), (off_t)(j.off + k)); if (r < 0 && errno == EINTR) continue; }
            if (r == 0) break;
            if (r < 0) { ok = false; break; }
            k += r;
        }
        std::lock_guard<std::mutex> lk(d->m);
        if (!ok) d->bad++;
        if (--d->rem[j.tag] == 0) { d->rem.erase(j.tag); d->done.push_back(j.tag); d->cd.notify_all(); }
    }
}
// threads[i] workers on queue i; returns the engine id
int64_t dq_create(std::vector<int64_t> threads, int64_t dev) {
    auto d = std::make_unique<DQ>(); d->dev = (int)dev; d->q.resize(threads.size());
    for (size_t i = 0; i < threads.size(); ++i) d->cj.emplace_back(new std::condition_variable());
    DQ* p = d.get();
    for (size_t i = 0; i < threads.size(); ++i) for (int64_t t = 0; t < threads[i]; ++t) p->th.emplace_back(dq_work, p, (int)i);
    g_dq.push_back(std::move(d)); return (int64_t)g_dq.size() - 1;
}
// jobs: queue index, mode (1 cuFileRead into registered base + boff, 0 pread into base + boff), fh/fd, file off, len, tag
void dq_submit(int64_t id, std::vector<int64_t> qi, std::vector<int64_t> mode, std::vector<int64_t> fh, std::vector<int64_t> base,
               std::vector<int64_t> boff, std::vector<int64_t> off, std::vector<int64_t> len, std::vector<int64_t> tag) {
    DQ* d = g_dq[id].get();
    std::lock_guard<std::mutex> lk(d->m);
    for (size_t i = 0; i < qi.size(); ++i) {
        d->rem[tag[i]]++;
        d->q[qi[i]].push_back(DQJob{fh[i], base[i], boff[i], off[i], len[i], tag[i], (int)mode[i]});
    }
    for (auto& c : d->cj) c->notify_all();
}
// block (GIL released) until >= min_n tags completed; returns them; a leading -1 entry = read errors happened
std::vector<int64_t> dq_wait(int64_t id, int64_t min_n) {
    py::gil_scoped_release nogil;
    DQ* d = g_dq[id].get();
    std::unique_lock<std::mutex> lk(d->m);
    d->cd.wait(lk, [&] { return (int64_t)d->done.size() >= min_n || d->bad > 0; });
    std::vector<int64_t> out;
    if (d->bad) { out.push_back(-1); d->bad = 0; }
    out.insert(out.end(), d->done.begin(), d->done.end()); d->done.clear();
    return out;
}
// cuFileDriverOpen probes every visible GPU and leaves a ~550 MiB primary context on each (measured: 3 foreign
// contexts per rank = 1.6 GiB per GPU = ~5 hot slots/layer). Our reads only target the own device's registered
// memory, so release the other devices' primary contexts (ERGO_GDS_TRIM=1). Returns the number of devices reset.
int64_t gds_trim(int64_t own) {
    int n = 0; cudaGetDeviceCount(&n); int64_t k = 0;
    for (int d = 0; d < n; ++d) {
        if (d == own) continue;
        if (cudaSetDevice(d) == cudaSuccess && cudaDeviceReset() == cudaSuccess) ++k;
    }
    cudaSetDevice((int)own);
    return k;
}
// batched async copies with cudaMemcpyDefault (UVA: device staging rows or pinned host tier rows)
int64_t copy_batch(std::vector<int64_t> dst, std::vector<int64_t> src, std::vector<int64_t> len, int64_t stream) {
    for (size_t i = 0; i < dst.size(); ++i)
        if (cudaMemcpyAsync((void*)dst[i], (const void*)src[i], (size_t)len[i], cudaMemcpyDefault,
                            (cudaStream_t)stream) != cudaSuccess) return (int64_t)i + 1;
    return 0;
}
"""


def _gds():
    """cuFile extension (ERGO_GDS=1). libcufile + cufile.h from ERGO_CUFILE_HOME (default /opt/cufile: include/, lib/).
    Raises on failure: ERGO_GDS=1 is an explicit request, a silent fallback would hide a misconfigured image."""
    if not _GDS:
        from torch.utils.cpp_extension import load_inline
        h = os.environ.get("ERGO_CUFILE_HOME", "/opt/cufile")
        os.environ.setdefault("CUFILE_USE_PCIP2PDMA", "1")
        b = os.environ.get("ERGO_BUILD", "/tmp/ergo_build") + "_lmpfgds2"
        os.makedirs(b, exist_ok=True)
        m = load_inline("ergo_lmpf_gds", cpp_sources=[_GDS_SRC],
                        functions=["gds_open", "gds_handle", "gds_bufreg", "gds_batch", "copy_batch", "dq_create", "dq_submit", "dq_wait", "gds_trim"], build_directory=b,
                        extra_cflags=["-O2", f"-I{h}/include"],
                        extra_ldflags=[f"-L{h}/lib", "-lcufile", f"-Wl,-rpath,{h}/lib"], with_cuda=True, verbose=False)
        e = m.gds_open()
        if e:
            raise RuntimeError(f"ERGO_GDS=1: {e} (cufile.json at CUFILE_ENV_PATH_JSON={os.environ.get('CUFILE_ENV_PATH_JSON')})")
        if os.environ.get("ERGO_GDS_TRIM", "0") == "1" and torch.cuda.device_count() > 1:
            own = torch.cuda.current_device()
            busy = [d for d in range(torch.cuda.device_count()) if d != own and torch.cuda.memory_reserved(d) > 0]
            if not busy:                            # never reset a device torch itself uses in this process
                k = m.gds_trim(own)
                import logging; logging.getLogger("ergonq").info("ergo GDS: released %d foreign primary contexts (own dev %d)", k, own)
        _GDS.append(m)
    return _GDS[0]


def _io():
    """native batched pread (ERGO_LMPF_NATIVE_IO=1, default); None -> python thread-pool reads"""
    if not _IO:
        m = None
        if os.environ.get("ERGO_LMPF_NATIVE_IO", "1") == "1":
            try:
                from torch.utils.cpp_extension import load_inline
                b = os.environ.get("ERGO_BUILD", "/tmp/ergo_build") + "_lmpfio3"
                os.makedirs(b, exist_ok=True)
                m = load_inline("ergo_lmpf_io2", cpp_sources=[_IO_SRC], functions=["pread_batch", "h2d_batch", "dq_create", "dq_submit", "dq_wait"], build_directory=b,
                                extra_cflags=["-O2"], with_cuda=True, verbose=False)
            except Exception as ex:                       # build problems: keep the python path
                import logging; logging.getLogger("ergonq").warning("lmpf native io unavailable: %s", ex)
        _IO.append(m)
    return _IO[0]


def _cudart():
    if not _CRT:
        import ctypes, glob
        lib = None
        for nm in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
            try:
                lib = ctypes.CDLL(nm); break
            except OSError:
                pass
        if lib is None:
            lib = ctypes.CDLL(glob.glob(os.path.dirname(torch.__file__) + "/../nvidia/cu*/lib/libcudart.so*")[0])
        _CRT.append(lib)
    return _CRT[0]


def decode_quota(EN, nl, total, path):
    """ERGO_TIER_QUOTA=decode: {L: rows} for layers L0..L0+nl-1 from the "_quota" of a tier_decode ranking file, rescaled
    (largest remainder) to `total` rows, each <= NE; None if the file has no usable quota"""
    import json
    qd = {int(k): int(v) for k, v in json.load(open(path))["_quota"].items()}
    raw = np.array([max(qd.get(L, 0), 0) for L in range(EN.L0, EN.L0 + nl)], np.float64)
    if raw.sum() <= 0:
        return None
    qf = raw / raw.sum() * total; qi = np.floor(qf).astype(int)
    qi[np.argsort(-(qf - qi))[:total - qi.sum()]] += 1
    return {EN.L0 + i: int(min(v, EN.NE)) for i, v in enumerate(qi)}


def _pinned_rows(n, row):
    """n page-aligned pinned rows of `row` bytes (row % AL == 0) -> (owner tensor, [row views]). Pinned with
    cudaHostRegister on an exact-size host tensor: tensor.pin_memory() goes through torch's caching host allocator,
    which rounds every block up to a power of two (a 25 GB tier pinned 32 GiB)."""
    import ctypes
    t = torch.empty(n * row + AL, dtype=torch.uint8)
    lib = _cudart()
    rc = lib.cudaHostRegister(ctypes.c_void_p(t.data_ptr()), ctypes.c_size_t(t.numel()), ctypes.c_uint(1))  # portable
    if rc != 0:                                  # fall back to the caching allocator (clear the error first)
        lib.cudaGetLastError()
        t = t.pin_memory()
    else:                                        # unregister before the host memory can be reused
        import weakref
        weakref.finalize(t, lib.cudaHostUnregister, ctypes.c_void_p(t.data_ptr()))
    o = (-t.data_ptr()) % AL
    return t, [t[o + i * row:o + (i + 1) * row] for i in range(n)]


def drive_of(path):
    """mount name of a shard's real path (/nvme3/... -> nvme3)"""
    p = os.path.realpath(path).split("/")
    return p[1] if len(p) > 1 else "?"


def skew_rows(need, drv, speed, total):
    """per-(layer, rank) RAM-tier rows so the slowest drive of every layer reads as little as possible: every (L, r)
    misses at most tau * speed[drive] rows; tau bisected so the rows sum to total (each layer is bounded by its slowest
    rank, the layers run one after another). need[L][r] = rows the ring loads, drv[L][r] = drive name. -> {(L, r): rows}"""
    keys = [(L, r) for L in need for r in need[L]]

    def rows(t):
        return {k: int(max(0, min(need[k[0]][k[1]], need[k[0]][k[1]] - t * speed[drv[k[0]][k[1]]]))) for k in keys}
    lo, hi = 0.0, max(need[L][r] / speed[drv[L][r]] for L, r in keys)
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(rows(mid).values()) > total:
            lo = mid
        else:
            hi = mid
    q = rows(hi); left = total - sum(q.values())
    for k in sorted(keys, key=lambda k: (need[k[0]][k[1]] - q[k]) / speed[drv[k[0]][k[1]]], reverse=True):
        if left <= 0:
            break
        if q[k] < need[k[0]][k[1]]:
            q[k] += 1; left -= 1
    return q


def skew_plan(EN, rank, rows_per_rank, spec):
    """ERGO_RING_RAM_SKEW = "nvme5:13,nvme1:7.5,nvme3:7,nvme4:7" (GB/s per drive): the 4 ranks' tier rows (same total as
    the uniform split: 4 x rows_per_rank) placed by skew_rows; need = NE - ERGO_NHOT per (layer, rank). -> {L: rows} of
    this rank (identical computation on every rank)"""
    speed = {k: float(v) for k, v in (x.split(":") for x in spec.split(","))}
    root = os.environ["ERGO_NQ"]; tp = EN.TP; nh = int(os.environ.get("ERGO_NHOT", "50"))
    Ls = list(range(EN.L0, EN.L0 + int(os.environ.get("ERGO_RING_RAM_NL", EN.NL))))
    drv = {L: {r: drive_of(f"{root}/layers/L{L}/tp{r}.safetensors") for r in range(tp)} for L in Ls}
    if any(d not in speed for L in Ls for d in drv[L].values()):
        return None
    need = {L: {r: EN.NE - nh for r in range(tp)} for L in Ls}
    q = skew_rows(need, drv, speed, tp * rows_per_rank)
    return {L: q[L, rank] for L in Ls}


def make(EN):
    RAW_UP, RAW_B = EN.RAW_UP, EN.RAW_B
    RAW_DN = RAW_B - RAW_UP
    UPS = (RAW_UP + 2 * AL - 1) // AL * AL                  # aligned span of an unaligned range of RAW_UP bytes
    DNS = (RAW_DN + 2 * AL - 1) // AL * AL
    ROW = UPS + DNS

    class LMPFFast(EN.LMPF):
        def __init__(s, rt, n):
            super().__init__(rt, n)
            nb = int(os.environ.get("ERGO_LMPF_NB", "0")) or len(s.hb)   # experts per read batch (one read barrier each)
            if nb != len(s.hb):
                s.hb = [torch.empty(RAW_B, dtype=torch.uint8).pin_memory() for _ in range(nb)]
                s.gb = [torch.empty(RAW_B, dtype=torch.uint8, device=rt.dev) for _ in range(nb)]
            s.dio = os.environ.get("ERGO_LMPF_DIO", "1") == "1"
            s.fds = {}
            s.stripe = os.environ.get("ERGO_STRIPE", "")          # e.g. /nvme{d}/ergonq2 (speed-proportional stripes)
            s.sidx, s.sw = {}, None
            if s.stripe:
                assert s.dio, "ERGO_STRIPE needs ERGO_LMPF_DIO=1"
                EN.log.info("ergo LMPF ring reads from stripes %s on rank %d", s.stripe, rt.rank)
            if s.dio:
                s._own = [_pinned_rows(nb, ROW) for _ in range(2)]
                s.hbs = [o[1] for o in s._own]
            else:
                s.hbs = [s.hb, [torch.empty(RAW_B, dtype=torch.uint8).pin_memory() for _ in range(nb)]]
            s.gbs = [s.gb, [torch.empty(RAW_B, dtype=torch.uint8, device=rt.dev) for _ in range(nb)]]
            s.gbt = [torch.empty(nb, RAW_B, dtype=torch.uint8, device=rt.dev) for _ in range(2)]   # batched staging
            gb = float(os.environ.get("ERGO_RING_RAM_GB", "0"))
            rb = ROW if s.dio else RAW_B
            nt = int(gb * 2**30 // rb)
            s.tier, s.tmap, s.tq = None, {}, {}
            import threading
            s.tlock = threading.Lock(); s.tpre = None
            s.tpend = set()                               # (L, e) tier rows assigned by a lazy fill, read not done yet
            # ERGO_TIER_LAZY_HOLD=1 (default 0 = unchanged): ring loads do not claim tier rows (lazy fills) until the
            # boot-time prefill_tier has finished (if it has not started within ERGO_TIER_LAZY_HOLD_S seconds, default
            # 900, the hold ends: a build without LMPFW never calls prefill_tier), so warmup / profile-run ring orders
            # (expert id order) cannot use up the quota before the chosen fill rule runs. Filled rows are served as usual.
            import time as _t
            s.thold_until = (_t.time() + float(os.environ.get("ERGO_TIER_LAZY_HOLD_S", "900"))
                             if os.environ.get("ERGO_TIER_LAZY_HOLD", "0") == "1" else 0.0)
            nl = int(os.environ.get("ERGO_RING_RAM_NL", EN.NL))    # layers sharing the tier (tests: fewer)
            s.tquota = nt // nl if nt else 0
            s.tql = None                                  # per-layer quota (ERGO_RING_RAM_SKEW), else tquota everywhere
            sk = os.environ.get("ERGO_RING_RAM_SKEW", "")
            if s.tquota and sk:
                try:
                    q = skew_plan(EN, rt.rank, nt, sk)
                    if q is not None:
                        s.tql = q; nt = sum(q.values())
                        EN.log.info("ergo LMPF RAM tier skew (%s): rank %d %d rows (%.1f GB), per layer %d..%d", sk, rt.rank,
                                    nt, nt * rb / 1e9, min(q.values()), max(q.values()))
                except Exception:
                    EN.log.exception("ergo LMPF RAM tier skew failed, uniform quota")
            if s.tquota and s.tql is None and os.environ.get("ERGO_TIER_QUOTA", "") == "decode":
                # ERGO_TIER_QUOTA=decode (default off = uniform): per-layer rows from the "_quota" of the ERGO_TIER_DECODE
                # ranking (threads/41-jt2/tiersim2.py: proportional to the layer's decode promotions), rescaled to the same
                # total, so the tier holds the experts the decode streamer actually promotes (same pinned bytes)
                try:
                    pq = os.environ.get("ERGO_TIER_DECODE", os.environ.get("ERGO_NQ", "") + "/serving/tier_decode.json")
                    q = decode_quota(EN, nl, s.tquota * nl, pq)
                    if q is not None:
                        s.tql = q; nt = sum(q.values())
                        EN.log.info("ergo LMPF RAM tier quota: decode ranking %s, per layer %d..%d (%d rows)", pq,
                                    min(q.values()), max(q.values()), nt)
                except Exception:
                    EN.log.exception("ergo LMPF RAM tier quota: decode quota unusable, uniform")
            if s.tquota:
                s._town, s.tier = _pinned_rows(nt if s.tql is not None else s.tquota * nl, rb)
                s.tnext = 0
                EN.log.info("ergo LMPF RAM tier: %d rows (%.1f GiB pinned), %d per layer", s.tquota * nl,
                            s._town.numel() / 2**30, s.tquota)
            s.stats.update(tier_hit=0, tier_fill=0, tier_miss=0, read_s=0.0)
            si = float(os.environ.get("ERGO_SWITCH_INTERVAL", "0.0005"))    # GIL handoff latency (python default 5 ms)
            if si > 0:
                import sys; sys.setswitchinterval(si)
            s.nio = _io() if s.dio else None
            # GPUDirect Storage: ring misses are cuFileRead straight into two device staging sets laid out like the
            # padded pinned rows ([UPS | DNS] per expert, 4 KiB-aligned file spans), then D2D into the batched staging
            # (same copies/repack as the pinned path, so bit-identical). Tier rows (host RAM) keep the pread path.
            s.gds = None
            if os.environ.get("ERGO_GDS", "0") == "1":
                assert s.dio and s.nio is not None, "ERGO_GDS=1 needs ERGO_LMPF_DIO=1 and the native io extension"
                s.gds = _gds()
                GA = 1 << 16                                      # 64 KiB-aligned base (GPU page) for cuFileBufRegister
                s._gown, s.grow = [], []
                for _ in range(2):
                    t = torch.empty(nb * ROW + GA, dtype=torch.uint8, device=rt.dev)
                    p0 = (t.data_ptr() + GA - 1) // GA * GA
                    e = s.gds.gds_bufreg(p0, nb * ROW)
                    assert not e, ("ERGO_GDS=1", e)
                    s._gown.append(t); s.grow.append([(p0, j * ROW) for j in range(nb)])   # (registered base, row offset)
                s.gfh = {}
                s.gthreads = int(os.environ.get("ERGO_GDS_THREADS", "8"))
                EN.log.info("ergo LMPF GDS (cuFile) ring reads on rank %d: %d x 2 device staging rows (%.1f MiB), %d threads",
                            rt.rank, nb, 2 * nb * ROW / 2**20, s.gthreads)

        def _gh(s, ly):
            return s._ghp(ly.f.path)

        def _ghp(s, k):
            """cuFile handle of a shard / stripe file (registered once, on the O_DIRECT fd)"""
            if k not in s.gfh:
                fd = s._fdp(k)
                assert fd is not None, ("ERGO_GDS=1: no O_DIRECT on", k)
                h, e = s.gds.gds_handle(fd)
                assert not e, ("ERGO_GDS=1", k, e)
                s.gfh[k] = int(h)
            return s.gfh[k]

        def pick(s, L):
            """top-n non-hot by prior, but tier-resident experts just below the cut (within ERGO_RING_SLACK) replace the
            lowest-prior non-resident picks: the decode hot set moves the cut between prefills, which otherwise turns
            tier rows into misses (49% hits vs 64% quota in-server)"""
            hot = s.rt.hot[L - EN.L0]
            pr = s.rt.pr[L - EN.L0].numpy()
            lc = getattr(s, "lastc", {}).get(L)
            if lc is not None and os.environ.get("ERGO_RING_PICK", "prior") == "prev":
                # the layer's routing counts at its previous visit (previous chunk of this prompt, or the previous
                # prompt), with the prior as tie-break: the decode predictor moves the hot set away from the prefill
                # prior, so prior-ranked rings covered fewer prefill routes (L4 share 0.71 -> 0.59 once it ran)
                c = lc.cpu().numpy().astype(np.float64)
                pr = c / max(c.sum(), 1.0) + float(os.environ.get("ERGO_RING_PRIOR_W", "0.25")) * pr
            cand = [int(e) for e in np.argsort(-pr) if not hot[e]]
            top = cand[:s.n]
            if s.tier is None:
                return s.order(L, top)
            slack = int(os.environ.get("ERGO_RING_SLACK", "0"))   # 32 cost L4 share 0.71 -> 0.60
            ext = [e for e in cand[s.n:s.n + slack] if (L, e) in s.tmap]
            if ext:
                nonres = [e for e in top if (L, e) not in s.tmap]
                k = min(len(ext), len(nonres))
                if k:
                    drop = set(nonres[len(nonres) - k:])
                    top = [e for e in top if e not in drop] + ext[:k]
            return s.order(L, top)

        def order(s, L, ex):
            """ERGO_STRIPE_ORDER=1 (with ERGO_STRIPE): ring order such that every read batch of nb experts holds the drives'
            misses in proportion to drive speed (smooth weighted round robin over per-drive miss queues), RAM-tier rows
            spread evenly between them: a batch ends when its slowest drive's share lands, so equal per-drive times per
            batch keep all 4 drives busy. Order only (the table maps experts by this list): same slots, bit-identical."""
            if not s.stripe or EN._knob("stripe_order", int(os.environ.get("ERGO_STRIPE_ORDER", "0"))) != 1:   # knob: idle only
                return ex
            ix = s._sidx(L); w = {int(k): float(v) for k, v in ix["w"].items()}
            hits, q = [], {d: [] for d in w}
            for e in ex:
                if s.tier is not None and (L, e) in s.tmap:
                    hits.append(e)
                else:
                    q[ix["map"][str(e)][0]].append(e)
            cur = {d: 0.0 for d in w}; tot = sum(w.values()); miss = []
            while any(q.values()):
                live = [d for d in w if q[d]]
                for d in live:
                    cur[d] += w[d]
                d = max(live, key=lambda x: cur[x]); cur[d] -= sum(w[x] for x in live); miss.append(q[d].pop(0))
            if not hits:
                return miss
            n = len(miss) + len(hits)               # hits at evenly spaced positions, misses keep their WRR order
            key = [((i + 0.5) * n / len(hits), 0, e) for i, e in enumerate(hits)] + \
                  [((i + 0.5) * n / max(len(miss), 1), 1, e) for i, e in enumerate(miss)]
            out = [e for _, _, e in sorted(key)]
            assert sorted(out) == sorted(ex)
            return out

        def table(s, L, ly, ids, lv):
            if not hasattr(s, "lastc"):
                s.lastc = {}
            s.lastc[L] = torch.bincount(ids.reshape(-1), minlength=EN.NE)   # GPU; read at this layer's next issue
            return super().table(L, ly, ids, lv)

        def _fd(s, ly):
            return s._fdp(ly.f.path)

        def _fdp(s, k):
            if k not in s.fds:
                try:
                    s.fds[k] = os.open(os.path.realpath(k), os.O_RDONLY | os.O_DIRECT)
                except OSError:
                    s.fds[k] = None
            return s.fds[k]

        def _spans(s, ly, L, e):
            """O_DIRECT reads of expert e's residual into a padded row: [(file path, aligned offset, bytes, row base)].
            ERGO_STRIPE: one ROW record from the expert's stripe drive (stripe_nvme.py; same in-row layout)."""
            if s.stripe:
                ix = s._sidx(L)
                d, slot = ix["map"][str(e)]
                return [(s.stripe.format(d=d) + f"/layers/L{L}/tp{s.rt.rank}.stripe", slot * ROW, ROW, 0)]
            out = []
            for (o, nb_), base in zip(ly.p4src[e], (0, UPS)):
                a = o - o % AL
                out.append((ly.f.path, a, (o + nb_ - a + AL - 1) // AL * AL, base))
            return out

        def _sidx(s, L):
            ix = s.sidx.get(L)
            if ix is None:
                import json
                d0 = sorted(int(k) for k in s.sw)[0] if s.sw else int(os.environ.get("ERGO_STRIPE_D0", "5"))
                ix = json.load(open(s.stripe.format(d=d0) + f"/layers/L{L}/tp{s.rt.rank}.idx.json"))
                assert ix["row"] == ROW and ix["ups"] == UPS, ("ERGO_STRIPE row geometry", L, ix["row"], ROW)
                s.sidx[L] = ix; s.sw = ix["w"]
            return ix

        def _read(s, ly, e, row):
            """residual of expert e into pinned row (padded layout if dio)"""
            if not s.dio:
                ly.read_raw(e, row.numpy()); return
            if s.stripe:
                mv = memoryview(row.numpy())
                for k_, a, m_, base in s._spans(ly, ly.L, e):
                    fd_, k = s._fdp(k_), 0
                    while k < m_:
                        r = os.preadv(fd_, [mv[base + k:base + m_]], a + k)
                        assert r > 0, (k_, e, a + k); k += r
                return
            fd = s._fd(ly)
            mv = memoryview(row.numpy())
            for (o, n), base in zip(ly.p4src[e], (0, UPS)):
                a = o - o % AL; m = (o + n - a + AL - 1) // AL * AL; k = 0
                if fd is None:                       # no O_DIRECT on this filesystem: buffered, same layout
                    while k < n:
                        r = os.preadv(ly.f.fd, [mv[base + o % AL + k:base + o % AL + n]], o + k); assert r > 0; k += r
                    continue
                while k < o + n - a:
                    r = os.preadv(fd, [mv[base + k:base + m]], a + k)
                    assert r > 0, (ly.f.path, e, a + k)
                    k += r

        def _h2d(s, ly, e, row, g):
            if not s.dio:
                g.copy_(row, non_blocking=True); return
            (ou, _), (od, _) = ly.p4src[e]
            du, dd = ou % AL, od % AL
            g[:RAW_UP].copy_(row[du:du + RAW_UP], non_blocking=True)
            g[RAW_UP:].copy_(row[UPS + dd:UPS + dd + RAW_DN], non_blocking=True)

        def _src(s, L, e):
            """(pinned row to H2D from, needs read): tier row if resident / newly assigned, else None"""
            if s.tier is None:
                return None, True
            k = (L, e)
            with s.tlock:                        # the boot-time tier prefill thread assigns rows too
                if k in s.tmap:
                    return s.tier[s.tmap[k]], False
                if s.thold_until and s._held():
                    return None, True
                if s.tq.get(L, 0) < s._quota(L):
                    s.tq[L] = s.tq.get(L, 0) + 1; s.tmap[k] = s.tnext; s.tnext += 1
                    s.tpend.add(k)               # not readable by tier_row() until this load's reads are done
                    s.stats["tier_fill"] += 1
                    return s.tier[s.tmap[k]], True
            return None, True

        def _held(s):
            """lazy tier fills on hold (ERGO_TIER_LAZY_HOLD)? clears itself after the deadline"""
            import time
            if not s.thold_until:
                return False
            if s.tpre is not None:                   # prefill_tier started: hold until it finishes (its finally)
                return True
            if time.time() >= s.thold_until:         # never started (no LMPFW / ERGO_TIER_PREFILL=0): deadline
                s.thold_until = 0.0
            return bool(s.thold_until)

        def tier_nhot(s, nhot):
            """ERGO_TIER_NHOT: boot (default: the nhot passed in = the boot hot set size, prefill_tier runs at LMPFW
            setup before Runtime.grow), grown (wait until the first step has run Runtime.grow, up to
            ERGO_TIER_GROW_WAIT_S = 1800 s, then the grown rt.nhot), or an integer"""
            import time
            m = os.environ.get("ERGO_TIER_NHOT", "boot")
            if m == "boot":
                return int(nhot)
            if m == "grown":
                t_end = time.time() + float(os.environ.get("ERGO_TIER_GROW_WAIT_S", "1800"))
                while not getattr(s.rt, "grown", False) and time.time() < t_end:
                    time.sleep(0.5)
                return int(getattr(s.rt, "nhot", nhot))
            return int(m)

        def tier_candidates(s, nhot):
            """{L: tier fill order} for prefill_tier. ERGO_TIER_FILL=prior (default): the routing prior's ranks
            [nhot:] (most popular outside the prior's top nhot). ERGO_TIER_FILL=decode: the per-layer ranking of
            ERGO_TIER_DECODE (default $ERGO_NQ/serving/tier_decode.json, threads/40-ergo/tier_sim.py --emit): experts
            by how often the decode hot-set predictor promotes them (the decode streamer reads these from the tier,
            ERGO_DEC_RAMTIER); nhot is not used. Falls back to prior if the file is missing or malformed."""
            Ls = sorted(s.rt.lay); prior = lambda L: [int(e) for e in np.argsort(-s.rt.pr[L - EN.L0].numpy())[nhot:]]
            if os.environ.get("ERGO_TIER_FILL", "prior") == "decode":
                p = os.environ.get("ERGO_TIER_DECODE", os.environ.get("ERGO_NQ", "") + "/serving/tier_decode.json")
                try:
                    import json
                    d = json.load(open(p)); out = {}
                    for L in Ls:
                        r = [int(e) for e in d[str(L)]]
                        assert sorted(r) == list(range(EN.NE)), ("tier_decode ranking not a permutation", L)
                        out[L] = r
                    EN.log.info("ergo LMPF RAM tier fill: decode ranking %s", p)
                    return out
                except Exception:
                    EN.log.exception("ergo LMPF RAM tier fill: decode ranking %s unusable, prior fill", p)
            return {L: prior(L) for L in Ls}

        def tier_row(s, L, e):
            """decode promotions (ergo_nq.Streamer, ERGO_DEC_RAMTIER=1): the pinned tier row holding expert e of layer L
            if its read has completed, else None. Rows are never rewritten or evicted once filled (prefill_tier publishes
            a row only after its read; a lazy ring fill is published when its _load returns), so readers need no lock
            beyond this lookup: LMPF and the decode streamer only ever H2D from them."""
            if s.tier is None:
                return None
            k = (L, e)
            with s.tlock:
                i = s.tmap.get(k)
                return None if i is None or k in s.tpend else s.tier[i]

        def segs(s, ly, e, row):
            """[(pinned source view, byte offset in the raw residual)] of a tier / staging row: the raw residual
            (up.p4 | down.p4, = Layer.read_raw's buffer) is the concatenation (same offsets as _h2d / the batched H2D)"""
            if not s.dio:
                return [(row[:RAW_B], 0)]
            (ou, _), (od, _) = ly.p4src[e]
            du, dd = ou % AL, od % AL
            return [(row[du:du + RAW_UP], 0), (row[UPS + dd:UPS + dd + RAW_DN], RAW_UP)]

        def read_rows(s, ly, L, items):
            """decode misses (ERGO_DEC_DIO=1): residuals of [(e, padded pinned row)] by O_DIRECT (stripe record when
            ERGO_STRIPE) in one native batch, GIL released; same row layout as the ring / tier rows"""
            if not items:
                return
            if s.nio is None:
                for e, row in items:
                    s._read(ly, e, row)
                return
            J = [[], [], [], []]
            for e, row in items:
                for k_, a, m_, base in s._spans(ly, L, e):
                    J[0].append(s._fdp(k_)); J[1].append(a); J[2].append(m_); J[3].append(row.data_ptr() + base)
            if any(f is None for f in J[0]):
                for e, row in items:
                    s._read(ly, e, row)
                return
            bad = s.nio.pread_batch(J[0], J[1], J[2], J[3], int(os.environ.get("ERGO_DEC_IOTH", "16")))
            assert bad == 0, ("decode O_DIRECT read failed", ly.f.path, bad)

        def read_rows_multi(s, items):
            """ERGO_DEC_PIPE: read_rows over [(layer, L, e, padded pinned row)] of several layers in ONE native batch"""
            if not items:
                return
            if s.nio is None:
                for ly, L, e, row in items:
                    s._read(ly, e, row)
                return
            J = [[], [], [], []]
            for ly, L, e, row in items:
                for k_, a, m_, base in s._spans(ly, L, e):
                    J[0].append(s._fdp(k_)); J[1].append(a); J[2].append(m_); J[3].append(row.data_ptr() + base)
            if any(f is None for f in J[0]):
                for ly, L, e, row in items:
                    s._read(ly, e, row)
                return
            bad = s.nio.pread_batch(J[0], J[1], J[2], J[3], int(os.environ.get("ERGO_DEC_IOTH", "16")))
            assert bad == 0, ("decode O_DIRECT read failed (multi)", bad)

        def _quota(s, L):
            return s.tquota if s.tql is None else s.tql.get(L, 0)

        def prefill_tier(s, nhot, floor_gb=70.0, mbps=1500.0, batch=8):
            """background thread: fill the RAM tier before the first prefill (else the first prompt's ring reads double
            as tier fills: 8K fill 18-22 s vs 8.7 s repeat). Per layer the quota's worth of the most popular experts
            outside the prior's top `nhot` (the decode hot set lives on the GPU), layers round-robin so every layer
            fills evenly; native O_DIRECT reads into the padded tier rows (the ring loader's layout), throttled to
            `mbps` MB/s per rank; stops when MemAvailable < floor_gb (the tier is pinned already, so it should not
            move) or when the tier is full. A row becomes visible to the loader only after its read completed."""
            import threading, time
            if s.tpre is not None:
                return
            if s.tier is None or not s.dio:
                s.thold_until = 0.0                      # nothing will fill: release the lazy-fill hold
                return
            EN_ = EN

            def mem_avail_gb():
                try:
                    for ln in open("/proc/meminfo"):
                        if ln.startswith("MemAvailable:"):
                            return int(ln.split()[1]) / 2**20
                except OSError:
                    pass
                return 1e9

            def run():
                try:
                    torch.cuda.set_device(s.rt.dev)
                    Ls = sorted(s.rt.lay)
                    nh = s.tier_nhot(nhot)
                    cand = s.tier_candidates(nh)
                    EN_.log.info("ergo LMPF RAM tier prefill rank %d: fill %s, nhot %d, lazy hold %s", s.rt.rank,
                                 os.environ.get("ERGO_TIER_FILL", "prior"), nh, "on" if s.thold_until else "off")
                    order = []
                    for j in range(EN_.NE):
                        for L in Ls:
                            if j < len(cand[L]):
                                order.append((L, cand[L][j]))
                    t0 = time.time(); nb = 0; n = 0; why = "full"
                    i = 0
                    while i < len(order):
                        if mem_avail_gb() < floor_gb:
                            why = "MemAvailable floor"; break
                        jobs = []
                        while i < len(order) and len(jobs) < batch:
                            L, e = order[i]; i += 1
                            with s.tlock:
                                if (L, e) in s.tmap or s.tq.get(L, 0) >= s._quota(L):
                                    continue
                                idx = s.tnext; s.tnext += 1; s.tq[L] = s.tq.get(L, 0) + 1
                            jobs.append((L, e, idx))
                        if not jobs:
                            if i >= len(order):
                                break
                            continue
                        J = [[], [], [], []]
                        for L, e, idx in jobs:
                            ly = s.rt.lay[L]; row = s.tier[idx]
                            for k_, a, m_, base in s._spans(ly, L, e):
                                J[0].append(s._fdp(k_)); J[1].append(a); J[2].append(m_)
                                J[3].append(row.data_ptr() + base)
                        if s.nio is not None and all(f is not None for f in J[0]):
                            bad = s.nio.pread_batch(J[0], J[1], J[2], J[3], len(jobs))
                        else:
                            bad = 0
                            for L, e, idx in jobs:
                                s._read(s.rt.lay[L], e, s.tier[idx])
                        if bad:
                            why = f"read error ({bad})"; break
                        with s.tlock:
                            for L, e, idx in jobs:
                                s.tmap.setdefault((L, e), idx)
                        n += len(jobs); nb += len(jobs) * RAW_B
                        lag = nb / (mbps * 1e6) - (time.time() - t0)   # throttle
                        if lag > 0:
                            time.sleep(lag)
                    s.stats["tier_prefill"] = n
                    EN_.log.info("ergo LMPF RAM tier prefill rank %d: %d rows (%.1f GB) in %.1f s, stop: %s", s.rt.rank, n,
                                 nb / 1e9, time.time() - t0, why)
                except Exception:
                    EN_.log.exception("ergo LMPF RAM tier prefill failed (lazy fill continues)")
                finally:
                    s.thold_until = 0.0                  # the fill rule ran: ring loads may claim leftover rows
            s.tpre = threading.Thread(target=run, name="ergo-tier-prefill", daemon=True); s.tpre.start()

        def _load(s, h, L, ex):
            r = s._load_inner(h, L, ex)
            if s.tpend:                              # every read of this load has completed (all paths read synchronously)
                with s.tlock:
                    s.tpend.difference_update((L, e) for e in ex)
            return r

        def _load_inner(s, h, L, ex):
            if (s.gds is not None or (s.dio and s.nio is not None)) and s.stripe and \
                    EN._knob("lmpf_dq", int(os.environ.get("ERGO_LMPF_DQ", "0"))) == 1:   # knob (idle only)
                return s._load_dq(h, L, ex)
            if s.dio and s.nio is not None and os.environ.get("ERGO_LMPF_ASYNC", "0") == "1":
                return s._load_async(h, L, ex)
            import time
            torch.cuda.set_device(s.rt.dev)
            T0 = time.time()
            if s.free_ev[h] is not None:
                s.free_ev[h].synchronize()
            T1 = time.time(); s.stats["t_free"] = s.stats.get("t_free", 0.0) + T1 - T0
            ly = s.rt.lay[L]; nb = len(s.hb)
            evs = [None, None]
            for bi, b0 in enumerate(range(0, len(ex), nb)):
                k = bi & 1; hb, gb = s.hbs[k], s.gbs[k]
                if evs[k] is not None:
                    tq = time.time()
                    evs[k].synchronize()                 # the GPU has consumed this staging set (2 batches ago)
                    s.stats["t_evsync"] = s.stats.get("t_evsync", 0.0) + time.time() - tq
                grp = ex[b0:b0 + nb]
                srcs, reads = [], []
                greads = []                              # ERGO_GDS: (device row ptr, e) read by cuFile
                for j, e in enumerate(grp):
                    row, need = s._src(L, e)
                    if row is None and s.gds is not None:
                        gb0, go = s.grow[k][j]
                        srcs.append(gb0 + go); greads.append((gb0, go, e)); s.stats["tier_miss"] += 1
                        continue
                    if row is None:
                        row = hb[j]; s.stats["tier_miss"] += 1
                    elif not need:
                        s.stats["tier_hit"] += 1
                    srcs.append(row)
                    if need:
                        reads.append((row, e))
                if greads:
                    t = time.time()
                    J = [[], [], [], [], []]
                    for gb0, go, e in greads:
                        for k_, a, m_, base in s._spans(ly, L, e):
                            J[0].append(s._ghp(k_)); J[1].append(gb0); J[2].append(go + base); J[3].append(a)
                            J[4].append(m_)
                    nbad = s.gds.gds_batch(J[0], J[1], J[2], J[3], J[4], torch.cuda.current_device(), s.gthreads)
                    assert nbad == 0, ("lmpf cuFileRead failed", ly.f.path, nbad)
                    s.stats["read_s"] += time.time() - t
                    s.stats["gds_reads"] = s.stats.get("gds_reads", 0) + len(greads)
                if reads:
                    t = time.time()
                    fd = s._fd(ly) if s.nio is not None else None
                    if fd is not None:
                        J = [[], [], [], []]
                        for row, e in reads:
                            for k_, a, m_, base in s._spans(ly, L, e):
                                J[0].append(s._fdp(k_)); J[1].append(a); J[2].append(m_)
                                J[3].append(row.data_ptr() + base)
                        nbad = s.nio.pread_batch(J[0], J[1], J[2], J[3], int(os.environ.get("ERGO_LMPF_IOTH", "16")))
                        assert nbad == 0, ("lmpf native pread failed", ly.f.path, nbad)
                    else:
                        list(s.io.map(lambda a: s._read(ly, a[1], a[0]), reads))
                    s.stats["read_s"] += time.time() - t
                tl_ = time.time()
                with torch.cuda.stream(s.st):
                    if s.nio is not None and os.environ.get("ERGO_LMPF_BATCH", "1") == "1":
                        # one native call for all H2D copies, then the repack of the whole batch as 2-D strided launches
                        # (= Layer.fill_slot per expert, bit-identical)
                        m = len(grp); G_ = s.gbt[k]; D, S_, N_ = [], [], []
                        for j, e in enumerate(grp):
                            row = srcs[j]; g0 = G_[j].data_ptr()
                            rp = row if isinstance(row, int) else row.data_ptr()     # int = GDS device row
                            if s.dio:
                                (ou, _), (od, _) = ly.p4src[e]
                                D += [g0, g0 + RAW_UP]; S_ += [rp + ou % AL, rp + UPS + od % AL]
                                N_ += [RAW_UP, RAW_DN]
                            else:
                                D.append(g0); S_.append(rp); N_.append(RAW_B)
                        if s.gds is not None:                # device rows + pinned tier rows: cudaMemcpyDefault
                            rc = s.gds.copy_batch(D, S_, N_, s.st.cuda_stream)
                        else:
                            rc = s.nio.h2d_batch(D, S_, N_, s.st.cuda_stream)
                        assert rc == 0, ("lmpf h2d_batch failed", rc)
                        sl = s.buf[h, b0:b0 + m]
                        sl[:, EN.DN_OFF:EN.DN_OFF + EN.P4DN_B].zero_()
                        R = EN.nqr()
                        R.repack(G_[:m, :RAW_UP], ly.inv["up"], EN.NREC, EN.BITS_UP, sl[:, :EN.P4UP_B], EN.NREC, 0)
                        R.repack(G_[:m, RAW_UP:RAW_B], ly.inv["down"], EN.NREC, EN.BITS_DN,
                                 sl[:, EN.DN_OFF:EN.DN_OFF + EN.P4DN_B], EN.NREC, 0)
                    else:
                        assert s.gds is None, "ERGO_GDS=1 needs ERGO_LMPF_BATCH=1"
                        for j, e in enumerate(grp):
                            s._h2d(ly, e, srcs[j], gb[j])
                            EN.Layer.fill_slot(gb[j], s.buf[h, b0 + j], ly.inv)
                    evs[k] = torch.cuda.Event(); evs[k].record(s.st)
                s.stats["t_launch"] = s.stats.get("t_launch", 0.0) + time.time() - tl_
            ev = torch.cuda.Event(); ev.record(s.st)
            ev.synchronize() if os.environ.get("ERGO_LMPF_TIMEDONE") == "1" else None
            s.stats["t_total"] = s.stats.get("t_total", 0.0) + time.time() - T0
            s.stats["bytes"] += len(ex) * RAW_B
            return ev

        def _dq_init(s):
            """per-drive queue engine + its device staging pool (ERGO_LMPF_DQ=1, needs ERGO_GDS=1 and ERGO_STRIPE)"""
            GA = 1 << 16
            M = int(os.environ.get("ERGO_LMPF_DQ_ROWS", str(3 * len(s.hb))))
            s.dqx = s.gds if s.gds is not None else s.nio            # engine: cuFile reads or native O_DIRECT pread
            if s.gds is not None:                                     # device staging rows (cuFile registered)
                t = torch.empty(M * ROW + GA, dtype=torch.uint8, device=s.rt.dev)
                p0 = (t.data_ptr() + GA - 1) // GA * GA
                e = s.gds.gds_bufreg(p0, M * ROW)
                assert not e, ("ERGO_LMPF_DQ", e)
            else:                                                     # pinned host staging rows (page aligned)
                t, rows = _pinned_rows(M, ROW); p0 = rows[0].data_ptr()
            s._dqown, s.dqbase, s.dqM = t, p0, M
            spec = os.environ.get("ERGO_LMPF_DQ_THREADS", "5:8,1:4,3:4,4:4")     # drive:threads
            s.dqdrv = {}; th = []
            for i, kv in enumerate(spec.split(",")):
                d, n = kv.split(":"); s.dqdrv[int(d)] = i; th.append(int(n))
            s.dq = s.dqx.dq_create(th, torch.cuda.current_device())
            EN.log.info("ergo LMPF per-drive read queues on rank %d: %s threads, %d staging rows (%.0f MiB)", s.rt.rank,
                        spec, M, M * ROW / 2**20)

        def _load_dq(s, h, L, ex):
            """= _load with per-drive read queues: every miss of the layer goes to its stripe drive's queue as soon as a
            staging row is free (fast drives run ahead), completions are copied + repacked in batches of up to nb in
            COMPLETION order; ex (= lm.half[h][1], which the table uses) is rewritten in place to the slot order.
            Same bytes, same repack per expert: slots bit-identical up to the order (table maps experts to slots)."""
            import time
            torch.cuda.set_device(s.rt.dev)
            if not hasattr(s, "dq"):
                s._dq_init()
            T0 = time.time()
            if s.free_ev[h] is not None:
                s.free_ev[h].synchronize()
            ly = s.rt.lay[L]; nb = len(s.hb); M = s.dqM
            free = list(range(M)); busy = []          # (event, [rows]) of launched batches
            src = {}; hits = []; misses = []
            for e in ex:
                row, need = s._src(L, e)
                if row is not None and not need:
                    hits.append((e, row)); s.stats["tier_hit"] += 1
                elif row is not None:
                    misses.append((e, row)); s.stats["tier_miss"] += 1     # tier fill: read into its tier row (pread)
                else:
                    misses.append((e, None)); s.stats["tier_miss"] += 1
            pend = list(misses); outst = 0; gtag = {}
            ix = s._sidx(L)

            def submit_some():
                nonlocal outst
                J = [[] for _ in range(8)]
                while pend:
                    e, trow = pend[0]
                    if trow is None and not free:
                        break
                    pend.pop(0)
                    if trow is None:
                        r = free.pop(); gtag[e] = ("g", r)
                        for k_, a, m_, base in s._spans(ly, L, e):
                            J[0].append(s.dqdrv.get(ix["map"][str(e)][0], 0))
                            if s.gds is not None:
                                J[1].append(1); J[2].append(s._ghp(k_))
                            else:
                                J[1].append(0); J[2].append(s._fdp(k_))
                            J[3].append(s.dqbase); J[4].append(r * ROW + base); J[5].append(a); J[6].append(m_); J[7].append(e)
                    else:
                        gtag[e] = ("t", trow)
                        for k_, a, m_, base in s._spans(ly, L, e):
                            J[0].append(s.dqdrv.get(ix["map"][str(e)][0], 0)); J[1].append(0); J[2].append(s._fdp(k_))
                            J[3].append(trow.data_ptr()); J[4].append(base); J[5].append(a); J[6].append(m_); J[7].append(e)
                    outst += 1
                if J[0]:
                    s.dqx.dq_submit(s.dq, *J)
            submit_some()
            order = []; evs = [None, None]; bi = 0; hq = list(hits)
            ttr = 0.0
            while outst or hq:
                ready = []
                if outst:
                    tq = time.time()
                    got = s.dqx.dq_wait(s.dq, min(outst, nb))
                    ttr += time.time() - tq
                    assert not (got and got[0] == -1), ("lmpf per-drive read failed", ly.f.path)
                    outst -= len(got); ready = got
                # top up the batch with tier hits (no read), keep batches <= nb
                while hq and len(ready) < nb:
                    e, trow = hq.pop(0); ready.append(e); gtag[e] = ("h", trow)
                for i0 in range(0, len(ready), nb):
                    grp = ready[i0:i0 + nb]; k = bi & 1; bi += 1
                    if evs[k] is not None:
                        evs[k].synchronize()
                    b0 = len(order); order += grp; m = len(grp)
                    with torch.cuda.stream(s.st):
                        G_ = s.gbt[k]; D, S_, N_ = [], [], []; rows = []
                        for j, e in enumerate(grp):
                            kind, r = gtag[e]
                            rp = s.dqbase + r * ROW if kind == "g" else r.data_ptr()
                            if kind == "g":
                                rows.append(r)
                            (ou, _), (od, _) = ly.p4src[e]
                            g0 = G_[j].data_ptr()
                            D += [g0, g0 + RAW_UP]; S_ += [rp + ou % AL, rp + UPS + od % AL]; N_ += [RAW_UP, RAW_DN]
                        rc = s.gds.copy_batch(D, S_, N_, s.st.cuda_stream) if s.gds is not None else \
                            s.nio.h2d_batch(D, S_, N_, s.st.cuda_stream)
                        assert rc == 0, ("lmpf copy_batch failed", rc)
                        sl = s.buf[h, b0:b0 + m]
                        sl[:, EN.DN_OFF:EN.DN_OFF + EN.P4DN_B].zero_()
                        R = EN.nqr()
                        R.repack(G_[:m, :RAW_UP], ly.inv["up"], EN.NREC, EN.BITS_UP, sl[:, :EN.P4UP_B], EN.NREC, 0)
                        R.repack(G_[:m, RAW_UP:RAW_B], ly.inv["down"], EN.NREC, EN.BITS_DN,
                                 sl[:, EN.DN_OFF:EN.DN_OFF + EN.P4DN_B], EN.NREC, 0)
                        evs[k] = torch.cuda.Event(); evs[k].record(s.st)
                        ce = torch.cuda.Event(); ce.record(s.st)
                    busy.append((ce, rows))
                # reclaim staging rows whose copies finished; wait for the oldest if nothing is free but reads remain
                while busy and (busy[0][0].query() or (not free and pend and any(t is None for _, t in pend))):
                    ce, rows = busy.pop(0); ce.synchronize(); free.extend(rows)
                submit_some()
            assert sorted(order) == sorted(ex), ("lmpf dq order", len(order), len(ex))
            ex[:] = order                              # the table maps experts to slots by this list
            s.stats["read_s"] += ttr; s.stats["t_rwait"] = s.stats.get("t_rwait", 0.0) + ttr
            s.stats["gds_reads"] = s.stats.get("gds_reads", 0) + sum(1 for _, t in misses if t is None)
            ev = torch.cuda.Event(); ev.record(s.st)
            s.stats["t_total"] = s.stats.get("t_total", 0.0) + time.time() - T0
            s.stats["bytes"] += len(ex) * RAW_B
            return ev

        def _load_async(s, h, L, ex):
            """= _load (same staging sets, same copies/repack, bit-identical) with the reads of batch b+1 issued as soon
            as batch b's reads are done (native call on a reader thread, GIL released), BEFORE batch b's copies are
            launched; batch b+1's job lists are built while batch b's reads are in flight. Removes the Python/GIL gap
            between consecutive read batches (the drives idled between batches under main-thread GIL load)."""
            import time
            from concurrent.futures import ThreadPoolExecutor
            if not hasattr(s, "rio"):
                s.rio = ThreadPoolExecutor(1)
            torch.cuda.set_device(s.rt.dev)
            T0 = time.time()
            if s.free_ev[h] is not None:
                s.free_ev[h].synchronize()
            T1 = time.time(); s.stats["t_free"] = s.stats.get("t_free", 0.0) + T1 - T0
            ly = s.rt.lay[L]; nb = len(s.hb); dev = torch.cuda.current_device()
            ioth = int(os.environ.get("ERGO_LMPF_IOTH", "16"))
            evs = [None, None]
            B = list(range(0, len(ex), nb))

            def prep(bi):
                k = bi & 1; hb = s.hbs[k]; b0 = B[bi]; grp = ex[b0:b0 + nb]
                srcs, JG, JP = [], [[], [], [], [], []], [[], [], [], []]
                ng = 0
                for j, e in enumerate(grp):
                    row, need = s._src(L, e)
                    if row is None and s.gds is not None:
                        gb0, go = s.grow[k][j]
                        srcs.append(gb0 + go); s.stats["tier_miss"] += 1; ng += 1
                        for k_, a, m_, base in s._spans(ly, L, e):
                            JG[0].append(s._ghp(k_)); JG[1].append(gb0); JG[2].append(go + base); JG[3].append(a)
                            JG[4].append(m_)
                        continue
                    if row is None:
                        row = hb[j]; s.stats["tier_miss"] += 1
                    elif not need:
                        s.stats["tier_hit"] += 1
                    srcs.append(row)
                    if need:
                        for k_, a, m_, base in s._spans(ly, L, e):
                            JP[0].append(s._fdp(k_)); JP[1].append(a); JP[2].append(m_); JP[3].append(row.data_ptr() + base)
                s.stats["gds_reads"] = s.stats.get("gds_reads", 0) + ng
                return grp, srcs, JG, JP

            def reads(JG, JP):
                t = time.time(); bad = 0
                if JG[0]:
                    bad += s.gds.gds_batch(JG[0], JG[1], JG[2], JG[3], JG[4], dev, s.gthreads)
                if JP[0]:
                    bad += s.nio.pread_batch(JP[0], JP[1], JP[2], JP[3], ioth)
                return bad, time.time() - t

            def submit(bi):
                k = bi & 1
                if evs[k] is not None:
                    tq = time.time()
                    evs[k].synchronize()                 # the GPU has consumed this staging set (2 batches ago)
                    s.stats["t_evsync"] = s.stats.get("t_evsync", 0.0) + time.time() - tq
                return s.rio.submit(reads, P[bi][2], P[bi][3])

            P = {0: prep(0)}; F = {0: submit(0)}
            for bi, b0 in enumerate(B):
                k = bi & 1
                if bi + 1 < len(B):
                    P[bi + 1] = prep(bi + 1)             # job lists of b+1 while b's reads run
                tw = time.time()
                bad, dt = F.pop(bi).result()
                s.stats["t_rwait"] = s.stats.get("t_rwait", 0.0) + time.time() - tw
                assert bad == 0, ("lmpf async read failed", ly.f.path, bad)
                s.stats["read_s"] += dt
                if bi + 1 < len(B):
                    F[bi + 1] = submit(bi + 1)           # next reads go out before this batch's copies launch
                grp, srcs, _, _ = P.pop(bi)
                tl_ = time.time()
                with torch.cuda.stream(s.st):
                    m = len(grp); G_ = s.gbt[k]; D, S_, N_ = [], [], []
                    for j, e in enumerate(grp):
                        row = srcs[j]; g0 = G_[j].data_ptr()
                        rp = row if isinstance(row, int) else row.data_ptr()
                        (ou, _), (od, _) = ly.p4src[e]
                        D += [g0, g0 + RAW_UP]; S_ += [rp + ou % AL, rp + UPS + od % AL]
                        N_ += [RAW_UP, RAW_DN]
                    if s.gds is not None:
                        rc = s.gds.copy_batch(D, S_, N_, s.st.cuda_stream)
                    else:
                        rc = s.nio.h2d_batch(D, S_, N_, s.st.cuda_stream)
                    assert rc == 0, ("lmpf h2d_batch failed", rc)
                    sl = s.buf[h, b0:b0 + m]
                    sl[:, EN.DN_OFF:EN.DN_OFF + EN.P4DN_B].zero_()
                    R = EN.nqr()
                    R.repack(G_[:m, :RAW_UP], ly.inv["up"], EN.NREC, EN.BITS_UP, sl[:, :EN.P4UP_B], EN.NREC, 0)
                    R.repack(G_[:m, RAW_UP:RAW_B], ly.inv["down"], EN.NREC, EN.BITS_DN,
                             sl[:, EN.DN_OFF:EN.DN_OFF + EN.P4DN_B], EN.NREC, 0)
                    evs[k] = torch.cuda.Event(); evs[k].record(s.st)
                s.stats["t_launch"] = s.stats.get("t_launch", 0.0) + time.time() - tl_
            ev = torch.cuda.Event(); ev.record(s.st)
            s.stats["t_total"] = s.stats.get("t_total", 0.0) + time.time() - T0
            s.stats["bytes"] += len(ex) * RAW_B
            return ev
    return LMPFFast
