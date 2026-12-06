"""Speed-proportional stripe copy of the LMPF ring residuals (ERGO_STRIPE, read by lmpf_fast).

Today layer L / rank r lives whole on one drive (shard_nvme.py: d = (5,3,1,4)[(2L+r)%4]), so every layer waits on the
slowest drive (nvme4 6.4 GiB/s; ranks 1/3 always land on nvme3/nvme4). Here each expert's residual record of (L, r)
goes to one of the 4 drives with a smooth weighted round robin over expert ids (weights = measured GDS/O_DIRECT GiB/s),
phase-shifted per (L, r), so any run of experts of any rank spreads over all drives in proportion to their speed.

Record = ROW bytes = [UPS | DNS]: the 4 KiB-aligned spans the O_DIRECT loader reads today (a = o - o % 4096 for the
up.p4 and down.p4 ranges), copied verbatim, so the payload sits at the same in-row offsets (o % 4096, UPS + o % 4096)
and the loader's H2D / repack is unchanged (bit-identical by construction). One read per expert instead of two.

Layout: /nvme{d}/ergonq2/layers/L{L}/tp{r}.stripe (records back to back, ROW-aligned)
        /nvme{d}/ergonq2/layers/L{L}/tp{r}.idx.json on EVERY drive: {"row": ROW, "map": {e: [d, slot]}, "w": weights,
        "src": source shard size, "sha": {d: sha256 of the stripe file}}  (written last = completeness marker)
Existing shards are only read.

  python stripe_nvme.py [--serve /pool/jarrelscy/models/Ergo-NQ-serve] [--layers 1-63] [--jobs 4] [--w 5:13.1,1:6.8,3:6.8,4:6.4]
  python stripe_nvme.py --verify [--layers ...]     (re-reads every record and compares the payload with the source)
  Other SSD setups: --out "/mnt/ssd{d}/ergo" --w 0:7.0,1:7.0,2:3.5 (drive id : measured GiB/s), then serve with the same
  STRIPE / STRIPE_W (serve_ergo.sh).
"""
import argparse, hashlib, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor

AL = 4096
NE = 256


def st_index(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    h.pop("__metadata__", None); base = 8 + n
    return {k: (base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0]) for k, v in h.items()}


def spans(t):
    """per expert: [(aligned file offset, payload offset in span, bytes)] for up.p4, down.p4"""
    out = {}
    for e in range(NE):
        out[e] = []
        for pn in ("up", "down"):
            o, n = t[f"E{e}.{pn}.p4"]
            out[e].append((o - o % AL, o % AL, n))
    return out


def row_geom(sp):
    nu = sp[0][0][2]; nd = sp[0][1][2]
    UPS = (nu + 2 * AL - 1) // AL * AL; DNS = (nd + 2 * AL - 1) // AL * AL
    return UPS, DNS


def assign(L, r, w):
    """smooth weighted round robin over expert ids; phase = (L * 4 + r) * 7 steps"""
    drv = sorted(w); cur = {d: 0.0 for d in drv}; tot = sum(w.values()); seq = []
    for _ in range(NE + (L * 4 + r) * 7):
        for d in drv:
            cur[d] += w[d]
        d = max(drv, key=lambda x: (cur[x], -x)); cur[d] -= tot; seq.append(d)
    seq = seq[-NE:]
    slot = {d: 0 for d in drv}; m = {}
    for e in range(NE):
        d = seq[e]; m[e] = [d, slot[d]]; slot[d] += 1
    return m


def pread_full(fd, n, off):
    b = bytearray(n); mv = memoryview(b); k = 0
    while k < n:
        r = os.preadv(fd, [mv[k:]], off + k)
        if r <= 0:
            break                                         # aligned span past EOF: zero tail (never payload)
        k += r
    return b


def job(serve, out, L, r, w, verify):
    src = os.path.realpath(f"{serve}/layers/L{L}/tp{r}.safetensors")
    t = st_index(src); sp = spans(t); UPS, DNS = row_geom(sp); ROW = UPS + DNS
    m = assign(L, r, w)
    dirs = {d: out.format(d=d) + f"/layers/L{L}" for d in w}
    idxn = f"tp{r}.idx.json"
    if not verify and all(os.path.exists(f"{dirs[d]}/{idxn}") for d in w):
        return f"L{L} tp{r}: done"
    fd = os.open(src, os.O_RDONLY)
    T = time.time()
    try:
        if verify:
            idx = json.load(open(f"{dirs[next(iter(w))]}/{idxn}")); bad = 0
            sf = {d: os.open(f"{dirs[d]}/tp{r}.stripe", os.O_RDONLY) for d in w}
            for e in range(NE):
                d, s_ = idx["map"][str(e)]
                rec = pread_full(sf[d], ROW, s_ * ROW)
                for (a, po, n), base in zip(sp[e], (0, UPS)):
                    if rec[base + po:base + po + n] != pread_full(fd, n, a + po):
                        bad += 1
            for d in sf.values():
                os.close(d)
            return f"L{L} tp{r}: verify {'OK' if not bad else 'BAD %d' % bad} {time.time() - T:.1f}s"
        for d in w:
            os.makedirs(dirs[d], exist_ok=True)
        bufs = {d: [] for d in w}
        for e in range(NE):
            d, s_ = m[e]
            rec = bytearray(ROW)
            for (a, po, n), base in zip(sp[e], (0, UPS)):
                span = pread_full(fd, UPS if base == 0 else DNS, a)
                rec[base:base + len(span)] = span
            assert len(bufs[d]) == s_
            bufs[d].append(bytes(rec))
        sha = {}
        for d in w:
            p = f"{dirs[d]}/tp{r}.stripe"; tmp = p + ".tmp"
            with open(tmp, "wb") as f:
                h = hashlib.sha256()
                for rec in bufs[d]:
                    f.write(rec); h.update(rec)
                f.flush(); os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            os.replace(tmp, p); sha[d] = h.hexdigest()
        idx = {"row": ROW, "ups": UPS, "dns": DNS, "w": w, "src": os.path.getsize(src),
               "map": {str(e): m[e] for e in range(NE)}, "sha": {str(d): sha[d] for d in w},
               "count": {str(d): len(bufs[d]) for d in w}}
        for d in w:
            json.dump(idx, open(f"{dirs[d]}/{idxn}.tmp", "w")); os.replace(f"{dirs[d]}/{idxn}.tmp", f"{dirs[d]}/{idxn}")
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return f"L{L} tp{r}: wrote {ROW * NE / 1e9:.2f} GB {dict((d, len(bufs[d])) for d in w)} {time.time() - T:.1f}s"
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", default="/pool/jarrelscy/models/Ergo-NQ-serve")
    ap.add_argument("--out", default="/nvme{d}/ergonq2")
    ap.add_argument("--layers", default="1-63"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--w", default="5:13.1,1:6.8,3:6.8,4:6.4"); ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    w = {int(k): float(v) for k, v in (x.split(":") for x in a.w.split(","))}
    lo, hi = (int(v) for v in a.layers.split("-")) if "-" in a.layers else (int(a.layers),) * 2
    jobs = [(L, r) for L in range(lo, hi + 1) for r in range(4)]
    with ThreadPoolExecutor(a.jobs) as ex:
        for msg in ex.map(lambda j: job(a.serve, a.out, j[0], j[1], w, a.verify), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
