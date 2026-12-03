"""Read bandwidth of the sharded serve tree (O_DIRECT, so the page cache does not count).

Pattern = serving swaps: random experts' L4 residual (up.p4 + down.p4, ~5.3 MiB per expert-rank, 2 reads) from
random layers, all 4 ranks at once (each rank reads its own tp{r} files -> spread over the 4 drives), T threads per rank.
Also a 'layer' pattern = LMPF: at layer L every rank reads all 256 experts' p4 of its tp{r} (4 different drives).

  python bench_nvme.py [--serve DIR] [--secs 20] [--threads 8] [--pattern swap|layer]
"""
import argparse, json, mmap, os, random, struct, threading, time

AL = 4096


def index(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    base = 8 + n
    return {k: (base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0]) for k, v in h.items()}


def rd(fd, buf, off, n):
    a = off // AL * AL
    m = (off + n - a + AL - 1) // AL * AL
    mv = memoryview(buf)[:m]
    got = 0
    while got < m:
        r = os.preadv(fd, [mv[got:]], a + got)
        if r <= 0:
            break
        got += r
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", default="/pool/jarrelscy/models/Ergo-NQ-serve")
    ap.add_argument("--secs", type=float, default=20)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pattern", default="swap")
    a = ap.parse_args()
    Ls = sorted(int(d[1:]) for d in os.listdir(f"{a.serve}/layers"))
    files = {}
    for L in Ls:
        for r in range(4):
            p = os.path.realpath(f"{a.serve}/layers/L{L}/tp{r}.safetensors")
            if os.path.exists(p):
                files[(L, r)] = (os.open(p, os.O_RDONLY | os.O_DIRECT), index(p))
    tot = [0] * (4 * a.threads)
    stop = time.time() + a.secs
    lock = threading.Lock()
    nxt = {"L": 0}

    def worker(i):
        r = i % 4
        buf = mmap.mmap(-1, 4 << 20 << 1)
        rnd = random.Random(i)
        while time.time() < stop:
            if a.pattern == "swap":
                L = rnd.choice(Ls); e = rnd.randrange(256)
            else:
                with lock:
                    k = nxt["L"]; nxt["L"] += 1
                L = Ls[(k // 1024) % len(Ls)]; e = k % 256
            fd, ix = files[(L, r)]
            for pn in ("up", "down"):
                off, n = ix[f"E{e}.{pn}.p4"]
                tot[i] += rd(fd, buf, off, n)

    th = [threading.Thread(target=worker, args=(i,)) for i in range(4 * a.threads)]
    t0 = time.time()
    [t.start() for t in th]
    [t.join() for t in th]
    dt = time.time() - t0
    print(f"{a.pattern}: {len(Ls)} layers, {4 * a.threads} threads: {sum(tot) / dt / 1e9:.1f} GB/s total "
          f"({sum(tot) / 5.57e6 / dt:.0f} expert-rank residuals/s)")


if __name__ == "__main__":
    main()
