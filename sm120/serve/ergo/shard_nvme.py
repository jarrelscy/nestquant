"""Shard the Ergo NQ TP4 artifact over the standalone NVMe drives for SSD streaming bandwidth (ink2 layout).

Layer L, rank r -> DRIVE/ergonq/layers/L{L}/tp{r}.safetensors, DRIVE = drives[(2L + r) % n] (default /nvme5,3,1,4)
(at any layer the 4 ranks read 4 different drives; each rank's layers rotate over all 4 drives).
The serve tree SERVE/layers/L{L}/ holds manifest.json (copy) + tp{r}.safetensors symlinks to the drive copies.
Only finalized layers are copied (manifest.json present, all 4 shards at manifest byte sizes); each copy is
verified against the manifest sha256 before its symlink is made. Idempotent: verified copies are skipped
(a .ok marker next to the copy records size + sha).

  python shard_nvme.py [--src ART] [--serve SERVE] [--jobs 4] [--layers 1-63] [--drives /a,/b,/c,/d]
  In place (--serve == --src, e.g. an `hf download` dir): each verified drive copy replaces the original by a symlink.
"""
import argparse, hashlib, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor

DRV = ["/nvme5", "/nvme3", "/nvme1", "/nvme4"]


def drive(L, r):
    return DRV[(2 * L + r) % len(DRV)]


def sha256(p, bs=64 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(bs)
            if not b:
                return h.hexdigest()
            h.update(b)


def job(src, serve, L, r, ent):
    s = f"{src}/layers/L{L}/tp{r}.safetensors"
    dd = f"{drive(L, r)}/ergonq/layers/L{L}"
    d = f"{dd}/tp{r}.safetensors"
    ok = d + ".ok"
    os.makedirs(dd, exist_ok=True)
    t = time.time()
    if not (os.path.exists(ok) and open(ok).read().strip() == f"{ent['bytes']} {ent['sha256']}"
            and os.path.getsize(d) == ent["bytes"]):
        tmp = d + ".tmp"
        shutil.copyfile(s, tmp)
        got = sha256(tmp)
        if got != ent["sha256"] or os.path.getsize(tmp) != ent["bytes"]:
            os.remove(tmp)
            return f"L{L} tp{r}: SHA MISMATCH {got}"
        os.replace(tmp, d)
        open(ok, "w").write(f"{ent['bytes']} {ent['sha256']}\n")
    link = f"{serve}/layers/L{L}/tp{r}.safetensors"
    if os.path.islink(link) and os.readlink(link) == d:
        return None
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(d, link)
    return f"L{L} tp{r} -> {drive(L, r)} {time.time() - t:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/pool/jarrelscy/models/Ergo-NestQuant-1.5-4bit")
    ap.add_argument("--serve", default="/pool/jarrelscy/models/Ergo-NQ-serve")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--layers", default="1-63")
    ap.add_argument("--drives", default="/nvme5,/nvme3,/nvme1,/nvme4", help="layer L rank r -> drives[(2L+r) %% n]")
    a = ap.parse_args()
    DRV[:] = a.drives.split(",")
    lo, hi = map(int, a.layers.split("-"))
    todo, skip = [], []
    for L in range(lo, hi + 1):
        mp = f"{a.src}/layers/L{L}/manifest.json"
        if not os.path.exists(mp):
            skip.append(L); continue
        m = json.load(open(mp))
        files = m["files"]
        if any(os.path.getsize(f"{a.src}/layers/L{L}/tp{r}.safetensors") != files[f"tp{r}.safetensors"]["bytes"]
               for r in range(4)):
            skip.append(L); continue
        os.makedirs(f"{a.serve}/layers/L{L}", exist_ok=True)
        if os.path.realpath(mp) != os.path.realpath(f"{a.serve}/layers/L{L}/manifest.json"):
            shutil.copyfile(mp, f"{a.serve}/layers/L{L}/manifest.json")
        todo += [(L, r, files[f"tp{r}.safetensors"]) for r in range(4)]
    print(f"{len(todo) // 4} layers to place, not final yet: {skip}", flush=True)
    bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for msg in ex.map(lambda j: job(a.src, a.serve, *j), todo):
            if msg:
                print(msg, flush=True)
                bad += "MISMATCH" in msg
    print(f"done, {bad} mismatches, not final: {skip}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
