"""LMPF ring loader with a double-buffered staging pipeline (ERGO_LMPF_IMPL=fast, the default) and an optional pinned
host-RAM tier for the ring residuals (ERGO_RING_RAM_GB = GB per rank, default 0 = off).

ergo_nq.LMPF._load reads a batch of 16 residuals (NVMe / page cache -> pinned), issues their H2D + repack, then
synchronises the loader stream before reading the next batch into the same pinned buffers: reads and copies never
overlap. Here two staging sets alternate (per-set events instead of a stream sync), so batch i+1 is read while batch
i is copied/repacked.

RAM tier: one pinned [n, RAW_B] buffer per rank, n = GB / RAW_B, split evenly over the 63 MoE layers (every layer is
visited once per prefill chunk, so every ring row is worth the same per byte). Filled lazily: the first time a layer's
ring load misses and the layer still has quota, the residual is pread straight into its tier row (no staging copy)
and later visits H2D from that row (~37 GB/s pinned) instead of re-reading NVMe / page cache. The ring pick is the
top-n non-hot experts by the routing prior, so the set per layer is stable and the hit rate after the first pass is
quota / ring size (2x96 ring, 25 GB/rank: 71/96 = 74%). Same bytes, same slots, same table rows: outputs are
bit-identical to LMPF.
"""
import os
import torch


def make(EN):
    class LMPFFast(EN.LMPF):
        def __init__(s, rt, n):
            super().__init__(rt, n)
            nb = len(s.hb)
            s.hb2 = [torch.empty(EN.RAW_B, dtype=torch.uint8).pin_memory() for _ in range(nb)]
            s.gb2 = [torch.empty(EN.RAW_B, dtype=torch.uint8, device=rt.dev) for _ in range(nb)]
            gb = float(os.environ.get("ERGO_RING_RAM_GB", "0"))
            nt = int(gb * 2**30 // EN.RAW_B)
            s.tier, s.tmap, s.tq = None, {}, {}
            s.tquota = nt // EN.NL if nt else 0
            if s.tquota:
                s.tier = torch.empty(s.tquota * EN.NL, EN.RAW_B, dtype=torch.uint8).pin_memory()
                s.tnext = 0
                EN.log.info("ergo LMPF RAM tier: %d rows (%.1f GiB pinned), %d per layer", s.tquota * EN.NL,
                            s.tier.numel() / 2**30, s.tquota)
            s.stats.update(tier_hit=0, tier_fill=0, tier_miss=0)

        def _src(s, L, e):
            """(pinned row to H2D from, needs read): tier row if resident / newly assigned, else None"""
            if s.tier is None:
                return None, True
            k = (L, e)
            if k in s.tmap:
                return s.tier[s.tmap[k]], False
            if s.tq.get(L, 0) < s.tquota:
                s.tq[L] = s.tq.get(L, 0) + 1; s.tmap[k] = s.tnext; s.tnext += 1
                s.stats["tier_fill"] += 1
                return s.tier[s.tmap[k]], True
            return None, True

        def _load(s, h, L, ex):
            torch.cuda.set_device(s.rt.dev)
            if s.free_ev[h] is not None:
                s.free_ev[h].synchronize()
            ly = s.rt.lay[L]; nb = len(s.hb)
            sets = [(s.hb, s.gb), (s.hb2, s.gb2)]; evs = [None, None]
            for bi, b0 in enumerate(range(0, len(ex), nb)):
                k = bi & 1; hb, gb = sets[k]
                if evs[k] is not None:
                    evs[k].synchronize()                 # the GPU has consumed this staging set (2 batches ago)
                grp = ex[b0:b0 + nb]
                srcs, reads = [], []
                for j, e in enumerate(grp):
                    row, need = s._src(L, e)
                    if row is None:
                        row = hb[j]; s.stats["tier_miss"] += 1
                    elif not need:
                        s.stats["tier_hit"] += 1
                    srcs.append(row)
                    if need:
                        reads.append((row, e))
                if reads:
                    list(s.io.map(lambda a: ly.read_raw(a[1], a[0].numpy()), reads))
                with torch.cuda.stream(s.st):
                    for j, e in enumerate(grp):
                        gb[j].copy_(srcs[j], non_blocking=True)
                        EN.Layer.fill_slot(gb[j], s.buf[h, b0 + j], ly.inv)
                    evs[k] = torch.cuda.Event(); evs[k].record(s.st)
            ev = torch.cuda.Event(); ev.record(s.st)
            s.stats["bytes"] += len(ex) * EN.RAW_B
            return ev
    return LMPFFast
