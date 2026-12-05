"""LMPF ring loader with a double-buffered staging pipeline (ERGO_LMPF_IMPL=fast; default off until measured).

ergo_nq.LMPF._load reads a batch of 16 residuals (NVMe / page cache -> pinned), issues their H2D + repack, then
synchronises the loader stream before reading the next batch into the same pinned buffers: reads and copies never
overlap. Here two staging sets alternate (per-set events instead of a stream sync), so batch i+1 is read while batch
i is copied/repacked. Same bytes, same slots, same table rows: outputs are bit-identical to LMPF.
"""
import torch


def make(EN):
    class LMPFFast(EN.LMPF):
        def __init__(s, rt, n):
            super().__init__(rt, n)
            nb = len(s.hb)
            s.hb2 = [torch.empty(EN.RAW_B, dtype=torch.uint8).pin_memory() for _ in range(nb)]
            s.gb2 = [torch.empty(EN.RAW_B, dtype=torch.uint8, device=rt.dev) for _ in range(nb)]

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
                list(s.io.map(lambda a: ly.read_raw(a[1], hb[a[0]].numpy()), list(enumerate(grp))))
                with torch.cuda.stream(s.st):
                    for j, e in enumerate(grp):
                        gb[j].copy_(hb[j], non_blocking=True)
                        EN.Layer.fill_slot(gb[j], s.buf[h, b0 + j], ly.inv)
                    evs[k] = torch.cuda.Event(); evs[k].record(s.st)
            ev = torch.cuda.Event(); ev.record(s.st)
            s.stats["bytes"] += len(ex) * EN.RAW_B
            return ev
    return LMPFFast
