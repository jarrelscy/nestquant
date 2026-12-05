"""Copy-engine reduce-scatter of prefill route rows (ce_rs.cu; ERGO_PF_CE=1, experimental, default off).

CERS(rank, tp, dev, rc, hc, nslot): one IPC slab per rank [nslot, tp(sender), rc, hc] bf16 + flag / ack words, mapped by
every peer. send(slot, inp) on the copy stream: for shift s = 1..tp-1 the chunk for peer (rank+s)%tp is DMA-copied into
that peer's slab (one destination per phase), then a 1-thread kernel stores the slot's epoch into the peer's flag word.
finish(slot, inp, out) on the compute stream: spin on the peers' flags, sum the tp chunks in rank order (fp32 -> bf16),
then ack each sender (its slab slot may be rewritten). Copy engines move the bytes, so the RS no longer competes with the
expert GEMMs for SMs. Sum order is fixed and identical on all ranks (differs from NCCL's ring order: KL-gate class).
"""
import os
import torch

_M = {}
_INST = {}


def get(rank, tp, dev, rc, hc, nslot=4):
    """per-process CERS (collective on first call: every TP rank must call it at the same point)"""
    k = (rc, hc, nslot)
    if k not in _INST:
        from vllm.distributed import get_tp_group
        import torch.distributed as dist
        cg = get_tp_group().cpu_group

        def ago(o):
            out = [None] * tp; dist.all_gather_object(out, o, group=cg); return out
        _INST[k] = CERS(rank, tp, dev, rc, hc, nslot, ago)
    return _INST[k]


def ext():
    if "m" not in _M:
        from torch.utils.cpp_extension import load
        d = os.path.dirname(os.path.abspath(__file__))
        b = os.environ.get("ERGO_BUILD", "/data/Jarrel/ergo-nq/ext/moe") + "_cers"
        os.makedirs(b, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0a")
        _M["m"] = load("ergo_cers", [os.path.join(d, "ce_rs.cu")], build_directory=b, verbose=False, extra_cuda_cflags=["-O3"])
    return _M["m"]


class CERS:
    def __init__(s, rank, tp, dev, rc, hc, nslot, all_gather_obj):
        import mk_decode
        mk = mk_decode.ext(); m = ext()
        s.r, s.tp, s.dev, s.rc, s.hc, s.ns = rank, tp, torch.device(dev), rc, hc, nslot
        s.slab_b = rc * hc * 2                                     # one sender's chunk slot
        data_b = nslot * tp * s.slab_b
        s.flag_off = data_b; s.ack_off = data_b + nslot * tp * 4
        nb = data_b + 2 * nslot * tp * 4 + 4096
        with torch.cuda.device(s.dev):
            reg = mk.ipc_alloc(nb)
            hs = dict(all_gather_obj((rank, reg[1:])))
            s.base = [reg[0] if p == rank else mk.ipc_open(hs[p]) for p in range(tp)]
        s.epoch = [0] * nslot
        s.cs = torch.cuda.Stream(s.dev)
        s.timeouts = torch.zeros(1, dtype=torch.int32, device=s.dev)
        s.m = m

    def _slab(self_, p, slot, sender):
        return self_.base[p] + (slot * self_.tp + sender) * self_.slab_b

    def _flag(self_, p, slot, sender):
        return self_.base[p] + self_.flag_off + (slot * self_.tp + sender) * 4

    def _ack(self_, p, slot, sender):
        return self_.base[p] + self_.ack_off + (slot * self_.tp + sender) * 4

    def send(s, slot, inp, n):
        """inp [tp, n, hc] bf16 contiguous (chunk p -> rank p), ready on the current stream; returns the copy-done event"""
        s.epoch[slot] += 1; e = s.epoch[slot]; m = s.m; tp, r = s.tp, s.r
        ev0 = torch.cuda.Event(); ev0.record()
        nbytes = n * s.hc * 2
        with torch.cuda.stream(s.cs):
            s.cs.wait_event(ev0)
            for sh in range(1, tp):
                p = (r + sh) % tp
                if e > 1:                                          # peer p consumed this slot's previous epoch
                    m.spin(s._ack(r, slot, p), 1, e - 1, s.timeouts)
                m.copy(s._slab(p, slot, r), inp[p].data_ptr(), nbytes)
                m.store_flag(s._flag(p, slot, r), e)
            ev1 = torch.cuda.Event(); ev1.record(s.cs)
        return ev1

    def finish(s, slot, inp, n, out, sent=None):
        """compute stream: wait for the peers' chunks of this slot, out[:n] = sum over ranks (rank order). sent = the
        event send() returned: inp must outlive our own outgoing copies (the allocator may reuse it after this call)"""
        e = s.epoch[slot]; m = s.m; tp, r = s.tp, s.r
        if sent is not None:
            torch.cuda.current_stream().wait_event(sent)
        for q in range(tp):
            if q != r:
                m.spin(s._flag(r, slot, q), 1, e, s.timeouts)
        m.reduce4(inp[r].data_ptr(), [s._slab(r, slot, q) for q in range(tp)], r, n * s.hc, out)
        for q in range(tp):
            if q != r:
                m.store_flag(s._ack(q, slot, r), e)
