"""T40 Ergo: native checkpoint reader (Amazon-FMR/Ergo, MXFP4 routed experts, BF16/F32 everything else).

    import ergo_src as S
    src = S.Source()                      # default /pool/jarrelscy/models/Ergo-mxfp4
    Wu, Wd = src.expert(L, E)             # fp32 [out, in]: up [4096, 8192], down [8192, 4096] (dequantised MXFP4)
    t = src.get("layers.5.attention.wqkv.weight")

Checkpoint layout (verified against Amazon-FMR/Ergo-bf16 range-fetched experts, check_src.py):
  layers.L.feed_forward.up_proj        U8 [256, 4096, 4096]  = [E, out, in/2]  two fp4 (e2m1) per byte, LOW nibble first
  layers.L.feed_forward.up_proj_scale  U8 [256, 4096, 256]   = [E, out, in/32] e8m0, value 2^(s-127)
  layers.L.feed_forward.down_proj      U8 [256, 8192, 2048]  = [E, out, in/2]
  layers.L.feed_forward.down_proj_scale U8 [256, 8192, 128]
Expert forward (transformers modeling_ergo.ErgoExperts): y = down(relu(up x)^2); out_e = rms_norm(y) * norm_scale[e]
(fp32, eps 1e-12); token output = sum_k p_k out_{e_k}, p = sigmoid scores of the top-8 (by score + router_bias),
renormalised over the 8 and times routed_scaling_factor (2.828).
"""
import json
import os

import torch
from safetensors import safe_open

SRC = os.environ.get("ERGO_SRC", "/pool/jarrelscy/models/Ergo-mxfp4")
FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
N_LAYERS, N_EXP, HID, INTER = 64, 256, 8192, 4096


def dequant_mxfp4(blocks, scales, dtype=torch.float32):
    """blocks U8 [..., out, in/2], scales U8 [..., out, in/32] -> [..., out, in] (exact in fp32 / bf16)."""
    dev = blocks.device
    lut = FP4.to(dev, dtype)
    b = blocks.long()
    v = torch.stack([lut[b & 15], lut[b >> 4]], -1).flatten(-2)            # low nibble = even element
    sh = v.shape
    v = v.view(*sh[:-1], sh[-1] // 32, 32)
    s = torch.exp2(scales.to(torch.int32).to(dtype) - 127.0)
    return (v * s.unsqueeze(-1)).view(sh)


_LUT2 = {}


def dequant_fast(blocks, scales, dtype=torch.bfloat16):
    """== dequant_mxfp4 (bit-identical in bf16/fp32: fp4 x 2^k is exact), one gather through a byte -> (lo, hi) table."""
    key = (blocks.device, dtype)
    if key not in _LUT2:
        b = torch.arange(256)
        _LUT2[key] = torch.stack([FP4[b & 15], FP4[b >> 4]], -1).to(blocks.device, dtype)
    v = _LUT2[key][blocks.int()]                                            # [..., in/2, 2]
    sh = blocks.shape[:-1] + (blocks.shape[-1] * 2,)
    v = v.view(*sh[:-1], sh[-1] // 32, 32)
    s = torch.exp2(scales.float() - 127.0).to(dtype)                         # exact powers of two
    return (v * s.unsqueeze(-1)).view(sh)


class Source:
    def __init__(self, root=SRC):
        self.root = root
        self.wm = json.load(open(f"{root}/model.safetensors.index.json"))["weight_map"] \
            if os.path.exists(f"{root}/model.safetensors.index.json") else None
        self._fh = {}

    def _f(self, name):
        if self.wm is None:      # index not downloaded yet: fall back to the scratch copy
            self.wm = json.load(open(os.environ["ERGO_INDEX"]))["weight_map"]
        f = self.wm[name]
        if f not in self._fh:
            self._fh[f] = safe_open(f"{self.root}/{f}", "pt", device="cpu")
        return self._fh[f]

    def get(self, name):
        return self._f(name).get_tensor(name)

    def slice(self, name):
        return self._f(name).get_slice(name)

    def has(self, name):
        if self.wm is None:
            self._f  # noqa
            self.wm = json.load(open(os.environ["ERGO_INDEX"]))["weight_map"]
        return name in self.wm

    def files_of_layer(self, L):
        return sorted({f for k, f in self.wm.items() if k.startswith(f"layers.{L}.")})

    def expert(self, L, E, device="cuda", dtype=torch.float32):
        """-> (W_up [4096, 8192], W_down [8192, 4096]) [out, in]."""
        p = f"layers.{L}.feed_forward."
        out = []
        for n in ("up_proj", "down_proj"):
            b = self.slice(p + n)[E:E + 1][0].to(device)
            s = self.slice(p + n + "_scale")[E:E + 1][0].to(device)
            out.append(dequant_mxfp4(b, s, dtype))
        return out

    def experts_raw(self, L, device="cuda"):
        """Whole layer, packed (for the capture forward): dict of U8 tensors on device (~9.4 GB)."""
        p = f"layers.{L}.feed_forward."
        return {n: self.get(p + n).to(device) for n in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")}

    def mmap(self, name):
        """numpy memmap of a tensor straight from its safetensors file (no host copy; for row gathers)."""
        import struct, numpy as np
        f = f"{self.root}/{self._f(name) and self.wm[name]}"
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))[name]
        dt = {"F32": np.float32, "BF16": np.uint16, "U8": np.uint8, "F16": np.float16}[h["dtype"]]
        a, b = h["data_offsets"]
        return np.memmap(f, dtype=dt, mode="r", offset=8 + n + a, shape=tuple(h["shape"]))

    def norm_scale(self, L):
        return self.get(f"layers.{L}.feed_forward.expert_output_norm.scale").float()
