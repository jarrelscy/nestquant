"""T40 Ergo: NestQuant v1 encoder glue for up-only experts (no gate projection), TP4 shards, pattern-rate base.

Import this module instead of nq_encode directly.  It:
  * sets the build env for this host (SM120: CUDA_HOME=/home/jarrelscy/cuda128, arch 12.0a, ninja from nqenv);
  * puts the repo's thread dirs on sys.path (the thread files hard-code /home/coder/git/nestquant, absent here);
  * installs thread 35's pattern-rate base (nq15) with NE.BASE_K = ERGO_BASE_K (default 1.5 = (1, 0xAAAA));
  * sets NE.PROJ = ("up", "down"): up = [4096 out, 8192 in] sharded on out ("n"), down = [8192 out, 4096 in]
    sharded on in ("k");
  * makes the unit order TP4: D.unit_order defaults nsh to NSH (4) and every packed plane records meta["nsh"], so
    decoders (nq_decode.ring_levels / res_K_units, nq15.ring_levels, sm120 nqload) read the right shard geometry
    (lesson from ink2: GLM's TP8 256-channel default decoded down_proj as noise for another TP).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.environ.setdefault("CUDA_HOME", "/home/jarrelscy/cuda128")
os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("ERGO_ARCH", "12.0a")
_bin = os.path.dirname(sys.executable)
if _bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = os.environ["CUDA_HOME"] + "/bin:" + _bin + ":" + os.environ.get("PATH", "")
for t in ("05-exl3-harness", "15-level4-decode", "12-reference-encoder", "35-nq15", "40-ergo"):
    p = f"{REPO}/threads/{t}"
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import nq_decode as D  # noqa: E402

NSH = int(os.environ.get("ERGO_NSH", "4"))
_unit_order = D.unit_order


def unit_order(tk, tn, shard_axis, device="cpu", nsh=None):
    return _unit_order(tk, tn, shard_axis, device, nsh or NSH)


D.unit_order = unit_order

import nq15  # noqa: E402  (installs the pattern base over nq_encode / nq_decode)
import nq_encode as NE  # noqa: E402
import nq_patvit as PV  # noqa: E402

# nq15.ext builds its CUDA ext under /tmp/nestquant/35-nq15/ext with CUDA_HOME from the A100 box; point it here
_EXT_DIR = os.environ.get("ERGO_EXT_DIR", "/data/Jarrel/ergo-nq/ext")
os.makedirs(_EXT_DIR, exist_ok=True)


def _build(name, src, d):
    import exllamav3
    from torch.utils.cpp_extension import load
    inc = os.path.join(os.path.dirname(exllamav3.__file__), "exllamav3_ext")
    os.makedirs(d, exist_ok=True)
    return load(name=name, sources=[src], extra_include_paths=[inc, os.path.dirname(src)], build_directory=d,
                extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)


_OLD = _C = None


def _ext_old():
    """thread 35's nq15_fracvit (exllamav3 quantize_tiles_frac_kernel, 16-bit traceback history)."""
    global _OLD
    if _OLD is None:
        _OLD = _build("nq15_fracvit", f"{REPO}/threads/35-nq15/csrc/nq15_fracvit.cu", _EXT_DIR)
    return _OLD


def _ext_c():
    """T40 compressed-history build (csrc/ergo_fracvit.cu): bit-identical states, 4x less history traffic."""
    global _C
    if _C is None:
        _C = _build("ergo_fracvit", f"{HERE}/csrc/ergo_fracvit.cu", _EXT_DIR + "/c")
    return _C


VIT = os.environ.get("ERGO_VIT", "c")      # "c" = compressed history (default after check_vit.py), "old"


def _ext():
    if nq15._EXT is None:
        nq15._EXT = _ext_c() if VIT == "c" else _ext_old()
    return nq15._EXT


nq15.ext = _ext
PV.ext = _ext

# refit_dense un-rotates H on the CPU (8192^2 here, seconds per call and host-contended with several workers);
# same math on the GPU (sm120/quickfit/fit_prod.py does the same)
_Qm = NE._Qm()
_unrot = _Qm.unrotate_H
_Qm.unrotate_H = lambda H, s: _unrot(H.cuda(), s.cuda())

BASE_K = float(os.environ.get("ERGO_BASE_K", "1.5"))
NE.BASE_K = BASE_K
PROJ = ("up", "down")
NE.PROJ = PROJ
NE.PROD["sigma"] = {"up": 0.5, "down": 1.0}
NE.PROD["axis"] = {"up": "n", "down": "k"}
# residual pattern per projection (L4 = base + residual); CONFIGS name -> (base_K, res_K)
CONFIGS = {
    "b15": (1.5, {"up": 2.5, "down": 2.8125}),
    "b15d": (1.5, {"up": 2.5, "down": 2.5625}),
    "b15e": (1.5, {"up": 2.5625, "down": 2.5625}),
    "b175": (1.75, {"up": 2.25, "down": 2.5625}),
}

_pack = NE.pack


def pack(P, enc, meta, scales):
    planes = _pack(P, enc, meta, scales)
    planes["meta"]["nsh"] = NSH
    assert len(planes["base"]["shards"]) == NSH, (len(planes["base"]["shards"]), NSH)
    return planes


NE.pack = pack


@torch.no_grad()
def decode_expert(art, level, device="cuda"):
    """art {up, down: planes} -> [W_up, W_down] fp32 [out, in]."""
    return [D.decode_matrix(art[p], level, device) for p in PROJ]
