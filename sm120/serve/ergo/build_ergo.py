"""JIT build of ergo_moe.cu (Ergo NQ decode kernels + prefill dense decode). ERGO_BUILD = build dir."""
import os, sys, torch
from torch.utils.cpp_extension import load
D = os.path.dirname(os.path.abspath(__file__))
_M = None


def get(defs=None):
    global _M
    if _M is None:
        defs = defs if defs is not None else [d for d in os.environ.get("ERGO_NQ_DEFS", "").split(",") if d]
        tag = ("_" + "_".join(d.replace("=", "") for d in defs)) if defs else ""
        b = os.environ.get("ERGO_BUILD", "/data/Jarrel/ergo-nq/ext/moe") + tag
        os.makedirs(b, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0a")
        _M = load("ergo_moe" + tag, [os.path.join(D, "ergo_moe.cu")], build_directory=b, verbose=False,
                  extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo", "-DNQ_NO_MASK"] + ["-D" + d for d in defs])
    return _M


if __name__ == "__main__":
    get(); print("built")
