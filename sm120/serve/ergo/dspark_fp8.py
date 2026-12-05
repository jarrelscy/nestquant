"""Ergo DSpark draft -> block-FP8 checkpoint (halves the draft's per-GPU weights: 2.16 -> ~1.24 GiB under TP4).

  python dspark_fp8.py [SRC=/pool/jarrelscy/models/Ergo-dspark] [DST=/pool/jarrelscy/models/Ergo-dspark-fp8]

Every 2-D linear weight of the draft (layers.*.self_attn.{q,k,v,o}_proj, layers.*.mlp.{gate,up,down}_proj, fc) becomes
float8_e4m3fn with a 128 x 128 block scale `<name>_scale_inv` fp32 [N/128, K/128] (W ~= Wq * scale, DeepSeek-V3
convention), and config.json gets quantization_config {"quant_method": "fp8", "activation_scheme": "dynamic",
"weight_block_size": [128, 128]}: vLLM's stock Fp8Config / Fp8LinearMethod loads it (block-FP8 GEMM; the target already
runs DeepGemmFp8BlockScaledMMKernel on SM120). Kept BF16: markov_head (Embedding / ParallelLMHead: not LinearBase,
Fp8Config leaves them unquantized), norms, confidence_head. All TP4 shards stay 128-aligned (k/v 1024 rows -> 256).
Drafts are verified losslessly by the target, so FP8 can only change the acceptance length (bench it vs BF16).
Verifies after writing: dequantized max rel error per tensor (FP8 e4m3: ~2^-4 worst element, ~2^-6 RMS).
"""
import json, os, shutil, sys
import torch
from safetensors.torch import load_file, save_file

SRC = sys.argv[1] if len(sys.argv) > 1 else "/pool/jarrelscy/models/Ergo-dspark"
DST = sys.argv[2] if len(sys.argv) > 2 else "/pool/jarrelscy/models/Ergo-dspark-fp8"
B = 128
FMAX = torch.finfo(torch.float8_e4m3fn).max                         # 448


def is_linear(name, t):
    return t.dim() == 2 and name.endswith(".weight") and (
        name == "fc.weight" or ".self_attn." in name and name.split(".")[-2].endswith("_proj")
        or ".mlp." in name)


def quant(w):
    N, K = w.shape
    assert N % B == 0 and K % B == 0, (N, K)
    wb = w.float().view(N // B, B, K // B, B)
    s = (wb.abs().amax((1, 3)) / FMAX).clamp_min(1e-12)              # [N/B, K/B]
    q = (wb / s[:, None, :, None]).clamp(-FMAX, FMAX).to(torch.float8_e4m3fn).view(N, K)
    return q, s.contiguous()


def deq(q, s):
    N, K = q.shape
    return (q.float().view(N // B, B, K // B, B) * s[:, None, :, None]).view(N, K)


def main():
    os.makedirs(DST, exist_ok=True)
    sd = load_file(f"{SRC}/model.safetensors")
    out, nq, b0, b1, worst = {}, 0, 0, 0, 0.0
    for k, t in sd.items():
        b0 += t.numel() * t.element_size()
        if is_linear(k, t):
            q, s = quant(t)
            d = deq(q, s); rms = float((d - t.float()).norm() / t.float().norm())
            worst = max(worst, rms)
            out[k] = q; out[k + "_scale_inv"] = s; nq += 1
        else:
            out[k] = t.contiguous()
    b1 = sum(t.numel() * t.element_size() for t in out.values())
    save_file(out, f"{DST}/model.safetensors", metadata={"format": "pt"})
    cfg = json.load(open(f"{SRC}/config.json"))
    cfg["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [B, B]}
    json.dump(cfg, open(f"{DST}/config.json", "w"), indent=2)
    for f in ("LICENSE.md", "README.md"):
        if os.path.exists(f"{SRC}/{f}"):
            shutil.copy(f"{SRC}/{f}", f"{DST}/{f}")
    print(f"{nq} linear weights -> FP8 (block {B}); {b0 / 2**30:.2f} -> {b1 / 2**30:.2f} GiB; worst tensor rel RMS "
          f"error {worst:.4f}; written {DST}")


if __name__ == "__main__":
    main()
