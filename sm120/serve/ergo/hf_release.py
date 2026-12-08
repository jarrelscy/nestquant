"""HF release of Ergo NestQuant 1.5/4 (jarrelscy/Ergo-NestQuant-1.5-4bit): staging tree of symlinks + upload.

Repo layout (what serve_ergo.sh / start_ergo.sh expect after `hf download`):
  README.md                         model card (sm120/serve/ergo/hf_card.md)
  LICENSE.md                        Amazon Ergo Open-Weights License incl. Exhibit A (Acceptable Use Policy), verbatim
  layers/L{1..63}/manifest.json     NestQuant 1.5/4 routed experts, TP4 shards = the serve format (read directly)
  layers/L{1..63}/tp{0..3}.safetensors
  model/                            non-expert weights (BF16/F32 originals, FP8 applied at load), config.json without
                                    quantization_config, tokenizer, chat template, generation config, LICENSE.md
  serving/prior.json                routing prior (initial hot set, prefill)
  serving/prior_decode.json         routing prior for decode (preferred by ergo_nq.py when present)
  serving/predictor/net_cnt.pt      hot-set predictor (decode_v1) + eval_slots.json (its slot/hot-share evaluation)
  draft/                            DSpark draft (Amazon-FMR/Ergo-dspark) converted to block FP8 by dspark_fp8.py, same
                                    license (LICENSE.md copied verbatim next to it)
Never staged: decode traces, prompts, capture data, PV, work dirs (aggregate routing priors / the predictor net only).

  python hf_release.py plan  [--stage DIR]           build the staging tree, print file list + sizes (no upload)
  python hf_release.py upload --stage DIR            create the public repo (if missing) and upload_large_folder
"""
import argparse, json, os, sys

ART = "/pool/jarrelscy/models/Ergo-NQ-serve"
NONEXP = "/pool/jarrelscy/models/Ergo-nonexpert"
ORIG = "/pool/jarrelscy/models/Ergo-mxfp4"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "jarrelscy/Ergo-NestQuant-1.5-4bit"
DRAFT = "/pool/jarrelscy/models/Ergo-dspark-fp8"
FORBID = ("decode", "trace", "prompt", "ergo-nq-cap", "tfcap", "/pv", "ergo-nq-work")
ALLOW = ("serving/prior_decode.json", "serving/tier_decode_jt2.json", "serving/predictor/")   # aggregate artifacts whose names contain "decode"


def plan():
    f = {}                                                   # repo path -> source path
    f["README.md"] = f"{HERE}/hf_card.md"
    f["LICENSE.md"] = f"{ORIG}/LICENSE.md"
    for L in range(1, 64):
        f[f"layers/L{L}/manifest.json"] = f"{ART}/layers/L{L}/manifest.json"
        for r in range(4):
            f[f"layers/L{L}/tp{r}.safetensors"] = f"{ART}/layers/L{L}/tp{r}.safetensors"
    ix = json.load(open(f"{NONEXP}/model.safetensors.index.json"))
    for sh in sorted(set(ix["weight_map"].values())):
        f[f"model/{sh}"] = f"{NONEXP}/{sh}"
    f["model/model.safetensors.index.json"] = f"{NONEXP}/model.safetensors.index.json"
    f["model/config.json"] = f"{ART}/model/config.json"     # quantization_config removed
    for n in ("chat_template.jinja", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "LICENSE.md",
              "nonexpert_manifest.json"):
        f[f"model/{n}"] = f"{NONEXP}/{n}"
    f["model/tokenizer.model"] = f"{ORIG}/tokenizer.model"
    f["serving/prior.json"] = f"{ART}/serving/prior.json"
    f["serving/prior_decode.json"] = f"{ART}/serving/prior_decode.json"
    f["serving/tier_decode_jt2.json"] = f"{ART}/serving/tier_decode_jt2.json"
    for n in ("net_cnt.pt", "eval_slots.json", "jt_sal.pt", "delta_full.json"):   # count net (fallback) + eval; jT salience
        # predictor (threads/40-ergo/jt_ergo.py, default ERGO_NET) + its per-expert c_e table (ERGO_SALP_CE); weights only
        f[f"serving/predictor/{n}"] = f"{ART}/serving/predictor/{n}"
    for n in ("config.json", "model.safetensors", "LICENSE.md"):
        f[f"draft/{n}"] = f"{DRAFT}/{n}"
    for k, v in f.items():
        rp = os.path.realpath(v)
        assert not any(b in rp for b in FORBID if not (b == "decode" and k.startswith(ALLOW))), (k, v)
    return f


def stage(f, d):
    for k, v in f.items():
        p = f"{d}/{k}"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if os.path.lexists(p):
            os.remove(p)
        os.symlink(os.path.realpath(v), p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "upload"])
    ap.add_argument("--stage", default="/pool/jarrelscy/models/Ergo-NQ-hf-stage")
    ap.add_argument("--workers", type=int, default=2)            # few workers: /pool shares the NVMe drives with serving
    a = ap.parse_args()
    f = plan()
    miss = [k for k, v in f.items() if not os.path.exists(v)]
    tot = {}
    for k, v in f.items():
        if os.path.exists(v):
            top = k.split("/")[0]
            tot[top] = tot.get(top, 0) + os.path.getsize(v)
    print(f"{len(f)} files, {sum(tot.values()) / 1e9:.1f} GB; " + ", ".join(f"{k} {n / 1e9:.2f} GB" for k, n in sorted(tot.items())))
    big = max((os.path.getsize(v), k) for k, v in f.items() if os.path.exists(v))
    print(f"largest file {big[1]} {big[0] / 1e9:.2f} GB; max files per folder "
          f"{max(sum(1 for k in f if os.path.dirname(k) == dd) for dd in set(os.path.dirname(k) for k in f))}")
    if miss:
        print(f"MISSING ({len(miss)}): {miss[:10]}")
    stage(f, a.stage)
    print(f"staged at {a.stage}")
    if a.cmd == "upload":
        assert not miss, "refusing to upload with missing files"
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
        api.upload_large_folder(repo_id=REPO, repo_type="model", folder_path=a.stage, num_workers=a.workers)
        print("uploaded")


if __name__ == "__main__":
    main()
