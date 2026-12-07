"""Live-gate decode KL, method G (production decode, unpaired): generate from the 56 holdout prompts of runs/nq_full with
the live server (its real decode path: hot-set predictor, swaps, DSpark), top-20 logprobs per generated token, saved in the
ergo_decode run format (seq/{qi}.npz: tokens, n_prompt, top_idx, top_lp) -> tf_export.py -> cap_fwd.py --gen-top (BF16
native, GPUs, server DOWN) -> kl_report.py, exactly the original decode-KL pipeline (first --max-new tokens).
  python live_gen.py --out /data/Jarrel/ergo-nq/livegate/G_<arm> [--max-new 768] [--conc 4] [--temp 1.0 --top-p 0.99]"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates")
from common import post

RUN = "/data/Jarrel/ergo-nq/decode/runs/nq_full"; TF = "/data/Jarrel/ergo-nq/decode/tf/nq_full"
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--max-new", type=int, default=768); ap.add_argument("--conc", type=int, default=4)
ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--top-p", type=float, default=0.99); ap.add_argument("--k", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(f"{a.out}/seq", exist_ok=True)
segs = [json.loads(l) for l in open(f"{TF}/segs.jsonl")]
segs = [s for s in segs if s["split"] == "holdout"]
t0 = time.time()


def one(s):
    fo = f"{a.out}/seq/{s['qi']}.npz"
    if os.path.exists(fo):
        return 0
    z = np.load(f"{RUN}/seq/{s['qi']}.npz"); npr = int(z["n_prompt"]); prompt = [int(x) for x in z["tokens"][:npr]]
    r = post("/v1/completions", {"model": "local", "prompt": prompt, "max_tokens": a.max_new, "temperature": a.temp,
                                 "top_p": a.top_p, "logprobs": a.k, "seed": a.seed + int(s["qi"]),
                                 "return_tokens_as_token_ids": True, "ignore_eos": False})
    lp = r["choices"][0]["logprobs"]
    gen = [int(t.split(":")[1]) for t in lp["tokens"]]
    ti = np.zeros((len(gen), a.k), np.int32); tl = np.full((len(gen), a.k), -1e4, np.float32)
    for j, d in enumerate(lp["top_logprobs"]):
        it = sorted(((v, int(t.split(":")[1])) for t, v in d.items()), reverse=True)[:a.k]
        tl[j, :len(it)] = [x[0] for x in it]; ti[j, :len(it)] = [x[1] for x in it]
    np.savez(fo, tokens=np.asarray(prompt + gen, np.int32), n_prompt=npr, top_idx=ti, top_lp=tl)
    return len(gen)


with ThreadPoolExecutor(a.conc) as ex:
    n = sum(ex.map(one, segs))
with open(f"{a.out}/meta.jsonl", "w") as f:                    # tf_export.py input
    for s in segs:
        z = np.load(f"{a.out}/seq/{s['qi']}.npz")
        f.write(json.dumps(dict(qi=s["qi"], id=s["id"], source=s["source"], category=s["category"], split=s["split"],
                                n_prompt=int(z["n_prompt"]), n_gen=int(len(z["tokens"]) - int(z["n_prompt"])))) + "\n")
print(f"{len(segs)} prompts, {n} generated tokens in {time.time() - t0:.0f}s")
