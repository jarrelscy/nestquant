"""Live-gate decode KL, method T (teacher-forced through the live DECODE path, paired with the offline predkl arms): for
each holdout trace of runs/nq_full (first --max-gen decoded tokens), request prompt = tokens[:npr + j] one position at a
time (max_tokens 1, top-20 logprobs, one cache_salt per trace, serial), so every request's forward is the <= 16-token
uncached tail on the decode path, with the hot-set predictor counting / refreshing / swapping as in decode. The tail is
recomputed (~8.5 rows per position), so set the runtime knob blk_div ~ mean tail (default 8.5, written to $ERGO_KNOBS dir)
to keep one refresh per ~16 positions. Output = ergo_decode npz format -> klse.py 768 20 against the same native reference
as the offline arms (paired). Cross-boot noise (PROGRESS "9. Decode quality gate": |dlogprob| 0.156 between two boots of
one config) means arms need a control (re-boot of the baseline) before reading small deltas.
  python live_tfdec.py --out /data/Jarrel/ergo-nq/livegate/T_<arm> [--max-gen 768] [--blk-div 8.5] [--knobs DIR]"""
import argparse, json, os, sys, time, uuid
import numpy as np
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates")
from common import post

RUN = "/data/Jarrel/ergo-nq/decode/runs/nq_full"; TF = "/data/Jarrel/ergo-nq/decode/tf/nq_full"
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--max-gen", type=int, default=768); ap.add_argument("--k", type=int, default=20)
ap.add_argument("--blk-div", type=float, default=8.5); ap.add_argument("--knobs", default="/data/Jarrel/ergo-nq/serve/build/knobs")
a = ap.parse_args()
os.makedirs(f"{a.out}/seq", exist_ok=True); os.makedirs(a.knobs, exist_ok=True)
kf = os.path.join(a.knobs, "blk_div"); open(kf, "w").write(str(a.blk_div))
segs = [json.loads(l) for l in open(f"{TF}/segs.jsonl")]
segs = [s for s in segs if s["split"] == "holdout"]
t0 = time.time(); ntot = 0
try:
    for i, s in enumerate(segs):
        fo = f"{a.out}/seq/{s['qi']}.npz"
        if os.path.exists(fo):
            continue
        z = np.load(f"{RUN}/seq/{s['qi']}.npz"); npr = int(z["n_prompt"]); toks = [int(x) for x in z["tokens"]][:npr + a.max_gen]
        ng = len(toks) - npr; salt = uuid.uuid4().hex
        ti = np.zeros((ng, a.k), np.int32); tl = np.full((ng, a.k), -1e4, np.float32)
        for j in range(ng):
            r = post("/v1/completions", {"model": "local", "prompt": toks[:npr + j], "max_tokens": 1, "temperature": 0.0,
                                         "logprobs": a.k, "cache_salt": salt, "return_tokens_as_token_ids": True})
            d = r["choices"][0]["logprobs"]["top_logprobs"][0]
            it = sorted(((v, int(t.split(":")[1])) for t, v in d.items()), reverse=True)[:a.k]
            tl[j, :len(it)] = [x[0] for x in it]; ti[j, :len(it)] = [x[1] for x in it]
        np.savez(fo, tokens=np.asarray(toks, np.int32), n_prompt=npr, top_idx=ti, top_lp=tl)
        ntot += ng
        print(f"{i + 1}/{len(segs)} qi {s['qi']} gen {ng} ({ntot / (time.time() - t0):.1f} pos/s)", flush=True)
finally:
    os.remove(kf)
