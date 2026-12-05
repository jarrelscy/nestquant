"""Teacher-forced decode-path quality gate (server: ERGO_MK_TOGGLE=1, HOT=static, NQ_DET, no draft). For every position p of a
fixed corpus text (code + prose), request prompt = ids[:p] with max_tokens 1 and top-20 logprobs, one config-specific cache_salt:
the prefix cache holds the full 16-token blocks, so each request's forward is the <= 16-token tail = the MK path (T <= 16) when
knob mk=1, the NCCL path when mk=0. Records the reference token's logprob (if in top-20) and the top-1 logprob per position.
  python tfgate.py OUT.json CONFIG(mk=1|mk=0|...) [--n 1024] [--skip 2000000] [--ctx 512]"""
import argparse, json, os, sys, uuid
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates")
from common import post
from bench import corpus_ids

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("config")
ap.add_argument("--n", type=int, default=1024); ap.add_argument("--skip", type=int, default=2000000)
ap.add_argument("--ctx", type=int, default=512)
a = ap.parse_args()
KD = "/data/Jarrel/ergo-nq/serve/build/knobs"
kn = dict(kv.split("=") for kv in a.config.split(",") if kv)
for k, v in kn.items():
    open(os.path.join(KD, k), "w").write(v)
ids = corpus_ids(a.ctx + a.n + 1, a.skip)
salt = uuid.uuid4().hex
rows = []
for p in range(a.ctx, a.ctx + a.n):
    r = post("/v1/completions", {"model": "local", "prompt": ids[:p], "max_tokens": 1, "temperature": 0.0, "logprobs": 20,
                                 "cache_salt": salt, "return_tokens_as_token_ids": True})
    lp = r["choices"][0]["logprobs"]["top_logprobs"][0]
    top = max(lp.values())
    rows.append(dict(p=p, top1=top, ref_lp=lp.get(f"token_id:{ids[p]}"), tops=lp))
for k in kn:
    os.remove(os.path.join(KD, k))
json.dump(dict(config=a.config, ref=ids[a.ctx:a.ctx + a.n], rows=rows), open(a.out, "w"))
print(json.dumps(dict(config=a.config, n=len(rows))))
