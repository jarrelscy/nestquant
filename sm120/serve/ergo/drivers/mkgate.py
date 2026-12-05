"""Exact in-boot MK gate (server booted eager with ERGO_MK_TOGGLE=1, static hot set, NQ_DET): knob mk=1 / mk=0 toggles the
decode megakernel path vs the NCCL path between requests. Per prompt (cache_salt each request = same prefill path):
mk=1 twice (determinism), mk=0 once; compare greedy tokens + top-1 logprobs. Writes JSON to argv[1]."""
import json, sys, uuid
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates")
from common import post
from greedy_dump import P

K = "/data/Jarrel/ergo-nq/serve/build/knobs/mk"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256


def run(p):
    r = post("/v1/chat/completions", {"model": "local", "messages": [{"role": "user", "content": p}], "max_tokens": N,
                                      "temperature": 0.0, "logprobs": True, "top_logprobs": 2, "ignore_eos": True,
                                      "cache_salt": uuid.uuid4().hex})
    return [[t["token"], [(c["token"], c["logprob"]) for c in t["top_logprobs"]]] for t in r["choices"][0]["logprobs"]["content"]]


res = {}
for mk in ("1", "1", "0"):
    open(K, "w").write(mk)
    res.setdefault(mk, []).append([run(p) for p in P])
open(K, "w").write("1")
on_a, on_b, off = res["1"][0], res["1"][1], res["0"][0]
out = {"mk_repeat_identical": on_a == on_b, "prompts": []}
for i, (x, y) in enumerate(zip(on_a, off)):
    d = next((j for j, (u, v) in enumerate(zip(x, y)) if u[0] != v[0]), None)
    lim = d if d is not None else len(x)
    dl = [abs(x[j][1][0][1] - y[j][1][0][1]) for j in range(lim)]
    marg = (x[d][1][0][1] - x[d][1][1][1]) if d is not None else None
    out["prompts"].append(dict(first_div=d, margin_at_div=marg, max_dlp_before=max(dl) if dl else 0.0,
                               mean_dlp_before=sum(dl) / len(dl) if dl else 0.0, bit_identical=x == y))
json.dump(dict(out, raw=res), open(sys.argv[1], "w"))
print(json.dumps(out))
