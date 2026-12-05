"""Component split of the in-boot MK gate (eager, ERGO_MK_TOGGLE=1): configs of knobs mk / mk_route / mk_shovl; each vs the
NCCL path (mk=0). 5 prompts x N tok, cache_salt per request. argv: out.json N"""
import json, sys, uuid, os
sys.path.insert(0, "/data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates")
from common import post
from greedy_dump import P
KD = "/data/Jarrel/ergo-nq/serve/build/knobs"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
CFG = [("nccl", dict(mk=0)), ("mk_all", dict(mk=1)), ("mk_all_rep", dict(mk=1)), ("mk_noshovl", dict(mk=1, mk_shovl=0)),
       ("mk_noroute", dict(mk=1, mk_route=0)), ("mk_fin_only", dict(mk=1, mk_shovl=0, mk_route=0))]


def run(p):
    r = post("/v1/chat/completions", {"model": "local", "messages": [{"role": "user", "content": p}], "max_tokens": N,
                                      "temperature": 0.0, "logprobs": True, "top_logprobs": 2, "ignore_eos": True,
                                      "cache_salt": uuid.uuid4().hex})
    return [[t["token"], [(c["token"], c["logprob"]) for c in t["top_logprobs"]]] for t in r["choices"][0]["logprobs"]["content"]]


res = {}
for name, kn in CFG:
    for k in ("mk", "mk_route", "mk_shovl"):
        open(os.path.join(KD, k), "w").write(str(kn.get(k, 1)))
    res[name] = [run(p) for p in P]
for k in ("mk", "mk_route", "mk_shovl"):
    os.remove(os.path.join(KD, k))
ref = res["nccl"]; summ = {}
for name in res:
    if name == "nccl":
        continue
    rows = []
    for x, y in zip(res[name], ref):
        d = next((j for j, (u, v) in enumerate(zip(x, y)) if u[0] != v[0]), None)
        lim = d if d is not None else len(x)
        dl = [abs(x[j][1][0][1] - y[j][1][0][1]) for j in range(lim)]
        rows.append(dict(div=d, margin=(y[d][1][0][1] - y[d][1][1][1]) if d is not None else None,
                         mean_dlp=round(sum(dl) / max(len(dl), 1), 5), identical=x == y))
    summ[name] = rows
summ["mk_repeat_identical"] = res["mk_all"] == res["mk_all_rep"]
json.dump(dict(summary=summ, raw=res), open(sys.argv[1], "w"))
for k, v in summ.items():
    print(k, v if isinstance(v, bool) else [(r["div"], None if r["margin"] is None else round(r["margin"], 3), r["mean_dlp"]) for r in v])
