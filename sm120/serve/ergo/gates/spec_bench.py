"""DSpark bench: per prompt kind (code, prose) x temperature, decode tok/s and acceptance length from /metrics deltas.
  python spec_bench.py [--n 1024] [--temps 0,1] [--long 0] [--out f.json]"""
import argparse, json, re, urllib.request
from common import URL, key, stream_completion
from bench import SHORT, corpus_ids


def metrics():
    t = urllib.request.urlopen(urllib.request.Request(URL + "/metrics", headers={"Authorization": f"Bearer {key()}"})).read().decode()
    g = lambda n: sum(float(m) for m in re.findall(rf"^{n}(?:{{[^}}]*}})? ([0-9.e+]+)$", t, re.M))
    return g("vllm:spec_decode_num_accepted_tokens_total"), g("vllm:spec_decode_num_drafts_total"), g("vllm:spec_decode_num_draft_tokens_total")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1024); ap.add_argument("--temps", default="0,1")
    ap.add_argument("--long", type=int, default=0); ap.add_argument("--out", default="")
    a = ap.parse_args(); res = []
    for temp in map(float, a.temps.split(",")):
        for name, p in SHORT.items():
            m0 = metrics()
            if a.long:
                body = {"model": "local", "prompt": corpus_ids(a.long, 2000000) + [], "max_tokens": a.n, "temperature": temp, "ignore_eos": True}
            else:
                body = {"model": "local", "messages": [{"role": "user", "content": p}], "max_tokens": a.n, "temperature": temp, "ignore_eos": True}
            ttft, dt, n, _ = stream_completion(body)
            m1 = metrics(); acc, nd = m1[0] - m0[0], m1[1] - m0[1]
            r = dict(kind=name if not a.long else f"long{a.long}", temp=temp, tokens=n, tok_s=(n - 1) / dt, ttft=ttft,
                     accept_len=(acc / nd + 1) if nd else None, drafts=nd)
            res.append(r); print(json.dumps(r), flush=True)
            if a.long:
                break
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
