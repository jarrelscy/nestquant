"""Prefix-cache gate (correctness + effectiveness + DSpark acceptance after a hit) for the Ergo NQ server.

  python pcache_gate.py [--len 49152] [--skip 4200000] [--turns 8] [--out pcache.json]

A  correctness: one long raw-token prompt P (--len), greedy 64 tokens with per-token logprobs:
     cold1 / cold2 (fresh cache_salt each: repeat floor), warm_mid (cache P[:mid] first, mid not block aligned, then P:
     suffix >= 2048 -> LMPFW window starting at num_computed_tokens > 0), warm_small (cache P[:len-1000], then P: suffix
     < 2048 -> live hot-set path). Pass = same greedy tokens as cold1 and max |dlogprob| within the cold1/cold2 floor
     (+ 1e-3 slack); the server log 'done:' lines show the LMPFW start (= cached tokens).
B  effectiveness: tb4-like chat loop (system + growing history; user turns of 0.5-8K tokens of corpus text, assistant
     replies of 96 tokens appended verbatim) up to ~--maxtok tokens: per-turn TTFT, prompt tokens, cached tokens
     (usage.prompt_tokens_details when given) and the /metrics prefix-cache counters; template check = longest common
     prefix of turn n's rendered prompt (+ its reply) with turn n+1's (/tokenize with messages).
C  DSpark acceptance (spec_decode counters in /metrics) for a 256-token greedy continuation cold vs after a hit.
"""
import argparse, json, random, re, time, urllib.request
import numpy as np
from common import post, URL, key


def corpus_ids(n, skip=0):
    t = np.load("/data/Jarrel/ergo-nq/corpus/tokens.npy", mmap_mode="r")
    out = []
    for w in range(t.shape[0]):
        out.extend(int(x) for x in t[w] if x > 3)
        if len(out) >= n + skip:
            break
    return out[skip:skip + n]


def metrics():
    req = urllib.request.Request(URL + "/metrics", headers={"Authorization": f"Bearer {key()}"})
    txt = urllib.request.urlopen(req, timeout=60).read().decode()
    m = {}
    for ln in txt.splitlines():
        if ln.startswith("#"):
            continue
        mm = re.match(r'^(vllm:[a-z_]*(?:prefix_cache|spec_decode)[a-z_]*)(\{[^}]*\})?\s+([0-9.eE+-]+)$', ln)
        if mm:
            k = mm.group(1) + (re.sub(r'model_name="[^"]*",?|engine="[^"]*",?', "", mm.group(2) or "").replace("{}", ""))
            m[k] = m.get(k, 0.0) + float(mm.group(3))
    return m


def mdelta(a, b):
    return {k: round(b[k] - a.get(k, 0.0), 3) for k in b if b[k] - a.get(k, 0.0)}


def gen(prompt, salt, n=64, ret_logprobs=True):
    body = {"model": "local", "prompt": prompt, "max_tokens": n, "temperature": 0.0, "ignore_eos": True}
    if ret_logprobs:
        body["logprobs"] = 1
    if salt:
        body["cache_salt"] = salt
    t = time.time(); r = post("/v1/completions", body); dt = time.time() - t
    c = r["choices"][0]; lp = c.get("logprobs") or {}
    return dict(text=c["text"], toks=lp.get("tokens"), lps=lp.get("token_logprobs"), t=dt, usage=r.get("usage"))


def cmp(a, b):
    same = a["toks"] == b["toks"]
    n = min(len(a["lps"]), len(b["lps"]))
    d = [abs(x - y) for x, y in zip(a["lps"][:n], b["lps"][:n]) if x is not None and y is not None]
    fd = next((i for i in range(n) if a["toks"][i] != b["toks"][i]), None)
    return dict(same_tokens=same, first_tok_diff=fd, max_dlp=max(d) if d else None, mean_dlp=float(np.mean(d)) if d else None)


def part_a(a, res):
    P = corpus_ids(a.len, a.skip); tag = f"{random.getrandbits(32):08x}"
    mid = int(a.len * 0.73) | 1                                  # not block aligned; suffix >= 2048
    out = {}
    out["cold1"] = gen(P, f"c1-{tag}"); out["cold2"] = gen(P, f"c2-{tag}")
    gen(P[:mid], f"wm-{tag}", n=1, ret_logprobs=False); out["warm_mid"] = gen(P, f"wm-{tag}")
    gen(P[:a.len - 1000], f"ws-{tag}", n=1, ret_logprobs=False); out["warm_small"] = gen(P, f"ws-{tag}")
    out["warm_full"] = gen(P, f"c1-{tag}")                       # whole prompt cached (only the last block recomputed)
    floor = cmp(out["cold1"], out["cold2"])
    rep = dict(len=a.len, mid=mid, floor=floor, times={k: round(v["t"], 2) for k, v in out.items()})
    ok = True
    for k in ("warm_mid", "warm_small", "warm_full"):
        c = cmp(out["cold1"], out[k]); rep[k] = c
        tol = (floor["max_dlp"] or 0.0) + 1e-3
        c["pass"] = bool(c["same_tokens"] and (c["max_dlp"] or 0.0) <= tol)
        ok &= c["pass"]
    rep["pass"] = ok
    res["A"] = rep
    print("A", json.dumps(rep), flush=True)


def detok(ids):
    return post("/detokenize", {"model": "local", "tokens": ids})["prompt"]


def tok_msgs(msgs):
    return post("/tokenize", {"model": "local", "messages": msgs, "add_generation_prompt": True})["tokens"]


def part_b(a, res):
    rng = random.Random(7); skip = a.skip + a.len + 100000
    sizes = [512, 6000, 1500, 8000, 3000, 700, 5000, 2500, 8000, 1200][:a.turns]
    msgs = [{"role": "system", "content": "You are a coding agent working in a Linux terminal. Be concise."}]
    turns = []; prev = None; m0 = metrics()
    for i, n in enumerate(sizes):
        txt = detok(corpus_ids(n, skip)); skip += n + 1000
        msgs.append({"role": "user", "content": f"Turn {i}: here is more of the file, summarise what changed.\n" + txt})
        toks = tok_msgs(msgs)
        lcp = None
        if prev is not None:
            lcp = next((j for j in range(min(len(prev), len(toks))) if prev[j] != toks[j]), min(len(prev), len(toks)))
        mb = metrics(); t = time.time()
        body = {"model": "local", "messages": msgs, "max_tokens": 96, "temperature": 0.0, "stream": True,
                "stream_options": {"include_usage": True}}
        r = post("/v1/chat/completions", body, stream=True); t1 = None; reply = []; usage = None
        for raw in r:
            ln = raw.decode().strip()
            if not ln.startswith("data:") or ln.endswith("[DONE]"):
                continue
            d = json.loads(ln[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                dl = c.get("delta") or {}
                piece = dl.get("content") or ""
                if (piece or dl.get("reasoning_content") or dl.get("reasoning")) and t1 is None:
                    t1 = time.time()
                reply.append(piece)
        ttft = (t1 or time.time()) - t
        md = mdelta(mb, metrics())
        msgs.append({"role": "assistant", "content": "".join(reply)})
        after = tok_msgs(msgs[:-1] + [msgs[-1]])            # this turn's prompt + reply as the next turn will render it
        prev = after
        tr = dict(turn=i, new_user_tok=n, prompt_tok=len(toks), ttft=round(ttft, 2),
                  cached=(usage or {}).get("prompt_tokens_details", {}) and usage["prompt_tokens_details"].get("cached_tokens"),
                  lcp_prev=lcp, metrics=md)
        turns.append(tr); print("B", json.dumps(tr), flush=True)
    res["B"] = dict(turns=turns, metrics_total=mdelta(m0, metrics()))


def part_c(a, res):
    P = corpus_ids(32768, a.skip + 2000000); tag = f"{random.getrandbits(32):08x}"
    m0 = metrics(); c = gen(P, f"dc-{tag}", n=256); m1 = metrics()
    w = gen(P, f"dc-{tag}", n=256); m2 = metrics()
    acc = lambda d: {k: v for k, v in d.items() if "spec_decode" in k}
    res["C"] = dict(cold=acc(mdelta(m0, m1)), warm=acc(mdelta(m1, m2)), same_tokens=c["toks"] == w["toks"],
                    t_cold=round(c["t"], 2), t_warm=round(w["t"], 2))
    print("C", json.dumps(res["C"]), flush=True)


def part_d(a, res):
    """Anthropic /v1/messages multi-turn (Claude Code style): the system prompt ends in a changing
    <total_tokens>N tokens left</total_tokens> line each turn; with the serving.py fix the prefix still matches."""
    skip = a.skip + a.len + 400000; sysp = "You are Claude Code, an interactive CLI agent. Follow the user's instructions.\n" + \
        detok(corpus_ids(3000, skip)); skip += 4000
    msgs = []; turns = []; left = 180000
    for i, n in enumerate([4000, 1500, 3000, 800, 2500, 1200][:max(3, a.turns - 2)]):
        msgs.append({"role": "user", "content": detok(corpus_ids(n, skip))}); skip += n + 500
        body = {"model": "local", "max_tokens": 48, "temperature": 0.0,
                "system": sysp + f"\n<total_tokens>{left} tokens left</total_tokens>", "messages": msgs}
        mb = metrics(); t = time.time(); r = post("/v1/messages", body); dt = time.time() - t; md = mdelta(mb, metrics())
        txt = "".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
        msgs.append({"role": "assistant", "content": txt or "ok"})
        q = sum(v for k, v in md.items() if "prefix_cache_queries" in k); h = sum(v for k, v in md.items() if "prefix_cache_hits" in k)
        u = r.get("usage", {})
        tr = dict(turn=i, t=round(dt, 2), input_tokens=u.get("input_tokens"), cache_read=u.get("cache_read_input_tokens"),
                  hit_rate=round(h / q, 3) if q else None, metrics=md)
        turns.append(tr); print("D", json.dumps(tr), flush=True)
        left -= 7000
    res["D"] = dict(turns=turns)


def part_e(a, res):
    """/v1/messages robustness: (1) past assistant thinking renders in the history (count_tokens with vs without a
    thinking block), (2) an image block in a user turn and in a tool_result does not 400 (adapter placeholder)."""
    import base64
    png = base64.b64encode(bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                                         "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")).decode()
    out = {}
    base = [{"role": "user", "content": "What is 2+2?"}]
    for name, asst in (("no_thinking", [{"type": "text", "text": "4"}]),
                       ("thinking", [{"type": "thinking", "thinking": "Adding two and two gives four.", "signature": "x"},
                                     {"type": "text", "text": "4"}])):
        try:
            r = post("/v1/messages/count_tokens", {"model": "local", "messages": base + [{"role": "assistant", "content": asst},
                                                                                       {"role": "user", "content": "And 3+3?"}]})
            out[name] = r.get("input_tokens")
        except Exception as ex:
            out[name] = repr(ex)[:200]
    out["thinking_renders"] = isinstance(out.get("thinking"), int) and isinstance(out.get("no_thinking"), int) and \
        out["thinking"] > out["no_thinking"]
    img_user = {"role": "user", "content": [{"type": "text", "text": "Describe this image."},
                                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}]}
    tool_hist = [{"role": "user", "content": "Read the screenshot."},
                 {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/x.png"}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                               "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}]}]}]
    tools = [{"name": "Read", "description": "read a file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}}}]
    for name, body in (("image_user", {"messages": [img_user]}), ("image_tool_result", {"messages": tool_hist, "tools": tools})):
        try:
            r = post("/v1/messages", dict(body, model="local", max_tokens=32, temperature=0.0))
            out[name] = "ok: " + "".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")[:80]
        except Exception as ex:
            msg = getattr(ex, "read", lambda: b"")()
            out[name] = "ERROR " + repr(ex)[:80] + " " + (msg.decode()[:200] if msg else "")
    res["E"] = out; print("E", json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--len", type=int, default=49152); ap.add_argument("--skip", type=int, default=4200000)
    ap.add_argument("--turns", type=int, default=8); ap.add_argument("--out", default="")
    ap.add_argument("--parts", default="E,A,B,C,D")
    a = ap.parse_args(); res = {}
    for p in a.parts.split(","):
        try:
            dict(A=part_a, B=part_b, C=part_c, D=part_d, E=part_e)[p](a, res)
        except Exception as ex:                     # keep going: one broken part must not hide the others
            import traceback; res[p] = dict(error=repr(ex)); print(p, "ERROR", repr(ex), flush=True); traceback.print_exc()
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
