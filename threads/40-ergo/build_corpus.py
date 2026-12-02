"""T40 Ergo calibration corpus: public chat / code / reasoning / agent / tool / web text rendered in Ergo's chat
template (chat_template.jinja, jinja2 like transformers), packed into windows of S=2048 tokens.

Run with a python that has pyarrow + tokenizers + jinja2 (e.g. /home/jarrelscy/.venv/bin/python):
    python build_corpus.py --raw /data/Jarrel/ergo-nq/corpus/raw --tok /data/Jarrel/ergo-nq/tok --out /data/Jarrel/ergo-nq/corpus

Output (OUT/):
  tokens.npy int32 [W, S], seg.npy int32 [W, S] (segment = document piece id, -1 = pad), pos.npy int32 [W, S]
  (position within the piece; restarts per piece), split.npy uint8 [W] (0 fit, 1 val), windows.jsonl (per window:
  categories), docs.jsonl (doc id, source, category, n_tokens, split), summary.json.
Val = whole documents (hash of the doc key), never split across fit and val.  Long documents are cut to
MAX_DOC tokens and split across consecutive windows (each piece restarts positions; no cross-window context).
Sources (one HF shard each, public, see fetch_corpus.py); budgets in tokens (fit + val):
"""
import argparse, ast, collections, glob, hashlib, json, os, random, re

import numpy as np

S = 2048
MAX_DOC = 12288
BUDGET = {
    "chat/ultrachat": 450_000, "chat/oasst2": 150_000,
    "code/codefeedback": 350_000, "code/github": 350_000,
    "reason/openthoughts": 600_000, "reason/openr1": 300_000,
    "agent/swe-agent": 650_000, "agent/openhands": 550_000,
    "tool/hermes": 250_000, "web/fineweb-edu": 200_000,
}
N_FIT, N_VAL = 1792, 64


def lit(v):
    """Columns of nested structs sometimes arrive as python-repr strings."""
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except Exception:
            return json.loads(v)
    return v


class Renderer:
    def __init__(self, tokdir):
        import jinja2, jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(f"{tokdir}/tokenizer.json")

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        def raise_exception(m):
            raise jinja2.exceptions.TemplateError(m)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.tpl = env.from_string(open(f"{tokdir}/chat_template.jinja").read())

    def chat(self, messages, tools=None):
        s = self.tpl.render(messages=messages, tools=tools, add_generation_prompt=False)
        return self.tok.encode(s, add_special_tokens=False).ids

    def raw(self, text):
        return [2] + self.tok.encode(text, add_special_tokens=False).ids        # <bos> + text


def strip_none(x):
    if isinstance(x, dict):
        return {k: strip_none(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [strip_none(v) for v in x]
    return x


def pq_rows(path, cols=None):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    for rg in range(f.num_row_groups):
        for r in f.read_row_group(rg, columns=cols).to_pylist():
            yield r


def one(raw, pat):
    g = sorted(glob.glob(f"{raw}/{pat}", recursive=True))
    assert g, pat
    return g[0]


THINK = re.compile(r"<think>(.*?)</think>(.*)", re.S)


def src_ultrachat(raw, R):
    for r in pq_rows(one(raw, "HuggingFaceH4__ultrachat_200k/**/test_sft*.parquet")):
        ms = [{"role": m["role"], "content": m["content"]} for m in lit(r["messages"])]
        yield r["prompt_id"], R.chat(ms)


def src_oasst2(raw, R):
    rows = list(pq_rows(one(raw, "OpenAssistant__oasst2/**/validation*.parquet")))
    by_id = {r["message_id"]: r for r in rows}
    kids = collections.defaultdict(list)
    for r in rows:
        kids[r["parent_id"]].append(r)
    for r in rows:                                      # one thread per leaf: walk to the root
        if kids.get(r["message_id"]) or r["role"] != "assistant" or str(r["deleted"]) == "True":
            continue
        chain = []; c = r
        while c is not None:
            chain.append(c); c = by_id.get(c["parent_id"])
        chain = chain[::-1]
        ms = [{"role": "user" if c["role"] == "prompter" else "assistant", "content": c["text"]} for c in chain]
        yield r["message_id"], R.chat(ms)


def src_codefeedback(raw, R):
    for i, line in enumerate(open(one(raw, "m-a-p__CodeFeedback-Filtered-Instruction/*.jsonl"))):
        d = json.loads(line)
        yield f"cf{i}", R.chat([{"role": "user", "content": d["query"]}, {"role": "assistant", "content": d["answer"]}])


def src_github(raw, R):
    for r in pq_rows(one(raw, "codeparrot__github-code-clean/**/*.parquet"), ["code", "repo_name", "path"]):
        if len(r["code"]) < 400:
            continue
        yield f"{r['repo_name']}/{r['path']}", R.raw(r["code"])


def src_openthoughts(raw, R):
    pat = re.compile(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", re.S)
    for i, r in enumerate(pq_rows(one(raw, "open-thoughts__OpenThoughts-114k/**/*.parquet"))):
        conv = lit(r["conversations"])
        ms = []
        for c in conv:
            if c["from"] == "user":
                ms.append({"role": "user", "content": c["value"]})
            else:
                m = pat.search(c["value"])
                if not m:
                    break
                ms.append({"role": "assistant", "reasoning_content": m.group(1).strip(), "content": m.group(2).strip()})
        if len(ms) >= 2:
            yield f"ot{i}", R.chat(ms)


def src_openr1(raw, R):
    for i, r in enumerate(pq_rows(one(raw, "open-r1__OpenR1-Math-220k/**/*.parquet"))):
        gens = lit(r.get("generations") or [])
        ok = lit(r.get("correctness_math_verify") or [True] * len(gens))
        for g, c in zip(gens, ok):
            m = THINK.search(g or "")
            if c and m:
                yield f"r1{i}", R.chat([{"role": "user", "content": r["problem"]},
                                        {"role": "assistant", "reasoning_content": m.group(1).strip(), "content": m.group(2).strip()}])
                break


def src_swe_agent(raw, R):
    for i, r in enumerate(pq_rows(one(raw, "nebius__SWE-agent-trajectories/**/*.parquet"))):
        traj = lit(r["trajectory"])
        ms = []
        for t in traj:
            role = {"system": "system", "user": "user", "ai": "assistant"}.get(t.get("role"))
            txt = (t.get("system_prompt") if t.get("role") == "system" else t.get("text")) or ""
            if role:
                ms.append({"role": role, "content": txt})
        if len(ms) >= 3:
            yield f"swe{r.get('instance_id', i)}:{i}", R.chat(ms)


def src_openhands(raw, R):
    for i, r in enumerate(pq_rows(one(raw, "SWE-Gym__OpenHands-Sampled-Trajectories/**/*.parquet"))):
        msgs = lit(r["messages"])
        tools = strip_none(lit(r["tools"])) if r.get("tools") else None
        ms = []
        for m in msgs:
            role = m.get("role")
            content = m.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            x = {"role": role, "content": content or ""}
            if role == "assistant" and m.get("tool_calls"):
                x["tool_calls"] = [{"id": c.get("id"), "function": {"name": c["function"]["name"],
                                                                    "arguments": c["function"]["arguments"]}}
                                   for c in lit(m["tool_calls"])]
            if role == "tool":
                x["tool_call_id"] = m.get("tool_call_id")
            if role in ("system", "user", "assistant", "tool"):
                ms.append(x)
        if len(ms) >= 3:
            yield f"oh{r.get('instance_id', i)}:{i}", R.chat(ms, tools)


def src_hermes(raw, R):
    tc = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
    data = json.load(open(one(raw, "NousResearch__hermes-function-calling-v1/func-calling.json")))
    for d in data:
        conv = d["conversations"]
        tools = None; ms = []
        for c in conv:
            v = c["value"]
            if c["from"] == "system":
                m = re.search(r"<tools>(.*?)</tools>", v, re.S)
                if m:
                    try:
                        tl = json.loads(m.group(1).strip())
                    except Exception:
                        try:
                            tl = [json.loads(x) for x in m.group(1).strip().splitlines() if x.strip()]
                        except Exception:
                            tl = None
                    if tl:
                        tools = [t if "function" in t else {"type": "function", "function": t} for t in (tl if isinstance(tl, list) else [tl])]
            elif c["from"] == "human":
                ms.append({"role": "user", "content": v})
            elif c["from"] == "gpt":
                calls = []
                for j in tc.findall(v):
                    try:
                        o = json.loads(j)
                    except Exception:
                        try:
                            o = ast.literal_eval(j)
                        except Exception:
                            continue
                    calls.append({"function": {"name": o.get("name"), "arguments": o.get("arguments", {})}})
                x = {"role": "assistant", "content": tc.sub("", v).strip()}
                if calls:
                    x["tool_calls"] = calls
                ms.append(x)
            elif c["from"] == "tool":
                ms.append({"role": "tool", "content": re.sub(r"</?tool_response>", "", v).strip()})
        if len(ms) >= 2:
            try:
                yield d.get("id", str(len(ms))), R.chat(ms, tools)
            except Exception:
                continue


def src_fineweb(raw, R):
    for r in pq_rows(one(raw, "HuggingFaceFW__fineweb-edu/**/*.parquet"), ["text", "id"]):
        yield r["id"], R.raw(r["text"])


SOURCES = {
    "chat/ultrachat": src_ultrachat, "chat/oasst2": src_oasst2, "code/codefeedback": src_codefeedback,
    "code/github": src_github, "reason/openthoughts": src_openthoughts, "reason/openr1": src_openr1,
    "agent/swe-agent": src_swe_agent, "agent/openhands": src_openhands, "tool/hermes": src_hermes,
    "web/fineweb-edu": src_fineweb,
}


def is_val(key, frac=0.045):
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    return h / 2 ** 32 < frac


def pack(docs, n_windows, rng):
    """docs [(doc_idx, ids)] -> tokens/seg/pos [n_windows, S]; long docs split across consecutive windows."""
    rng.shuffle(docs)
    T = np.zeros((n_windows, S), np.int32); G = np.full((n_windows, S), -1, np.int32); P = np.zeros((n_windows, S), np.int32)
    flat_t, flat_g, flat_p = [], [], []
    w = 0; fill = 0; piece = 0
    piece_doc = []
    stream = []
    for di, ids in docs:
        stream.append((di, ids))
    i = 0; off = 0
    while w < n_windows and i < len(stream):
        di, ids = stream[i]
        take = min(len(ids) - off, S - fill)
        T[w, fill:fill + take] = ids[off:off + take]
        G[w, fill:fill + take] = piece
        P[w, fill:fill + take] = np.arange(take)
        piece_doc.append(di)
        fill += take; off += take; piece += 1
        if off >= len(ids):
            i += 1; off = 0
        if fill == S:
            w += 1; fill = 0
    return T, G, P, w, i, piece_doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/data/Jarrel/ergo-nq/corpus/raw")
    ap.add_argument("--tok", default="/data/Jarrel/ergo-nq/tok")
    ap.add_argument("--out", default="/data/Jarrel/ergo-nq/corpus")
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    R = Renderer(a.tok)
    rng = random.Random(a.seed)
    docs = {0: [], 1: []}
    meta = []
    stats = collections.Counter()
    for cat, fn in SOURCES.items():
        got = 0; n = 0; errs = 0
        it = fn(a.raw, R)
        while got < BUDGET[cat] * 1.05:
            try:
                key, ids = next(it)
            except StopIteration:
                break
            except Exception as e:                           # one malformed record must not kill the build
                errs += 1
                if errs > 200:
                    raise
                continue
            if len(ids) < 32:
                continue
            ids = ids[:MAX_DOC]
            sp = int(is_val(f"{cat}:{key}"))
            di = len(meta)
            meta.append(dict(doc=di, cat=cat, key=str(key)[:200], n=len(ids), split=sp))
            docs[sp].append((di, ids))
            got += len(ids); n += 1
        stats[f"{cat}:tokens"] = got; stats[f"{cat}:docs"] = n; stats[f"{cat}:errors"] = errs
        print(f"{cat}: {n} docs, {got} tokens, {errs} errors", flush=True)
    out = {}
    for sp, nw in ((0, N_FIT), (1, N_VAL)):
        T, G, P, w, used, pdoc = pack(docs[sp], nw, rng)
        print(f"split {sp}: {w}/{nw} windows filled, docs used {used}/{len(docs[sp])}", flush=True)
        assert w == nw, f"not enough tokens for split {sp}: {w} < {nw} windows"
        out[sp] = (T, G, P, pdoc)
    nfp = len(out[0][3])
    G1 = np.where(out[1][1] >= 0, out[1][1] + nfp, -1)                    # val pieces numbered after fit pieces
    T = np.concatenate([out[0][0], out[1][0]]); G = np.concatenate([out[0][1], G1])
    np.save(f"{a.out}/piece_doc.npy", np.array(out[0][3] + out[1][3], np.int32))
    P = np.concatenate([out[0][2], out[1][2]])
    split = np.array([0] * N_FIT + [1] * N_VAL, np.uint8)
    os.makedirs(a.out, exist_ok=True)
    np.save(f"{a.out}/tokens.npy", T); np.save(f"{a.out}/seg.npy", G); np.save(f"{a.out}/pos.npy", P)
    np.save(f"{a.out}/split.npy", split)
    with open(f"{a.out}/docs.jsonl", "w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    json.dump(dict(S=S, n_fit=N_FIT, n_val=N_VAL, budget=BUDGET, max_doc=MAX_DOC, seed=a.seed, stats=stats),
              open(f"{a.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
