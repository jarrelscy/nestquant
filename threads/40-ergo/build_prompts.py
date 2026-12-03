"""T40 local decode traces: prompt pool from public benchmark / dataset prompts (fetch_prompts.py), rendered with Ergo's
chat template + generation prompt with reasoning on ("\\nAssistant<ctrl0><ctrl1>"), tokenized, split by WHOLE dataset into
train (predictor training) and holdout (predictor validation only).

    /home/jarrelscy/.venv/bin/python -I build_prompts.py [--raw R] [--tok T] [--out O]

Output O/:
  prompts.jsonl   one record per prompt: id, source, category, split (train|holdout), n_tok, ids (token ids), meta
  queue.json      decode order (prompt indices): weighted interleave over categories, holdout ~15% of picks
  summary.json    counts / token stats per source
Agent-style prompts are real public trajectories cut right before an assistant turn (the model writes that turn);
tool prompts carry their tool definitions. Prompts longer than MAX_PROMPT tokens are dropped (agent cuts are chosen to fit).
No user data beyond what these public datasets publish; nothing leaves the box.
"""
import argparse, ast, collections, glob, hashlib, json, os, random, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_corpus import Renderer, lit, strip_none, pq_rows, one   # noqa: E402

MAX_PROMPT = 6144
CAT_W = {"agent": 0.30, "code": 0.20, "math": 0.18, "reason": 0.10, "chat": 0.15, "tool": 0.07}
HOLDOUT_FRAC = 0.15
# source -> (category, split, max prompts)
SRC = {
    "math/numina": ("math", "train", 700), "math/gsm8k": ("math", "train", 250),
    "code/codeforces": ("code", "train", 450), "code/magicoder": ("code", "train", 450),
    "code/swebench-lite": ("code", "train", 300),
    "reason/mmlu-pro": ("reason", "train", 500),
    "chat/ultrachat": ("chat", "train", 500), "chat/no_robots": ("chat", "train", 300),
    "agent/openhands": ("agent", "train", 1200),
    "tool/glaive": ("tool", "train", 300), "tool/hermes-single": ("tool", "train", 250),
    # holdout: whole datasets
    "math/math500": ("math", "holdout", 200), "math/aime24": ("math", "holdout", 30),
    "code/humanevalplus": ("code", "holdout", 100), "code/mbpp": ("code", "holdout", 100),
    "reason/arc-challenge": ("reason", "holdout", 150),
    "chat/arena-hard": ("chat", "holdout", 200), "chat/alpaca-eval": ("chat", "holdout", 150),
    "agent/swe-agent": ("agent", "holdout", 300),
    "tool/toolace": ("tool", "holdout", 200),
}


def user(t):
    return [{"role": "user", "content": t}]


def s_numina(raw):
    for i, r in enumerate(pq_rows(one(raw, "AI-MO__NuminaMath-CoT/**/*.parquet"), ["problem", "source"])):
        yield f"numina{i}", user(r["problem"]), None, {"src": r["source"]}


def s_gsm8k(raw):
    for i, r in enumerate(pq_rows(one(raw, "openai__gsm8k/**/*.parquet"), ["question"])):
        yield f"gsm{i}", user(r["question"]), None, {}


def s_codeforces(raw):
    cols = ["id", "title", "description", "input_format", "output_format", "examples", "note", "interaction_format",
            "time_limit", "memory_limit", "rating"]
    for r in pq_rows(one(raw, "open-r1__codeforces/**/*.parquet"), cols):
        if not r.get("description") or r.get("interaction_format"):
            continue
        ex = "".join(f"\n\nExample input:\n{e['input']}\nExample output:\n{e['output']}" for e in (lit(r.get("examples")) or [])[:3])
        t = (f"{r['title']}\n\n{r['description']}\n\nInput\n{r.get('input_format') or ''}\n\nOutput\n{r.get('output_format') or ''}"
             f"{ex}" + (f"\n\nNote\n{r['note']}" if r.get("note") else "") +
             f"\n\nTime limit: {r.get('time_limit')} s, memory limit: {r.get('memory_limit')} MB. "
             f"Write a {random.Random(r['id']).choice(['Python 3', 'C++17'])} solution that reads stdin and writes stdout.")
        yield f"cf{r['id']}", user(t), None, {"rating": r.get("rating")}


def s_magicoder(raw):
    for i, line in enumerate(open(one(raw, "ise-uiuc__Magicoder-OSS-Instruct-75K/*.jsonl"))):
        d = json.loads(line)
        yield f"mc{d.get('index', i)}", user(d["problem"]), None, {"lang": d.get("lang")}


def s_swebench(raw):
    for r in pq_rows(one(raw, "princeton-nlp__SWE-bench_Lite/**/*.parquet"), ["repo", "instance_id", "problem_statement"]):
        t = (f"Repository: {r['repo']}\n\nIssue:\n{r['problem_statement']}\n\nExplain the likely cause of this issue in the "
             f"repository's code and write a patch (unified diff) that fixes it.")
        yield f"swebl:{r['instance_id']}", user(t), None, {}


def s_mmlupro(raw):
    for r in pq_rows(one(raw, "TIGER-Lab__MMLU-Pro/**/*.parquet"), ["question_id", "question", "options", "category"]):
        opts = "\n".join(f"{chr(65 + j)}. {o}" for j, o in enumerate(lit(r["options"])))
        t = f"{r['question']}\n\n{opts}\n\nAnswer with the letter of the correct option."
        yield f"mmlupro{r['question_id']}", user(t), None, {"subject": r["category"]}


def s_ultrachat(raw):
    for r in pq_rows(one(raw, "HuggingFaceH4__ultrachat_200k/**/train_sft*.parquet"), ["prompt", "prompt_id"]):
        yield f"uc{r['prompt_id'][:16]}", user(r["prompt"]), None, {}


def s_norobots(raw):
    for r in pq_rows(one(raw, "HuggingFaceH4__no_robots/**/train-*.parquet"), ["messages", "prompt_id", "category"]):
        ms = []
        for m in lit(r["messages"]):
            if m["role"] == "assistant":
                break
            ms.append({"role": m["role"], "content": m["content"]})
        if ms and ms[-1]["role"] == "user":
            yield f"nr{r['prompt_id'][:16]}", ms, None, {"cat": r["category"]}


def cut_points(ms):
    """indices i such that ms[i] is an assistant turn (prompt = ms[:i])."""
    return [i for i, m in enumerate(ms) if m["role"] == "assistant" and i > 0]


def s_openhands(raw):
    for i, r in enumerate(pq_rows(one(raw, "SWE-Gym__OpenHands-Sampled-Trajectories/**/*.parquet"))):
        tools = strip_none(lit(r["tools"])) if r.get("tools") is not None else None
        ms = []
        for m in lit(r["messages"]):
            role, content = m.get("role"), m.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            x = {"role": role, "content": content or ""}
            if role == "assistant" and m.get("tool_calls"):
                x["tool_calls"] = [{"id": c.get("id"), "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                                   for c in lit(m["tool_calls"])]
            if role == "tool":
                x["tool_call_id"] = m.get("tool_call_id")
            if role in ("system", "user", "assistant", "tool"):
                ms.append(x)
        yield f"oh{r.get('instance_id', i)}:{i}", ms, tools, {"agent_cut": True}


def s_sweagent(raw):
    for i, r in enumerate(pq_rows(one(raw, "nebius__SWE-agent-trajectories/**/*.parquet"), ["instance_id", "trajectory"])):
        ms = []
        for t in lit(r["trajectory"]):
            role = {"system": "system", "user": "user", "ai": "assistant"}.get(t.get("role"))
            txt = (t.get("system_prompt") if t.get("role") == "system" else t.get("text")) or ""
            if role:
                ms.append({"role": role, "content": txt})
        yield f"swe{r['instance_id']}:{i}", ms, None, {"agent_cut": True}


TC = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def hermes_conv(conv):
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
            for j in TC.findall(v):
                try:
                    o = json.loads(j)
                except Exception:
                    try:
                        o = ast.literal_eval(j)
                    except Exception:
                        continue
                calls.append({"function": {"name": o.get("name"), "arguments": o.get("arguments", {})}})
            x = {"role": "assistant", "content": TC.sub("", v).strip()}
            if calls:
                x["tool_calls"] = calls
            ms.append(x)
        elif c["from"] == "tool":
            ms.append({"role": "tool", "content": re.sub(r"</?tool_response>", "", v).strip()})
    return ms, tools


def s_hermes(raw, fname, tag):
    for d in json.load(open(one(raw, f"NousResearch__hermes-function-calling-v1/{fname}"))):
        ms, tools = hermes_conv(d["conversations"])
        if d.get("tools"):
            tl = lit(d["tools"]) if not isinstance(d["tools"], str) else json.loads(d["tools"])
            tools = [t if "function" in t else {"type": "function", "function": t} for t in (tl or [])] or tools
        if tools:
            yield f"{tag}{d['id']}", ms, tools, {"agent_cut": True}


def s_math500(raw):
    for line in open(one(raw, "HuggingFaceH4__MATH-500/*.jsonl")):
        d = json.loads(line)
        yield f"m500:{d['unique_id']}", user(d["problem"]), None, {"subject": d["subject"], "level": d["level"]}


def s_aime(raw):
    for r in pq_rows(one(raw, "Maxwell-Jia__AIME_2024/*.parquet"), ["ID", "Problem"]):
        yield f"aime{r['ID']}", user(r["Problem"]), None, {}


def s_humaneval(raw):
    for line in open(one(raw, "evalplus__humanevalplus/*.jsonl")):
        d = json.loads(line)
        yield d["task_id"], user(f"Complete the following Python function.\n\n```python\n{d['prompt']}```"), None, {}


def s_mbpp(raw):
    for r in pq_rows(one(raw, "google-research-datasets__mbpp/**/*.parquet"), ["task_id", "text", "test_list"]):
        tests = "\n".join(lit(r["test_list"]))
        yield f"mbpp{r['task_id']}", user(f"{r['text']}\nYour code should pass these tests:\n\n{tests}"), None, {}


def s_arc(raw):
    for r in pq_rows(one(raw, "allenai__ai2_arc/**/*.parquet"), ["id", "question", "choices"]):
        ch = lit(r["choices"])
        opts = "\n".join(f"{l}. {t}" for l, t in zip(ch["label"], ch["text"]))
        yield f"arc{r['id']}", user(f"{r['question']}\n\n{opts}\n\nAnswer with the letter of the correct option."), None, {}


def s_arena(raw):
    for line in open(one(raw, "lmarena-ai__arena-hard-auto/**/question.jsonl")):
        d = json.loads(line)
        p = d.get("prompt") or d["turns"][0]["content"]
        yield f"ah{d['uid']}", user(p), None, {"cluster": d.get("cluster")}


def s_alpaca(raw):
    for i, d in enumerate(json.load(open(one(raw, "tatsu-lab__alpaca_eval/alpaca_eval.json")))):
        yield f"ae{i}", user(d["instruction"]), None, {"ds": d.get("dataset")}


def s_toolace(raw):
    for i, d in enumerate(json.load(open(one(raw, "Team-ACE__ToolACE/data.json")))):
        ms = [{"role": "system", "content": d["system"]}]
        for c in d["conversations"]:
            role = {"user": "user", "assistant": "assistant", "tool": "tool"}.get(c["from"])
            if role:
                ms.append({"role": role, "content": c["value"]})
        yield f"tace{i}", ms, None, {"agent_cut": True}


FN = {
    "math/numina": s_numina, "math/gsm8k": s_gsm8k, "code/codeforces": s_codeforces, "code/magicoder": s_magicoder,
    "code/swebench-lite": s_swebench, "reason/mmlu-pro": s_mmlupro, "chat/ultrachat": s_ultrachat,
    "chat/no_robots": s_norobots, "agent/openhands": s_openhands,
    "tool/glaive": lambda raw: s_hermes(raw, "glaive-function-calling-5k.json", "glv"),
    "tool/hermes-single": lambda raw: s_hermes(raw, "func-calling-singleturn.json", "hs"),
    "math/math500": s_math500, "math/aime24": s_aime, "code/humanevalplus": s_humaneval, "code/mbpp": s_mbpp,
    "reason/arc-challenge": s_arc, "chat/arena-hard": s_arena, "chat/alpaca-eval": s_alpaca,
    "agent/swe-agent": s_sweagent, "tool/toolace": s_toolace,
}


def render(R, ms, tools):
    s = R.tpl.render(messages=ms, tools=tools, add_generation_prompt=True)
    assert s.endswith("\nAssistant<ctrl0><ctrl1>"), s[-40:]
    return R.tok.encode(s, add_special_tokens=False).ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/data/Jarrel/ergo-nq/decode/prompts/raw")
    ap.add_argument("--tok", default="/data/Jarrel/ergo-nq/tok")
    ap.add_argument("--out", default="/data/Jarrel/ergo-nq/decode/prompts")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    R = Renderer(a.tok)
    recs = []
    summ = {}
    for name, (cat, split, cap) in SRC.items():
        rng = random.Random(f"{a.seed}:{name}")
        items = list(FN[name](a.raw))
        rng.shuffle(items)
        n = 0; toks = []; drop = 0
        for key, ms, tools, meta in items:
            if n >= cap:
                break
            try:
                if meta.pop("agent_cut", False):
                    cps = cut_points(ms)
                    if not cps:
                        drop += 1; continue
                    rng.shuffle(cps)
                    ids = None
                    for c in cps[:6]:                       # a random assistant turn whose prefix fits
                        x = render(R, ms[:c], tools)
                        if len(x) <= MAX_PROMPT:
                            ids, meta["cut_turn"], meta["n_turns"] = x, c, len(ms)
                            break
                    if ids is None:
                        drop += 1; continue
                else:
                    ids = render(R, ms, tools)
                    if len(ids) > MAX_PROMPT:
                        drop += 1; continue
            except Exception:
                drop += 1; continue
            recs.append(dict(id=f"{name}:{key}", source=name, category=cat, split=split, n_tok=len(ids), ids=ids, meta=meta))
            toks.append(len(ids)); n += 1
        summ[name] = dict(category=cat, split=split, n=n, dropped=drop, tok_mean=float(np.mean(toks)) if toks else 0,
                          tok_p50=float(np.median(toks)) if toks else 0, tok_max=int(max(toks)) if toks else 0)
        print(name, summ[name], flush=True)
    # dedup ids (exact token sequences)
    seen = set(); out = []
    for r in recs:
        h = hashlib.sha1(np.asarray(r["ids"], np.int32).tobytes()).hexdigest()
        if h not in seen:
            seen.add(h); out.append(r)
    recs = out
    # queue: weighted interleave over (split, category), round-robin over sources inside a category
    rng = random.Random(a.seed)
    pools = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, r in enumerate(recs):
        pools[(r["split"], r["category"])][r["source"]].append(i)
    for p in pools.values():
        for v in p.values():
            rng.shuffle(v)
    queue = []
    rr = collections.Counter()
    while True:
        split = "holdout" if rng.random() < HOLDOUT_FRAC else "train"
        live = [c for c in CAT_W if any(pools[(split, c)].values())]
        if not live:
            other = "train" if split == "holdout" else "holdout"
            if not any(any(pools[(other, c)].values()) for c in CAT_W):
                break
            continue
        c = rng.choices(live, weights=[CAT_W[x] for x in live])[0]
        srcs = sorted(s for s, v in pools[(split, c)].items() if v)
        s = srcs[rr[(split, c)] % len(srcs)]; rr[(split, c)] += 1
        queue.append(pools[(split, c)][s].pop())
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/prompts.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(queue, open(f"{a.out}/queue.json", "w"))
    tot = collections.Counter(); ntok = collections.Counter()
    for r in recs:
        tot[(r["split"], r["category"])] += 1; ntok[(r["split"], r["category"])] += r["n_tok"]
    first = collections.Counter(recs[i]["split"] for i in queue[:1000])
    summ["_total"] = dict(n=len(recs), by_split_cat={f"{k[0]}/{k[1]}": [tot[k], ntok[k]] for k in sorted(tot)},
                          queue_first1000_split=dict(first), max_prompt=MAX_PROMPT, cat_w=CAT_W, holdout_frac=HOLDOUT_FRAC)
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps(summ["_total"], indent=1))


if __name__ == "__main__":
    main()
