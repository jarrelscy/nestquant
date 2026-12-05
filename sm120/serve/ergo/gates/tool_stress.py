"""Claude-Code-style tool-call stress through /v1/messages: a coding task with Bash / Read / Write / Edit / Grep tools, the
client answers every tool_use with a canned tool_result, until --calls tool calls were made. Fails on any HTTP error,
any tool_use whose input is not a JSON object with the tool's required keys, or a turn with neither text nor tool_use.
Auth: Bearer and x-api-key are both exercised.

  python tool_stress.py [--calls 20]
"""
import argparse, json, time, urllib.request, urllib.error
from common import URL, key

TOOLS = [
    {"name": "Bash", "description": "Run a shell command and return stdout/stderr.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}, "description": {"type": "string"}},
                      "required": ["command"]}},
    {"name": "Read", "description": "Read a file from disk.",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "offset": {"type": "integer"},
                                                        "limit": {"type": "integer"}}, "required": ["file_path"]}},
    {"name": "Write", "description": "Write a file to disk.",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["file_path", "content"]}},
    {"name": "Edit", "description": "Replace old_string with new_string in a file.",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"},
                                                        "new_string": {"type": "string"}},
                      "required": ["file_path", "old_string", "new_string"]}},
    {"name": "Grep", "description": "Search files for a regex.",
     "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                      "required": ["pattern"]}},
]
REQ = {t["name"]: t["input_schema"]["required"] for t in TOOLS}
SYSTEM = ("You are Claude Code, an interactive CLI agent for software engineering tasks. Use the tools to inspect and "
          "modify the repository. Work step by step: one or a few tool calls per turn, read results, continue.")
TASK = ("In /app there is a Python project with a failing test in tests/test_math.py (an off-by-one in src/mathx.py "
        "function `triangular`). Find the bug with the tools, fix it, and run the tests with pytest until they pass. "
        "Then add a docstring to `triangular` and run the tests again.")


def fake_result(name, inp, i):
    if name == "Bash":
        c = inp.get("command", "")
        if "pytest" in c:
            return "1 failed, 4 passed in 0.12s\nFAILED tests/test_math.py::test_triangular - assert 10 == 15" if i < 12 \
                else "5 passed in 0.10s"
        return f"$ {c}\nsrc/  tests/  pyproject.toml  README.md"
    if name == "Read":
        return ('def triangular(n):\n    """"""\n    return sum(range(n))\n\n\ndef square(n):\n    return n * n\n'
                if "mathx" in inp.get("file_path", "") else
                "from src.mathx import triangular\n\ndef test_triangular():\n    assert triangular(5) == 15\n")
    if name == "Grep":
        return "src/mathx.py:1:def triangular(n):"
    return "OK"


def call(body, auth):
    hdr = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    if auth == "bearer":
        hdr["Authorization"] = f"Bearer {key()}"
    else:
        hdr["x-api-key"] = key()
    req = urllib.request.Request(URL + "/v1/messages", data=json.dumps(body).encode(), headers=hdr)
    return json.load(urllib.request.urlopen(req, timeout=1800))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--calls", type=int, default=20); ap.add_argument("--max_turns", type=int, default=40)
    a = ap.parse_args()
    msgs = [{"role": "user", "content": TASK}]
    ncalls, errors, turns, t0 = 0, [], 0, time.time()
    byname = {}
    while ncalls < a.calls and turns < a.max_turns:
        turns += 1
        auth = "bearer" if turns % 2 else "x-api-key"
        body = {"model": "local", "max_tokens": 4096, "temperature": 1.0, "system": SYSTEM + f"\n<total_tokens>{200000 - turns * 3000} tokens left</total_tokens>",
                "messages": msgs, "tools": TOOLS}
        try:
            t = time.time(); r = call(body, auth); dt = time.time() - t
        except urllib.error.HTTPError as ex:
            errors.append(f"turn {turns} HTTP {ex.code}: {ex.read().decode()[:300]}"); break
        content = r.get("content", [])
        uses = [c for c in content if c.get("type") == "tool_use"]
        texts = [c for c in content if c.get("type") == "text" and c.get("text", "").strip()]
        if not uses and not texts:
            errors.append(f"turn {turns}: empty content, stop_reason {r.get('stop_reason')}")
        for u in uses:
            inp = u.get("input")
            if not isinstance(inp, dict):
                errors.append(f"turn {turns}: tool_use input not an object: {str(inp)[:200]}")
            elif u.get("name") not in REQ:
                errors.append(f"turn {turns}: unknown tool {u.get('name')}")
            elif any(k not in inp for k in REQ[u["name"]]):
                errors.append(f"turn {turns}: {u['name']} missing required keys: {inp}")
            byname[u.get("name")] = byname.get(u.get("name"), 0) + 1
        print(json.dumps(dict(turn=turns, auth=auth, t=round(dt, 2), stop=r.get("stop_reason"), tool_uses=[u.get("name") for u in uses],
                              text=(texts[0]["text"][:80] if texts else ""), usage=r.get("usage"))), flush=True)
        msgs.append({"role": "assistant", "content": content})
        if not uses:
            msgs.append({"role": "user", "content": "Continue: run the tests again and keep going until they pass, then add the docstring."})
            continue
        res = []
        for u in uses:
            ncalls += 1
            res.append({"type": "tool_result", "tool_use_id": u["id"], "content": fake_result(u.get("name"), u.get("input") or {}, ncalls)})
        msgs.append({"role": "user", "content": res})
    out = dict(tool_calls=ncalls, turns=turns, by_tool=byname, errors=errors, wall_s=round(time.time() - t0, 1),
               PASS=(not errors and ncalls >= a.calls))
    print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
