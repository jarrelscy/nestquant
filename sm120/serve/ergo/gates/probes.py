"""Coherence / format probes: short factual, arithmetic, code, a tool call (ergo tool parser), reasoning split."""
import json
from common import post

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def chat(msg, **kw):
    return post("/v1/chat/completions", dict({"model": "local", "messages": [{"role": "user", "content": msg}],
                                              "max_tokens": 4096, "temperature": 0.0}, **kw))


def main():
    for q, want in (("What is the capital of France? One word.", "Paris"), ("What is 17 * 23? Number only.", "391")):
        m = chat(q)["choices"][0]["message"]
        print(json.dumps(dict(q=q, ok=want in (m.get("content") or ""), content=(m.get("content") or "")[:200],
                              reasoning_chars=len(m.get("reasoning_content") or m.get("reasoning") or ""))))
    m = chat("Write a Python function is_prime(n) and nothing else.")["choices"][0]["message"]
    print(json.dumps(dict(q="code", content=(m.get("content") or "")[:400])))
    m = chat("What's the weather in Melbourne right now?", tools=TOOLS)["choices"][0]["message"]
    tc = m.get("tool_calls") or []
    print(json.dumps(dict(q="tool", ok=bool(tc) and tc[0]["function"]["name"] == "get_weather",
                          tool_calls=tc, content=(m.get("content") or "")[:200])))


if __name__ == "__main__":
    main()
