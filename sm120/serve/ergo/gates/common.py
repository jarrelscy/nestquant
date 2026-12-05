"""shared helpers for the Ergo NQ serve gates (stdlib only: run with any python3)."""
import json, os, time, urllib.request

URL = os.environ.get("ERGO_URL", "http://localhost:8001")


def key():
    k = os.environ.get("VLLM_API_KEY")
    if k:
        return k
    for f, pre in (("/home/jarrelscy/homeassistant/.env", "VLLM_API_KEY="), ("/home/jarrelscy/.bashrc", "export VLLM_API_KEY=")):
        try:
            for line in open(f):
                if line.startswith(pre):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
        except OSError:
            pass
    return ""


def post(path, body, timeout=7200, stream=False):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=timeout)
    return r if stream else json.load(r)


def tokenize(text):
    return post("/tokenize", {"model": "local", "prompt": text, "add_special_tokens": False})["tokens"]


def stream_completion(body, timeout=7200):
    """-> (ttft s, decode s, n completion tokens, text); body is a /v1/completions or /v1/chat/completions request"""
    path = "/v1/chat/completions" if "messages" in body else "/v1/completions"
    body = dict(body, stream=True, stream_options={"include_usage": True})
    t0 = time.time(); t1 = None; n = 0; txt = []
    r = post(path, body, timeout, stream=True)
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            n = d["usage"]["completion_tokens"]
        for c in d.get("choices", []):
            piece = c.get("text") or (c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("reasoning_content") \
                or (c.get("delta") or {}).get("reasoning") or ""
            if piece and t1 is None:
                t1 = time.time()
            txt.append(piece)
    t2 = time.time(); t1 = t1 or t2
    return t1 - t0, t2 - t1, n, "".join(txt)
