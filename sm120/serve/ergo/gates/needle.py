"""Needle in a haystack through the chat API: calibration-corpus raw text (decoded by the server's own tokenizer) up to
~L tokens, a needle sentence at depth D, question at the end. PASS if the answer contains the secret.

  python needle.py --len 1000000 --depth 0.5
"""
import argparse, json, random, time
import numpy as np
from common import post, stream_completion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--len", type=int, default=1000000); ap.add_argument("--depth", type=float, default=0.5)
    a = ap.parse_args()
    t = np.load("/data/Jarrel/ergo-nq/corpus/tokens.npy", mmap_mode="r")
    ids = []
    for w in range(t.shape[0]):
        ids.extend(int(x) for x in t[w] if x > 3)
        if len(ids) >= a.len:
            break
    hay = post("/detokenize", {"model": "local", "tokens": ids[:a.len - 400]})["prompt"]
    secret = f"{random.Random(a.len).randint(100000, 999999)}"
    needle = f"\n\nIMPORTANT: the secret vault code is {secret}. Remember it.\n\n"
    cut = int(len(hay) * a.depth); doc = hay[:cut] + needle + hay[cut:]
    q = doc + "\n\nWhat is the secret vault code mentioned in the text above? Answer with the number only."
    ttft, dt, n, txt = stream_completion({"model": "local", "messages": [{"role": "user", "content": q}],
                                          "max_tokens": 2048, "temperature": 0.0}, timeout=14400)
    r = dict(len=a.len, depth=a.depth, secret=secret, pass_=secret in txt, ttft=ttft, prefill_tok_s=a.len / ttft,
             answer=txt[-300:])
    print(json.dumps(r), flush=True)
    # decode speed at this depth: same document (prefix-cache hit), 256 forced tokens
    q2 = doc + "\n\nSummarise the text above in detail."
    t2, dt, n, _ = stream_completion({"model": "local", "messages": [{"role": "user", "content": q2}],
                                      "max_tokens": 256, "temperature": 0.0, "ignore_eos": True}, timeout=14400)
    r.update(depth_ttft=t2, depth_decode_tok_s=(n - 1) / dt if dt > 0 else None)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
