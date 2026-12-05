"""Summarise a vLLM torch-profiler trace (one rank): GPU kernel time by name, per decode step.
python profsum.py TRACE.json [--top 30]. Steps = count of the per-step marker kernel (heuristic: most frequent count / 63 layers)."""
import json, sys, argparse, collections, re

ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--top", type=int, default=30)
ap.add_argument("--layers", type=int, default=63)
ap.add_argument("--decode_only", type=int, default=1)   # drop everything up to the last prefill-only kernel (RS f32 / AllGather)
a = ap.parse_args()
ev = json.load(open(a.trace))["traceEvents"]
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
k.sort(key=lambda e: e["ts"])
if a.decode_only:
    pf = [e["ts"] + e["dur"] for e in k if "ReduceScatter_f32" in e["name"]]
    if pf:
        cut = max(pf); k = [e for e in k if e["ts"] > cut]
        print(f"decode-only window: dropped kernels before {cut - min(e['ts'] for e in k) if k else 0:.0f} us offset")
if not k:
    sys.exit("no kernels")
t0, t1 = k[0]["ts"], max(e["ts"] + e["dur"] for e in k)
byn = collections.defaultdict(lambda: [0, 0.0])
streams = collections.defaultdict(float)
for e in k:
    n = re.sub(r"<.*", "", e["name"])[:90]
    byn[n][0] += 1; byn[n][1] += e["dur"]; streams[e.get("args", {}).get("stream", "?")] += e["dur"]
tot = sum(v[1] for v in byn.values())
# steps: the cuda-graph launches show as many kernels; use the most common count that is a multiple of the layer count
cnts = collections.Counter(v[0] for v in byn.values())
mul = [c for c in sorted(cnts, key=lambda c: -cnts[c]) if c % a.layers == 0]
steps = (mul[0] // a.layers) if mul else 1
mr = [v[0] for n, v in byn.items() if "mk_route" in n or n.startswith("void mk_fin")]
if mr: steps = max(1, max(mr) // a.layers)
print(f"window {1e-3*(t1-t0):.1f} ms, kernel time {1e-3*tot:.1f} ms, est steps {steps} -> {1e-3*tot/steps:.2f} ms kernel/step,"
      f" {1e-3*(t1-t0)/steps:.2f} ms wall/step; streams " + " ".join(f"{s}:{1e-3*v:.0f}ms" for s, v in streams.items()))
iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in k); busy = 0.0; cs, ce = iv[0]
gaps = []
for a0, a1 in iv[1:]:
    if a0 > ce:
        busy += ce - cs; gaps.append(a0 - ce); cs, ce = a0, a1
    else:
        ce = max(ce, a1)
busy += ce - cs
big = sorted(gaps)[-10:]
print(f"GPU busy (union of all streams) {1e-3*busy:.1f} ms = {100*busy/(t1-t0):.1f}% of window; idle {1e-3*(t1-t0-busy)/steps:.2f} ms/step; "
      f"gaps > 50us: {sum(1 for g in gaps if g > 50)} totalling {1e-3*sum(g for g in gaps if g > 50):.1f} ms; largest {[round(g) for g in big]}")
for n, (c, d) in sorted(byn.items(), key=lambda x: -x[1][1])[:a.top]:
    print(f"{100*d/tot:5.1f}%  {1e-3*d/steps:7.3f} ms/step  {c/steps:6.1f}/step  {d/c:7.1f} us/call  {n}")
