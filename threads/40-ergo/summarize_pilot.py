"""Summarise /data/Jarrel/ergo-nq/pilot/eval.jsonl: per arm means over the 9 experts + per-expert rows."""
import json, sys, collections
import numpy as np
P = sys.argv[1] if len(sys.argv) > 1 else "/data/Jarrel/ergo-nq/pilot/eval.jsonl"
rows = [json.loads(l) for l in open(P)]
arms = collections.OrderedDict()
for r in rows:
    arms.setdefault(r["tag"], []).append(r)
K = ["L2.bits", "L4.bits", "L2.up.cos", "L2.down.cos", "L4.up.cos", "L4.down.cos", "L2.up.rel", "L2.down.rel",
     "L4.up.rel", "L4.down.rel", "L2.rel_out", "L4.rel_out", "L2.rel_down", "L4.rel_down", "t_stats", "t_encode"]
print("| arm | " + " | ".join(K) + " |")
print("|---|" + "---|" * len(K))
for a, rs in arms.items():
    print(f"| {a} | " + " | ".join(f"{np.mean([r[k] for r in rs if k in r]):.4g}" for k in K) + " |")
print()
base = {(r["layer"], r["expert"]): r for r in arms.get("glm", [])}
for a, rs in arms.items():
    if a == "glm" or not base:
        continue
    for lv in (2, 4):
        for m in ("rel_out", "rel_down"):
            d = [r[f"L{lv}.{m}"] / base[(r["layer"], r["expert"])][f"L{lv}.{m}"] - 1 for r in rs if (r["layer"], r["expert"]) in base]
            print(f"{a} vs glm L{lv} {m}: mean {100*np.mean(d):+.1f}%  worst {100*max(d):+.1f}%  best {100*min(d):+.1f}%")
print()
print("| arm | L | E | n_val | n_routed_fit | L2 up/down cos | L4 up/down cos | L2 rel_out | L4 rel_out | L2 rel_down | L4 rel_down | lr |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for a, rs in arms.items():
    for r in rs:
        print(f"| {a} | {r['layer']} | {r['expert']} | {r['n_val']} | {r['n_routed_fit']} | {r['L2.up.cos']:.3f}/{r['L2.down.cos']:.3f} | "
              f"{r['L4.up.cos']:.4f}/{r['L4.down.cos']:.4f} | {r['L2.rel_out']:.4f} | {r['L4.rel_out']:.4f} | {r['L2.rel_down']:.4f} | {r['L4.rel_down']:.4f} | {r['lr_rank']} |")
