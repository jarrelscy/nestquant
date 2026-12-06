"""T41 base2 report: stage-A screen tables, ftp gate tables (paired vs base), fp32 sensitivity / rate-slope table.

    python b2report.py screen [--dir /data/Jarrel/ergo-nq/base2/screen]
    python b2report.py gate   [--files /data/Jarrel/ergo-nq/base2/gates/ftp_L*.json]
    python b2report.py sens   [--files /data/Jarrel/ergo-nq/base2/sens/ftp_L*.json]

screen: per (layer, arm) means over the 16 screen experts of the held-out val-row metrics of pilot_eval.py
        (L2/L4 rel_down = gout/rho-weighted output error, the campaign's target; rel_out; L2/L4 bits) and the paired
        per-expert ratio arm / base (geomean) with the share of experts improved.  NOTE: Fisher arms optimise a
        different metric; judge them on the gate, not on rel_down.
gate:   KL(native || arm) +- SE per arm/level, and paired (arm - base) per level: mean +- SE over windows, % windows better.
sens:   per layer: KL(all-L2), KL(all-L4), emulated base 1.75 / 1.25 (W_nat + f (W_L2 - W_nat), f 0.84 / 1.19) ->
        dKL per +0.25 bpw and per -0.25 bpw (what a per-layer rate allocation trades).
"""
import argparse, glob, json, math, os, re
import numpy as np


def screen(a):
    rows = {}
    for f in sorted(glob.glob(f"{a.dir}/*_L*.json")):
        arm, L = re.match(r"(.+)_L(\d+)\.json", os.path.basename(f)).groups()
        for line in open(f):
            if line.startswith("{"):
                r = json.loads(line)
                rows.setdefault((int(L), arm), {})[r["expert"]] = r
    keys = ("L2.rel_down", "L4.rel_down", "L2.rel_out", "L4.rel_out", "L2.bits", "L4.bits")
    for L in sorted({k[0] for k in rows}):
        base = rows.get((L, "base"), {})
        print(f"\nL{L}  (n experts; mean; geomean ratio vs base [% experts better])")
        print(f"{'arm':6s} {'n':>3s} " + " ".join(f"{k:>22s}" for k in keys))
        for arm in sorted({k[1] for k in rows if k[0] == L}, key=lambda s: (s != "base", s)):
            R = rows[(L, arm)]
            out = []
            for k in keys:
                v = [R[e][k] for e in R if k in R[e]]
                m = np.mean(v) if v else float("nan")
                if arm != "base" and base and not k.endswith("bits"):
                    rat = [R[e][k] / base[e][k] for e in R if e in base and k in R[e] and base[e].get(k)]
                    g = math.exp(np.mean(np.log(rat))) if rat else float("nan")
                    out.append(f"{m:8.4f} {g:6.3f}[{100 * np.mean(np.array(rat) < 1) if rat else 0:3.0f}%]")
                else:
                    out.append(f"{m:22.4f}")
            print(f"{arm:6s} {len(R):3d} " + " ".join(f"{s:>22s}" for s in out))


def gate(a):
    for f in sorted(glob.glob(a.files), key=lambda p: int(re.search(r"L(\d+)", os.path.basename(p)).group(1))):
        d = json.load(open(f))
        L = d["layer"]
        print(f"\nL{L}: {d['n_windows']} windows, {d['n_tokens']} tokens   ({f})")
        kl = d["kl"]
        for n in sorted(kl, key=lambda s: (s.split(".")[-1], s)):
            v = kl[n]
            print(f"  {n:28s} KL {v['mean']:.5f} +- {v['se']:.5f}")
        pw = {n: np.array(v["per_window"]) for n, v in kl.items() if "per_window" in v}
        for n in sorted(pw):
            m = re.match(r"(.+)\.L(\d)$", n)
            if not m or m.group(1) == "base" or f"base.L{m.group(2)}" not in pw:
                continue
            dlt = pw[n] - pw[f"base.L{m.group(2)}"]
            rel = dlt.mean() / pw[f"base.L{m.group(2)}"].mean()
            print(f"  paired {n:12s} - base.L{m.group(2)}: {dlt.mean():+.5f} +- {dlt.std(ddof=1) / math.sqrt(len(dlt)):.5f} "
                  f"({100 * rel:+.1f}%, {100 * np.mean(dlt < 0):.0f}% windows better)")


def sens(a):
    print(f"{'L':>3s} {'KL L2':>9s} {'KL L4':>9s} {'KL b1.75~':>10s} {'KL b1.25~':>10s} {'gain +.25b':>10s} {'loss -.25b':>10s}  local rel L2/L4")
    for f in sorted(glob.glob(a.files), key=lambda p: int(re.search(r"L(\d+)", os.path.basename(p)).group(1))):
        d = json.load(open(f)); kl = d["kl"]
        g = lambda n: kl.get(n, {}).get("mean", float("nan"))
        k2, k4 = g("base.L2"), g("base.L4")
        s75 = next((v["mean"] for n, v in kl.items() if n.startswith("x_scale0.84")), float("nan"))
        s25 = next((v["mean"] for n, v in kl.items() if n.startswith("x_scale1.19")), float("nan"))
        loc = d.get("local", {})
        print(f"{d['layer']:3d} {k2:9.5f} {k4:9.5f} {s75:10.5f} {s25:10.5f} {k2 - s75:10.5f} {s25 - k2:10.5f}  "
              f"{loc.get('base.L2', {}).get('rel_layer', float('nan')):.4f}/{loc.get('base.L4', {}).get('rel_layer', float('nan')):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["screen", "gate", "sens"])
    ap.add_argument("--dir", default="/data/Jarrel/ergo-nq/base2/screen")
    ap.add_argument("--files", default=None)
    a = ap.parse_args()
    if a.files is None:
        a.files = f"/data/Jarrel/ergo-nq/base2/{'gates' if a.cmd == 'gate' else 'sens'}/ftp_L*.json"
    {"screen": screen, "gate": gate, "sens": sens}[a.cmd](a)


if __name__ == "__main__":
    main()
