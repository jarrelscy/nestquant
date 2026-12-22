"""Decode-speed model: NestQuant (low-bit base of every expert + 4-bit slots) against a plain expert cache that
misses to the SSD. Same model as the interactive page; writes nq_pareto.png next to this file.

time per token = non-expert time + expert bytes / effective memory BW + SSD stall
  plain cache : experts at one precision; the cache holds what fits; a miss reads from the SSD (prefetch hides a share)
  NestQuant   : every expert has a base in memory (no SSD stall); leftover memory holds 4-bit experts
coverage      : Zipf per layer, exponent fitted so a cache of 39% of the experts covers `cov39`
                (STBLarge: DeepSeek-V4.1 about 95%; GLM-5.3-Flash about 82% from its read volumes)
Not modelled: drafting, prefill, the SSD bandwidth NestQuant needs to refresh its slots. Bits per selected expert is a
stand-in for quality, not a KLD.
  python nq_pareto.py
"""
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MIB = 1 / 1024
PRESETS = {
    "GLM-5.3-Flash": dict(layers=42, epl=288, k=8, mib_per_bit=3.0, release=8.0, cov39=0.82, mem=100),
    "DeepSeek-V4.1-1214": dict(layers=40, epl=384, k=6, mib_per_bit=4.21, release=4.25, cov39=0.947, mem=104),
}
HW = dict(ssd=11.0, hide=0.25, tres=35.0, bw=178.0)   # GiB/s, share hidden, ms, GiB/s (DGX Spark)


def coverage(f, n, s):
    if f >= 1:
        return 1.0
    w = np.arange(1, n + 1, dtype=float) ** -s
    c = np.concatenate([[0.0], np.cumsum(w)])
    x = f * n
    i = int(x)
    return (c[i] + (x - i) * (w[i] if i < n else 0.0)) / c[-1]


def fit_s(n, c39):
    lo, hi = 0.0, 4.0
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if coverage(0.39, n, m) < c39 else (lo, m)
    return (lo + hi) / 2


def model(p, hw=HW):
    n, e, kt = p["epl"], p["layers"] * p["epl"], p["k"] * p["layers"]
    s = fit_s(n, p["cov39"])
    size = lambda b: b * p["mib_per_bit"] * MIB

    def cache(bits):
        f = min(1.0, p["mem"] / (e * size(bits)))
        h = coverage(f, n, s)
        t = hw["tres"] + kt * size(bits) / hw["bw"] * 1e3 + kt * (1 - h) * size(bits) / hw["ssd"] * 1e3 * (1 - hw["hide"])
        return dict(bits=bits, h=h, tps=1e3 / t)

    def nq(b):
        base = e * size(b)
        if base > p["mem"]:
            return None
        h = coverage(min(1.0, (p["mem"] - base) / (e * size(4.25))), n, s)
        t = hw["tres"] + kt * (h * size(4.25) + (1 - h) * size(b)) / hw["bw"] * 1e3
        return dict(bits=h * 4.25 + (1 - h) * b, base=b, h=h, tps=1e3 / t)

    return cache(p["release"]), cache(4.25), [r for r in map(nq, np.arange(0.75, 3.01, 0.25)) if r]


INK, INK2, GRID = "#16181a", "#4f5357", "#e9ebe8"
C_REL, C_Q4, C_NQ = "#2a78d6", "#eb6834", "#1baf7a"


def frontier(pts):
    out, best = [], -1
    for p in sorted(pts, key=lambda r: -r["tps"]):
        if p["bits"] > best + 1e-9:
            out.append(p)
            best = p["bits"]
    return out


def pareto_panel(ax, name, p):
    rel, q4, nqs = model(p)
    pts = ([rel] if p["release"] > 4.3 else []) + [q4] + nqs
    fr = frontier(pts)
    ax.plot([r["tps"] for r in fr], [r["bits"] for r in fr], ls=(0, (4, 4)), color="#7c8085", lw=1.2, zorder=1)
    ax.plot([r["tps"] for r in nqs], [r["bits"] for r in nqs], color=C_NQ, lw=2, zorder=2)
    for r in nqs:
        big = abs(r["base"] - 1.5) < 1e-6
        ax.scatter(r["tps"], r["bits"], s=70 if big else 32, color=C_NQ, edgecolor="white", lw=1.5, zorder=3)
    if p["release"] > 4.3:
        ax.scatter(rel["tps"], rel["bits"], s=55, color=C_REL, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(f"cache at release\nprecision ({p['release']:.0f}-bit)", (rel["tps"], rel["bits"]), xytext=(8, -4),
                    textcoords="offset points", fontsize=8.5, color=INK2, va="top")
    ax.scatter(q4["tps"], q4["bits"], s=55, color=C_Q4, edgecolor="white", lw=1.5, zorder=3)
    ax.annotate(f"4-bit cache\n{q4['tps']:.1f} tok/s", (q4["tps"], q4["bits"]), xytext=(-8, 8), textcoords="offset points",
                fontsize=8.5, color=INK2, ha="right")
    b15 = next(r for r in nqs if abs(r["base"] - 1.5) < 1e-6)
    ax.annotate(f"NestQuant, 1.5-bit base\n{b15['tps']:.1f} tok/s, {b15['bits']:.2f} bits\n{b15['h']*100:.0f}% of selections at 4-bit",
                (b15["tps"], b15["bits"]), xytext=(-14, -18), textcoords="offset points", fontsize=8.5, color=INK2,
                ha="right", va="top")
    ax.annotate(f"base {nqs[-1]['base']:.2f}", (nqs[-1]["tps"], nqs[-1]["bits"]), xytext=(8, 0), textcoords="offset points",
                fontsize=8, color=INK2, va="center")
    ax.annotate(f"base {nqs[0]['base']:.2f}", (nqs[0]["tps"], nqs[0]["bits"]), xytext=(-2, 9), textcoords="offset points",
                fontsize=8, color=INK2, ha="right")
    ax.set_title(name, loc="left", fontsize=11.5, color=INK)
    ax.set_xlim(0, max(r["tps"] for r in pts) * 1.15)
    ax.set_ylim(0, max(4.6, max(r["bits"] for r in pts)) * 1.08)
    ax.set_xlabel("decode tok/s (model, no drafter)", color=INK2, fontsize=9)
    ax.set_ylabel("bits per selected expert", color=INK2, fontsize=9)


def heat_panel(ax, fig, p):
    xs = np.linspace(0.6, 0.99, 40)
    ys = 2.0 ** np.linspace(-1, 2, 31)
    e4 = p["layers"] * p["epl"] * 4.25 * p["mib_per_bit"] * MIB
    z = np.full((len(ys), len(xs)), np.nan)
    for j, r in enumerate(ys):
        for i, c in enumerate(xs):
            _, q4, nqs = model(dict(p, cov39=c, mem=e4 / r))
            b = next((x for x in nqs if abs(x["base"] - 1.5) < 1e-6), None)
            if b:
                z[j, i] = math.log2(b["tps"] / q4["tps"])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    ax.set_facecolor("#e9ebe8")
    ax.text(0.62, 3.3, "1.5-bit base of every expert does not fit in memory", fontsize=8.5, color=INK2)
    im = ax.pcolormesh(xs, ys, z, cmap=cmap, vmin=-1, vmax=1, shading="nearest")
    cs = ax.contour(xs, ys, z, levels=[math.log2(1.25), math.log2(1.5)], colors=INK2, linewidths=0.8)
    ax.clabel(cs, fmt={math.log2(1.25): "1.25×", math.log2(1.5): "1.5×"}, fontsize=8)
    ax.set_yscale("log", base=2)
    ax.set_yticks([0.5, 1, 2, 4], ["0.5×", "1×", "2×", "4×"])
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 0.99], ["60%", "70%", "80%", "90%", "99%"])
    for name, q in PRESETS.items():
        r = q["layers"] * q["epl"] * 4.25 * q["mib_per_bit"] * MIB / q["mem"]
        ax.scatter(q["cov39"], r, s=40, color=INK, edgecolor="white", lw=1.5, zorder=4)
        ax.annotate(name, (q["cov39"], r), xytext=(-8, 6), textcoords="offset points", fontsize=8.5, color=INK, ha="right")
    ax.set_title("NestQuant (1.5-bit base) speed ÷ 4-bit cache speed", loc="left", fontsize=11.5, color=INK,
                 fontweight="semibold")
    ax.set_xlabel("routing locality: coverage when 39% of experts are cached", color=INK2, fontsize=9)
    ax.set_ylabel("all experts at 4 bits ÷ expert memory", color=INK2, fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(["0.5× (cache faster)", "1×", "2× (NestQuant faster)"], fontsize=8, color=INK2)
    cb.outline.set_visible(False)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw=dict(width_ratios=[1, 1, 1.2]))
    for ax, (name, p) in zip(axes[:2], PRESETS.items()):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        pareto_panel(ax, f"{name} on a DGX Spark", p)
    heat_panel(axes[2], fig, PRESETS["GLM-5.3-Flash"])
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=7) for c in (C_REL, C_Q4, C_NQ)]
    handles.append(plt.Line2D([], [], ls=(0, (4, 4)), color="#7c8085"))
    fig.legend(handles, ["cache at release precision", "4-bit cache", "NestQuant, base 0.75–3 bits (big dot = 1.5)",
                         "best trade-off"], loc="lower left", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.01, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nq_pareto.png")
    fig.savefig(out, dpi=110, facecolor="white")
    for name, p in PRESETS.items():
        rel, q4, nqs = model(p)
        b = next(r for r in nqs if abs(r["base"] - 1.5) < 1e-6)
        print(f"{name}: release {rel['tps']:.1f}  4-bit {q4['tps']:.1f}  NQ1.5 {b['tps']:.1f} tok/s, {b['bits']:.2f} bits, "
              f"{b['h']*100:.1f}% at 4-bit")
    print(out)


if __name__ == "__main__":
    main()
