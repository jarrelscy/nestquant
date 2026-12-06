"""T41 base2 whole-model KL check (protocol of /data/Jarrel/ergo-nq/decode/kliso, PROGRESS "Decode KL isolation"):
the winning pilot arm's re-encoded layers swapped into the offline decode engine, everything else the current release.

    python b2wm.py pick                    # gates/ftp2*_L*.json -> wm/winner.json (adopt rule; best arm even if none passes)
    python b2wm.py run <ctl|arm> <b|b2>    # tf_b2.py --gen-cap 768 --streams <st>, swapped layers = winner's layers,
                                           #   from the arm dir (arm) or the campaign WORK (ctl = same dense path, current
                                           #   encode) -> wm/<ctl|arm>_<st>/seq/*.npz
    python b2wm.py report                  # klse.py 768 20 (36,701-position holdout, first 768 decoded tokens = 18,666
                                           #   positions, K 20, BF16 native reference) -> wm/kl.txt
Swapped set = the best arm PER LAYER by paired L2 KL in the gates (layers where no arm improved keep the campaign
encode); wm/override.json {"swap": {"L": arm}} pins it instead.
Report rows: vs D3 (0.0328 floor), the current B (0.0482) / B2 (0.1093) runs of the KL agent, and the exact paired
arm - ctl per stream (only the swapped layers differ; ctl - B / B2 = the dense-path effect, expected ~0).
"""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/data/Jarrel/nqenv/bin/python"
ROOT = "/data/Jarrel/ergo-nq/base2"
WORK = "/pool/jarrelscy/ergo-nq-base2"
CAMPAIGN = "/pool/jarrelscy/ergo-nq-work"
KLISO = "/data/Jarrel/ergo-nq/decode/kliso"
PILOT_LAYERS = (3, 9, 33)


def pick():
    import glob, re
    per = {}
    for f in glob.glob(f"{ROOT}/gates/ftp2*_L*.json"):
        d = json.load(open(f)); L = d["layer"]
        pw = {n: np.array(v["per_window"]) for n, v in d["kl"].items()}
        for n in pw:
            m = re.match(r"(.+)\.L(\d)$", n)
            if not m or m.group(1) == "base":
                continue
            arm, lv = m.group(1), m.group(2)
            dl = pw[n] - pw[f"base.L{lv}"]
            se = dl.std(ddof=1) / np.sqrt(len(dl))
            per.setdefault(arm, {}).setdefault(L, {})[lv] = dict(rel=float(dl.mean() / pw[f"base.L{lv}"].mean()),
                                                                 z=float(dl.mean() / max(se, 1e-12)))
    out = {}
    for arm, Ls in per.items():
        l2 = [v["2"] for v in Ls.values() if "2" in v]; l4 = [v["4"] for v in Ls.values() if "4" in v]
        better = sum(x["z"] <= -2 for x in l2); worse = sum(x["z"] > 1 for x in l2)
        ok = better >= min(2, len(l2)) and worse == 0 and all(x["z"] <= 1 for x in l4)
        out[arm] = dict(layers=sorted(Ls), passes=bool(ok), mean_rel_L2=float(np.mean([x["rel"] for x in l2])),
                        per_layer=Ls)
    if not out:
        sys.exit("no gate results")
    cand = sorted(out, key=lambda k: (not out[k]["passes"], out[k]["mean_rel_L2"]))
    # swapped set = best arm PER LAYER by paired L2 KL change (only where < 0; else that layer keeps the campaign encode)
    best = {}
    for arm, x in out.items():
        for L, v in x["per_layer"].items():
            if "2" in v and v["2"]["rel"] < 0 and (L not in best or v["2"]["rel"] < best[L][1]):
                best[L] = (arm, v["2"]["rel"])
    w = dict(best_single_arm=cand[0], best_single_passes=out[cand[0]]["passes"],
             swap={str(L): a_ for L, (a_, _) in sorted(best.items())},
             swap_rel_L2={str(L): round(r, 4) for L, (_, r) in sorted(best.items())}, all=out)
    ov = f"{ROOT}/wm/override.json"                    # {"swap": {"L": arm}, "why": ..} (decision recorded)
    if os.path.exists(ov):
        o = json.load(open(ov))
        w.update(swap=o["swap"], override=o.get("why"))
    os.makedirs(f"{ROOT}/wm", exist_ok=True)
    json.dump(w, open(f"{ROOT}/wm/winner.json", "w"), indent=1)
    print(json.dumps({k: (v if k != "all" else {a: (x["passes"], round(x["mean_rel_L2"], 4), x["layers"]) for a, x in v.items()})
                      for k, v in w.items()}))


def run(which, st):
    # ctl: every pilot layer from the campaign through the dense path (independent of the winner -> can run early);
    # arm: the winner per layer, the campaign (dense) on the other pilot layers -> arm - ctl exactly paired
    sw = {}
    if which == "arm":
        w = json.load(open(f"{ROOT}/wm/winner.json"))
        sw = {int(L): arm for L, arm in w["swap"].items()}
    d = ";".join(f"{L}={WORK}/{sw[L]}" if L in sw else f"{L}={CAMPAIGN}" for L in PILOT_LAYERS)
    cmd = [PY, f"{HERE}/tf_b2.py", "--gen-cap", "768", "--streams", st, "--swap-dir", d,
           "--swap-layers", ",".join(map(str, PILOT_LAYERS)), "--out", f"{ROOT}/wm/{which}"]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


def report():
    w = json.load(open(f"{ROOT}/wm/winner.json"))
    K = f"{PY} {KLISO}/klse.py 768 20"
    R = lambda n: f"{ROOT}/wm/{n}"
    lines = [f"swapped (best arm per layer by paired L2 KL): {w['swap']} rel {w['swap_rel_L2']}; "
             f"best single arm {w['best_single_arm']} (passes adopt rule: {w['best_single_passes']})"]
    for title, runs in (("vs D3 floor", [f"{KLISO}/D_d3", f"{KLISO}/B_b", f"{KLISO}/B_b2", R("ctl_b"), R("arm_b"), R("ctl_b2"), R("arm_b2")]),
                        ("arm - ctl, b (100% L4)", [R("ctl_b"), R("arm_b")]),
                        ("arm - ctl, b2 (84% L4 decode plan)", [R("ctl_b2"), R("arm_b2")]),
                        ("dense-path check: ctl_b vs B", [f"{KLISO}/B_b", R("ctl_b")]),
                        ("dense-path check: ctl_b2 vs B2", [f"{KLISO}/B_b2", R("ctl_b2")])):
        out = subprocess.run(K.split() + runs, capture_output=True, text=True).stdout
        lines += [f"\n== {title}", out]
    open(f"{ROOT}/wm/kl.txt", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    c = sys.argv[1]
    {"pick": lambda: pick(), "run": lambda: run(sys.argv[2], sys.argv[3]), "report": lambda: report()}[c]()
