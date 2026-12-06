"""T41 base2 pilot driver: stages, GPU queue (1 worker per GPU), resume from files, cost estimates.

    PY=/data/Jarrel/nqenv/bin/python
    $PY b2pilot.py plan                                   # CPU: every job of every stage + GPU-hour estimate, input checks
    $PY b2pilot.py run --stage sens   --gpus 0,1,2,3      # fp32 single-layer sensitivity sweep, existing artifacts only
    $PY b2pilot.py run --stage A      --gpus 0,1,2,3      # screen: 16 experts/layer x screen arms, local held-out metrics
    $PY b2pilot.py run --stage fisher --gpus 0,1,2,3      # downstream Fisher rows (needed by F / PF / PFL0)
    $PY b2pilot.py run --stage A2     --gpus 0,1,2,3      # screen of the Fisher arms
    $PY b2pilot.py run --stage B      --gpus 0,1,2,3      # 256-expert re-encode of the stage-B arms at the pilot layers
    $PY b2pilot.py run --stage gate   --gpus 0,1,2,3      # ftp_eval --fp32 all per layer: base + B arms at L2 and L4
    $PY b2pilot.py status                                 # progress per stage
    touch /data/Jarrel/ergo-nq/base2/STOP                 # drain: no new launches

Guards: a GPU is used only if nvidia-smi shows < --max-used GiB used on it (another agent's job = skip it); no launch
below --min-avail GB host MemAvailable (box rule 45 GB + margin).  Everything is idempotent: encode workers skip
existing experts, evals/gates skip existing outputs.
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b2lib as B

PY = "/data/Jarrel/nqenv/bin/python"
T40 = os.path.join(os.path.dirname(HERE), "40-ergo")
FTP_MAIN = "/data/Jarrel/ergo-nq/nq-kliso/threads/40-ergo/ftp_eval.py"   # kliso efe80a9 (--fp32/--wins/--extra) == sha c4db332f
FTP = os.path.join(HERE, "ftp_eval_b2.py")                         # = FTP_MAIN (sha c4db332f) + --extra proj:<arm>:<lv>:<up|down>
FTP_ENV = {"PYTHONPATH": os.path.dirname(FTP_MAIN)}                 # its ergo_model (fp32 PARTS) / nqe / ergo_src
ROOT = "/data/Jarrel/ergo-nq/base2"                             # logs, evals, gates (small)
WORK = "/pool/jarrelscy/ergo-nq-base2"                           # arm experts + fisher rows (big)
CAMPAIGN = "/pool/jarrelscy/ergo-nq-work"
CAP = "/pool/jarrelscy/ergo-nq-cap"

LAYERS = (9, 33, 50)                     # early (sliding, not global: L11 is), the PV/ftp reference layer, late
SENS_LAYERS = (1, 3, 6, 9, 14, 20, 27, 33, 40, 47, 54, 60)
WINS = "51,56,3,57,1,0,2,4,8,12,16,20,24,30,40,62"   # = the 12-06 fp32 N3 set (6 hard + 10 spread; 32,735 tokens)
SCREEN_ARMS = ("P", "PL0", "PL15", "O", "R2", "L0", "L15")
SCREEN_ARMS_F = ("F", "PF")
B_ARMS = ("P", "PL0", "PF", "PFL0")
SCALE_EXTRA = "scale:base:2:0.84,scale:base:2:1.19"
PROJ_EXTRA = "proj:base:2:up,proj:base:2:down,proj:base:4:up,proj:base:4:down"
PROJ_LAYERS = (3, 9, 33, 50)
SENS2_LAYERS = (1, 20, 47)                                  # trimmed to ~2 GPU-h at the measured fp32 ftp speed
P2_ARMS = os.environ.get("B2_ARMS", "AS@3+9+33,ASP@3+9,P@9+33,PF@9+33")                   # pilot2 arms; "X@33+50" = arm X only at those layers   # emulated base 1.75 / 1.25 (iid RD: rel-MSE 0.097 / 0.194 vs 0.137)
N_SCREEN = 16
ENC_S = 38.7                             # s/expert/GPU, campaign median (timing/enc.json, 504 chunks, 1 worker/GPU)
FTP_S = 0.55                             # s per arm x window x downstream layer, fp32 all (measured 12-06 proj_L*: 9 arms, 16 win)
DEC_S = 137.0                            # s per decoded arm-level per layer (measured proj_L50: 8 arms 1098 s)


def mem_avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def gpu_used_gib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return {int(a): float(b) / 1024 for a, b in (l.split(",") for l in out.strip().splitlines())}
    except Exception:
        return {}


def gpus_with_procs():
    """GPU indices that have ANY compute process (ours from an earlier driver, or anyone else's)."""
    try:
        q = lambda a: subprocess.run(["nvidia-smi", f"--query-{a}", "--format=csv,noheader"], capture_output=True,
                                     text=True, timeout=20).stdout.strip().splitlines()
        idx = {l.split(",")[1].strip(): int(l.split(",")[0]) for l in q("gpu=index,pci.bus_id")}
        return {idx[l.split(",")[1].strip()] for l in q("compute-apps=pid,gpu_bus_id") if l.strip()}
    except Exception:
        return set()


def alive(name):
    """A job launched by another (earlier) driver instance is still running: don't launch it twice."""
    try:
        pid = int(open(f"{ROOT}/run/{name}.pid").read())
        os.kill(pid, 0)
        return open(f"/proc/{pid}/cmdline", "rb").read().find(b"41-base2") >= 0
    except Exception:
        return False


def ergo_container():
    """True if a docker container named like ergo-nq (the server) is running: never start next to it."""
    try:
        out = subprocess.run(["docker", "ps", "--format", "{{.Names}} {{.Image}}"], capture_output=True, text=True,
                             timeout=20).stdout
        return any("ergo" in l.lower() for l in out.splitlines())
    except Exception:
        return False


def screen_experts(L, n=N_SCREEN):
    """n experts spread over the routing-load quantiles of layer L (capture loads, both ranks)."""
    ld = sum(np.array(json.load(open(f"{CAP}/L{L}/r{r}.done.json"))["load"]) for r in (0, 1))
    o = np.argsort(ld)
    return sorted(int(o[int(round(q))]) for q in np.linspace(0, 255, n))


def fisher_ready():
    return os.path.exists(f"{WORK}/fisher/meta.json")


# ------------------------------------------------------------------------------------------------ jobs
def jobs(stage):
    """-> list of dict(name, cmd, out (exists = done), est_s)."""
    J = []
    if stage in ("A", "A2"):
        arms = SCREEN_ARMS if stage == "A" else SCREEN_ARMS_F
        for L in LAYERS:
            el = ",".join(map(str, screen_experts(L)))
            for arm in arms:
                d = f"{WORK}/{arm}/L{L}/experts"
                todo = [e for e in el.split(",") if not os.path.exists(f"{d}/E{e}.pt")]
                J.append(dict(name=f"encA_{arm}_L{L}", out=None if todo else f"{d}/E{el.split(',')[-1]}.pt",
                              cmd=[PY, f"{HERE}/b2enc.py", "--arm", arm, "--layer", str(L), "--expert-list", el,
                                   "--work", WORK], est_s=len(todo) * ENC_S, cwd=HERE))
            for arm in ("base",) + arms:
                w = CAMPAIGN if arm == "base" else f"{WORK}/{arm}"
                J.append(dict(name=f"evalA_{arm}_L{L}", out=f"{ROOT}/screen/{arm}_L{L}.json", after=f"encA_{arm}_L{L}",
                              cmd=[PY, f"{T40}/pilot_eval.py", "--work", w, "--layer", str(L), "--experts", el,
                                   "--tag", arm], stdout=f"{ROOT}/screen/{arm}_L{L}.json", est_s=N_SCREEN * 6, cwd=T40))
    elif stage == "fisher":
        for r in (0, 1):
            J.append(dict(name=f"fisher_r{r}", out=f"{WORK}/fisher/done.r{r}.o0.full",
                          cmd=[PY, f"{HERE}/fisher_cap.py", "--rank", str(r), "--stride", "8", "--offset", "0",
                               "--batch", "16", "--lmin", "1", "--out", f"{WORK}/fisher"],
                          est_s=112 * 0.054 * 64 * 8 + 7 * 64 * 9, cwd=HERE, touch_when_done=True))
        J.append(dict(name="fisher_merge", out=f"{WORK}/fisher/meta.json", after="fisher_r0,fisher_r1", cpu=True,
                      cmd=[PY, f"{HERE}/fisher_cap.py", "--merge", "--out", f"{WORK}/fisher"], est_s=60, cwd=HERE))
    elif stage == "B":
        for arm in B_ARMS:
            for L in LAYERS:
                for a, b in ((0, 128), (128, 256)):                    # 2 chunks per layer: 4 GPUs stay busy
                    d = f"{WORK}/{arm}/L{L}/experts"
                    n = sum(not os.path.exists(f"{d}/E{e}.pt") for e in range(a, b))
                    J.append(dict(name=f"encB_{arm}_L{L}_{a}", out=None if n else f"{d}/E{b - 1}.pt",
                                  cmd=[PY, f"{HERE}/b2enc.py", "--arm", arm, "--layer", str(L), "--experts", f"{a}:{b}",
                                       "--work", WORK], est_s=n * ENC_S, cwd=HERE))
    elif stage == "gate":
        arms = ",".join([f"base={CAMPAIGN}"] + [f"{a}={WORK}/{a}" for a in B_ARMS])
        for L in LAYERS:
            n_arms = 1 + 2 * (1 + len(B_ARMS)) + 2
            J.append(dict(name=f"gate_L{L}", out=f"{ROOT}/gates/ftp_L{L}.json", cwd=os.path.dirname(FTP),
                          cmd=[PY, FTP, "--layer", str(L), "--arms", arms, "--levels", "2,4", "--wins", WINS,
                               "--fp32", "all", "--moe-windows", "16", "--extra", SCALE_EXTRA,
                               "--out", f"{ROOT}/gates/ftp_L{L}.json"],
                          est_s=n_arms * 16 * (63 - L) * FTP_S + (n_arms - 1) * DEC_S + 60))
    elif stage == "sens":
        for L in SENS_LAYERS:
            J.append(dict(name=f"sens_L{L}", out=f"{ROOT}/sens/ftp_L{L}.json", cwd=os.path.dirname(FTP),
                          cmd=[PY, FTP, "--layer", str(L), "--arms", f"base={CAMPAIGN}", "--levels", "2,4",
                               "--wins", WINS, "--fp32", "all", "--moe-windows", "16", "--extra", SCALE_EXTRA,
                               "--out", f"{ROOT}/sens/ftp_L{L}.json"],
                          est_s=5 * 16 * (63 - L) * FTP_S + 4 * DEC_S + 60))
    elif stage == "pilot2":
        J += [dict(name="vitcheck", out=f"{ROOT}/logs/vitcheck.ok", cmd=[PY, f"{HERE}/check_vit_b2.py"], est_s=120,
                   cwd=HERE, touch_when_done=True),
              dict(name="fsmoke", out=f"{WORK}/fisher_smoke/done.r0.o0.json", est_s=1200, cwd=HERE,
                   cmd=[PY, f"{HERE}/fisher_cap.py", "--rank", "0", "--stride", "8", "--offset", "0", "--batch", "2",
                        "--limit", "2", "--lmin", "1", "--out", f"{WORK}/fisher_smoke"])]
        for L in PROJ_LAYERS:
            J.append(dict(name=f"proj_L{L}", out=f"{ROOT}/proj/ftp_L{L}.json", cwd=HERE, env=FTP_ENV,
                          cmd=[PY, FTP, "--layer", str(L), "--arms", f"base={CAMPAIGN}", "--levels", "2,4", "--wins", WINS,
                               "--fp32", "all", "--moe-windows", "16", "--extra", PROJ_EXTRA + "," + SCALE_EXTRA,
                               "--out", f"{ROOT}/proj/ftp_L{L}.json"],
                          est_s=9 * 16 * (63 - L) * FTP_S + 8 * DEC_S + 60))
        # windows i % 8 == 0 of each rank = i % 16 in {0, 8}: 4 jobs (2 per rank), batch 8 (smoke: 28.4 GiB at batch 2,
        # ~5 GiB per window on top of ~18 GiB head + layer); 540 s for 2 windows -> ~15 min fixed per batch (3 x 64 layer loads)
        fis_jobs, fj = [], []
        for r in (0, 1):
            for off in (0, 8):
                fj.append(f"fisher_r{r}o{off}")
                fis_jobs.append(dict(name=fj[-1], out=f"{WORK}/fisher/done.r{r}.o{off}.full", after="fsmoke",
                                     cmd=[PY, f"{HERE}/fisher_cap.py", "--rank", str(r), "--stride", "16", "--offset", str(off),
                                          "--batch", "8", "--lmin", "1", "--out", f"{WORK}/fisher"],
                                     est_s=7 * (900 + 8 * 35), cwd=HERE, touch_when_done=True))
        fis_jobs.append(dict(name="fisher_merge", out=f"{WORK}/fisher/meta.json", after=",".join(fj), cpu=True,
                             cmd=[PY, f"{HERE}/fisher_cap.py", "--merge", "--out", f"{WORK}/fisher"], est_s=60, cwd=HERE))
        arms = []
        for spec in P2_ARMS.split(","):
            name, _, ls = spec.partition("@")
            arms.append((name, [int(x) for x in ls.split("+")] if ls else list(LAYERS)))
        enc, placed = [], False
        for name, Ls in arms:
            fis = B.arm_cfg(name)["stats"] == "fisher"
            if fis and not placed:
                J += fis_jobs; placed = True
            for L in Ls:
                asym = B.layer_cfg(B.arm_cfg(name), L)["base_K_up"] is not None
                for a, b in ((0, 128), (128, 256)):
                    d = f"{WORK}/{name}/L{L}/experts"
                    n = sum(not os.path.exists(f"{d}/E{e}.pt") for e in range(a, b))
                    enc.append(dict(name=f"enc2_{name}_L{L}_{a}", out=None if n else f"{d}/E{b - 1}.pt", L=L, rng=(d, a, b),
                                    after="fisher_merge" if fis else ("vitcheck" if asym else ""),
                                    cmd=[PY, f"{HERE}/b2enc.py", "--arm", name, "--layer", str(L), "--experts", f"{a}:{b}",
                                         "--work", WORK, "--mem-frac", "0.6"], est_s=n * ENC_S, cwd=HERE))
                    J.append(enc[-1])
            if name == arms[min(1, len(arms) - 1)][0] and not placed:     # Fisher pass right after the 2 main arms
                J += fis_jobs; placed = True
        # gates per layer and arm group (asymmetric-base group first, so its results land without waiting for P / PF);
        # L3 keeps its original name (already running / done as gate2_L3 with AS + ASP)
        groups = [("", [n for n, _ in arms if B.arm_cfg(n).get("asym")]), ("b", [n for n, _ in arms if not B.arm_cfg(n).get("asym")])]
        for L in sorted({L for _, Ls in arms for L in Ls}):
            for gname, members in groups:
                al = [n for n, Ls in arms if L in Ls and n in members]
                if not al:
                    continue
                na = 1 + 2 * (1 + len(al))
                tag = f"gate2{gname}_L{L}"
                J.append(dict(name=tag, out=f"{ROOT}/gates/ftp2{gname}_L{L}.json", cwd=HERE, env=FTP_ENV,
                              after=",".join(j["name"] for j in enc if j["L"] == L and any(f"enc2_{n}_" in j["name"] for n in al)),
                              cmd=[PY, FTP, "--layer", str(L), "--arms", ",".join([f"base={CAMPAIGN}"] + [f"{n}={WORK}/{n}" for n in al]),
                                   "--levels", "2,4", "--wins", WINS, "--fp32", "all", "--moe-windows", "16",
                                   "--out", f"{ROOT}/gates/ftp2{gname}_L{L}.json"],
                              est_s=na * 16 * (63 - L) * FTP_S + (na - 1) * DEC_S + 60))
        # whole-model KL check (b2wm.py): winner's layers swapped into the offline decode engine, 4 tf runs ~85 min each
        gates = [j["name"] for j in J if j["name"].startswith("gate2")]
        J.append(dict(name="wm_pick", out=f"{ROOT}/wm/winner.json", after=",".join(gates), cpu=True, est_s=10, cwd=HERE,
                      cmd=[PY, f"{HERE}/b2wm.py", "pick"]))
        wm = []
        for which in ("arm", "ctl"):
            for st in ("b", "b2"):
                wm.append(f"wm_{which}_{st}")
                J.append(dict(name=wm[-1], out=f"{ROOT}/wm/{which}_{st}/session_0.json", after="wm_pick" if which == "arm" else "", cwd=HERE,
                              cmd=[PY, f"{HERE}/b2wm.py", "run", which, st], est_s=5000))
        J.append(dict(name="wm_report", out=f"{ROOT}/wm/kl.txt", after=",".join(wm), cpu=True, est_s=120, cwd=HERE,
                      cmd=[PY, f"{HERE}/b2wm.py", "report"]))
        for L in SENS2_LAYERS:
            J.append(dict(name=f"sens_L{L}", out=f"{ROOT}/sens/ftp_L{L}.json", cwd=HERE, env=FTP_ENV,
                          cmd=[PY, FTP, "--layer", str(L), "--arms", f"base={CAMPAIGN}", "--levels", "2,4",
                               "--wins", WINS, "--fp32", "all", "--moe-windows", "16", "--extra", SCALE_EXTRA,
                               "--out", f"{ROOT}/sens/ftp_L{L}.json"],
                          est_s=5 * 16 * (63 - L) * FTP_S + 4 * DEC_S + 60))
    else:
        raise SystemExit(f"unknown stage {stage}")
    return J


def is_done(j):
    if j.get("rng"):                                          # encode chunk: every expert file of its range exists
        d, a0, b0 = j["rng"]
        return all(os.path.exists(f"{d}/E{e}.pt") for e in range(a0, b0))
    o = j.get("out")
    if not (o and os.path.exists(o) and os.path.getsize(o) > 0):
        return False
    try:
        if j["name"].startswith("evalA"):                    # pilot_eval: one JSON line per expert
            return sum(l.startswith("{") for l in open(o)) >= N_SCREEN
        if j["name"].startswith(("gate", "sens", "proj_")):
            json.load(open(o))
    except Exception:
        return False
    return True


def plan(a):
    tot = {}
    print(f"ftp_eval: {FTP} sha256 {hashlib.sha256(open(FTP, 'rb').read()).hexdigest()[:16]}  (needs --fp32/--wins)")
    for st in ("pilot2",) if a.stage == "pilot2" else ("sens", "A", "fisher", "A2", "B", "gate"):
        try:
            J = jobs(st)
        except FileNotFoundError as e:
            print(f"[{st}] missing input: {e}"); continue
        s = sum(j["est_s"] for j in J if not is_done(j))
        tot[st] = s / 3600
        print(f"\n[{st}] {len(J)} jobs, {sum(is_done(j) for j in J)} done, est {s / 3600:.1f} GPU-h left")
        for j in J[:a.show]:
            print(f"   {'DONE ' if is_done(j) else '     '}{j['name']:22s} {j['est_s'] / 60:6.1f} min  {' '.join(j['cmd'][1:])[:220]}")
        if len(J) > a.show:
            print(f"   ... {len(J) - a.show} more")
    full = 16128 * ENC_S / 3600
    print(f"\nPILOT total est {sum(tot.values()):.1f} GPU-h ({sum(tot.values()) / 4:.1f} h wall on 4 GPUs): "
          + ", ".join(f"{k} {v:.1f}" for k, v in tot.items()))
    print(f"FULL re-encode (16,128 experts, 1 worker/GPU @ {ENC_S} s): {full:.0f} GPU-h = {full / 4:.0f} h on 4 GPUs, "
          f"{full / 2:.0f} h on 2; + fisher stride 4 both ranks ~{2 * 3.96:.0f} GPU-h; + fin_layer ~1 min/layer")
    print(f"host MemAvailable {mem_avail_gb():.1f} GB; GPU used GiB {gpu_used_gib()}")


def run(a):
    os.makedirs(f"{ROOT}/logs", exist_ok=True)
    for d in ("screen", "gates", "sens", "proj", "run"):
        os.makedirs(f"{ROOT}/{d}", exist_ok=True)
    if a.stage == "pilot2":
        pass
    elif a.stage in ("A2", "B") and any(x in ("F", "PF", "PFL0") for x in (SCREEN_ARMS_F if a.stage == "A2" else B_ARMS)) \
            and not fisher_ready():
        sys.exit("fisher arms need the Fisher rows first: run --stage fisher")
    J_all = jobs(a.stage)
    names = {j["name"] for j in J_all}
    J = [j for j in J_all if not is_done(j)]
    gpus = [int(g) for g in a.gpus.split(",")]
    running = {}                                                    # gpu -> (job, Popen)
    finished = set(j["name"] for j in J_all if is_done(j))
    print(f"{time.strftime('%H:%M:%S')} stage {a.stage}: {len(J)} jobs on GPUs {gpus}", flush=True)
    while J or running:
        for g, (j, p) in list(running.items()):
            if p.poll() is not None:
                rc = p.returncode
                print(f"{time.strftime('%H:%M:%S')} {j['name']} gpu{g} rc {rc}", flush=True)
                if rc == 0:
                    finished.add(j["name"])
                    if j.get("touch_when_done"):
                        open(j["out"], "w").write("ok\n")
                del running[g]
        if os.path.exists(f"{ROOT}/STOP"):
            if not running:
                print("STOP: drained"); return
            time.sleep(10); continue
        used = gpu_used_gib()
        busy = gpus_with_procs()
        for g in gpus:
            if g in running or not J:
                continue
            for j in [j for j in J if is_done(j)]:            # finished meanwhile (e.g. by an earlier driver)
                J.remove(j); finished.add(j["name"])
            ready = [j for j in J if not alive(j["name"]) and all(x in finished or x not in names for x in filter(None, j.get("after", "").split(",")))]
            if not ready:
                break
            if used.get(g, 0) > a.max_used or g in busy:
                continue
            if mem_avail_gb() < a.min_avail:
                print(f"{time.strftime('%H:%M:%S')} hold: MemAvailable {mem_avail_gb():.1f} GB", flush=True); break
            if ergo_container():
                print(f"{time.strftime('%H:%M:%S')} hold: an ergo-nq container is running", flush=True); break
            ready.sort(key=lambda j: not j["name"].startswith(("gate2", "wm_")))   # results first
            j = ready[0]; J.remove(j)
            if mem_avail_gb() < a.min_avail:
                J.insert(0, j); break
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if j.get("cpu") else str(g), **j.get("env", {}))
            log = open(f"{ROOT}/logs/{j['name']}.log", "a")
            out = open(j["stdout"], "w") if j.get("stdout") else log
            p = subprocess.Popen(j["cmd"], cwd=j["cwd"], env=env, stdout=out, stderr=log)
            running[g] = (j, p)
            open(f"{ROOT}/run/{j['name']}.pid", "w").write(str(p.pid))
            print(f"{time.strftime('%H:%M:%S')} launch {j['name']} gpu{g} pid {p.pid} (est {j['est_s'] / 60:.0f} min)", flush=True)
        time.sleep(15)
    print(f"{time.strftime('%H:%M:%S')} stage {a.stage} DONE", flush=True)


def status(a):
    for st in ("sens", "A", "fisher", "A2", "B", "gate"):
        try:
            J = jobs(st)
        except FileNotFoundError:
            continue
        print(f"[{st}] {sum(is_done(j) for j in J)}/{len(J)} done")
    for arm in sorted(set(SCREEN_ARMS + SCREEN_ARMS_F + B_ARMS)):
        n = {L: len(glob.glob(f"{WORK}/{arm}/L{L}/experts/E*.pt")) for L in LAYERS}
        if any(n.values()):
            print(f"   {arm:5s} experts {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "status"])
    ap.add_argument("--stage", default="A")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--max-used", type=float, default=8.0, help="skip a GPU with more GiB already in use")
    ap.add_argument("--min-avail", type=float, default=50.0)
    ap.add_argument("--show", type=int, default=6)
    a = ap.parse_args()
    {"plan": plan, "run": run, "status": status}[a.cmd](a)


if __name__ == "__main__":
    main()
