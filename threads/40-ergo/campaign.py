"""T40 Ergo full encode campaign driver (pattern of threads/35 nq35_campaign.py, no shared gpu.lock: this box's GPUs
0 and 1 are ours).  Everything restarts from filesystem state, so `run` is idempotent (watchdog.sh restarts it):

  encoded(L, E) = WORK/L{L}/experts/E{E}.pt     (enc_layer.py saves atomically, skips existing)
  final(L)      = OUT/layers/L{L}/manifest.json  (fin_layer.py: TP4 safetensors + manifest + checks, then moved in)
  COMPLETE      = OUT/COMPLETE (every layer final; sha256 of every file)

  python campaign.py run    [--root R] [--gpus 0,1] [--wpg 3] [--cfg b15] [--recipe full] [--layers 1-63]
  python campaign.py status [--root R]
  touch R/STOP  -> drain (no new launches) and exit; watchdog does not restart while STOP exists.

Host RAM guard (box rule: >= 60 GB available at all times): no launches below --min-avail-launch GB available; below
--min-avail-kill GB the youngest own encode worker is killed (its experts are simply redone later).
"""
import argparse, json, os, re, signal, statistics, subprocess, sys, time, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
NEXP = 256


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + "Z"


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def jdump(o, p):
    json.dump(o, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)


def parse_layers(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def mem_avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


class Campaign:
    def __init__(self, a):
        self.a = a
        self.root = a.root
        for d in ("logs", "fail", "timing"):
            os.makedirs(f"{self.root}/{d}", exist_ok=True)
        self.layers = parse_layers(a.layers)
        self.gpus = [int(x) for x in a.gpus.split(",")]
        self.jobs = []
        cfg = dict(cfg=a.cfg, recipe=a.recipe, work=a.work, out=a.out, cap=a.cap, layers=self.layers,
                   code=self.code_ids())
        old = jload(f"{self.root}/campaign.json")
        if old:
            for k in ("cfg", "recipe", "work", "out", "cap"):
                if old[k] != cfg[k]:
                    raise SystemExit(f"campaign.json has {k}={old[k]!r}, run asked {cfg[k]!r}")
            if old["code"] != cfg["code"]:
                self.alert("code_drift", None, f"{old['code']} -> {cfg['code']}")
                old.setdefault("code_history", []).append(dict(t=now(), code=cfg["code"]))
                old["code"] = cfg["code"]; jdump(old, f"{self.root}/campaign.json")
        else:
            cfg["started"] = now(); jdump(cfg, f"{self.root}/campaign.json")
        self.env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                        CUDA_DEVICE_ORDER="PCI_BUS_ID")
        for k in [k for k in self.env if k.startswith("HF_TOKEN") or k == "HUGGING_FACE_HUB_TOKEN"]:
            self.env.pop(k)

    def code_ids(self):
        h = {}
        for f in ("nqe.py", "ergo_src.py", "ergo_stats.py", "enc_layer.py", "fin_layer.py"):
            h[f] = hashlib.sha256(open(f"{HERE}/{f}", "rb").read()).hexdigest()[:16]
        for f in ("12-reference-encoder/nq_encode.py", "12-reference-encoder/nq_decode.py", "35-nq15/nq15.py"):
            h[f] = hashlib.sha256(open(f"{HERE}/../{f}", "rb").read()).hexdigest()[:16]
        return h

    def log(self, m):
        line = f"{now()} {m}"
        print(line, flush=True)
        open(f"{self.root}/driver.log", "a").write(line + "\n")

    def alert(self, kind, L, msg):
        self.log(f"ALERT {kind} L{L}: {msg}")
        open(f"{self.root}/ALERTS.jsonl", "a").write(json.dumps(dict(t=now(), kind=kind, layer=L, msg=msg)) + "\n")

    # ------------------------------------------------------------------ state
    def done_experts(self, L):
        d = f"{self.a.work}/L{L}/experts"
        if not os.path.isdir(d):
            return set()
        return {int(f[1:-3]) for f in os.listdir(d) if re.fullmatch(r"E\d+\.pt", f)}

    def final(self, L):
        return os.path.exists(f"{self.a.out}/layers/L{L}/manifest.json")

    def cap_ready(self, L):
        return all(os.path.exists(f"{self.a.cap}/L{L}/r{r}.done.json") for r in range(2))

    def fails(self, kind, L):
        return len((jload(f"{self.root}/fail/{kind}_L{L}.json") or {}).get("fails", []))

    def add_fail(self, kind, L, info):
        p = f"{self.root}/fail/{kind}_L{L}.json"
        r = jload(p) or dict(fails=[]); r["fails"].append(info); jdump(r, p)

    def s_per_expert(self):
        t = [c["s"] / c["got"] for c in (jload(f"{self.root}/timing/enc.json") or {}).get("chunks", [])
             if c.get("got", 0) >= 2 and c["rc"] == 0]
        return statistics.median(t[-48:]) if t else self.a.est_s

    # ------------------------------------------------------------------ processes
    def launch(self, kind, L, gpu, cmd, rng=None):
        tag = time.strftime("%m%d%H%M%S", time.gmtime())
        lp = f"{self.root}/logs/{kind}_L{L}_{rng[0] if rng else ''}_{tag}.log"
        env = dict(self.env, CUDA_VISIBLE_DEVICES=str(gpu))
        p = subprocess.Popen(cmd, env=env, stdout=open(lp, "w"), stderr=subprocess.STDOUT, start_new_session=True,
                             close_fds=True, cwd=HERE)
        self.jobs.append(dict(kind=kind, L=L, gpu=gpu, p=p, t0=time.time(), rng=rng, log=lp))
        self.log(f"launch {kind} L{L} {rng or ''} gpu{gpu} pid {p.pid}")

    def kill(self, j):
        j["killed"] = True
        try:
            os.killpg(j["p"].pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        for _ in range(30):
            if j["p"].poll() is not None:
                break
            time.sleep(1)
        try:
            os.killpg(j["p"].pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def reap(self):
        for j in list(self.jobs):
            rc = j["p"].poll()
            if rc is None:
                continue
            self.jobs.remove(j)
            dt = time.time() - j["t0"]; L = j["L"]
            tail = open(j["log"]).read()[-1500:]
            if j["kind"] == "enc":
                a, b = j["rng"]
                have = self.done_experts(L)
                got = len([e for e in range(a, b) if e in have and e not in j["had"]])
                p = f"{self.root}/timing/enc.json"
                r = jload(p) or dict(chunks=[])
                r["chunks"].append(dict(L=L, a=a, b=b, got=got, s=round(dt, 1), gpu=j["gpu"], rc=rc, t=now(),
                                        conc=j["conc"]))
                jdump(r, p)
                self.log(f"enc L{L} {a}:{b} rc {rc} {got} new in {dt:.0f}s ({dt / max(got, 1):.1f} s/expert/worker)")
                if rc != 0 and not j.get("killed"):
                    self.add_fail("enc", L, dict(rng=[a, b], rc=rc, t=now(), tail=tail[-800:]))
                    self.alert("enc_fail", L, f"{a}:{b} rc {rc}: {tail[-400:]}")
            elif j["kind"] == "fin":
                if j.get("killed"):
                    continue
                if rc != 0:
                    self.add_fail("fin", L, dict(rc=rc, t=now(), tail=tail[-800:]))
                    self.alert("fin_fail", L, f"rc {rc}: {tail[-600:]}")
                else:
                    self.log(f"fin L{L} ok in {dt:.0f}s: {tail.strip().splitlines()[-1][:300]}")

    def running(self, kind=None, L=None):
        return [j for j in self.jobs if (kind is None or j["kind"] == kind) and (L is None or j["L"] == L)]

    def next_chunk(self):
        for L in self.layers:
            if self.final(L) or self.fails("enc", L) >= 3 or not self.cap_ready(L):
                continue
            have = self.done_experts(L)
            taken = set()
            for j in self.running("enc", L):
                taken |= set(range(*j["rng"]))
            miss = [e for e in range(NEXP) if e not in have and e not in taken]
            if not miss:
                continue
            a = miss[0]; b = a; n = 0
            while b < NEXP and b not in taken and n < self.a.chunk:
                n += b not in have; b += 1
            return L, a, b, have
        return None

    def schedule(self):
        av = mem_avail_gb()
        if av < self.a.min_avail_kill:
            enc = sorted(self.running("enc"), key=lambda j: -j["t0"])
            if enc:
                self.alert("mem_guard", enc[0]["L"], f"MemAvailable {av:.1f} GB < {self.a.min_avail_kill}: kill pid {enc[0]['p'].pid}")
                self.kill(enc[0])
            return
        if av < self.a.min_avail_launch or os.path.exists(f"{self.root}/STOP"):
            return
        # finalize: one at a time, on the least busy GPU
        for L in self.layers:
            if (not self.final(L) and len(self.done_experts(L)) == NEXP and not self.running("enc", L)
                    and not self.running("fin") and self.fails("fin", L) < 2):
                busy = [j["gpu"] for j in self.jobs]
                g = min(self.gpus, key=lambda i: busy.count(i))
                self.launch("fin", L, g, [PY, f"{HERE}/fin_layer.py", "--layer", str(L), "--work", self.a.work,
                                          "--out", self.a.out, "--campaign", f"{self.root}/campaign.json"])
                return
        for g in self.gpus:
            if len([j for j in self.running("enc") if j["gpu"] == g]) < self.a.wpg:
                nc = self.next_chunk()
                if nc is None:
                    return
                L, a, b, have = nc
                self.launch("enc", L, g, [PY, f"{HERE}/enc_layer.py", "--layer", str(L), "--experts", f"{a}:{b}",
                                          "--work", self.a.work, "--cfg", self.a.cfg, "--recipe", self.a.recipe,
                                          "--cap", self.a.cap, "--mem-frac", str(self.a.mem_frac)], rng=(a, b))
                self.jobs[-1]["had"] = set(have); self.jobs[-1]["conc"] = len(self.running("enc"))
                return            # one launch per tick: staggers process start-up (host RAM, disk)

    def all_final(self):
        return all(self.final(L) for L in self.layers)

    def status(self):
        lay = {L: dict(enc=len(self.done_experts(L)), final=self.final(L)) for L in self.layers}
        n_done = sum(v["enc"] if not v["final"] else NEXP for v in lay.values())
        n_tot = NEXP * len(self.layers)
        spe = self.s_per_expert()
        rate = len(self.gpus) * self.a.wpg / spe                       # experts / s (all workers)
        hist = jload(f"{self.root}/timing/progress.json") or dict(points=[])
        hist["points"] = (hist["points"] + [[time.time(), n_done]])[-720:]
        jdump(hist, f"{self.root}/timing/progress.json")
        pts = [p for p in hist["points"] if p[0] > time.time() - 3 * 3600]
        obs = (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0]) if len(pts) > 2 and pts[-1][0] > pts[0][0] + 600 else None
        r = obs or rate
        eta_h = (n_tot - n_done) / r / 3600 if r > 0 else None
        st = dict(t=now(), n_done=n_done, n_total=n_tot, n_final=sum(v["final"] for v in lay.values()),
                  s_per_expert_worker=round(spe, 1), experts_per_h_est=round(rate * 3600), experts_per_h_obs=
                  round(obs * 3600) if obs else None, eta_h=round(eta_h, 1) if eta_h else None,
                  eta=time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(time.time() + eta_h * 3600)) if eta_h else None,
                  mem_avail_gb=round(mem_avail_gb(), 1),
                  jobs=[dict(kind=j["kind"], L=j["L"], gpu=j["gpu"], rng=j["rng"], pid=j["p"].pid,
                             age=round(time.time() - j["t0"])) for j in self.jobs],
                  layers={L: v for L, v in lay.items() if v["enc"] or v["final"]})
        jdump(st, f"{self.root}/status.json")

    def write_complete(self):
        files = {}
        for L in self.layers:
            m = json.load(open(f"{self.a.out}/layers/L{L}/manifest.json"))
            for f, v in m["files"].items():
                files[f"layers/L{L}/{f}"] = v
            files[f"layers/L{L}/manifest.json"] = dict(sha256=hashlib.sha256(
                open(f"{self.a.out}/layers/L{L}/manifest.json", "rb").read()).hexdigest())
        jdump(dict(format="nestquant-v1", model="Amazon-FMR/Ergo", tp=4, layers=self.layers, files=files,
                   campaign=jload(f"{self.root}/campaign.json"), time=now()), f"{self.a.out}/COMPLETE")
        self.log("COMPLETE written")

    def run(self):
        open(f"{self.root}/driver.pid", "w").write(str(os.getpid()))
        self.log(f"driver start pid {os.getpid()} gpus {self.gpus} wpg {self.a.wpg} cfg {self.a.cfg} recipe {self.a.recipe}")
        last = 0
        stop = False

        def on_term(*_):
            nonlocal stop
            stop = True
        signal.signal(signal.SIGTERM, on_term)
        while not stop:
            self.reap()
            if self.all_final():
                if not os.path.exists(f"{self.a.out}/COMPLETE"):
                    self.write_complete()
                self.status(); self.log("ALL DONE"); return
            if os.path.exists(f"{self.root}/STOP") and not self.jobs:
                self.log("STOP file and no jobs: exit"); self.status(); return
            self.schedule()
            if time.time() - last > 60:
                self.status(); last = time.time()
            time.sleep(3)
        self.log("SIGTERM: driver exits, workers keep running (orphans finish their chunk; resume skips them)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--root", default="/data/Jarrel/ergo-nq/campaign")
    ap.add_argument("--work", default="/pool/jarrelscy/ergo-nq-work")
    ap.add_argument("--out", default="/pool/jarrelscy/models/Ergo-NestQuant-1.5-4bit")
    ap.add_argument("--cap", default="/pool/jarrelscy/ergo-nq-cap")
    ap.add_argument("--cfg", default="b15")
    ap.add_argument("--recipe", default="full")
    ap.add_argument("--layers", default="1-63")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--wpg", type=int, default=3)
    ap.add_argument("--mem-frac", type=float, default=0.24)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--est-s", type=float, default=90.0)
    ap.add_argument("--min-avail-launch", type=float, default=72.0)
    ap.add_argument("--min-avail-kill", type=float, default=62.0)
    a = ap.parse_args()
    os.makedirs(a.root, exist_ok=True)
    if a.cmd == "status":
        st = jload(f"{a.root}/status.json")
        print(json.dumps({k: v for k, v in st.items() if k != "layers"}, indent=1))
        print(" ".join(f"L{L}:{v['enc']}{'F' if v['final'] else ''}" for L, v in st["layers"].items()))
        return
    Campaign(a).run()


if __name__ == "__main__":
    main()
