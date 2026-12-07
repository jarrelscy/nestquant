"""CPU test of Runtime._load_net fallbacks: (1) ERGO_NET present + ERGO_SALP=1 -> JTPredictor; (2) ERGO_NET missing ->
net_cnt.pt with a warning; (3) jT ckpt but ERGO_SALP off -> net_cnt.pt with a warning; (4) neither file -> None (EMA).
  NQ_HOME=<tree> python test_predfallback_cpu.py"""
import importlib.util, logging, os, shutil, sys, tempfile
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
PD = "/pool/jarrelscy/models/Ergo-NQ-serve/serving/predictor"
logging.basicConfig(level=logging.WARNING)


def mod(salp):
    os.environ.pop("ERGO_SALP", None)
    if salp:
        os.environ["ERGO_SALP"] = "1"
    spec = importlib.util.spec_from_file_location(f"en{salp}", f"{HERE}/ergo_nq.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


d = tempfile.mkdtemp(); os.makedirs(f"{d}/serving/predictor")
shutil.copy(f"{PD}/net_cnt.pt", f"{d}/serving/predictor/net_cnt.pt")
fb = f"{d}/serving/predictor/net_cnt.pt"
pr = np.random.default_rng(0).random((63, 256)) * 100 + 1
ok = True
for salp, npath, want in ((1, f"{PD}/jt_sal.pt", "JTPredictor"), (1, f"{d}/missing.pt", "NetPredictor"),
                          (0, f"{PD}/jt_sal.pt", "NetPredictor")):
    E = mod(salp); r = E.Runtime.__new__(E.Runtime); r.dev = torch.device("cpu")
    net = r._load_net(npath, pr, fb)
    got = type(net).__name__
    print(f"ERGO_SALP={salp} ERGO_NET={os.path.basename(npath)} -> {got} ({r.net_path})", "OK" if got == want else "FAIL")
    ok &= got == want
os.remove(fb)
E = mod(1); r = E.Runtime.__new__(E.Runtime); r.dev = torch.device("cpu")
n = r._load_net(f"{d}/missing.pt", pr, fb); print("no files -> ", n, "OK" if n is None else "FAIL"); ok &= n is None
shutil.rmtree(d)
print("ALL PASS" if ok else "FAIL")
