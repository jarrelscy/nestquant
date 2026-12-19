"""Torch-profiler decode trace: start_profile, one 40-token request (E2E_PROF_TOKENS) (code prompt, server default sampling), stop_profile.
usage: python3 prof.py <runtime dir on host> <out.json>"""
import json,os,sys,time,glob,urllib.request,subprocess
URL="http://127.0.0.1:"+os.environ.get("NQ_PORT","8001");H={"Authorization":"Bearer "+os.environ["VLLM_API_KEY"],"Content-Type":"application/json"}
def post(path,body=None):
    return urllib.request.urlopen(urllib.request.Request(URL+path,data=json.dumps(body or {}).encode(),headers=H,method="POST"),timeout=1800).read()
rt=sys.argv[1];before=set(glob.glob(rt+"/prof/dp0*.pt.trace.json.gz"))
post("/start_profile")
post("/v1/chat/completions",dict(model="glm-5.3-flash-nq",messages=[dict(role="user",content="Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, with docstrings and unit tests.")],max_tokens=int(os.environ.get("E2E_PROF_TOKENS","40")),ignore_eos=True))
post("/stop_profile")
new=None
for _ in range(120):
    new=sorted(set(glob.glob(rt+"/prof/dp0*.pt.trace.json.gz"))-before)
    if new:
        s1=os.path.getsize(new[-1]);time.sleep(5)
        if os.path.getsize(new[-1])==s1:break
    time.sleep(5)
if not new:raise SystemExit("no trace written")
subprocess.run([sys.executable,os.path.join(os.path.dirname(os.path.abspath(__file__)),"decgroup.py"),new[-1],"--json",sys.argv[2]],check=True)
