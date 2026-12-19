"""Greedy (temperature 0) outputs on 5 fixed prompts, two passes, same server. stdlib only.
usage: python3 greedy.py out.json   (reads VLLM_API_KEY, NQ_PORT)"""
import json,os,sys,time,urllib.request
URL="http://127.0.0.1:"+os.environ.get("NQ_PORT","8001");H={"Authorization":"Bearer "+os.environ["VLLM_API_KEY"],"Content-Type":"application/json"}
PROMPTS=["Explain in detail how a household refrigerator works, step by step.",
 "Write a Python function that parses ISO 8601 durations such as P3DT4H12M and returns the total number of seconds. Include tests.",
 "List the first 30 prime numbers, then explain the sieve of Eratosthenes and its time complexity.",
 "Translate into French: 'The quick brown fox jumps over the lazy dog while the old farmer sleeps under the tree.' Then explain the grammar choices.",
 "Write a YAML configuration for a web service with a Postgres database, a Redis cache, structured logging and dev, staging and prod environments."]
def ask(p):
    b=dict(model="glm-5.3-flash-nq",messages=[dict(role="user",content=p)],max_tokens=256,temperature=0.0,seed=0)
    t=time.time();r=json.load(urllib.request.urlopen(urllib.request.Request(URL+"/v1/chat/completions",data=json.dumps(b).encode(),headers=H),timeout=1800))
    m=r["choices"][0]["message"];return dict(text=(m.get("content") or "")+"\x00"+(m.get("reasoning_content") or m.get("reasoning") or ""),completion_tokens=r["usage"]["completion_tokens"],seconds=round(time.time()-t,2))
def cp(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return n
res={"prompts":PROMPTS,"passes":[]}
for rep in range(2):res["passes"].append([ask(p) for p in PROMPTS]);print("greedy pass",rep,"done",flush=True)
A,B=res["passes"];res["within_run"]=[dict(identical=a["text"]==b["text"],common_prefix_chars=cp(a["text"],b["text"]),len_a=len(a["text"]),len_b=len(b["text"])) for a,b in zip(A,B)]
res["within_run_identical"]=sum(x["identical"] for x in res["within_run"])
json.dump(res,open(sys.argv[1],"w"),indent=1);print("within-run identical %d/5"%res["within_run_identical"])
