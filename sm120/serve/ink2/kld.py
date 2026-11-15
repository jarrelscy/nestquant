"""Teacher-forced top-k prompt logprobs from the server, and KLD between two saved runs.
  kld.py dump LABEL [URL]   -> /data/Jarrel/ink2nq/kld/LABEL.json (prompt_logprobs=20 over a fixed text set)
  kld.py cmp REF TEST       -> mean KLD(REF||TEST) on REF's top-20 support (renormalised), per text and overall
No native logits exist locally, so this compares serving modes against each other (e.g. static vs float vs a
larger hot set), not against the README reference."""
import json,math,os,sys,urllib.request
OUT='/data/Jarrel/ink2nq/kld'
TEXTS=[
 "The French Revolution began in 1789 with the storming of the Bastille. Over the following decade, the monarchy was abolished, a republic was declared, and the country went through periods of radical change including the Reign of Terror. Historians continue to debate the causes, pointing to fiscal crisis, Enlightenment ideas, and food shortages.",
 "def merge_sort(a):\n    if len(a) <= 1:\n        return a\n    mid = len(a) // 2\n    left = merge_sort(a[:mid])\n    right = merge_sort(a[mid:])\n    out = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    return out + left[i:] + right[j:]\n",
 "Photosynthesis converts light energy into chemical energy. In the light-dependent reactions, water is split and oxygen is released, while ATP and NADPH are produced. The Calvin cycle then uses these to fix carbon dioxide into sugars.",
 "To solve 3x + 7 = 22, subtract 7 from both sides to get 3x = 15, then divide by 3 to get x = 5. Checking: 3 times 5 is 15, plus 7 is 22, so the answer is correct.",
 "SELECT customer_id, COUNT(*) AS orders, SUM(total) AS revenue\nFROM orders\nWHERE created_at >= '2026-01-01'\nGROUP BY customer_id\nHAVING COUNT(*) > 3\nORDER BY revenue DESC\nLIMIT 10;",
 "東京は日本の首都であり、世界で最も人口の多い都市圏の一つです。江戸時代には江戸と呼ばれ、徳川幕府の本拠地でした。",
]
def dump(label,url):
    key=os.environ.get('BENCH_KEY','');res=[]
    for t in TEXTS:
        body=dict(model='local',prompt=t,max_tokens=1,temperature=0,prompt_logprobs=20)
        rq=urllib.request.Request(url+'/v1/completions',json.dumps(body).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+key})
        r=json.load(urllib.request.urlopen(rq,timeout=600))
        pl=r['choices'][0].get('prompt_logprobs') or r.get('prompt_logprobs')
        res.append([{k:v['logprob'] for k,v in p.items()} if p else None for p in pl])
    os.makedirs(OUT,exist_ok=True);json.dump(res,open(f'{OUT}/{label}.json','w'))
    print('saved',label,[len(x) for x in res])
def kl(p,q):
    ks=list(p);a=[math.exp(p[k]) for k in ks];za=sum(a)
    fl=min(q.values())-2.3                     # tokens missing from TEST's top-20: floor ~ 10x below its 20th
    b=[math.exp(q.get(k,fl)) for k in ks];zb=sum(b)
    return sum(x/za*math.log((x/za)/(y/zb)) for x,y in zip(a,b))
def cmp(ref,test):
    R=json.load(open(f'{OUT}/{ref}.json'));T=json.load(open(f'{OUT}/{test}.json'));tot=[]
    for i,(r,t) in enumerate(zip(R,T)):
        v=[kl(a,b) for a,b in zip(r,t) if a and b];tot+=v
        print(f'text{i} n={len(v)} kld={sum(v)/len(v):.4f}')
    print(f'{ref}->{test} mean KLD {sum(tot)/len(tot):.4f} over {len(tot)} positions')
if __name__=='__main__':
    if sys.argv[1]=='dump':dump(sys.argv[2],sys.argv[3] if len(sys.argv)>3 else 'http://localhost:8001')
    else:cmp(sys.argv[2],sys.argv[3])
