# usage: K=<api key> [Q=<tail question>] [MAXTOK=n (ignore_eos)] needle.py TARGET_TOKENS
# needle at depth 0.5 in a ~TARGET-token chat prompt on :8011; streams the answer, reports TTFT (prefill) and decode tok/s
import json,os,sys,time,urllib.request,random
K=os.environ['K'];U='http://localhost:8011'
TARGET=int(sys.argv[1]) if len(sys.argv)>1 else 950000
def post(p,b,**kw):return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Authorization':'Bearer '+K,'Content-Type':'application/json'}),timeout=7200,**kw)
random.seed(0)
subj=['The river','A merchant','The old library','Every winter the village','The committee','A young engineer','The lighthouse','Our neighbour']
verb=['recorded','discussed','repaired','forgot about','painted','measured','sold','described']
obj=['the northern bridge','a set of brass instruments','the harvest accounts','an unusual storm','the market square','three wooden boats','the railway timetable','a box of letters']
para=lambda:' '.join(f'{random.choice(subj)} {random.choice(verb)} {random.choice(obj)} in {random.randint(1700,1999)}.' for _ in range(40))
p1=para();n1=json.load(post('/tokenize',{'model':'local','prompt':p1}))['count']
nparas=int(TARGET/n1)
paras=[para() for _ in range(nparas)]
needle='The secret passphrase for the vault is violet-harbor-4817.'
q0='\n\nWhat is the secret passphrase for the vault? Answer with the passphrase only.'
paras.insert(nparas//2,needle)
q=os.environ.get('Q',q0)
body={'model':'local','messages':[{'role':'user','content':'\n'.join(paras)+q}],'max_tokens':int(os.environ.get('MAXTOK',1024)),'ignore_eos':bool(os.environ.get('MAXTOK')),'temperature':0,'stream':True,'stream_options':{'include_usage':True}}
t0=time.time();tf=None;txt='';n=0;pt=0;tl=None
for l in post('/v1/chat/completions',body):
    l=l.decode().strip()
    if not l.startswith('data:') or l=='data: [DONE]':continue
    d=json.loads(l[5:])
    dl=d['choices'][0]['delta'] if d.get('choices') else {}
    c=(dl.get('content') or '')+(dl.get('reasoning_content') or dl.get('reasoning') or '')
    if c:
        tl=time.time()
        if tf is None:tf=tl
        txt+=c
    if d.get('usage'):n=d['usage']['completion_tokens'];pt=d['usage']['prompt_tokens']
print(f'prompt {pt} tok, TTFT {tf-t0:.0f}s (prefill {pt/(tf-t0):.0f} tok/s), decode {(n-1)/(tl-tf):.1f} tok/s over {n} tok')
print('PASS' if '4817' in txt and 'violet' in txt.lower() else 'FAIL', repr(txt[-300:]))
