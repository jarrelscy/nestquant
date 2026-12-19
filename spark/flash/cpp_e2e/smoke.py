"""Smoke test for the DFlash2 Spark variant. Python stdlib only; run on the Spark host.

    VLLM_API_KEY=... python3 smoke.py --runtime-dir $NQ_FLASH_DATA/dflash2-runtime

Checks: health + model id; a one-word Paris answer; a short code generation;
a ~60K-token needle in a haystack; a tool-call round trip; DFlash2 acceptance
(mean accepted length per verify step) from /metrics; c1 decode tok/s for prose
and code; peak host memory and memory-guard headroom over the smoke window and
the whole run (guard host-memory.jsonl). Writes one JSON summary
(smoke-<UTC time>.json in the runtime dir) and prints its path. The API key is
read from the environment and never written or printed.
"""
import argparse,ast,json,os,pathlib,random,re,subprocess,sys,time,urllib.error,urllib.request

GiB=1<<30
ap=argparse.ArgumentParser()
ap.add_argument('--base',default=os.environ.get('NQ_SMOKE_BASE',f"http://127.0.0.1:{os.environ.get('NQ_PORT','8001')}"))
ap.add_argument('--model',default='glm-5.3-flash-nq')
ap.add_argument('--runtime-dir',default=str(pathlib.Path(os.environ.get('NQ_FLASH_DATA',str(pathlib.Path.home()/'nq-flash')))/'dflash2-runtime'))
ap.add_argument('--container',default=os.environ.get('NQ_FLASH_CONTAINER','nq-spark-flash-dflash2'))
ap.add_argument('--needle-tokens',type=int,default=60000)
ap.add_argument('--max-model-len',type=int,default=int(os.environ.get('NQ_MAXLEN','65536')))
ap.add_argument('--skip',default='',help='comma list: needle,tool,code,paris,speed')
args=ap.parse_args()
KEY=os.environ.get('VLLM_API_KEY')
if not KEY:raise SystemExit('Set VLLM_API_KEY in the environment')
RT=pathlib.Path(args.runtime_dir);skip=set(filter(None,args.skip.split(',')))

def req(path,body=None,timeout=600,auth=True,raw=False):
    h={'Content-Type':'application/json'}
    if auth:h['Authorization']='Bearer '+KEY
    r=urllib.request.Request(args.base+path,data=None if body is None else json.dumps(body).encode(),headers=h,method='GET' if body is None else 'POST')
    with urllib.request.urlopen(r,timeout=timeout) as f:
        data=f.read()
        return data.decode() if raw else json.loads(data)

def metrics():
    try:text=req('/metrics',raw=True,timeout=30)
    except Exception as e:return {'error':type(e).__name__}
    out={'per_pos':{}}
    for line in text.splitlines():
        if not line.startswith('vllm:spec_decode'):continue
        m=re.match(r'(vllm:spec_decode_[a-z_]+?)(?:_total)?(\{[^}]*\})?\s+([0-9.eE+-]+)$',line)
        if not m:continue
        name,labels,val=m.group(1),m.group(2) or '',float(m.group(3))
        if name.endswith('_per_pos'):
            pos=re.search(r'position="(\d+)"',labels)
            if pos:out['per_pos'][pos.group(1)]=out['per_pos'].get(pos.group(1),0)+val
        else:out[name]=out.get(name,0)+val
    return out

def accept(a,b):
    if 'error' in a or 'error' in b:return {'error':'metrics unavailable'}
    d=lambda k:b.get(k,0)-a.get(k,0)
    drafts=d('vllm:spec_decode_num_drafts');dt=d('vllm:spec_decode_num_draft_tokens');acc=d('vllm:spec_decode_num_accepted_tokens')
    per={p:b['per_pos'].get(p,0)-a['per_pos'].get(p,0) for p in sorted(b['per_pos'],key=int)}
    return dict(verify_steps=drafts,draft_tokens=dt,accepted_tokens=acc,
        mean_accepted_length_per_step=(1+acc/drafts) if drafts else None,
        mean_accepted_drafts_per_step=(acc/drafts) if drafts else None,
        draft_acceptance_rate=(acc/dt) if dt else None,
        per_position_acceptance={p:(v/drafts if drafts else None) for p,v in per.items()})

def chat(messages,max_tokens,temperature=None,timeout=900,**extra):
    body=dict(model=args.model,messages=messages,max_tokens=max_tokens,stream=True,stream_options={'include_usage':True},**extra)
    if temperature is not None:body['temperature']=temperature
    r=urllib.request.Request(args.base+'/v1/chat/completions',data=json.dumps(body).encode(),
        headers={'Content-Type':'application/json','Authorization':'Bearer '+KEY},method='POST')
    t0=time.monotonic();first=last=None;text=[];usage=None;finish=None
    with urllib.request.urlopen(r,timeout=timeout) as f:
        for raw in f:
            line=raw.decode().strip()
            if not line.startswith('data:'):continue
            data=line[5:].strip()
            if data=='[DONE]':break
            ev=json.loads(data)
            if ev.get('usage'):usage=ev['usage']
            for ch in ev.get('choices',[]):
                delta=ch.get('delta',{})
                piece=(delta.get('content') or '')+(delta.get('reasoning_content') or delta.get('reasoning') or '')
                if piece:
                    now=time.monotonic();first=first or now;last=now;text.append(delta.get('content') or '')
                finish=ch.get('finish_reason') or finish
    n=(usage or {}).get('completion_tokens')
    decode=(n-1)/(last-first) if n and n>1 and last and first and last>first else None
    return dict(text=''.join(text),completion_tokens=n,prompt_tokens=(usage or {}).get('prompt_tokens'),
        ttft_s=(first-t0) if first else None,decode_tokens_per_s=decode,wall_s=time.monotonic()-t0,finish_reason=finish)

def guard_rows():
    p=RT/'guard'/'host-memory.jsonl';rows=[]
    if p.exists():
        for line in p.read_text().splitlines():
            try:r=json.loads(line);rows.append((r['time'],r['host']['memory_available_bytes'],r['host']['memory_all_bytes']))
            except Exception:pass
    return rows

def memory(t0,t1):
    rows=guard_rows()
    def summ(sel):
        if not sel:return None
        avail=min(a for _,a,_ in sel);total=sel[-1][2]
        return dict(samples=len(sel),min_available_gib=round(avail/GiB,3),peak_used_gib=round((total-avail)/GiB,3),
                    total_gib=round(total/GiB,3),headroom_above_5gib_stop=round((avail-5*GiB)/GiB,3),
                    headroom_above_4gib_kill=round((avail-4*GiB)/GiB,3))
    out=dict(smoke_window=summ([r for r in rows if t0<=r[0]<=t1]),whole_guard_log=summ(rows),
             guard_tripped=(RT/'guard'/'host-memory-guard.json').exists())
    try:out['docker_stats']=subprocess.check_output(['docker','stats','--no-stream','--format','{{json .}}',args.container],text=True,timeout=30,stderr=subprocess.DEVNULL).strip()
    except Exception as e:out['docker_stats']=f'unavailable: {type(e).__name__}'
    return out

def routing():
    try:
        r=json.loads((RT/'routing.json').read_text())
        return {k:{f:v.get(f) for f in ('token_rows','hit_rate','mean_hot_of_8','hot_salience_coverage','desired_pool_hit_rate')} for k,v in r.get('total',{}).items()}
    except Exception as e:return {'error':type(e).__name__}

def haystack(target):
    rng=random.Random(20261215)
    subj=['The harbor clerk','A glassblower','The night auditor','An orchard keeper','The tram inspector','A cartographer','The archivist','A beekeeper']
    verb=['catalogued','repainted','measured','misplaced','repaired','described','counted','photographed']
    obj=['seventeen copper kettles','a ledger of tide tables','the north stairwell','three crates of slate','a faded weather map','the east greenhouse','a box of brass keys','the old signal lamp']
    tail=['before the rain arrived.','while the bells rang twice.','during the long inventory week.','after the market closed.','near the river warehouse.','under a grey morning sky.']
    sent=lambda i:f'Record {i}: {rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)} {rng.choice(tail)}'
    probe=' '.join(sent(i) for i in range(200))
    try:ratio=req('/tokenize',dict(model=args.model,prompt=probe))['count']/200
    except Exception:ratio=len(probe)/200/3.5
    n=int(target/ratio);rng.seed(20261215)
    lines=[sent(i) for i in range(n)]
    code=f'{rng.randrange(1000,9999)}-{rng.choice(["AMBER","COBALT","SAFFRON","VIOLET"])}-{rng.randrange(100,999)}'
    lines.insert(n//2,f'Important: the vault access code for the lighthouse archive is {code}. Remember it.')
    return '\n'.join(lines),code,ratio

summary=dict(schema='nq-dflash2-smoke-v1',base=args.base,model=args.model,started_at=time.time(),checks={},
             note='Untested-variant smoke test; numbers are single-run observations, not benchmarks.')
T0=time.time();m0=metrics();ok=True
def check(name,fn):
    global ok
    if any(name==k or name.startswith(k+'_') for k in skip):summary['checks'][name]={'skipped':True};return  # 'needle' skips needle_60k, 'tool' skips tool_call
    t=time.time()
    try:res=fn();res.setdefault('pass',True)
    except Exception as e:res={'pass':False,'error':f'{type(e).__name__}: {str(e)[:300]}'}
    res['elapsed_s']=round(time.time()-t,2);summary['checks'][name]=res;ok&=bool(res['pass'])
    print(json.dumps({name:{k:v for k,v in res.items() if k not in ('text','sample')}}),flush=True)

def health():
    try:h=urllib.request.urlopen(args.base+'/health',timeout=30).status
    except urllib.error.HTTPError as e:h=e.code
    ids=[m['id'] for m in req('/v1/models')['data']]
    return {'pass':h==200 and args.model in ids,'health_status':h,'models':ids}
check('health',health)

def paris():
    r=chat([{'role':'user','content':'What is the capital of France? Answer with exactly one word.'}],16,temperature=0)
    w=re.sub(r'[^a-z]','',r['text'].strip().lower())
    return {'pass':w=='paris','answer':r['text'].strip()[:80]}
check('paris',paris)

def code():
    r=chat([{'role':'user','content':'Write a Python function is_prime(n: int) -> bool. Reply with only one Python code block.'}],400,temperature=0)
    m=re.search(r'```(?:python)?\n(.*?)```',r['text'],re.S);src=m.group(1) if m else r['text']
    try:tree=ast.parse(src);compiled=True
    except SyntaxError:tree=None;compiled=False
    has=bool(tree) and any(isinstance(n,ast.FunctionDef) and n.name=='is_prime' for n in ast.walk(tree))
    return {'pass':compiled and has,'parses':compiled,'defines_is_prime':has,'completion_tokens':r['completion_tokens'],'sample':src[:600]}
check('code',code)

def speed(kind,prompt):
    a=metrics()
    r=chat([{'role':'user','content':prompt}],512)
    b=metrics()
    return {'pass':bool(r['decode_tokens_per_s']),'decode_tokens_per_s':r['decode_tokens_per_s'],'completion_tokens':r['completion_tokens'],
            'ttft_s':r['ttft_s'],'finish_reason':r['finish_reason'],'acceptance':accept(a,b),
            'method':'(completion_tokens-1)/(last-first streamed content time), c1, server default sampling (temperature 0.7, top_p 0.95)'}
check('speed_prose',lambda:speed('prose','Write a detailed 450-word essay on the history of lighthouses and the people who kept them. Plain prose, no lists.'))
check('speed_code',lambda:speed('code','Implement a thread-safe LRU cache class in Python with get, put, delete and a capacity limit, followed by pytest unit tests. Code only.'))

def needle():
    target=min(args.needle_tokens,args.max_model_len-1024)
    hay,code_,ratio=haystack(target-200)
    a=metrics()
    r=chat([{'role':'system','content':'Answer from the document only.'},
            {'role':'user','content':hay+'\n\nQuestion: what is the vault access code for the lighthouse archive? Reply with the code only.'}],32,temperature=0,timeout=3600)
    b=metrics();pt=r['prompt_tokens'] or 0
    return {'pass':code_ in r['text'] and pt<=args.max_model_len,'expected':code_,'answer':r['text'].strip()[:80],'prompt_tokens':pt,
            'ttft_s':r['ttft_s'],'prefill_tokens_per_s':(pt/r['ttft_s']) if pt and r['ttft_s'] else None,'tokens_per_filler_sentence':round(ratio,2),'acceptance':accept(a,b)}
check('needle_60k',needle)

def tool():
    tools=[{'type':'function','function':{'name':'get_current_weather','description':'Current weather for a city',
            'parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}]
    msgs=[{'role':'user','content':'What is the weather in Tokyo right now? Use the tool.'}]
    r1=req('/v1/chat/completions',dict(model=args.model,messages=msgs,tools=tools,tool_choice='auto',temperature=0,max_tokens=256))
    m=r1['choices'][0]['message'];calls=m.get('tool_calls') or []
    if not calls:return {'pass':False,'stage':'no tool call','content':(m.get('content') or '')[:200]}
    c=calls[0];fargs=json.loads(c['function']['arguments'] or '{}')
    msgs+=[{'role':'assistant','content':m.get('content') or '','tool_calls':[c]},
           {'role':'tool','tool_call_id':c['id'],'content':json.dumps({'city':fargs.get('city'),'temperature_c':17,'condition':'light rain'})}]
    r2=req('/v1/chat/completions',dict(model=args.model,messages=msgs,tools=tools,temperature=0,max_tokens=200))
    final=r2['choices'][0]['message'].get('content') or ''
    good=c['function']['name']=='get_current_weather' and 'tokyo' in str(fargs.get('city','')).lower() and '17' in final
    return {'pass':good,'tool_name':c['function']['name'],'arguments':fargs,'final':final[:200]}
check('tool_call',tool)

T1=time.time();m1=metrics()
summary.update(finished_at=T1,all_pass=ok,acceptance_whole_smoke=accept(m0,m1),memory=memory(T0,T1),routing=routing(),
               num_spec=os.environ.get('NUM_SPEC'),launch_receipt=(json.loads((RT/'portable-launch-receipt.json').read_text()) if (RT/'portable-launch-receipt.json').exists() else None))
out=RT/time.strftime('smoke-%Y%m%dT%H%M%SZ.json',time.gmtime());out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(summary,indent=1))
print(json.dumps({'summary':str(out),'all_pass':ok}))
sys.exit(0 if ok else 1)
