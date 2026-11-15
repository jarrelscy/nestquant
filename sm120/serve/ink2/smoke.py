"""temp-0 smoke for the ink2 server: factual, short code, reasoning with thinking. usage: smoke.py [URL] [MODEL]"""
import json,os,sys,urllib.request
URL=sys.argv[1] if len(sys.argv)>1 else 'http://localhost:8001/v1';MODEL=sys.argv[2] if len(sys.argv)>2 else 'local'
KEY=os.environ.get('BENCH_KEY')
def ask(msg,think,mt):
    b=dict(model=MODEL,messages=[{'role':'user','content':msg}],max_tokens=mt,temperature=0,chat_template_kwargs={'enable_thinking':think})
    h={'Content-Type':'application/json'}
    if KEY:h['Authorization']=f'Bearer {KEY}'
    r=json.load(urllib.request.urlopen(urllib.request.Request(URL+'/chat/completions',json.dumps(b).encode(),h),timeout=1800))
    m=r['choices'][0]['message'];return m.get('reasoning_content') or m.get('reasoning') or '',m.get('content') or '',r['usage']
for name,msg,think,mt in (('fact','What is the capital of Australia? Answer in one sentence.',False,64),
                          ('code','Write a Python function is_prime(n) that returns True if n is prime. Code only.',False,256),
                          ('reason','A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?',True,2048)):
    th,c,u=ask(msg,think,mt)
    print(f'=== {name} ({u["completion_tokens"]} tok)');print(('[think] '+th[:600]+'\n') if th else '',c[:1200],flush=True)
