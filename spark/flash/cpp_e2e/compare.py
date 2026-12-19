"""Compare e2e runs (gpu-host): tps medians, KLD, smoke checks, prof groups, and greedy agreement between runs.
usage: compare.py <ref run dir> <run dir> [<run dir> ...]
Greedy agreement of two runs = per prompt, common-prefix chars / max length, over both passes of each run
(4 pairings per prompt); within-run agreement is reported for each run too."""
import json,sys,pathlib,statistics,itertools
def load(d):
    d=pathlib.Path(d);s=json.loads((d/'summary.json').read_text())
    g=json.loads((d/'greedy.json').read_text()) if (d/'greedy.json').exists() else None
    return s,g
def cp(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return n/max(len(a),len(b),1)
def agree(g1,g2):
    if not g1 or not g2:return None
    per=[]
    for i in range(len(g1['prompts'])):
        v=[cp(g1['passes'][p][i]['text'],g2['passes'][q][i]['text']) for p in range(2) for q in range(2)]
        per.append(statistics.mean(v))
    return dict(mean_prefix_fraction=round(statistics.mean(per),3),identical_prompts=sum(1 for x in per if x==1.0),per_prompt=[round(x,3) for x in per])
runs=[load(d) for d in sys.argv[1:]];ref=runs[0]
for (s,g),d in zip(runs,sys.argv[1:]):
    t=s.get('tps',{});k=s.get('kld',{})
    print(f"== {s['label']} flags={s.get('flags')} boot_attempts={s.get('boot_attempts')}")
    print('  tps median prose/code/structured:',[t.get(c,{}).get('median') for c in ('prose','code','structured')],' runs:',[t.get(c,{}).get('runs') for c in ('prose','code','structured')])
    print('  greedy tps:',[t.get(c+'_greedy',{}).get('median') for c in ('prose','code','structured')])
    print('  KLD:',k.get('kld'),'top1',k.get('top1_agreement'),'per window',k.get('per_window'))
    print('  smoke:',s.get('smoke',{}).get('checks'))
    p=s.get('prof');print('  prof pass ms mean/median:',p and (round(p['pass_ms_mean'],1),round(p['pass_ms_median'],1)),'step period median:',p and p.get('step_period_ms_median'))
    if p:print('  groups ms/pass:',p['groups_ms_per_pass'])
    if g:print('  greedy within-run identical:',sum(1 for i in range(5) if g['passes'][0][i]['text']==g['passes'][1][i]['text']),'/5; vs ref:',agree(ref[1],g))
