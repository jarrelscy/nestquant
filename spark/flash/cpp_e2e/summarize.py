"""Collect one e2e run dir into summary.json (stdlib only). KLD is added later by kld_score.py on gpu-host."""
import json,sys,pathlib,statistics,glob
rd=pathlib.Path(sys.argv[1]);S={'run_dir':str(rd),'label':rd.name}
def rj(p):
    try:return json.loads(pathlib.Path(p).read_text())
    except Exception:return None
S['git_rev']=(rd/'GIT_REV').read_text().strip() if (rd/'GIT_REV').exists() else None
S['flags']=[l for l in (rd/'flags.txt').read_text().splitlines() if l] if (rd/'flags.txt').exists() else []
S['build']=(rd/'build.txt').read_text().strip() if (rd/'build.txt').exists() else None
S['boot_attempts']=int((rd/'boot_attempts').read_text()) if (rd/'boot_attempts').exists() else None
S['boot_seconds']=int((rd/'boot_seconds').read_text()) if (rd/'boot_seconds').exists() else None
if (rd/'tps.jsonl').exists():
    rows=[json.loads(l) for l in (rd/'tps.jsonl').read_text().splitlines() if l.strip()];T={}
    for r in rows:
        k=r['case']+('_greedy' if r['temperature']==0.0 else '');T.setdefault(k,[]).append(r)
    S['tps']={k:dict(runs=[x['tps'] for x in v],median=statistics.median(x['tps'] for x in v),mean=round(statistics.mean(x['tps'] for x in v),2),
        accepted_len=[x['accepted_len'] for x in v]) for k,v in T.items()}
g=rj(rd/'greedy.json')
if g:S['greedy']=dict(within_run_identical=g['within_run_identical'],within_run=g['within_run'])
p=rj(rd/'prof.json')
if p:S['prof']={k:p[k] for k in ('passes','pass_ms_mean','pass_ms_median','busy_pct','step_period_ms_median','step_period_ms_mean','groups_ms_per_pass','groups_calls_per_pass','between_passes_ms_per_step')}
sm=sorted(glob.glob(str(rd/'smoke-*.json')))
if sm:
    x=rj(sm[-1]);S['smoke']=dict(all_pass=x.get('all_pass'),checks={k:(v.get('pass') if isinstance(v,dict) else v) for k,v in x.get('checks',{}).items()},guard_tripped=x.get('memory',{}).get('guard_tripped'))
k=rj(rd/'kld-status.json')
if k:S['kld_capture']=k
S['guard_stop']=rj(rd/'host-memory-guard.json') is not None
st=rj(rd/'final-container-state.json')
if st:S['container_final']={kk:st.get(kk) for kk in ('Status','ExitCode','OOMKilled','Error')}
old=rj(rd/'summary.json') or {}
for kk in ('kld',):
    if kk in old:S[kk]=old[kk]
(rd/'summary.json').write_text(json.dumps(S,indent=1));print(json.dumps({k:v for k,v in S.items() if k in ('label','tps','greedy','smoke','guard_stop')},indent=1)[:3000])
