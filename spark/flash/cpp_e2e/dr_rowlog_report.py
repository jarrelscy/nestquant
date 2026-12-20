"""cpp/dr-nq: per-token 4-bit exposure (NQ_DR_ROWLOG) and its relation to per-position KLD, drafter on vs off.
usage: dr_rowlog_report.py <run dir> [<run dir> ...]
A run dir is an e2e-results dir (rt/dr_rowlog.bin, output/confirmation-*/per_position_kld.npy from kld_score.py).
Per run: salience-weighted hot coverage of committed decode rows, overall and by row index within the verify pass,
plus the same for executed (incl. rejected) rows. If KLD was scored: the KLD windows are the last four logged
requests that reach position >= 2000, in order; per-position KL is joined to the committed row at that position.
With two or more runs: paired per-position differences against the first run (same teacher text, same positions)."""
import sys,json,pathlib
import numpy as np
F=('request','position','row_in_pass','rows_in_pass','committed_in_pass','accepted','salience_total',
   'salience_hot','salience_desired','active','hot','desired','t_step_start')
C={k:i for i,k in enumerate(F)}
def cov(r,num='salience_hot'):
    d=r[:,C['salience_total']].sum();return float(r[:,C[num]].sum()/d) if d else None
def load(rd):
    rd=pathlib.Path(rd);r=np.fromfile(rd/'rt'/'dr_rowlog.bin').reshape(-1,len(F));out=dict(run=rd.name,rows=r)
    win={}
    reqs=[q for q in np.unique(r[:,0]) if r[r[:,0]==q,1].max()>=2000]
    kfiles=sorted((rd/'output').glob('confirmation-*/per_position_kld.npy'))
    if kfiles and len(reqs)>=len(kfiles):
        for q,f in zip(reqs[-len(kfiles):],kfiles):
            k=np.load(f).astype(np.float64);rr=r[(r[:,0]==q)&(r[:,C['accepted']]==1)]
            pos=rr[:,1].astype(int);ok=pos<len(k)
            win[f.parent.name]=dict(kld=k,rows=rr[ok],kl_at=k[pos[ok]])
    out['win']=win;return out
def summary(x):
    r=x['rows'];c=r[r[:,C['accepted']]==1];s=dict(run=x['run'],executed_rows=len(r),committed_rows=len(c),
        mean_rows_per_pass=float(np.mean(r[r[:,2]==0,3])) if len(r) else None,
        mean_committed_per_pass=float(np.mean(r[r[:,2]==0,4])) if len(r) else None,
        committed_hot_salience=cov(c),committed_desired_salience=cov(c,'salience_desired'),
        executed_hot_salience=cov(r),committed_hit_rate=float(c[:,C['hot']].sum()/c[:,C['active']].sum()) if len(c) else None)
    s['committed_hot_salience_by_row_in_pass']={int(j):dict(rows=int((c[:,2]==j).sum()),cov=cov(c[c[:,2]==j]))
                                                for j in np.unique(c[:,2])}
    # per-row coverage distribution (token-level exposure, not salience pooled)
    t=c[:,C['salience_hot']]/np.maximum(c[:,C['salience_total']],1e-30)
    s['per_token_coverage_p10_p50_p90']=[float(v) for v in np.percentile(t,[10,50,90])] if len(t) else None
    if x['win']:
        kl=np.concatenate([w['kl_at'] for w in x['win'].values()]);rr=np.concatenate([w['rows'] for w in x['win'].values()])
        tc=rr[:,C['salience_hot']]/np.maximum(rr[:,C['salience_total']],1e-30)
        s['kld_windows']={k:float(w['kld'].mean()) for k,w in x['win'].items()}
        s['kld_mean_all_positions']=float(np.mean([w['kld'].mean() for w in x['win'].values()]))
        s['kld_joined_rows']=len(kl);s['kld_by_row_in_pass']={int(j):float(kl[rr[:,2]==j].mean()) for j in np.unique(rr[:,2])}
        s['corr_kl_vs_token_coverage']=float(np.corrcoef(kl,tc)[0,1]) if len(kl)>2 else None
        q=np.quantile(tc,[0,.25,.5,.75,1]);s['kld_by_token_coverage_quartile']=[float(kl[(tc>=a)&(tc<=b)].mean()) for a,b in zip(q[:-1],q[1:])]
    return s
def paired(a,b):
    """per-position paired differences b - a over the KLD windows both runs have"""
    dk=[];dc=[]
    for w in a['win']:
        if w not in b['win']:continue
        A,B=a['win'][w],b['win'][w];n=min(len(A['kld']),len(B['kld']))
        dk.append(B['kld'][:n]-A['kld'][:n])
        ca=dict(zip(A['rows'][:,1].astype(int),A['rows'][:,C['salience_hot']]/np.maximum(A['rows'][:,C['salience_total']],1e-30)))
        cb=dict(zip(B['rows'][:,1].astype(int),B['rows'][:,C['salience_hot']]/np.maximum(B['rows'][:,C['salience_total']],1e-30)))
        dc.append(np.array([cb.get(p,np.nan)-ca.get(p,np.nan) for p in range(n)]))
    if not dk:return None
    dk=np.concatenate(dk);dc=np.concatenate(dc);m=np.isfinite(dc)
    # block SE (64-position blocks) because neighbouring positions are correlated
    nb=len(dk)//64;blk=dk[:nb*64].reshape(nb,64).mean(1)
    return dict(runs=f"{b['run']} - {a['run']}",positions=len(dk),mean_dkl=float(dk.mean()),dkl_block_se=float(blk.std(ddof=1)/np.sqrt(nb)),
                mean_dcoverage=float(np.nanmean(dc)),corr_dkl_dcoverage=float(np.corrcoef(dk[m],dc[m])[0,1]) if m.sum()>2 else None)
runs=[load(d) for d in sys.argv[1:]]
for x in runs:print(json.dumps(summary(x)))
for x in runs[1:]:print(json.dumps({'paired':paired(runs[0],x)}))
