"""Direct per-position comparison of two KLD runs' captured log-softmax rows (same teacher text, same positions):
KL(A||B) per position, overall and grouped by A's row index in its verify pass (from A's NQ_DR_ROWLOG, if present).
Compare drafter-on vs drafter-off against the same-arm pairs (on vs on, off vs off) for the run-to-run noise floor.
usage: rowcompare.py <run A> <run B> [<run for row index, default A>]   (e2e-results dirs with output/confirmation-*/decode.f16.zst kept)"""
import sys,json,pathlib,subprocess
import numpy as np
V=154880;N=2047
A,B=map(pathlib.Path,sys.argv[1:3]);RS=pathlib.Path(sys.argv[3]) if len(sys.argv)>3 else A
def rows(rd,tag):
    z=rd/'output'/tag/'decode.f16.zst'
    raw=subprocess.run(['zstd','-q','-d','-c','-T8',str(z)],check=True,capture_output=True).stdout
    return np.frombuffer(raw,dtype='<f2').reshape(N,V)
rip=None
try:
    sys.path.insert(0,str(pathlib.Path(__file__).parent))
    _argv=sys.argv;sys.argv=[_argv[0]]
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):import dr_rowlog_report as R
    sys.argv=_argv;x=R.load(RS);rip={k:dict(zip(w['rows'][:,1].astype(int),w['rows'][:,2].astype(int))) for k,w in x['win'].items()}
except Exception as e:print('no row index:',repr(e),file=sys.stderr)
allkl=[];byrow={}
for i in range(4):
    tag=f'confirmation-{i:04d}';a=rows(A,tag);b=rows(B,tag);kl=np.empty(N)
    for s in range(0,N,64):
        p=a[s:s+64].astype(np.float64);q=b[s:s+64].astype(np.float64)
        kl[s:s+64]=(np.exp(p)*(p-q)).sum(-1)
    allkl.append(kl)
    if rip and tag in rip:
        for pos,j in rip[tag].items():
            if pos<N:byrow.setdefault(j,[]).append(kl[pos])
k=np.concatenate(allkl)
out=dict(A=A.name,B=B.name,positions=len(k),kl_mean=float(k.mean()),kl_median=float(np.median(k)),kl_p90=float(np.percentile(k,90)),
         kl_mean_se=float(k.std()/np.sqrt(len(k))),
         row_index_from=RS.name,by_row_in_pass={int(j):dict(n=len(v),mean=float(np.mean(v))) for j,v in sorted(byrow.items())})
print(json.dumps(out))
