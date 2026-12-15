"""Scale the U050 flat50 layer allocation to a new active-slot total.

U050 (u_distribution_2630_flat50.json) is 0.5 x U + 0.5 x uniform with
largest-remainder rounding (ties by layer ID), where U_L is proportional to
(layer_mean_payload_bpw_L - 1.5) / 2.5. This script reproduces the shipped
2,630-slot file byte-for-byte in its budgets before writing a new total, so the
uneven per-layer shape is kept; only the total changes.

    python3 gen_u_distribution.py 3161   # writes u_distribution_3161_flat50.json
"""
import json,pathlib,sys
HERE=pathlib.Path(__file__).resolve().parent
SRC=HERE.parent/'u_distribution_2630_flat50.json'

def allocate(bpw,total):
    u={L:(b-1.5)/2.5 for L,b in bpw.items()};s=sum(u.values())
    raw={L:0.5*total*u[L]/s+0.5*total/len(u) for L in u}
    counts={L:int(v) for L,v in raw.items()}
    for L in sorted(raw,key=lambda L:(-(raw[L]-counts[L]),L))[:total-sum(counts.values())]:counts[L]+=1
    return counts

def main(total):
    src=json.loads(SRC.read_text())
    bpw={int(L):v for L,v in src['layer_mean_payload_bpw'].items()}
    if allocate(bpw,src['active_slots'])!={int(L):n for L,n in src['budgets'].items()}:
        raise SystemExit('Formula does not reproduce the shipped U050 allocation')
    budgets=allocate(bpw,total)
    if sum(budgets.values())!=total or not all(1<=n<=288 for n in budgets.values()):raise SystemExit('Invalid allocation')
    out=dict(source=src['source'],method=src['method']+f'; rescaled from {SRC.name} to {total} active slots',
             active_slots=total,base_bpw_for_mapping=src['base_bpw_for_mapping'],
             layer_mean_payload_bpw=src['layer_mean_payload_bpw'],budgets={str(L):n for L,n in sorted(budgets.items())})
    path=HERE/f'u_distribution_{total}_flat50.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    v=list(budgets.values())
    print(json.dumps(dict(path=path.name,total=total,min=min(v),max=max(v),mean=round(total/len(v),2))))

if __name__=='__main__':main(int(sys.argv[1]))
