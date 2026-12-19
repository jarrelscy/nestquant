"""Sample PFNs of a process's largest shared mapping (the expert slot pool) twice and count pages that moved.
usage: sudo python3 pagemap_probe.py <pid> <seconds> [stride_pages=997]"""
import sys,struct,time,os
pid,secs=int(sys.argv[1]),float(sys.argv[2]);stride=int(sys.argv[3]) if len(sys.argv)>3 else 997
best=None
for l in open(f'/proc/{pid}/maps'):
    a,b=[int(x,16) for x in l.split()[0].split('-')]
    if '/dev/zero' in l and (best is None or b-a>best[1]-best[0]):best=(a,b,l.strip())
a,b,desc=best;n=(b-a)//4096;idx=list(range(0,n,stride))
def snap():
    out={}
    with open(f'/proc/{pid}/pagemap','rb') as f:
        for i in idx:
            f.seek(((a>>12)+i)*8);v=struct.unpack('<Q',f.read(8))[0]
            out[i]=(v>>63&1,v&((1<<55)-1))
    return out
s0=snap();time.sleep(secs);s1=snap()
present=sum(1 for i in idx if s0[i][0]);moved=sum(1 for i in idx if s0[i][0] and s1[i][0] and s0[i][1]!=s1[i][1])
print(dict(mapping=desc[:80],pages_sampled=len(idx),present=present,pfn_nonzero=sum(1 for i in idx if s0[i][1]),moved=moved,seconds=secs))
