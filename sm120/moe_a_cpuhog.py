"""CPU memory-traffic load for moe-a contention tests: N processes copying 256 MB buffers for T seconds."""
import sys,time,numpy as np,multiprocessing as mp
def w(T):
    a=np.ones(32<<20);b=np.empty_like(a);t=time.time()
    while time.time()-t<T:np.copyto(b,a)
if __name__=='__main__':
    n,T=int(sys.argv[1]),float(sys.argv[2]);ps=[mp.Process(target=w,args=(T,)) for _ in range(n)]
    [p.start() for p in ps];[p.join() for p in ps]
