"""Stream expert records with O_DIRECT for T seconds at ~R GB/s, optionally POSIX_FADV_DONTNEED after each read;
report page-cache growth, reclaim, compaction and migration.  usage: odirect_churn.py <rank0.bin> <rec_bytes> <secs> <gbps> <dontneed 0|1>"""
import os,sys,mmap,time,random
path,rb,T,R,dn=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),sys.argv[5]=='1'
def vm():return {l.split()[0]:int(l.split()[1]) for l in open('/proc/vmstat')}
K=['nr_file_pages','workingset_refault_file','pgsteal_kswapd','pgsteal_direct','compact_stall','compact_migrate_scanned','compact_free_scanned','pgmigrate_success','kcompactd_wake','kswapd_low_wmark_hit_quickly']
fd=os.open(path,os.O_RDONLY|os.O_DIRECT);nrec=os.fstat(fd).st_size//rb;buf=mmap.mmap(-1,rb);mv=memoryview(buf)
v0=vm();t0=time.time();tot=0;rng=random.Random(0)
while time.time()-t0<T:
    r=rng.randrange(nrec);tot+=os.preadv(fd,[mv],r*rb)
    if dn:os.posix_fadvise(fd,r*rb,rb,os.POSIX_FADV_DONTNEED)
    lag=tot/(R*1e9)-(time.time()-t0)
    if lag>0:time.sleep(lag)
v1=vm();dt=time.time()-t0
print(dict(dontneed=dn,gb=round(tot/1e9,1),gb_s=round(tot/1e9/dt,2),**{k:v1.get(k,0)-v0.get(k,0) for k in K}),flush=True)
