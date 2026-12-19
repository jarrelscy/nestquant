"""Does an O_DIRECT read of expert records go through the Linux page cache on this filesystem?
Reads N records (rec_bytes each, at record offsets) with O_DIRECT into an aligned buffer and reports /proc/vmstat
and ZFS ARC deltas.  usage: odirect_probe.py <rank0.bin> <rec_bytes> [n=200] [stride=997]"""
import os,sys,mmap,time
path,rb=sys.argv[1],int(sys.argv[2]);n=int(sys.argv[3]) if len(sys.argv)>3 else 200;stride=int(sys.argv[4]) if len(sys.argv)>4 else 997
def vm():
    d={}
    for l in open('/proc/vmstat'):
        k,v=l.split();d[k]=int(v)
    return d
def arc():
    d={}
    for l in open('/proc/spl/kstat/zfs/arcstats').read().splitlines()[2:]:
        f=l.split()
        if len(f)==3:d[f[0]]=int(f[2])
    return d
def meminfo():
    return {l.split(':')[0]:int(l.split()[1]) for l in open('/proc/meminfo')}
buf=mmap.mmap(-1,rb+4096);mv=memoryview(buf)
fd=os.open(path,os.O_RDONLY|os.O_DIRECT);size=os.fstat(fd).st_size;nrec=size//rb
v0,a0,m0=vm(),arc(),meminfo();t=time.time();tot=0
for i in range(n):
    r=(i*stride)%nrec;tot+=os.preadv(fd,[mv[:rb]],r*rb)
dt=time.time()-t;v1,a1,m1=vm(),arc(),meminfo()
keys=['pgpgin','workingset_refault_file','pgsteal_kswapd','pgscan_kswapd','pgmigrate_success','compact_migrate_scanned','nr_file_pages']
print(dict(read_gb=round(tot/1e9,3),seconds=round(dt,2),gb_s=round(tot/1e9/dt,2),vm={k:v1.get(k,0)-v0.get(k,0) for k in keys},
  cached_kb_delta=m1['Cached']-m0['Cached'],arc_size_delta_mb=round((a1['size']-a0['size'])/1e6,1),arc_hits=a1['hits']-a0['hits'],arc_misses=a1['misses']-a0['misses'],
  arc_direct=({k:a1[k]-a0.get(k,0) for k in a1 if 'direct' in k} or None)))
