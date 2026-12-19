"""Host-side sampler, JSON lines: GPU clocks/power/throttle reasons (nvidia-smi, 100 ms) and, every 100 ms, CPU busy
fraction, /proc/vmstat deltas (reclaim, compaction, THP, TLB shootdowns, faults), NVMe read bytes and memory PSI.
usage: sampler.py out.jsonl [container name]  (runs until killed; with a container: its cgroup memory.stat every 1 s)"""
import subprocess,sys,time,json,threading
out=open(sys.argv[1],'a',buffering=1)
KEYS=('pgscan_kswapd','pgscan_direct','pgsteal_kswapd','pgsteal_direct','compact_migrate_scanned','compact_free_scanned','compact_stall',
      'thp_fault_alloc','thp_collapse_alloc','thp_split_page','nr_tlb_remote_flush','nr_tlb_remote_flush_received','nr_tlb_local_flush_all',
      'nr_tlb_local_flush_one','pgfault','pgmajfault','pgmigrate_success','numa_pte_updates','workingset_refault_file','pswpin','allocstall_normal','allocstall_movable')
def cpu():
    a=[int(x) for x in open('/proc/stat').readline().split()[1:]];return sum(a),a[3]+a[4]
def vm():
    d={}
    for l in open('/proc/vmstat'):
        k,v=l.split()
        if k in KEYS:d[k]=int(v)
    return d
def disk():
    r=0
    for l in open('/proc/diskstats'):
        f=l.split()
        if f[2].startswith('nvme') and 'p' not in f[2][4:]:r+=int(f[5])*512
    return r
def gpu():
    p=subprocess.Popen(['nvidia-smi','--query-gpu=clocks.sm,power.draw,clocks_event_reasons.active,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits','-lms','100'],stdout=subprocess.PIPE,text=True)
    for l in p.stdout:
        f=[x.strip() for x in l.split(',')]
        try:out.write(json.dumps(dict(t=time.time(),k='gpu',sm=int(f[0]),power=float(f[1]) if 'N/A' not in f[1] else None,reasons=f[2],temp=int(f[3]),util=f[4]))+'\n')
        except Exception:pass
threading.Thread(target=gpu,daemon=True).start()
CG=None
if len(sys.argv)>2:
    try:
        cid=subprocess.check_output(['docker','inspect','-f','{{.Id}}',sys.argv[2]],text=True).strip();CG=f'/sys/fs/cgroup/system.slice/docker-{cid}.scope'
    except Exception:CG=None
CK=('anon','file','shmem','file_mapped','active_file','inactive_file','pgscan','pgsteal','workingset_refault_file','pgmajfault','thp_fault_alloc')
def cgstat():
    d={}
    for l in open(CG+'/memory.stat'):
        k,v=l.split()
        if k in CK:d[k]=int(v)
    d['current']=int(open(CG+'/memory.current').read());return d
def cgloop():
    p=None
    while True:
        try:
            c=cgstat();out.write(json.dumps(dict(t=time.time(),k='cg',**{k:c[k] for k in ('anon','file','shmem','file_mapped','current','active_file','inactive_file') if k in c},
                **({('d_'+k):c[k]-p.get(k,0) for k in ('pgscan','pgsteal','workingset_refault_file','pgmajfault') if k in c} if p else {})))+'\n');p=c
        except Exception:pass
        time.sleep(1)
if CG:threading.Thread(target=cgloop,daemon=True).start()
def procloop():
    """EngineCore memory by kind (smaps_rollup via sudo -n) every 1 s: anon / file / shmem / AnonHugePages."""
    pid=None
    while True:
        try:
            if pid is None:
                o=subprocess.run(['pgrep','-f','VLLM::EngineCore'],capture_output=True,text=True).stdout.split()
                pid=o[0] if o else None
            if pid:
                t=subprocess.run(['sudo','-n','cat',f'/proc/{pid}/smaps_rollup'],capture_output=True,text=True,timeout=5).stdout
                d={l.split(':')[0]:int(l.split()[1]) for l in t.splitlines()[1:] if l.split()[1:2] and l.split()[1].isdigit()}
                if d:out.write(json.dumps(dict(t=time.time(),k='proc',pid=pid,**{k:d.get(k) for k in ('Rss','Pss_Anon','Pss_File','Pss_Shmem','AnonHugePages','Locked')}))+'\n')
                else:pid=None
        except Exception:pid=None
        time.sleep(1)
threading.Thread(target=procloop,daemon=True).start()
t0,i0=cpu();v0=vm();d0=disk()
while True:
    time.sleep(0.1);t1,i1=cpu();v1=vm();d1=disk()
    try:psi=open('/proc/pressure/memory').read().split()[1]
    except Exception:psi=None
    out.write(json.dumps(dict(t=time.time(),k='host',busy=round(1-(i1-i0)/max(t1-t0,1),3),nvme_read_mb=round((d1-d0)/1e6,2),psi=psi,
        vm={k:v1[k]-v0.get(k,0) for k in v1 if v1[k]!=v0.get(k,0)}))+'\n');t0,i0,v0,d0=t1,i1,v1,d1
