"""Page-cache residency (mincore) of the model files.  usage: fincore.py <dir> [min_mb=100]"""
import ctypes,mmap,os,sys
libc=ctypes.CDLL(None,use_errno=True);PAGE=os.sysconf('SC_PAGE_SIZE')
def resident(path):
    sz=os.path.getsize(path)
    if sz==0:return 0,0
    fd=os.open(path,os.O_RDONLY)
    try:
        m=mmap.mmap(fd,sz,prot=mmap.PROT_READ);addr=ctypes.c_void_p.from_buffer(m) if False else None
        buf=(ctypes.c_char*1).from_buffer_copy(b'\0')
        n=(sz+PAGE-1)//PAGE;vec=(ctypes.c_ubyte*n)()
        base=ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(m)))
        r=libc.mincore(base,ctypes.c_size_t(sz),vec)
        cnt=sum(1 for b in vec if b&1) if r==0 else -1
        del base
        m.close()
        return sz,cnt*PAGE
    finally:os.close(fd)
tot=0;rows=[]
for root,ds,fs in os.walk(sys.argv[1],followlinks=False):
    for f in fs:
        p=os.path.join(root,f)
        if os.path.islink(p) or os.path.getsize(p)<(1<<20):continue
        try:sz,res=resident(p)
        except Exception as e:continue
        tot+=res;rows.append((res,sz,p))
mn=float(sys.argv[2]) if len(sys.argv)>2 else 100
for res,sz,p in sorted(rows,reverse=True):
    if res>=mn*2**20:print('%8.0f MB of %8.0f MB  %s'%(res/2**20,sz/2**20,p))
print('TOTAL resident MB',round(tot/2**20))
