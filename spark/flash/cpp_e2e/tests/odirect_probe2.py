import os,sys,mmap,time
path=sys.argv[1]
def vm():
    return {l.split()[0]:int(l.split()[1]) for l in open('/proc/vmstat')}
fd=os.open(path,os.O_RDONLY|os.O_DIRECT);size=os.fstat(fd).st_size
for label,bs,align in [('8MiB@16MiB-aligned',8<<20,16<<20),('8310784@rec',8310784,8310784),('1MiB@1MiB',1<<20,1<<20),('128KiB@128KiB',128<<10,128<<10)]:
    buf=mmap.mmap(-1,bs);mv=memoryview(buf);v0=vm();tot=0;n=max(1,(1<<30)//bs)
    base=(hash(label)%1000+3000)*(16<<20)
    for i in range(n):tot+=os.preadv(fd,[mv],(base+i*align*7)%(size-bs)//align*align)
    v1=vm();print(label,'read_mb',tot>>20,'nr_file_pages +MB',(v1['nr_file_pages']-v0['nr_file_pages'])*4096>>20,'refault MB',(v1['workingset_refault_file']-v0['workingset_refault_file'])*4096>>20,flush=True)
