"""Does posix_fadvise(DONTNEED) drop the file pages that plain reads create on this filesystem?"""
import os,sys,time
def nfp():return {l.split()[0]:int(l.split()[1]) for l in open('/proc/vmstat')}['nr_file_pages']*4096/2**30
p=sys.argv[1];off=int(sys.argv[2]);n=int(sys.argv[3])
fd=os.open(p,os.O_RDONLY);a=nfp();os.lseek(fd,off,0);r=0
while r<n:
    b=os.read(fd,8<<20)
    if not b:break
    r+=len(b)
b1=nfp();os.posix_fadvise(fd,off,n,os.POSIX_FADV_DONTNEED);time.sleep(1);c=nfp()
print(dict(read_gb=round(r/2**30,2),file_pages_before=round(a,2),after_read=round(b1,2),after_dontneed=round(c,2)))
