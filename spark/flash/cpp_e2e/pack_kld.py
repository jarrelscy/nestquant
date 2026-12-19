"""decode.f32 (fp32 log-softmax rows) -> decode.f16 for transport (fp16 changes the 4-window KLD by ~3e-7)."""
import sys,pathlib,numpy as np
for d in sorted(pathlib.Path(sys.argv[1]).glob('confirmation-*')):
 f=d/'decode.f32'
 if not f.exists():continue
 n=f.stat().st_size//4;V=154880;s=np.memmap(f,mode='r',dtype='<f4',shape=(n//V,V))
 with open(d/'decode.f16','wb') as o:
  for a in range(0,s.shape[0],128):o.write(np.asarray(s[a:a+128]).astype('<f2').tobytes())
 f.unlink();print('packed',d.name,flush=True)
import os
if len(sys.argv)>2:
 for root,dirs,files in os.walk(sys.argv[1]):
  for x in dirs+files:os.chown(os.path.join(root,x),int(sys.argv[2]),int(sys.argv[3]))
 os.chown(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
