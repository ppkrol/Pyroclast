# compare-ears.py REF OURS: hear.py's output against `pyroclast hear --out`
import sys,os,numpy as np
r,o=[np.fromfile(p+'.heard',np.float32).reshape(-1,2048) for p in sys.argv[1:3]]; assert r.shape==o.shape,(r.shape,o.shape)
cos=(r*o).sum(1)/np.linalg.norm(r,axis=1)/np.linalg.norm(o,axis=1); e=np.linalg.norm(r-o,axis=1)/np.linalg.norm(r,axis=1)
if os.path.exists(sys.argv[2]+'.mel'): a,b=[np.fromfile(p+'.mel',np.float32) for p in sys.argv[1:3]]; print('frames: worst difference %.1e, mean %.1e'%(abs(a-b).max(),abs(a-b).mean()))
print('tokens',len(r),'cosine worst %.8f | relative error median %.1e worst %.1e'%(cos.min(),np.median(e),e.max()))
