# compare-reader.py PICTURE.png OURS AUTHORS.py READER.gguf: the authors' preparation (Pillow, their processing_minicpmo.py) and reader.py against
# what `pyroclast see PICTURE.png --out OURS` wrote (OURS.patches and OURS.seen)
import os,sys,subprocess,importlib.util,types,math,ast,numpy as np
from PIL import Image
src=open(sys.argv[3],encoding='utf8').read()
cls=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='MiniCPMVImageProcessor')
want={'ensure_divide','find_best_resize','get_refine_size','get_sliced_grid','slice_image','split_to_patches'}
ns={'math':math,'Image':Image}
exec(compile(ast.fix_missing_locations(ast.Module([ast.ClassDef('P',[],[],[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in want],[],type_params=[])],[])),'p','exec'),ns)
p=ns['P'](); p.scale_resolution=448;p.size_divisor=56
ov,patches,grid=p.slice_image(Image.open(sys.argv[1]).convert('RGB'))
tiles=[ov]+[t for r in patches for t in r]; px=[]; sz=[]
for t in tiles:
    a=((np.asarray(t,np.float32)/255-0.5)/0.5).transpose(2,0,1); h,w=a.shape[1]//14,a.shape[2]//14
    px.append(a.reshape(3,h,14,w,14).transpose(1,3,0,2,4).reshape(-1,588)); sz.append(f'{h},{w}')
np.concatenate(px).astype(np.float32).tofile('px.f32')
mine=np.fromfile(sys.argv[2]+'.patches',np.float32); ref=np.concatenate(px).reshape(-1); assert mine.shape==ref.shape,(mine.shape,ref.shape); d=np.abs(mine-ref)*127.5; print('patches: off by more than half a colour step %.4f%%, worst %.2f steps'%((d>.5).mean()*100,d.max()))
print(sys.argv[1].split('/')[-1],'grid',grid,'tiles',sz[0],sz[-1],len(tiles))
subprocess.run([sys.executable,os.path.dirname(os.path.abspath(__file__))+'/reader.py',sys.argv[4],'px.f32',';'.join(sz),'ref.f32'],check=True)
r=np.fromfile('ref.f32',np.float32).reshape(-1,2048); o=np.fromfile(sys.argv[2]+'.seen',np.float32).reshape(-1,2048)
assert r.shape==o.shape,(r.shape,o.shape)
cos=(r*o).sum(1)/np.linalg.norm(r,axis=1)/np.linalg.norm(o,axis=1); e=np.linalg.norm(r-o,axis=1)/np.linalg.norm(r,axis=1)
print('rows',len(r),'cosine worst %.8f mean %.8f | relative error median %.2e worst %.2e'%(cos.min(),cos.mean(),np.median(e),e.max()))
