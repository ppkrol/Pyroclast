# positions.py FOLDER: the known answers in src/minicpm/canvas.rs, by the authors' own processing_minicpmo.py and mrope_canvas.py in FOLDER
import sys,types,re,math,json,ast
import numpy as np, torch
R=sys.argv[1]
sys.path.insert(0,R)
import mrope_canvas as mc
# only the slicing methods of the authors' image processor, taken from their file as they are
src=open(R+'/processing_minicpmo.py',encoding='utf8').read(); tree=ast.parse(src)
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MiniCPMVImageProcessor')
want={'ensure_divide','find_best_resize','get_refine_size','get_sliced_grid'}
body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in want]
ns={'math':math}
exec(compile(ast.fix_missing_locations(ast.Module([ast.ClassDef('P',[],[],body,[],type_params=[])],[])),'p','exec'),ns)
p=ns['P'](); p.max_slice_nums=9;p.scale_resolution=448;p.patch_size=14;p.size_divisor=56
def plan(w,h,most=9):
    g=p.get_sliced_grid((w,h),most)
    if g is None: a=p.find_best_resize((w,h),448,14,allow_upscale=True); return a,None,None
    return p.find_best_resize((w,h),448,14),g,p.get_refine_size((w,h),g,448,14,allow_upscale=True)
UNK,IS,IE,SS,SE,NL=248077,248078,248079,248088,248089,198
def fnv(v):
    h=0xcbf29ce484222325
    for x in v: h=((h^(int(x)&0xffffffff))*0x100000001b3)&0xffffffffffffffff
    return h
out=[]
for w,h in [(100,60),(448,448),(449,448),(640,480),(1280,720),(1920,1080),(1080,1920),(2560,1440),(3840,2160),(1000,250),(300,2400),(5000,400),(64,64),(4000,3000),(777,1333)]:
    ov,g,rf=plan(w,h)
    ids=[1,2,3]; bounds=[]; ts=[]
    def tile(a,b,W,H):
        ids.append(a); s=len(ids); n=(W//56)*(H//56); ids.extend([UNK]*n); bounds.append((s,s+n)); ts.append((H//14,W//14)); ids.append(b)
    tile(IS,IE,*ov)
    if g:
        tw,th=rf[0]//g[0],rf[1]//g[1]
        for r in range(g[1]):
            if r: ids.append(NL)
            for c in range(g[0]): tile(SS,SE,tw,th)
    ids+= [7,8]
    t=torch.tensor(ids); pos=mc._compute_canvas_single(t,torch.arange(len(ids)),torch.tensor(bounds),torch.tensor(ts),dict(im_start_id=IS,im_end_id=IE,slice_start_id=SS,slice_end_id=SE,newline_id=NL))
    out.append((w,h,ov,g,rf,len(ids)-5,int(pos[0,-2]),fnv(pos.T.reshape(-1).tolist())))
for o in out:
    w,h,ov,g,rf,n,nx,f=o; g=g or [0,0]; rf=rf or (0,0)
    print(f'        (({w}, {h}), ({ov[0]}, {ov[1]}), ({g[0]}, {g[1]}), ({rf[0]}, {rf[1]}), {n}, {nx}, 0x{f:016x}),')
