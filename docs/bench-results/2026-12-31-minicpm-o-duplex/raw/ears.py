import numpy as np,sys,glob
c=sys.argv[1]; o=np.fromfile(f'F:/minicpm-ref/duplexdata/{c}/our/ears.heard','<f4').reshape(-1,10,2048)
r=np.stack([np.fromfile(f,'<f4').reshape(10,2048) for f in sorted(glob.glob(f'F:/minicpm-ref/duplexdata/{c}/ref/trace/audio_embed_*.bin'))])
n=min(len(o),len(r)); e=np.linalg.norm(o[:n]-r[:n],axis=2)/np.linalg.norm(r[:n],axis=2)
print('relative error per second (mean, worst token):',[(round(float(x.mean()),4),round(float(x.max()),4)) for x in e])
