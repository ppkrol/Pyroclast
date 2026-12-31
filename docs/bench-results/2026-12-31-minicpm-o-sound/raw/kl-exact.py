# kl-exact.py FOLDER NAME: llama.cpp, llama.cpp with llama-exact.patch and Pyroclast, each against the other
import sys,numpy as np
V=248168; d=sys.argv[1]; n=sys.argv[2]
def ls(p): x=np.fromfile(p,np.float32).reshape(-1,V).astype(np.float64); x-=x.max(1,keepdims=True); return x-np.log(np.exp(x).sum(1,keepdims=True))
r={k:ls(f'{d}/{n}.{f}') for k,f in(('llama','llama'),('exact','exact'),('prefill','pyro.prefill'))}; m=min(map(len,r.values())); r={k:v[len(v)-m:] for k,v in r.items()}
for a,b in(('exact','llama'),('exact','prefill'),('llama','prefill')):
    k=(np.exp(r[a])*(r[a]-r[b])).sum(1); print(f'{a:8}{b:8} mean {k.mean():.4f} median {np.median(k):.4f} worst {k.max():.2f} | by hundreds '+' '.join('%.3f'%k[i:i+100].mean() for i in range(0,m,100)),'| same top',(r[a].argmax(1)==r[b].argmax(1)).sum(),'of',m)
