# kl-pictures.py NAME..: NAME.llama (mtmdlogits) against NAME.pyro.decode and NAME.pyro.prefill (pyroclast logits)
import sys,numpy as np
V=248168
def ls(p):
    x=np.fromfile(p,np.float32).reshape(-1,V).astype(np.float64); x-=x.max(1,keepdims=True); return x-np.log(np.exp(x).sum(1,keepdims=True))
kl=lambda a,b:(np.exp(a)*(a-b)).sum(1)
for t in sys.argv[1:]:
    r,d,p=ls(t+'.llama'),ls(t+'.pyro.decode'),ls(t+'.pyro.prefill'); n=min(map(len,(r,d,p))); r,d,p=r[:n],d[:n],p[:n]
    print(f'{t:8} rows {n} | llama-decode KL {kl(r,d).mean():.5f} worst {kl(r,d).max():.4f} top {(r.argmax(1)==d.argmax(1)).sum()} | llama-prefill {kl(r,p).mean():.5f} top {(r.argmax(1)==p.argmax(1)).sum()} | ours both ways {kl(d,p).mean():.5f}')
    w=kl(r,d).argsort()[::-1][:3]; print('   worst rows',[(int(i),round(float(kl(r,d)[i]),4),int(r[i].argmax()),int(d[i].argmax())) for i in w])
