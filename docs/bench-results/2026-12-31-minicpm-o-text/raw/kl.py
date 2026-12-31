import sys,numpy as np
V=248168
def L(p): return np.fromfile(p,np.float32).reshape(-1,V).astype(np.float64)
def ls(x): x=x-x.max(1,keepdims=True); return x-np.log(np.exp(x).sum(1,keepdims=True))
for t in ('prose','code'):
    q=sys.argv[1]; r=ls(L(f'{t}.llama{q}'))
    for m in ('decode','prefill'):
        p=ls(L(f'{t}.pyro{q}.{m}')); kl=(np.exp(r)*(r-p)).sum(1)
        print(f'{t:6} Q{q} {m:8} rows {len(kl)} mean KL {kl.mean():.6f} median {np.median(kl):.6f} worst {kl.max():.5f} same top {(r.argmax(1)==p.argmax(1)).sum()}/{len(kl)}')
