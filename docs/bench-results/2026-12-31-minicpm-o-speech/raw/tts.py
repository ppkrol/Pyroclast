# The small Llama written out in PyTorch, f64: what it says to the words and thoughts in DIR (ids.i32: words; thoughts.f32), and its scores.
import sys,os,math,time,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'F:/minicpm-ref/scripts/voice'); import gg
torch.set_num_threads(8); torch.set_grad_enabled(False); dt=torch.float64; d=sys.argv[1]; torch.manual_seed(int(sys.argv[2]) if len(sys.argv)>2 else 1)
G=gg.load('F:/Models/MiniCPM-o-5_5-gguf/tts/MiniCPM-o-5_5-tts-F16.gguf',dt); E=G['emb_text.weight']
word=lambda i: torch.from_numpy(E[i].astype('f8')); lin=lambda n,x: F.linear(x,G[n+'.weight'],G.get(n+'.bias'))
rms=lambda x,w: x/torch.sqrt((x*x).mean(-1,keepdim=True)+1e-6)*w
fr=10000.0**(-torch.arange(32,dtype=dt)/32); KV=[None]*20; pos=0
def rot(x,p):
    a=p[:,None]*fr; c,s=a.cos(),a.sin(); e,o=x[...,0::2],x[...,1::2]; return torch.stack([e*c-o*s,e*s+o*c],-1).flatten(-2)
def run(x):
    global pos
    n=x.shape[0]; p=torch.arange(pos,pos+n,dtype=dt)
    for i in range(20):
        b=f'blk.{i}.'; h=rms(x,G[b+'attn_norm.weight']); q,k,v=[lin(b+'attn_'+c,h).reshape(n,12,64).transpose(0,1) for c in 'qkv']; q,k=rot(q,p),rot(k,p)
        if KV[i]: k,v=torch.cat([KV[i][0],k],1),torch.cat([KV[i][1],v],1)
        KV[i]=(k,v); a=q@k.transpose(1,2)/8; a=a+torch.triu(torch.full((n,k.shape[1]),-1e300,dtype=dt),k.shape[1]-n+1); x=x+lin(b+'attn_output',(a.softmax(-1)@v).transpose(0,1).flatten(1))
        h=rms(x,G[b+'ffn_norm.weight']); x=x+lin(b+'ffn_down',F.silu(lin(b+'ffn_gate',h))*lin(b+'ffn_up',h))
    pos+=n; return F.linear(rms(x[-1:],G['output_norm.weight']),G['head_code.0.weight'])[0]
ids=np.fromfile(d+'/ids.i32','<i4'); th=torch.from_numpy(np.fromfile(d+'/thoughts.f32','<f4').reshape(-1,2048)).to(dt)[:len(ids)]
out=[];S=[];said=[];t0=time.time()
for o in range(0,len(ids),10):
    c=ids[o:o+10]; last=o+10>=len(ids); v=lin('projector_semantic.linear2',F.relu(lin('projector_semantic.linear1',th[o:o+10])))
    l=run(torch.cat([word(c)+F.normalize(v,dim=-1),word([248101,248100] if last else [248100])])); m=[]
    for t in range(max(75,min(500,30*len(c)))):
        S.append(l.numpy().astype('<f4')); s=l/0.8
        if said:
            u,n=torch.tensor(said[-16:]).unique(return_counts=True); al=1.05**n.to(dt); s[u]=torch.where(s[u]<0,s[u]*al,s[u]/al)
            sl,si=s.sort(descending=False); cp=sl.softmax(-1).cumsum(-1); rm=cp<=0.15; rm[-3:]=False; s[si[rm]]=-math.inf; s[s<s.topk(25)[0][-1]]=-math.inf
        x=int(torch.multinomial(s.softmax(-1),1))
        if x==6561: break
        said.append(x); m.append(x); l=run(torch.from_numpy(np.array(G['emb_code.0.weight'][x]))[None])
    else: S.append(l.numpy().astype('<f4'))
    out+=[len(c),int(last)]+list(c)+[len(m)]+m
np.array(out,'<i4').tofile(d+'/words.i32'); np.array(S,'<f4').tofile(d+'/t-scores.f32'); np.array(said,'<i4').tofile(d+'/sounds.i32')
print(d,len(ids),'words',len(said),'sounds, %.1f s of speech, took %.1f s'%(len(said)/25,time.time()-t0))
