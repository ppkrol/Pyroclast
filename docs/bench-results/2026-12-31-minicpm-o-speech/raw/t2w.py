# The authors' Token2Wav written out in PyTorch, f64 by default: windows from cases.py -> t-mu, t-mel, t-pcm .f32. t2w.py DIR [f32]
import sys,math,time,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,__file__.rsplit('t2w.py',1)[0]); import gg
M='F:/Models/MiniCPM-o-5_5-gguf/token2wav-gguf/'; dt=torch.float32 if 'f32' in sys.argv else torch.float64
torch.set_num_threads(8); torch.set_grad_enabled(False)
E,D,X,H,P=[gg.load(M+n+'.gguf',dt) for n in('encoder','flow_matching','flow_extra','causal_hift','prompt_cache')]
lin=lambda W,n,x: F.linear(x,W[n+'.weight'],W.get(n+'.bias'))
def ln(x,w=None,b=None,eps=1e-5): return F.layer_norm(x,x.shape[-1:],w,b,eps)
def heads(x): return x.reshape(x.shape[0],-1,8,64).transpose(1,2)
def relpos(n):
    p=torch.arange(n-1,-n,-1,dtype=dt)[:,None]; k=torch.exp(-(math.log(10000.)/512)*torch.arange(0,512,2,dtype=dt)); a=p*k
    return torch.stack([a.sin(),a.cos()],-1).flatten(1)
class Conf:
    def __init__(s):
        s.cnn=P['prompt_cache.conformer_cnn_cache'].reshape(1,6,512); a=P['prompt_cache.conformer_att_cache'] # layer,head,t,128
        s.kv=[(a[l][None,:,:(151 if l<6 else 302),:64],a[l][None,:,:(151 if l<6 else 302),64:]) for l in range(10)]
    def layer(s,i,x,n):
        h=ln(x,E[n+'.norm_mha.weight'],E[n+'.norm_mha.bias'],1e-12); q,k,v=[heads(lin(E,f'{n}.self_attn.linear_{c}',h)) for c in 'qkv']
        k=torch.cat([s.kv[i][0],k],2); v=torch.cat([s.kv[i][1],v],2); s.kv[i]=(k,v); Tk,Tq=k.shape[2],q.shape[2]
        p=heads(lin(E,n+'.self_attn.linear_pos',relpos(Tk)[None])) # index j <-> distance Tk-1-j
        u,w=[E[n+'.self_attn.pos_bias_'+c][None,:,None,:] for c in 'uv']
        ac=(q+u)@k.transpose(2,3); bd=(q+w)@p.transpose(2,3)
        qi=torch.arange(Tk-Tq,Tk)[:,None]; ki=torch.arange(Tk)[None]; 
        bd=bd.gather(3,(Tk-1-(qi-ki))[None,None].expand(1,8,Tq,Tk))
        a=((ac+bd)/8).softmax(-1); x=x+lin(E,n+'.self_attn.linear_out',(a@v).transpose(1,2).flatten(2))
        h=ln(x,E[n+'.norm_ff.weight'],E[n+'.norm_ff.bias'],1e-12); return x+lin(E,n+'.feed_forward.w_2',F.silu(lin(E,n+'.feed_forward.w_1',h)))
    def chunk(s,ids,last):
        x=X['input_embedding.weight'][ids][None]
        x=ln(lin(E,'embed.out.0',x),E['embed.out.1.weight'],E['embed.out.1.bias'])*math.sqrt(512)
        if last: x=F.pad(x,(0,0,0,3))
        L='pre_lookahead_layer.'; y=F.leaky_relu(F.conv1d(x.transpose(1,2),E[L+'conv1.weight'],E[L+'conv1.bias']),0.01); t=y.shape[2]
        c1,c2=s.cnn[:,:2],s.cnn[:,2:]; yy=torch.cat([c1.transpose(1,2),y],2); n1=yy[:,:,-2:].transpose(1,2); x=F.conv1d(yy,E[L+'conv2.weight'],E[L+'conv2.bias']).transpose(1,2)+x[:,:t]
        for i in range(6): x=s.layer(i,x,f'encoders.{i}')
        u=torch.cat([c2,x.repeat_interleave(2,1)],1); s.cnn=torch.cat([n1,u[:,-4:]],1); x=F.conv1d(u.transpose(1,2),E['up_layer.conv.weight'],E['up_layer.conv.bias']).transpose(1,2)
        x=ln(lin(E,'up_embed.out.0',x),E['up_embed.out.1.weight'],E['up_embed.out.1.bias'])*math.sqrt(512)
        for i in range(4): x=s.layer(6+i,x,f'up_encoders.{i}')
        for i,(k,v) in enumerate(s.kv):
            p,h=(151,50) if i<6 else (302,100)
            if k.shape[2]>p+h: s.kv[i]=tuple(torch.cat([z[:,:,:p],z[:,:,-h:]],2) for z in (k,v))
        return lin(X,'encoder_proj',ln(x,E['after_norm.weight'],E['after_norm.bias'],1e-5))
class Dit:
    def __init__(s):
        s.cnn=P['prompt_cache.estimator_cnn_cache'].clone() # b, layerstep, t, 1024
        a=P['prompt_cache.estimator_att_cache'].reshape(2,80,8,302,128); s.kv=[a[:,i] for i in range(80)]
        spk=P['prompt_cache.spk_cb'].reshape(1,192); s.spk=lin(X,'spk_embed_affine_layer',spk/torch.sqrt((spk**2).sum()+1e-12))
        s.t=[1-math.cos(i/5*.5*math.pi) for i in range(6)]
    def net(s,x,t,step):
        a=torch.exp(-math.log(10000)*torch.arange(128,dtype=dt)/128)*t*1000; c=torch.cat([a.cos(),a.sin()])[None]
        c=F.silu(lin(D,'estimator.t_embedder.mlp.2',F.silu(lin(D,'estimator.t_embedder.mlp.0',c)))); x=lin(D,'estimator.in_proj',x)
        for l in range(16):
            n=f'estimator.blocks.{l}.'; m=lin(D,n+'adaLN_modulation.1',c)[0].reshape(9,512); j=step*16+l
            h=ln(x,eps=1e-6)*(1+m[1])+m[0]; q,k,v=[heads(lin(D,n+'attn.to_'+z,h)) for z in 'qkv']
            q=ln(q,D[n+'attn.q_norm.weight'],D[n+'attn.q_norm.bias']); k=ln(k,D[n+'attn.k_norm.weight'],D[n+'attn.k_norm.bias'])
            kv=torch.cat([torch.cat([k,v],3),s.kv[j]],2); a=(q@kv[...,:64].transpose(2,3)/8).softmax(-1)@kv[...,64:]
            s.kv[j]=kv if kv.shape[2]<=402 else torch.cat([kv[:,:,:100],kv[:,:,-302:]],2)
            x=x+m[2]*lin(D,n+'attn.proj',a.transpose(1,2).flatten(2))
            h=ln(x,eps=1e-6)*(1+m[7])+m[6]; h=torch.cat([s.cnn[:,j,:,:512],h],1); n1=h[:,-2:]
            y=F.conv1d(h.transpose(1,2),D[n+'conv.block.1.weight'],D[n+'conv.block.1.bias']).transpose(1,2); y=F.mish(ln(y,D[n+'conv.block.3.weight'],D[n+'conv.block.3.bias']))
            y=torch.cat([s.cnn[:,j,:,512:],y],1); s.cnn[:,j]=torch.cat([n1,y[:,-2:]],2)
            x=x+m[8]*F.conv1d(y.transpose(1,2),D[n+'conv.block.6.weight'],D[n+'conv.block.6.bias']).transpose(1,2)
            h=ln(x,eps=1e-6)*(1+m[4])+m[3]; x=x+m[5]*lin(D,n+'mlp.fc2',F.gelu(lin(D,n+'mlp.fc1',h),approximate='tanh'))
        m=lin(D,'estimator.final_layer.adaLN_modulation.1',c)[0].reshape(2,512); return lin(D,'estimator.final_layer.linear',ln(x,eps=1e-6)*(1+m[1])+m[0])
    def chunk(s,mu,z):
        x=z[None]; T=mu.shape[1]; c=torch.cat([torch.cat([mu,s.spk[None].expand(1,T,80),torch.zeros(1,T,80,dtype=dt)],2),torch.zeros(1,T,240,dtype=dt)],0)
        for i in range(5):
            d=s.net(torch.cat([x.expand(2,T,80),c],2),s.t[i],i); x=x+(1.7*d[:1]-.7*d[1:])*(s.t[i+1]-s.t[i])
        return x[0]
# the vocoder on everything at once: it is causal, so the bounded one of the authors gives the same
def hift(mel,noise):
    w=lambda n: (H[n+'.weight'],H[n+'.bias']); x=mel.T[None]; T=x.shape[2]
    h=F.pad(x,(0,3))
    for i in range(5):
        k=H[f'f0_predictor.condnet.{2*i}.weight'].shape[2]; h=F.elu(F.conv1d(h if i==0 else F.pad(h,(k-1,0)),*w(f'f0_predictor.condnet.{2*i}')))
    f0=lin(H,'f0_predictor.classifier',h[0].T).abs()[:,0]
    inc=(f0[:,None]*torch.arange(1,10,dtype=dt)/24000)%1; cyc=inc.cumsum(0)*480; s=(cyc%1*2*math.pi).sin().repeat_interleave(480,0); v=(f0>10).to(dt)[:,None].repeat_interleave(480,0)
    e=s*.1*v+noise*(v*.003+(1-v)*.1/3); src=torch.tanh(lin(H,'m_source.l_linear',e))[:,0]
    win=.5-.5*torch.cos(2*math.pi*torch.arange(16,dtype=dt)/16); st=torch.stft(src[None],16,4,16,win,center=True,pad_mode='reflect',return_complex=True)
    sp=torch.cat([st.real,st.imag],1); x=F.conv1d(F.pad(x,(0,4)),*w('conv_pre'))
    def snake(x,a): a=a[None,:,None]; return x+(x*a).sin()**2/(a+1e-9)
    def res(x,n,k):
        for i in range(3):
            y=F.conv1d(F.pad(snake(x,H[f'{n}.activations1.{i}.alpha']),((k-1)*(2*i+1),0)),*w(f'{n}.convs1.{i}'),dilation=2*i+1); x=x+F.conv1d(F.pad(snake(y,H[f'{n}.activations2.{i}.alpha']),(k-1,0)),*w(f'{n}.convs2.{i}'))
        return x
    for i,(r,sd,ks) in enumerate(((8,15,7),(5,3,7),(3,1,11))):
        k=H[f'ups.{i}.weight'].shape[2]; x=F.conv1d(F.pad(F.leaky_relu(x,.1).repeat_interleave(r,2),(k-1,0)),*w(f'ups.{i}'))
        if i==2: x=F.pad(x,(1,0),mode='reflect')
        y=F.conv1d(F.pad(sp,(sd-1,0)),*w(f'source_downs.{i}'),stride=sd); x=x+res(y,f'source_resblocks.{i}',ks); x=sum(res(x,f'resblocks.{3*i+j}',kk) for j,kk in enumerate((3,7,11)))/3
    x=F.conv1d(F.pad(F.leaky_relu(x,.01),(6,0)),*w('conv_post')); m=x[:,:9].exp().clamp(max=100); a=x[:,9:].sin()
    return f0,src,torch.istft(torch.complex(m*a.cos(),m*a.sin()),16,4,16,win,center=True)[0].clamp(-.99,.99)
if __name__=='__main__':
    d=sys.argv[1]; rd=lambda n,t: np.fromfile(d+'/'+n,t); tok=rd('tokens.i32','<i4'); z=torch.from_numpy(rd('noise.f32','<f4')).to(dt); src=torch.from_numpy(rd('source.f32','<f4').reshape(-1,9)).to(dt)
    c,e=Conf(),Dit(); at=zi=0; mu=[];mel=[]; t0=time.time()
    while at<len(tok):
        n,f=tok[at:at+2]; ids=torch.from_numpy(tok[at+2:at+2+n].astype('i8')); at+=2+n; m=c.chunk(ids,f); T=m.shape[1]; mu.append(m[0]); mel.append(e.chunk(m,z[zi:zi+80*T].reshape(80,T).T)); zi+=80*T
    mu,mel=torch.cat(mu),torch.cat(mel); f0,s,pcm=hift(mel,src); print(d,'%.1f s'%(time.time()-t0),len(mel),'frames',len(pcm),'samples')
    for n,v in(('mu',mu),('mel',mel),('f0',f0),('src',s),('pcm',pcm)): v.numpy().astype('<f4').tofile(d+f'/t-{n}.f32')
    def cmp(a,b): b=b.reshape(a.shape); return 'relative error %.1e, %.1f dB'%(np.sqrt(((a-b)**2).sum()/(b**2).sum()),10*np.log10((b**2).sum()/((a-b)**2).sum()))
    try:
        r=rd('ref-mel.f32','<f4'); print('  mel against omni',cmp(r,mel.numpy().ravel())); r=rd('ref-pcm.f32','<f4'); print('  sound against omni',len(r),cmp(r,pcm.numpy()[:len(r)]))
    except FileNotFoundError: pass
