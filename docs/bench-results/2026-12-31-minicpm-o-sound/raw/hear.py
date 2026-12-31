# hear.py AUDIO-GGUF AUTHORS.py IN.f32 OUT [stream]: MiniCPM-o's hearing after the authors' code, in PyTorch on the processor, FP32; the weights from the
# official GGUF file, the preparation by the authors' own classes. IN.f32: samples at 16 kHz. Writes OUT.mel [frames][80] and OUT.heard [tokens][2048]
import sys,os,ast,copy,math,numpy as np,torch,torch.nn.functional as F
from typing import *
from transformers import WhisperFeatureExtractor
from transformers.audio_utils import spectrogram,window_function
torch.set_num_threads(8)
import struct
def gguf(p):
    b=np.memmap(p,np.uint8,'r'); o=8
    def rd(f):
        nonlocal o
        s=struct.calcsize('<'+f); v=struct.unpack_from('<'+f,b,o)[0]; o+=s; return v
    def st():
        nonlocal o
        l=rd('Q'); v=bytes(b[o:o+l]); o+=l; return v
    K={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def val(t):
        if t==8: return st()
        if t==9: e=rd('I'); return [val(e) for _ in range(rd('Q'))]
        return rd(K[t])
    n=rd('Q'); k=rd('Q'); meta={}
    for _ in range(k): a=st().decode(); meta[a]=val(rd('I'))
    T=[]
    for _ in range(n): a=st().decode(); d=[rd('Q') for _ in range(rd('I'))]; T.append((a,d,rd('I'),rd('Q')))
    o=(o+31)//32*32; r={}
    for a,d,t,off in T:
        c=int(np.prod(d)); dt={0:np.float32,1:np.float16}[t]
        r[a]=torch.from_numpy(np.frombuffer(b,dt,c,o+off).astype(np.float32).reshape(d[::-1]))
    return r,meta
W,meta=gguf(sys.argv[1])
ns=dict(np=np,torch=torch,copy=copy,WhisperFeatureExtractor=WhisperFeatureExtractor,spectrogram=spectrogram,window_function=window_function,**{k:globals()[k] for k in ('Optional','Dict','List','Tuple','Union')})
src=ast.parse(open(sys.argv[2],encoding='utf8').read())
exec(compile(ast.Module([n for n in src.body if isinstance(n,ast.ClassDef) and n.name in('MiniCPMAAudioProcessor','StreamingMelProcessorExact')],[]),'p','exec'),ns)
fe=ns['MiniCPMAAudioProcessor'](feature_size=80,sampling_rate=16000,hop_length=160,chunk_length=30,n_fft=400)
d=np.abs(np.array(meta['filters'],np.float32).reshape(80,201)-np.asarray(fe.mel_filters,np.float32).T).max(); print('filters: file against transformers',d)
lin=lambda n,x:F.linear(x,W[n+'.weight'],W.get(n+'.bias'))
ln=lambda n,x:F.layer_norm(x,(1024,),W[n+'.weight'],W[n+'.bias'],1e-5)
def encode(mel,cache,mask,cut=(0,0)):     # mel [T][80]; cache: list of (k,v) per layer, or None
    x=F.gelu(F.conv1d(mel.T[None],W['encoder.conv1.weight'],W['encoder.conv1.bias'].view(-1),padding=1))
    x=F.gelu(F.conv1d(x,W['encoder.conv2.weight'],W['encoder.conv2.bias'].view(-1),padding=1,stride=2))[0].T
    x=x[cut[0]:len(x)-cut[1]]; past=cache[0][0].shape[1] if cache and cache[0] else 0
    x=x+W['encoder.positional_embedding'][past:past+len(x)]
    for i in range(24):
        p=f'encoder.blocks.{i}.'; h=ln(p+'attn_ln',x); s=lambda n:lin(p+'attn.'+n,h).view(-1,16,64).transpose(0,1)
        q,k,v=s('query'),s('key'),s('value')
        if cache is not None:
            if cache[i]: k,v=torch.cat([cache[i][0],k],1),torch.cat([cache[i][1],v],1)
            cache[i]=(k,v)
        y=F.scaled_dot_product_attention(q[None],k[None],v[None],attn_mask=mask)[0]
        x=x+lin(p+'attn.out',y.transpose(0,1).reshape(-1,1024))
        x=x+lin(p+'mlp.2',F.gelu(lin(p+'mlp.0',ln(p+'mlp_ln',x))))
    x=ln('encoder.ln_post',x)
    x=lin('audio_projector.linear2',F.relu(lin('audio_projector.linear1',x)))
    n=len(x)//5; return x[:n*5].view(n,5,2048).mean(1)
pcm=np.fromfile(sys.argv[3],np.float32); mels=[]; out=[]
with torch.no_grad():
    if 'stream' in sys.argv:
        m=ns['StreamingMelProcessorExact'](fe,chunk_ms=1000,first_chunk_ms=1035,cnn_redundancy_ms=20,enable_sliding_window=True,slide_trigger_seconds=30.0,slide_stride_seconds=10.0)
        at=0; cache=[None]*24; i=0
        while at+m.get_chunk_size()<=len(pcm):
            n=m.get_chunk_size(); mel,_=m.process(pcm[at:at+n]); at+=n; mel=torch.as_tensor(np.asarray(mel))[0].T
            past=cache[0][0].shape[1] if cache[0] else 0
            if past+(len(mel)-1)//2+1>=1500: cache=[None]*24
            mels.append(mel); out.append(encode(mel,cache,None,(0 if i==0 else 1,1))); i+=1
    else:
        for o in range(0,len(pcm),480000):
            f=fe(pcm[o:o+480000],sampling_rate=16000,return_tensors='pt',padding='max_length',return_attention_mask=True)
            mel=f['input_features'][0][:,:int(f['attention_mask'].sum())].T; n=(len(mel)-1)//2+1
            b=torch.arange(n)//50; mels.append(mel); out.append(encode(mel,None,b[None,:]<=b[:,None]))
np.concatenate([m.numpy() for m in mels]).astype(np.float32).tofile(sys.argv[4]+'.mel'); torch.cat(out).numpy().tofile(sys.argv[4]+'.heard'); print('frames',sum(map(len,mels)),'tokens',sum(map(len,out)))
