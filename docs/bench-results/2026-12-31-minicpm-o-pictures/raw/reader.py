# MiniCPM-o's picture reader after the authors' code, in PyTorch on the processor, FP32; the weights from the official GGUF file.
# reader.py FILE.gguf PATCHES.f32 "h,w;h,w;.." OUT.f32     patches: [n][3*14*14], tile after tile
import sys,struct,numpy as np,torch,torch.nn.functional as F
torch.set_num_threads(8)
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
    return r
W=gguf(sys.argv[1]); sizes=[tuple(map(int,x.split(','))) for x in sys.argv[3].split(';')]
px=torch.from_numpy(np.fromfile(sys.argv[2],np.float32)).reshape(-1,588)
lin=lambda n,x:F.linear(x,W[n+'.weight'],W[n+'.bias'])
ln=lambda n,x:F.layer_norm(x,x.shape[-1:],W[n+'.weight'],W[n+'.bias'],1e-6)
def attn(pre,x):                       # x [batch][n][D]
    B,N,D=x.shape; h=lambda n:lin(pre+n,x).view(B,N,16,72).transpose(1,2)
    y=F.scaled_dot_product_attention(h('attn_q'),h('attn_k'),h('attn_v'))
    return lin(pre+'attn_out',y.transpose(1,2).reshape(B,N,D))
def layer(i,x):
    p=f'v.blk.{i}.'
    x=x+attn(p,ln(p+'ln1',x)[None])[0]
    return x+lin(p+'ffn_up',F.gelu(lin(p+'ffn_down',ln(p+'ln2',x)),approximate='tanh'))
def four(x,h,w): return x.view(h//2,2,w//2,2,-1).permute(0,2,1,3,4).reshape(h*w//4,4,-1)
side=70; out=[]; at=0
with torch.no_grad():
    for h,w in sizes:
        x=px[at:at+h*w]@W['v.patch_embd.weight'].reshape(1152,588).T+W['v.patch_embd.bias']; at+=h*w
        r=(torch.arange(h)*side//h)[:,None]*side+(torch.arange(w)*side//w)[None]
        x=x+W['v.position_embd.weight'][r.reshape(-1)]
        for i in range(7): x=layer(i,x)
        m='v.vit_merger.'
        q=four(x,h,w)+attn(m,four(ln(m+'ln1',x),h,w))
        x=lin(m+'ds_ffn_down',F.gelu(lin(m+'ds_ffn_up',ln(m+'ds_ln',q.flatten(1))),approximate='tanh'))+q.mean(1)
        for i in range(7,27): x=layer(i,x)
        x=four(ln('v.post_ln',x),h//2,w//2).flatten(1)
        out.append(lin('mm.down',F.gelu(lin('mm.up',ln('mm.input_norm',x)))))
torch.cat(out).numpy().tofile(sys.argv[4]); print('tokens',sum(len(o) for o in out))
