import struct,numpy as np,torch
def load(p,dt=torch.float64):
    f=open(p,'rb');f.read(8);nt,nk=struct.unpack('<QQ',f.read(16)); sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def v(t):
        if t==8: f.read(struct.unpack('<Q',f.read(8))[0])
        elif t==9:
            e,n=struct.unpack('<IQ',f.read(12)); [v(e) for _ in range(n)]
        else: f.read(sz[t])
    for _ in range(nk): v(8); v(struct.unpack('<I',f.read(4))[0])
    T=[]
    for _ in range(nt):
        n=f.read(struct.unpack('<Q',f.read(8))[0]).decode(); d=struct.unpack('<I',f.read(4))[0]; s=struct.unpack('<%dQ'%d,f.read(8*d)); t,o=struct.unpack('<IQ',f.read(12)); T.append((n,s,t,o))
    b=(f.tell()+31)//32*32; m=np.memmap(p,mode='r'); r={}
    for n,s,t,o in T:
        c=int(np.prod(s)); w={0:4,1:2}[t]; a=np.frombuffer(m[b+o:b+o+c*w],{0:'<f4',1:'<f2'}[t]).reshape(s[::-1])
        r[n]=torch.from_numpy(a.astype('f8' if dt==torch.float64 else 'f4')) if not (n in('emb_text.weight',)) else a
    return r
