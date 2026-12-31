# Inputs for t2wref: windows of speech tokens, noise for the flow and for the vocoder. cases.py OUTDIR
import re,sys,os,numpy as np
src=open('F:/minicpm-ref/llama.cpp-omni/tools/omni/token2wav/token2wav-example.cpp',encoding='utf8').read()
best=max((re.findall(r'-?\d+',m) for m in re.findall(r'\{([\d,\s]+)\}',src)),key=len)
tok=[int(x) for x in best]; tok=[t for t in tok if 0<=t<6561]
print(len(tok),'tokens')
out=sys.argv[1]
def case(name,wins,seed):
    d=f'{out}/{name}'; os.makedirs(d,exist_ok=True); r=np.random.default_rng(seed); t=[];n=0
    for w,f in wins: t+=[len(w),int(f)]+list(w); n+=2*(len(w) if f else len(w)-3)
    np.array(t,'<i4').tofile(d+'/tokens.i32'); r.standard_normal(80*n).astype('<f4').tofile(d+'/noise.f32'); r.random((n*480,9)).astype('<f4').tofile(d+'/source.f32')
    print(name,len(wins),'windows',n,'frames')
s=(tok*20)[:253]
w=[];o=0
while o+28<=len(s): w.append((s[o:o+28],False)); o+=25
w.append((s[o:],True)); case('long',w,1)
case('short',[(s[:9],False),(s[6:20],False),(s[17:18],True)],2)
case('last1',[(s[:1],True)],3); case('last5',[(s[:5],True)],4); case('last28',[(s[:28],True)],5)
