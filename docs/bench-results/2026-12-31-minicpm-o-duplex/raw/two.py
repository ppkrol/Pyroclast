# two.py: a talk whose oldest seconds were forgotten in the context but not in the linear attention's state (A), and one that never heard them, which is what
# reading the last seconds again would give (B), both against the one that has everything
import json,math,wave,subprocess,sys
D='F:/minicpm-ref/duplexdata/long/'; rd=lambda f:[json.loads(l) for l in open(D+'our/'+f+'.jsonl',encoding='utf-8')]
w,a=rd('whole'),rd('slid')
size=lambda o: 17 if o['ids'][0]==248102 else 18+len(o['ids'])-1
n=k=0
while n<576: n+=size(w[k]); k+=1
print('forgotten: the first',k,'seconds,',n,'tokens')
if len(sys.argv)>1:
    x=wave.open(D+'all.wav'); b=x.readframes(x.getnframes())[k*32000:]
    import os; os.makedirs(D[:-1]+'-later/our',exist_ok=True); o=wave.open(D[:-1]+'-later/all.wav','wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes(b); o.close()
    open(D+'our/rest.jsonl','w').write('\n'.join(json.dumps(x) for x in w[k:])); sys.exit()
b=[json.loads(l) for l in open(D[:-1]+'-later/our/later.jsonl')]
def cmp(p,q,name):
    d=[];t=[0,0];c=[];s=0
    for x,y in zip(p,q):
        c.append(abs(x['chance']-y['chance'])); s+=(x['chance']>.3)==(y['chance']>.3)
        for r,u in zip(x['scores'],y['scores']):
            m=dict(map(tuple,u)); g=[(v,m[i]) for i,v in r if i in m]; t[1]+=1; t[0]+=r[0][0]==u[0][0]
            A=[math.exp(v-g[0][0]) for v,_ in g]; B=[math.exp(v-g[0][1]) for _,v in g]; A=[v/sum(A) for v in A]; B=[v/sum(B) for v in B]; d.append(sum(v*math.log(v/z) for v,z in zip(A,B)))
    print(f'{name}: {len(c)} seconds, decisions the same {s}, chance off by {max(c):.4f} at most; best token the same {t[0]} of {t[1]}; KL of the 8 best mean {sum(d)/len(d):.4f}, worst {max(d):.3f}')
f=104 # the first second after the first forgetting
cmp(w[f:],a[f:],'context slides, state stays'); cmp(w[f:],b[f-k:],'the last seconds read again  ')
cmp(w[:f],a[:f],'before that (two runs)      ')
