# compare.py CASE OUR.jsonl: decisions and scores of llama.cpp-omni's trace against Pyroclast's, which followed its words
import json,sys,math
ref=[json.loads(l) for l in open(f'F:/minicpm-ref/duplexdata/{sys.argv[1]}/ref/trace/trace.jsonl',encoding='utf-8')]
our=[json.loads(l) for l in open(sys.argv[2],encoding='utf-8')]
pre=[r for r in ref if r['event']=='prefill']; dec=[r for r in ref if r['event']=='decode']; tts=[r for r in ref if r['event']=='tts']
bar=0.3; same=0; worst=0; top=[0,0]; d=[]; near=[]
for i,(p,q,o) in enumerate(zip(pre,dec,our)):
    r=1/(1+math.exp(p['listen_logit']-p['speak_logit'])); worst=max(worst,abs(r-o['chance'])); same+=(r>bar)==(o['chance']>bar)
    if 0.01<r<0.99 or 0.01<o['chance']<0.99: near.append((i+1,round(r,4),round(o['chance'],4)))
    rows=[p]+q.get('steps',[])
    for a,b in zip(rows,o['scores']):
        top[1]+=1; top[0]+=a['top_ids'][0]==b[0][0]
        m=dict(map(tuple,b)); c=[(x,m[t]) for t,x in zip(a['top_ids'],a['top_logits']) if t in m]
        # softmax over the shared best tokens
        A=[math.exp(x-c[0][0]) for x,_ in c]; B=[math.exp(y-c[0][1]) for _,y in c]; A=[x/sum(A) for x in A]; B=[x/sum(B) for x in B]
        d.append(sum(x*math.log(x/y) for x,y in zip(A,B)))
print(f'{len(our)} seconds: the same side of {bar} in {same}, greatest difference of the chance {worst:.4f}; close ones (second, reference, ours): {near}')
print(f'best token the same in {top[0]} of {top[1]} steps; KL over the 8 best: mean {sum(d)/len(d):.5f}, worst {max(d):.4f}')
print('n_past ref',[q['n_past'] for q in dec][:3], '| sound tokens per second: ref',[len(t['tokens']) for t in tts],'ours',[o['sounds'] for o in our if o['ids'][0]==248103])
