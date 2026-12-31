# Spoken answers: the transcript against what the model's own ears hear, and the WAV files. Needs a server with --voice on.
import json,base64,urllib.request,sys,difflib,os
B='http://127.0.0.1:8083/v1/chat/completions'; O=sys.argv[1]; os.makedirs(O,exist_ok=True)
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request(B,json.dumps({**b,'temperature':0,'seed':int(sys.argv[2]) if len(sys.argv)>2 else 1,'reasoning_effort':'none','max_tokens':300}).encode(),{'Content-Type':'application/json'}),timeout=300))
def flat(t): return ''.join(c for c in t.lower().replace('-',' ') if c.isalnum() or c==' ')
Q={'en1':'Explain in four sentences how a refrigerator works.','en2':'Tell a very short story about a fox and a crow.','en3':'Give me three tips for sleeping better, without a list.','en4':'What should I see in Rome in one day? Four sentences.','en5':'Explain in simple words what a black hole is.','en6':'How do I make a good cup of tea? Keep it short, no list.'}
tot=[]
for k,q in ((k,q) for k,q in Q.items() if len(sys.argv)<4 or k.startswith(sys.argv[3])):
    r=post({'messages':[{'role':'user','content':q}],'modalities':['text','audio'],'audio':{'voice':'x','format':'wav'}}); a=r['choices'][0]['message']['audio']; open(f'{O}/{k}.wav','wb').write(base64.b64decode(a['data']))
    h=post({'messages':[{'role':'user','content':[{'type':'input_audio','input_audio':{'data':a['data'],'format':'wav'}},{'type':'text','text':'Transcribe this recording word for word, in its own language.'}]}]})['choices'][0]['message']['content']
    x,y=flat(a['transcript']),flat(h); x,y=(list(x.replace(' ','')),list(y.replace(' ',''))) if k[:2]=='zh' else (x.split(),y.split())
    c=100*difflib.SequenceMatcher(None,x,y,autojunk=False).ratio(); tot.append((len(x),c,r['timings']['speech']))
    print(k,'%.0f%%'%c,r['timings']['speech'],'\n  said :',a['transcript'][:230].replace('\n',' '),'\n  heard:',h[:230].replace('\n',' '),flush=True)
n=sum(t[0] for t in tot); sec=sum(t[2]['seconds'] for t in tot)
print('all: %d words, %.1f s, %.1f%% alike; %.0f ms per second of speech; the first sound after %d to %d ms'%(n,sec,sum(t[0]*t[1] for t in tot)/n,sum(t[2]['tokens_ms']+t[2]['sound_ms'] for t in tot)/sec,min(t[2]['first_ms'] for t in tot),max(t[2]['first_ms'] for t in tot)))
