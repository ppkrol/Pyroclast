# Spoken answers in several languages: the transcript against what the model's own ears hear, and the WAV files. Needs a server with --voice on.
import json,base64,urllib.request,sys,difflib,os
B='http://127.0.0.1:8083/v1/chat/completions'; O=sys.argv[1]; os.makedirs(O,exist_ok=True)
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request(B,json.dumps({**b,'temperature':0,'seed':int(sys.argv[2]) if len(sys.argv)>2 else 1,'reasoning_effort':'none','max_tokens':300}).encode(),{'Content-Type':'application/json'}),timeout=300))
def flat(t): return ''.join(c for c in t.lower().replace('-',' ') if c.isalnum() or c==' ')
Q={'en1':'Explain in four sentences how a refrigerator works.','en2':'Tell a very short story about a fox and a crow.','en3':'Give me three tips for sleeping better, without a list.','zh1':'用三句话介绍一下长城。','zh2':'请用两三句话说明为什么要多喝水。','pl1':'Opowiedz w trzech zdaniach, po co buduje się latarnie morskie.','pl2':'Odpowiedz po polsku w dwóch zdaniach: dlaczego jesienią spadają liście?'}
for k,q in ((k,q) for k,q in Q.items() if len(sys.argv)<4 or k.startswith(sys.argv[3])):
    r=post({'messages':[{'role':'user','content':q}],'modalities':['text','audio'],'audio':{'voice':'x','format':'wav'}}); a=r['choices'][0]['message']['audio']; open(f'{O}/{k}.wav','wb').write(base64.b64decode(a['data']))
    h=post({'messages':[{'role':'user','content':[{'type':'input_audio','input_audio':{'data':a['data'],'format':'wav'}},{'type':'text','text':'Transcribe this recording word for word, in its own language.'}]}]})['choices'][0]['message']['content']
    x,y=flat(a['transcript']),flat(h); x,y=(list(x.replace(' ','')),list(y.replace(' ',''))) if k[:2]=='zh' else (x.split(),y.split())
    print(k,'%.0f%%'%(100*difflib.SequenceMatcher(None,x,y,autojunk=False).ratio()),r['timings']['speech'],'\n  said :',a['transcript'][:230].replace('\n',' '),'\n  heard:',h[:230].replace('\n',' '),flush=True)
