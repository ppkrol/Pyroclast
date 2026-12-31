# Answers in a live conversation: their text against what the model's own ears hear. Needs a server with --voice on.
#   python live_heard.py FOLDER QUESTION.wav..     (16,000 samples a second, 16 bits, one channel)
import base64,difflib,json,os,struct,sys,urllib.request,wave
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),*['..']*4,'tools'))
from duplex_bench import Ws
O=sys.argv[1]; os.makedirs(O,exist_ok=True)
flat=lambda t:''.join(c for c in t.lower().replace('-',' ') if c.isalnum() or c==' ').split()
tot=[]
for k,f in enumerate(sys.argv[2:]):
    w=wave.open(f); n=w.getnframes(); q=[x/32768 for x in struct.unpack(f'<{n}h',w.readframes(n))]
    s=Ws('ws://127.0.0.1:8083/v1/realtime'); s.send({'type':'session.init','payload':{'config':{'seed':k+1}}}); s.recv()
    v=[0.0]*8000+q+[0.0]*16000*45; text='';snd=b'';over=False
    for i in range(0,len(v)-15999,16000):
        s.send({'type':'input.append','input':{'audio':base64.b64encode(struct.pack('<16000f',*v[i:i+16000])).decode()}})
        while True:
            e=s.recv()
            if e.get('kind')=='text': text+=e['text']
            if e.get('kind')=='audio': snd+=base64.b64decode(e['audio'])
            if e['type']=='response.done': over|=e['end_of_turn'] and i>8000+len(q); break
            if e.get('kind')=='listen': break
        if over: break
    s.send({'type':'session.close'})
    while s.recv(): pass
    s.close()
    p=struct.unpack(f'<{len(snd)//4}f',snd); p=struct.pack(f'<{len(p)}h',*(int(max(-1,min(1,x))*32767) for x in p))
    name=f'{O}/{os.path.basename(f)}'; o=wave.open(name,'wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(24000); o.writeframes(p); o.close()
    b={'messages':[{'role':'user','content':[{'type':'input_audio','input_audio':{'data':base64.b64encode(open(name,'rb').read()).decode(),'format':'wav'}},{'type':'text','text':'Transcribe this recording word for word.'}]}],'temperature':0,'reasoning_effort':'none'}
    h=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8083/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'})))['choices'][0]['message']['content']
    a,c=flat(text),flat(h); r=100*difflib.SequenceMatcher(None,a,c,autojunk=False).ratio(); tot.append((len(a),r,len(p)/48000))
    print(f'{os.path.basename(f)}: {r:.0f}% alike, {len(p)/48000:.1f} s\n  said : {text.strip()}\n  heard: {h.strip()}',flush=True)
print('all: %d words, %.1f s, %.1f%% alike'%(sum(t[0] for t in tot),sum(t[2] for t in tot),sum(t[0]*t[1] for t in tot)/sum(t[0] for t in tot)))
