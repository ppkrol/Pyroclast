# Cuts recordings into one-second files for llama.cpp-omni's duplex test, and writes the same as one WAV for `pyroclast duplex`.
import sys, wave, numpy as np, os, shutil, glob
S='F:/Models/MiniCPM-o-5_5-samples/assets/'
def rd(p):
    w=wave.open(p); assert w.getframerate()==16000 and w.getnchannels()==1, p
    return np.frombuffer(w.readframes(w.getnframes()),'<i2')
def wr(p,x):
    w=wave.open(p,'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.astype('<i2').tobytes()); w.close()
def case(name,x,frames=None):
    d=f'F:/minicpm-ref/duplexdata/{name}'; os.makedirs(d,exist_ok=True)
    n=-(-len(x)//16000); x=np.concatenate([x,np.zeros(n*16000-len(x),'<i2')])
    wr(d+'/all.wav',x)
    for i in range(n): wr(f'{d}/s_{i:04d}.wav',x[i*16000:][:16000])
    if frames:
        for i in range(n): shutil.copy(frames[min(i,len(frames)-1)],f'{d}/s_{i:04d}.jpg')
    print(name,n)
q=rd(S+'user_audio.wav'); z=lambda s:np.zeros(int(16000*s),'<i2')
case('question',np.concatenate([q,z(14)]))
c=rd(S+'example_case/data/audio_16k.wav')
case('spectators',c); case('spectators-seen',c,sorted(glob.glob(S+'example_case/data/frames/*.jpg')))
case('barge',np.concatenate([q,z(5),q,z(12)]))
V='F:/minicpm-ref/duplexdata/voices/'
v=lambda n: rd(V+n+'.wav')
if os.path.isdir(V):
    case('talk',np.concatenate([z(1),v('hello'),z(7),v('name'),z(7),v('capital'),z(12)]))
    case('barge-en',np.concatenate([z(.5),v('story'),z(9),v('stop'),z(10)]))
    case('count',np.concatenate([z(.5),v('count'),z(6),v('mm'),z(12)]))
    case('aside',np.concatenate([z(.5),v('weather'),z(8)]))
