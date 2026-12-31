# How far apart are two vocoders on the same mel, and how much of it is the phase of the source?
import sys,numpy as np,torch; sys.argv=['x','F:/minicpm-ref/t2wdata/long']; sys.path.insert(0,'F:/minicpm-ref/scripts/voice')
import t2w
d=sys.argv[1]; rd=lambda n: np.fromfile(d+'/'+n,'<f4'); mel=torch.from_numpy(rd('ref-mel.f32').reshape(-1,80)).double(); src=torch.from_numpy(rd('source.f32').reshape(-1,9)).double(); r=rd('ref-pcm.f32')
f,s,a=t2w.hift(mel,src); a=a.numpy(); db=lambda a,b: 10*np.log10((b**2).sum()/((a-b)**2).sum())
print('omni f32 vs torch f64, same mel: %.1f dB'%db(r,a),' by second:',' '.join('%.0f'%db(r[i:i+24000],a[i:i+24000]) for i in range(0,len(r),24000)))
m2=torch.from_numpy(rd('t-mel.f32').reshape(-1,80)).double(); f2,_,b=t2w.hift(m2,src); b=b.numpy()
print('mel differing by 88 dB, both f64: %.1f dB'%db(b,a),' by second:',' '.join('%.0f'%db(b[i:i+24000],a[i:i+24000]) for i in range(0,len(r),24000)),'largest F0 difference %.1e Hz, F0 up to %.0f'%((f-f2).abs().max(),f.max()))
S=lambda x: np.abs(np.lib.stride_tricks.sliding_window_view(x,1024)[::256]@np.exp(-2j*np.pi*np.outer(np.arange(1024),np.arange(513))/1024))
print('magnitude of the spectrum: %.1f dB, %.1f dB'%(db(S(r),S(a)),db(S(b),S(a))))
