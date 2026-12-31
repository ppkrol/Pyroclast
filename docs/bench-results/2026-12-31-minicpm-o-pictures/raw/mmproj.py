# The official picture reader's file as llama.cpp wants it: another name, and the embeddings of the four marks from the text model's file.
import sys,numpy as np
sys.path.insert(0,'F:/minicpm-ref/llama.cpp/gguf-py')
import gguf
from gguf import GGUFReader,GGUFWriter,GGUFValueType as V
D='F:/Models/MiniCPM-o-5_5-gguf/'; r=GGUFReader(D+'vision/MiniCPM-o-5_5-vision-F16.gguf'); t=GGUFReader(D+'MiniCPM-o-5_5-Q4_K_M.gguf')
w=GGUFWriter('F:/minicpm-ref/mmproj-minicpm.gguf','clip')
for k,f in r.fields.items():
    if k.startswith('GGUF.') or k=='general.architecture': continue
    v=f.contents(); ty=f.types[0]
    if k=='clip.projector_type': v='minicpmo5_5'
    w.add_key_value(k,v,ty,f.types[-1] if ty==V.ARRAY else None)
for x in r.tensors: w.add_tensor(x.name,np.array(x.data),raw_dtype=x.tensor_type)
e=next(x for x in t.tensors if x.name=='token_embd.weight'); print(e.tensor_type,e.data.shape)
sep=np.stack([gguf.quants.dequantize(e.data[i:i+1],e.tensor_type)[0] for i in (248079,248088,248089,198)]).astype(np.float32)
w.add_tensor('v.tok_embd_sep',sep); w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); print('ok',sep.shape)
