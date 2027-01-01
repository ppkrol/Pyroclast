#!/bin/bash
# fcref.sh NAME [client options]: the example case, or another, through llama.cpp-omni's server on the processor, with tools
G=F:/minicpm-ref/omnimodel; N=$1; shift; O=F:/minicpm-ref/duplexdata/tools; cd F:/minicpm-ref/llama.cpp-omni
rm -f $O/$N-top.jsonl*
OMNI_STALL_TIMEOUT_MS=0 DUPLEX_AS_PYTHON=1 OMNI_FC_TOP=$O/$N-top.jsonl OMNI_T2W_DEVICE=cpu OMNI_TTS_GREEDY=1 F:/minicpm-ref/omnibuild/bin/Release/llama-omni-server.exe \
 -m $G/MiniCPM-o-5_5-Q4_K_M.gguf --host 127.0.0.1 --port 8095 -ngl 0 -c 16384 -t 8 --temp 0 > $O/$N-server.log 2>&1 &
S=$!
for i in $(seq 180); do curl -sf -m 2 http://127.0.0.1:8095/health > /dev/null && break; sleep 1; done
PYTHONIOENCODING=utf-8 python F:/minicpm-ref/scripts/duplex/fcclient.py --url ws://127.0.0.1:8095/backend --out $O/$N.json "$@"
kill $S 2>/dev/null; taskkill //F //IM llama-omni-server.exe > /dev/null 2>&1
