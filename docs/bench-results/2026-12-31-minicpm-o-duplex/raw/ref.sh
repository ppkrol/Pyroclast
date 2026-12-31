#!/bin/bash
# ref.sh CASE N [more options]: llama.cpp-omni's duplex on the processor, with the authors' Python settings; always the likeliest token
G=F:/Models/MiniCPM-o-5_5-gguf; C=$1; N=$2; shift 2
O=F:/minicpm-ref/duplexdata/$C/ref; rm -rf "$O"; mkdir -p "$O/trace"
cd F:/minicpm-ref/llama.cpp-omni
DUPLEX_AS_PYTHON=1 OMNI_TTS_GREEDY=1 OMNI_DUPLEX_TRACE_DIR=$O/trace OMNI_T2W_DEVICE=cpu F:/minicpm-ref/omnibuild/bin/Release/llama-omni-test-duplex.exe \
 -m $G/MiniCPM-o-5_5-Q4_K_M.gguf --vision $G/vision/MiniCPM-o-5_5-vision-F16.gguf --audio $G/audio/MiniCPM-o-5_5-audio-F16.gguf \
 --tts $G/tts/MiniCPM-o-5_5-tts-F16.gguf --projector $G/tts/MiniCPM-o-5_5-projector-F16.gguf --t2w-dir $G/token2wav-gguf --t2w-steps 5 \
 -ngl 0 -c 8192 --force-listen 0 --temp 0 --top-k 100 --top-p 0.8 --repeat-penalty 1.05 --repeat-last-n 512 -o "$O" \
 --test F:/minicpm-ref/duplexdata/$C/s_ $N "$@" > "$O/log.txt" 2>&1
echo "exit $?"; grep -a "Chunk\|Error\|错误\|failed" "$O/log.txt" | tail -45
