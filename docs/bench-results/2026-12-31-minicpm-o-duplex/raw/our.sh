#!/bin/bash
# our.sh CASE NAME [options]: pyroclast duplex with the prompt of llama.cpp-omni
R=F:/minicpm-ref; C=$1; N=$2; shift 2; mkdir -p $R/duplexdata/$C/our
F:/Pyroclast/.claude/worktrees/minicpm-o/target/release/pyroclast.exe duplex $R/duplexdata/$C/all.wav --model ${MODEL:-F:/Models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf} --system "Streaming Duplex Conversation! You are a helpful assistant." \
 --sample $R/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav --trace $R/duplexdata/$C/our/$N.jsonl --out $R/duplexdata/$C/our/$N.wav "$@" 2>&1 | tail -n +9
