#!/bin/bash
# fcour.sh NAME [options]: pyroclast duplex on the authors' example with its tools
R=F:/minicpm-ref; N=$1; shift; A=F:/Models/MiniCPM-o-5_5-samples/assets/example_case/data
F:/Pyroclast/.claude/worktrees/minicpm-o/target/release/pyroclast.exe duplex $A/audio_16k.wav --frames $A/frames --tools $R/duplexdata/tools/case-tools.json --model ${MODEL:-F:/Models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf} \
 --sample $R/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav --trace $R/duplexdata/tools/$N.jsonl --out $R/duplexdata/tools/$N.wav "$@" 2>&1 | tail -n +9
