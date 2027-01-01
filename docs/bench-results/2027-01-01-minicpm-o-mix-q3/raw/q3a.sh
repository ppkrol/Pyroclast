#!/bin/bash
# q3a.sh: mix_q3gud_im: the scores against llama.cpp on the processor, check, same, and the server test
cd F:/Pyroclast/.claude/worktrees/minicpm-o; export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1; R=docs/bench-results/2027-01-01-minicpm-o-mix-q3/raw; M=F:/Models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5; W=F:/minicpm-ref/q3; A=F:/Models/MiniCPM-o-5_5-samples/assets; mkdir -p $R $W
cp F:/minicpm-ref/testtarget/release/pyroclast.exe $W/; P=$W/pyroclast.exe; Q=mix_q3gud_im; L=F:/minicpm-ref/llama.cpp/build/bin/Release/rawlogits.exe
$P tokens --model $M-$Q.gguf --file docs/HOW-IT-WORKS.md --n 1217 > $W/prose.ids; $P tokens --model $M-$Q.gguf --file src/server.rs --n 1500 > $W/code.ids
cd $W; for t in prose:1153 code:1436; do ${P} logits --ids ${t%:*}.ids --from ${t#*:} --out ${t%:*}.pyro$Q --model $M-$Q.gguf > /dev/null 2> logits.log || tail -3 logits.log; done; ls *.decode *.prefill
for t in prose:1153 code:1436; do printf "%s.ids\t%s\tprompt\t%s.llama$Q\n" ${t%:*} ${t#*:} ${t%:*}; done > jobs.txt
timeout 400 $L jobs.txt -m $M-$Q.gguf -ngl 0 -c 4096 -ub 512 -fa off -ctk f32 -ctv f32 -np 1 -t 8 > llama.log 2>&1; echo "llama exit $?"
cd - > /dev/null; K=docs/bench-results/2026-12-31-minicpm-o-text/raw/kl.py; (cd $W; python F:/Pyroclast/.claude/worktrees/minicpm-o/$K $Q) | tee $R/against-llama.cpp.txt
timeout 400 $P check --at 60,2040,5000 --voice on --model $M-$Q.gguf > $R/check.txt 2>&1; echo "check $?"; grep -E "^position|identical" $R/check.txt | cut -c1-150
timeout 400 $P same --at 5000 --n 150 --voice on --model $M-$Q.gguf > $R/same.txt 2>&1; echo "same $?"; grep "^prompt" $R/same.txt | cut -c1-200
(F:/minicpm-ref/scripts/srv7.sh start $Q > /dev/null 2>&1 &); sleep 4; until curl -sf -m 2 http://127.0.0.1:8083/health > /dev/null; do sleep 1; done
timeout 900 python tools/server_test.py --speech $A/example_case/data/audio_16k.wav=spectators --speech $A/ref_audio_en.wav=fear > $R/server-test.txt 2>&1; echo "server test: exit $?, $(grep -c '^ok' $R/server-test.txt) ok"; grep -A1 "^FAILED\|Error" $R/server-test.txt | cut -c1-300
F:/minicpm-ref/scripts/srv7.sh stop; echo Q3ADONE
