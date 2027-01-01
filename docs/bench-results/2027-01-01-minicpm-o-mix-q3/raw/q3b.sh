#!/bin/bash
# q3b.sh: how both files do with less graphics memory: CARD FILE pairs; a chat, and 75 s of a live conversation with a picture every second and tools
cd F:/Pyroclast/.claude/worktrees/minicpm-o; export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1; R=docs/bench-results/2027-01-01-minicpm-o-mix-q3/raw; D=F:/minicpm-ref/duplexdata; A=F:/Models/MiniCPM-o-5_5-samples/assets/example_case/data
for x in "$@"; do C=${x%:*}; Q=${x#*:}; T=$R/card$C-$Q.txt
 (F:/minicpm-ref/scripts/srv7.sh start $Q --card $C > /dev/null 2>&1 &); sleep 4; n=0; until curl -sf -m 2 http://127.0.0.1:8083/health > /dev/null; do sleep 1; n=$((n+1)); [ $n -gt 60 ] && break; done
 { grep -E "^Pyroclast|ready after|RAM is short|voice takes|weights loaded" $D/server.log; python F:/minicpm-ref/scripts/q3chat.py; python tools/duplex_bench.py $A/audio_16k.wav --frames $A/frames --tools $D/tools/case-tools.json --seed 12 --repeat 75; } > $T 2>&1; echo "== $x"; cut -c1-230 $T | tail -14
done; F:/minicpm-ref/scripts/srv7.sh stop; echo Q3BDONE
