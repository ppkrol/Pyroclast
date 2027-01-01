#!/bin/bash
# longtools.sh: the live checks, and ten minutes in real time with a picture every second and tools, for both files
cd F:/Pyroclast/.claude/worktrees/minicpm-o; export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1; R=docs/bench-results/2027-01-01-minicpm-o-duplex-tools/raw; D=F:/minicpm-ref/duplexdata; A=F:/Models/MiniCPM-o-5_5-samples/assets/example_case/data
go() { (F:/minicpm-ref/scripts/duplex/srv.sh start $1 > /dev/null 2>&1 &); sleep 4; until curl -sf -m 2 http://127.0.0.1:8083/health > /dev/null; do sleep 1; done; }
for Q in Q4_K_M Q8_0; do
 go $Q; python tools/server_test.py --only-live > $R/server-test-live-$Q.txt 2>&1; tail -1 $R/server-test-live-$Q.txt; grep FAILED $R/server-test-live-$Q.txt
 python tools/duplex_bench.py $A/audio_16k.wav --frames $A/frames --tools $D/tools/case-tools.json --seed 12 --repeat 600 --json $D/tools/$Q-10min.json > $R/ten-minutes-tools-$Q.txt 2>&1; tail -4 $R/ten-minutes-tools-$Q.txt
done
F:/minicpm-ref/scripts/duplex/srv.sh stop; echo ALLDONE
