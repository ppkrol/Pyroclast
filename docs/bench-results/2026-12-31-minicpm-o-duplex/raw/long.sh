#!/bin/bash
cd F:/Pyroclast/.claude/worktrees/minicpm-o; export PYTHONUTF8=1; R=docs/bench-results/2026-12-31-minicpm-o-duplex/raw; D=F:/minicpm-ref/duplexdata; V=$D/voices; F=F:/Models/MiniCPM-o-5_5-samples/assets/example_case/data/frames
go() { (F:/minicpm-ref/scripts/duplex/srv.sh start $1 > /dev/null 2>&1 &); sleep 3; until curl -s http://127.0.0.1:8083/health | grep -q '"ok"'; do sleep 1; done; }
for Q in Q8_0 Q4_K_M; do
 go $Q; python tools/server_test.py --only-live > $R/server-test-live-$Q.txt; tail -1 $R/server-test-live-$Q.txt
 [ $Q = Q8_0 ] && python $R/live_heard.py $D/heard8 $V/capital.wav $V/story.wav $V/count.wav $V/weather.wav $V/stop.wav > $R/heard-$Q.txt && tail -1 $R/heard-$Q.txt
 [ $Q = Q8_0 ] && python tools/duplex_bench.py $D/talk/all.wav --seed 11 --repeat 600 --quiet --json $D/$Q-sound.json > $R/ten-minutes-$Q.txt && cat $R/ten-minutes-$Q.txt
 python tools/duplex_bench.py $D/talk/all.wav --seed 12 --repeat 600 --quiet --frames $F --json $D/$Q-seen.json > $R/ten-minutes-pictures-$Q.txt; cat $R/ten-minutes-pictures-$Q.txt
done
F:/minicpm-ref/scripts/duplex/srv.sh stop; echo ALLDONE
