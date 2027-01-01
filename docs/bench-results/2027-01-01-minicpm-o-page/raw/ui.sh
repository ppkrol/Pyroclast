#!/bin/bash
# ui.sh: the page of the version in the worktree, on ports of its own, from a folder of its own (settings and chats stay there)
D=F:/minicpm-ref/uitest; mkdir -p $D
powershell -NoProfile -Command "Get-Process pyroclast -ErrorAction SilentlyContinue | Where-Object { \$_.Path -like '*minicpm-ref*uitest*' } | ForEach-Object { Stop-Process -Force -Id \$_.Id; Wait-Process -Id \$_.Id -Timeout 20 -ErrorAction SilentlyContinue }"; sleep .5; set -e
[ "$1" = stop ] && exit 0
cp "${EXE:-F:/minicpm-ref/testtarget/release/pyroclast.exe}" $D/
exec $D/pyroclast.exe ui --port 8290 --engine-port 8183 --browser off
