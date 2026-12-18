#!/bin/bash
# gx10 manages ring ownership, spark-b holds the checkpoint and cuts.
set -euo pipefail
cd "$HOME/dsgb10/w1214-src/ds41f-4xgx10-switchless"
export FLEET=$PWD/fleet/1214.conf
export OWNER=ckpt-1214-cut
B=dsgb10/w1214
ssh -o BatchMode=yes 10.0.0.3 "cd $B && bash cut.sh plan > plan.log 2>&1 && tail -25 plan.log"
ssh -o BatchMode=yes 10.0.0.3 "cd $B && bash cut.sh pack > pack.log 2>&1 && tail -10 pack.log" &
pack=$!
engine/server/ring.sh ssh -o BatchMode=yes 10.0.0.3 "cd $B && bash cut.sh convert > convert.log 2>&1 && tail -10 convert.log"
ssh -o BatchMode=yes 10.0.0.3 "cd $B && bash cut.sh verify > verify.log 2>&1 && tail -10 verify.log"
wait "$pack"
ssh -o BatchMode=yes 10.0.0.3 "cd $B && bash cut.sh hash"
