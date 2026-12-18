#!/bin/bash
# Use on gx10 for every 1214 start, stop and status. The shared lock stays
# with the lab's development jobs. All service/session paths belong to 1214.
set -euo pipefail
cd "$HOME/dsgb10/w1214-src/ds41f-4xgx10-switchless"
export FLEET="$PWD/fleet/1214.conf"
case ${1:-} in
  status|stop) exec engine/server/service.sh "$1" ;;
  start) ;;
  *) echo "usage: $0 start|status|stop" >&2; exit 2 ;;
esac
W="$HOME/dsgb10/w1214"
B="$HOME/dsgb10/bin1214"
"$B/mount-weights.sh"
ssh -n -o BatchMode=yes 10.0.0.4 'bash ~/dsgb10/bin1214/mount-weights.sh'
for r in 0 1 2 3; do
    check="cd $W && test -s rank.dsw && test -s engram_hashmap.bin && test -s vision.safetensors && test -s engram-l1-r${r}of4.bin && test -s engram-l14-r${r}of4.bin"
    hosts=(localhost 10.0.0.4 10.0.0.3 10.0.0.2)
    if (( r == 0 )); then bash -c "$check"; else ssh -n -o BatchMode=yes "${hosts[$r]}" "$check"; fi
done
export DSGB10_PROD=1 DSGB10_ADDR="127.0.0.1 100.73.105.27" DSGB10_PORT=8888
export DSGB10_FRONT_HOST=andy@100.73.105.27 DSGB10_FRONT_HOST_BIN="$B/dsfront"
export DSGB10_KEY_FILE="$HOME/dsgb10/front/api-key"
export DSGB10_FRONT_ARGS="--tokenizer $W/tokenizer.json --encoding 1214 --model-name deepseek-v4.1-flash-1214"
export DSGB10_ENGINE_ARGS="--max-ctx 262144 --weights $W/rank.dsw --shard1 $W/engram-l1.bin --shard14 $W/engram-l14.bin --vision $W/vision.safetensors"
export DSGB10_NOTE="DeepSeek-V4.1-Flash-1214 with vision, dsfront on s1ubuntu, ckpt-1214"
export DSGB10_BIN="$B/dsgb10_rank" DSGB10_FRONT_BIN="$B/dsfront"
export DSGB10_KEEP_GIB=4 DSGB10_YIELD_IDLE_S=120 DSGB10_HOLD_S=900 START_WAIT=600
export DSGB10_FLEET_CACHE_ONLY=1
exec engine/server/service.sh start
