#!/bin/bash
# Use on gx10 for every 1214 start, stop and status. The shared lock stays
# with the lab's development jobs. All service/session paths belong to 1214.
set -euo pipefail
TREE="${DSGB10_TREE:-$HOME/projects/dsgb10/ds41f-4xgx10-switchless}"
if [[ -z "${DSGB10_TREE:-}" && -d "$HOME/dsgb10/w1214opt-src/ds41f-4xgx10-switchless" ]]; then
    TREE="$HOME/dsgb10/w1214opt-src/ds41f-4xgx10-switchless"
fi
cd "$TREE"
export FLEET="$PWD/fleet/1214.conf"
case ${1:-} in
  status|stop) exec engine/server/service.sh "$1" ;;
  start|wait) ;;
  *) echo "usage: $0 start|status|stop|wait" >&2; exit 2 ;;
esac
W="$HOME/dsgb10/w1214"
B="$HOME/dsgb10/bin1214"
. engine/server/fleet.sh
fleet_load "$FLEET"
hosts=(localhost "${FLEET_WORKERS[@]}")
ready() {
    local r check
    # Don't create a second ring lock underneath a missing USB mount.
    mountpoint -q /data && test -w /data/dsgb10 || return 1
    for r in 0 1 2 3; do
        check="test \$(hostname) = $(fleet_get RANK${r}_HOSTNAME) &&
            cd $W && test -f rank$r.dsw && test ! -L rank$r.dsw &&
            test \$(stat -c %s rank$r.dsw) = 77719715840 &&
            test -s engram_hashmap.bin && test -s vision.safetensors &&
            test -s engram-l1-r${r}of4.bin && test -s engram-l14-r${r}of4.bin"
        if (( r == 0 )); then
            bash -c "$check" || return 1
        else
            ssh -n -o BatchMode=yes -o ConnectTimeout=5 "${hosts[$r]}" "$check" || return 1
        fi
    done
    ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$DSGB10_FRONT_HOST" \
        "test -x $DSGB10_FRONT_HOST_BIN && test -r $DSGB10_KEY_FILE && test -s $W/tokenizer.json"
}
export DSGB10_PROD=1 DSGB10_ADDR="127.0.0.1 100.73.105.27" DSGB10_PORT=8888
export DSGB10_FRONT_HOST=andy@100.73.105.27 DSGB10_FRONT_HOST_BIN="$B/dsfront"
export DSGB10_KEY_FILE="$HOME/dsgb10/front/api-key"
export DSGB10_FRONT_ARGS="--tokenizer $W/tokenizer.json --encoding 1214 --model-name deepseek-v4.1-flash-1214"
export DSGB10_ENGINE_ARGS="--short-prefill --spec-cost 16,2.5,3 --max-ctx 262144 --shard1 $W/engram-l1.bin --shard14 $W/engram-l14.bin --vision $W/vision.safetensors"
export DSGB10_NOTE="DeepSeek-V4.1-Flash-1214 with vision, dsfront on s1ubuntu, opt-1214"
export DSGB10_BIN="$HOME/dsgb10/bin1214opt/rank-release" DSGB10_FRONT_BIN="$B/dsfront"
export DSGB10_KEEP_GIB=4 DSGB10_YIELD_IDLE_S=120 DSGB10_HOLD_S=900 START_WAIT=600
export DSGB10_FLEET_CACHE_ONLY=1
if [[ $1 == wait ]]; then
    until ready; do echo "Waiting for /data, workers and s1ubuntu" >&2; sleep 30; done
    exit 0
fi
ready || { echo "1214 preflight failed" >&2; exit 1; }
exec engine/server/service.sh start
