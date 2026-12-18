#!/bin/bash
set -eu
. engine/server/fleet.sh
fleet_load "$FLEET"
hosts=(localhost "${FLEET_WORKERS[@]}")
for r in 0 1 2 3; do
   command="set -e; cd ~/dsgb10/w1214; test -z \"\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)\"; grep -E 'MemFree:|MemAvailable:' /proc/meminfo; test \$(awk '/MemAvailable:/ {print \$2}' /proc/meminfo) -gt 104857600; ../bin1214/dsw_load rank$r.dsw --verify-crc --rank $r"
   if [[ $r = 0 ]]; then
      bash -c "$command" > ~/dsgb10/w1214/load$r.log 2>&1 &
   else
      ssh -n -o BatchMode=yes "${hosts[$r]}" "$command" > ~/dsgb10/w1214/load$r.log 2>&1 &
   fi
   ids+=($!)
done
rc=0
for p in "${ids[@]}"; do wait "$p" || rc=1; done
cat ~/dsgb10/w1214/load?.log
exit "$rc"
