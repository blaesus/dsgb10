#!/bin/bash
# Run on spark-b. Only the convert step needs the GPU, under gx10's ring.sh.
set -euo pipefail
cd "$HOME/dsgb10/w1214"
B="$HOME/dsgb10/bin1214"
C="$PWD/checkpoint"
test "$(hostname)" = spark-3e2a
test "$(grep -c ': OK$' source.check)" -eq 51
case "$1" in
  plan)
    python3 "$B/make_hashmap_stdlib.py" "$C" "$PWD/engram_hashmap.bin"
    python3 "$B/vision_cut.py" "$C" "$PWD/vision.safetensors"
    for r in 0 1 2 3; do
      "$B/dsw_convert" --ckpt "$C" --rank "$r" --plan > "plan$r.log" 2>&1
      tail -6 "plan$r.log"
    done
    ;;
  pack)
    for r in 1 0 3 2; do
      date -u
      if [[ ! -s engram-l1-r${r}of4.bin || ! -s engram-l14-r${r}of4.bin ]]; then
        "$B/engram_pack" "$C" "$PWD" "$r"
      fi
      for l in 1 14; do
        "$B/engram_rowcheck" "engram-l$l-r${r}of4.bin" "$C" 20000
      done
      date -u
    done
    ;;
  convert)
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    test -z "$pids"
    test "$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)" -gt 104857600
    for r in 1 0 3 2; do
      date -u
      if [[ ! -s rank$r.dsw ]]; then
        "$B/dsw_convert" --ckpt "$C" --rank "$r" --out "$PWD/rank$r.dsw" > "convert$r.log" 2>&1 || { tail -15 "convert$r.log"; exit 1; }
      fi
      tail -6 "convert$r.log"
      test "$(stat -c %s "rank$r.dsw")" = 77719715840
      date -u
    done
    ;;
  verify)
    for r in 1 0 3 2; do
      date -u
      nice -n 19 "$B/dsw_verify" --ckpt "$C" --file "rank$r.dsw" --threads 4 > "verify$r.log" 2>&1 || { tail -15 "verify$r.log"; exit 1; }
      tail -6 "verify$r.log"
      python3 "$B/toc.py" "rank$r.dsw" --replicated | tail -n +2 > "replicated$r.txt"
      test "$(wc -l < "replicated$r.txt")" -eq 476
      cmp replicated1.txt "replicated$r.txt"
      date -u
    done
    ;;
  hash)
    printf '%s\n' rank[0-3].dsw engram-l*-r?of4.bin engram_hashmap.bin vision.safetensors | xargs -n1 -P4 sha256sum | sort -k2 > cut.sha256
    test "$(wc -l < cut.sha256)" -eq 14
    cat cut.sha256
    ;;
  *) exit 2 ;;
esac
