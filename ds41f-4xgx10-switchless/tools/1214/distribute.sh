#!/bin/bash
# Pull each worker's own files over its fast cable, then confirm the hashes.
set -euo pipefail
cd "$HOME/dsgb10/w1214"
case $(hostname) in
  gx10-9dd0) r=0; peer=10.0.0.3 ;;
  gx10-9e2a) r=1; peer=192.168.0.2 ;;
  spark-3e2a) r=2; peer= ;;
  spark-d1b4) r=3; peer=192.168.4.1 ;;
  *) exit 2 ;;
esac
pull() {
  local src=$1 dst=$2
  if [[ -f $dst ]]; then
    [[ "$(dd if="$dst" iflag=nocache bs=8M status=none | sha256sum | cut -d' ' -f1)" = "$(awk -v f="${src##*/}" '$2==f {print $1}' cut.sha256)" ]] || return 1
    return 0
  fi
  local flags=nocache
  if [[ $src == *.dsw ]]; then flags=direct; fi
  ssh -n -o BatchMode=yes -c aes128-gcm@openssh.com "$peer" "cd dsgb10/w1214 && dd if=$src iflag=$flags bs=8M status=none" |
    dd of="$dst.part" bs=8M iflag=fullblock oflag="$flags" conv=excl,fsync
  test "$(dd if="$dst.part" iflag=nocache bs=8M status=none | sha256sum | cut -d' ' -f1)" = "$(awk -v f="${src##*/}" '$2==f {print $1}' cut.sha256)"
  mv -n "$dst.part" "$dst"
}
date -u
if [[ $r != 2 ]]; then
  scp -q -o BatchMode=yes "$peer:dsgb10/w1214/cut.sha256" .
  test "$(wc -l < cut.sha256)" -eq 14
  for f in engram_hashmap.bin vision.safetensors engram-l{1,14}-r${r}of4.bin; do pull "$f" "$f"; done
  if [[ $r == 0 ]]; then
    peer=192.168.2.2
    pull export0/rank0.dsw rank0.dsw
  elif [[ $r == 1 ]]; then
    pull rank1.dsw rank1.dsw
  elif [[ $r == 3 ]]; then
    mkdir -p export0
    pull rank3.dsw rank3.dsw
    pull rank0.dsw export0/rank0.dsw
  fi
fi
test -f "rank$r.dsw" && test ! -L "rank$r.dsw" || exit 1
if [[ ! -L rank.dsw ]]; then ln -s "rank$r.dsw" rank.dsw; fi
test rank.dsw -ef "rank$r.dsw"
for l in 1 14; do
  if [[ ! -L engram-l$l.bin ]]; then ln -s "engram-l$l-r${r}of4.bin" "engram-l$l.bin"; fi
  test "engram-l$l.bin" -ef "engram-l$l-r${r}of4.bin"
done
mkdir -p -m 700 spill
date -u
df -h .
