#!/bin/bash
# On each GX10, read its DSW from its directly connected Spark. The rest is local.
set -euo pipefail
case $(hostname) in
  gx10-9dd0) r=0; peer=192.168.2.2 ;;
  gx10-9e2a) r=1; peer=192.168.0.2 ;;
  *) exit 2 ;;
esac
cd "$HOME/dsgb10/w1214"
mkdir -p remote
if ! mountpoint -q remote; then
  "$HOME/dsgb10/bin1214/usr/bin/sshfs" \
    -o ro,direct_io,reconnect,max_conns=4,ServerAliveInterval=15,ServerAliveCountMax=3,BatchMode=yes,Ciphers=aes128-gcm@openssh.com \
    -o sftp_server="$HOME/dsgb10/bin1214/sftp-weights.py" \
    "andy@$peer:$PWD/export$r" "$PWD/remote"
fi
findmnt -n -o SOURCE,TARGET,OPTIONS -T "$PWD/remote"
if [[ ${1:-} != --probe ]]; then
  test "$(stat -c %s "remote/rank$r.dsw")" = 77719715840
  if [[ ! -L rank.dsw ]]; then ln -s "remote/rank$r.dsw" rank.dsw; fi
  test "remote/rank$r.dsw" -ef rank.dsw
fi
