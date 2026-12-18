#!/usr/bin/python3
"""Read-only SFTP for a startup DSW served from a fellow rank's NVMe.

The SSHFS client requests O_DIRECT but OpenSSH on the supplier reads through
Linux's page cache. Release clean pages of just this file after reads so that
the supplier's CUDA allocations still see free pages during a service start.
"""
import os
from pathlib import Path
import subprocess
import sys

root = Path.home() / "dsgb10/w1214"
rank = {"spark-3e2a": 1, "spark-d1b4": 0}[os.uname().nodename]
weight = root / f"export{rank}/rank{rank}.dsw"
server = subprocess.Popen(["/usr/lib/openssh/sftp-server", "-R"])
last = 0
try:
    while server.poll() is None:
        try:
            server.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        try:
            stat = Path(f"/proc/{server.pid}/io").read_text()
            current = int(stat.splitlines()[0].split()[1])
            if last != current and weight.is_file():
                with weight.open("rb") as f:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            last = current
        except FileNotFoundError:
            pass
finally:
    if server.poll() is None:
        server.terminate()
    sys.exit(server.wait())
