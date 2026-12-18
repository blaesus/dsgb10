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
try:
    while server.poll() is None:
        try:
            server.wait(timeout=3)
        except subprocess.TimeoutExpired:
            # OpenSSH may restrict access to its /proc/PID/io. Cache
            # advice is best-effort and must never break an SFTP read.
            try:
                with weight.open("rb") as f:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
finally:
    if server.poll() is None:
        server.terminate()
    server.wait()
sys.exit(server.returncode)
