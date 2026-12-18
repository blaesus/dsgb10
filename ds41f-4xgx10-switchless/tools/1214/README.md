# Flash 1214 on this ring

Use the worktree on gx10 under ~/dsgb10/w1214-src. The fleet file fleet/1214.conf puts
the service, spill and model data in ~/dsgb10/w1214 (W). Binaries live in
~/dsgb10/bin1214 (B). Keep the shared ring lock. Source files stay on spark-b
in W/checkpoint. Only start one four-rank service at a time.

1. Build the engine, dsfront and conversion tools per the configuration README. Put
   dsgb10_rank and dsfront in B on gx10, x86 dsfront in B on s1ubuntu, and
   dsw_convert, dsw_verify, engram_pack, engram_rowcheck, make_hashmap_stdlib.py,
   vision_cut.py and toc.py in B on spark-b. Copy tokenizer.json to W on s1ubuntu.
2. Check the source against the checkpoint SHA-256 manifest on spark-b. Include inference/config.json for the hash map. Save the
   51 successful checks for all shards, config, tokenizer and index in W/source.check.
   Put cut.sh in W on spark-b, prepare.sh in W on gx10. From gx10 run
   `bash ~/dsgb10/w1214/prepare.sh`. Check plan, convert, verify, pack and cut.sha256
   on spark-b. The GPU conversion runs under ring.sh. The byte checker and
   row checker use the CPU.
3. Both GX10s lack room on root for a full rank and Engram. Each directly connected
   Spark supplies its neighbour's startup DSW over its cable. All Engram reads
   stay on local NVMe. Put sftp-weights.py in B on the Sparks, executable, and
   mount-weights.sh in B on the GX10s. On each GX10, in B, extract the Ubuntu
   sshfs package with `apt-get download sshfs && dpkg-deb -x sshfs_*.deb .`.
   The mount is read-only at both ends and reconnects. Direct I/O on the client
   alone leaves the supplier's page cache full. The SFTP helper advises away
   the clean pages of the exported DSW after reads.
4. Create W/export0 on spark-a and W/export1 on spark-b. Check space first.
   Run `bash ~/dsgb10/w1214/distribute.sh` on each node from its W copy.
   Check the destination hashes against cut.sha256. The script checks new
   copies before renaming them. Run cache1214.py on each node after checksums
   to release the staging files' page cache. Keep the DSW exports available
   across stops and lends. The 1214 supervisor restricts cache eviction to
   the files listed in fleet/1214.conf.
5. On gx10 run `~/dsgb10/w1214/serve1214.sh start`, then the same with
   `status` or `stop`. This wrapper mounts the two exports at start,
   checks files and runs service.sh. A normal stop leaves the read-only mounts
   for reuse. To detach them after stopping, on each GX10 use
   `fusermount3 -u ~/dsgb10/w1214/remote`. The service is started manually
   after reboot. Do not start the old service while 1214 owns the endpoint.

Before the first service start, run mount-weights.sh on each GX10 and put dsw_load
from this build in B on each host. From the configuration directory on gx10 run
`FLEET=$PWD/fleet/1214.conf OWNER=ckpt-1214-crc engine/server/ring.sh bash tools/1214/load-verify.sh`.
The four load logs in W should report that device copies match their CRCs.
The initial cache helper tried to read /proc/PID/io on the SFTP child.
OpenSSH denied access and this interrupted large reads even when a short read
succeeded. Cache advice now runs every three seconds without process inspection.
