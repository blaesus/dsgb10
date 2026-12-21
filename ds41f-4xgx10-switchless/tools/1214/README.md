# Flash 1214 on this ring

Run from ~/projects/dsgb10/ds41f-4xgx10-switchless on gx10 (or set DSGB10_TREE). The fleet file fleet/1214.conf puts
the service, spill and model data in ~/dsgb10/w1214 (W). The front end and tools live in
~/dsgb10/bin1214 (B). Keep the shared ring lock. Source files stay on spark-b
in W/checkpoint. Only start one four-rank service at a time.

1. Build the engine, dsfront and conversion tools per the configuration README. Install the
   rank as below, dsfront in B on gx10, x86 dsfront in B on s1ubuntu, and
   dsw_convert, dsw_verify, engram_pack, engram_rowcheck, make_hashmap_stdlib.py,
   vision_cut.py and toc.py in B on spark-b. Copy tokenizer.json to W on s1ubuntu.
2. Check the source against the checkpoint SHA-256 manifest on spark-b. Include inference/config.json for the hash map. Save the
   51 successful checks for all shards, config, tokenizer and index in W/source.check.
   Put cut.sh in W on spark-b, prepare.sh in W on gx10. From gx10 run
   `bash ~/dsgb10/w1214/prepare.sh`. Check plan, convert, verify, pack and cut.sha256
   on spark-b. The GPU conversion runs under ring.sh. The byte checker and
   row checker use the CPU.
3. Check NVMe space for each rank (77,719,715,840 bytes for the DSW alone),
   local Engram and spill. Run `bash ~/dsgb10/w1214/distribute.sh` on spark-b,
   spark-a, then both GX10s, using this directory's script on each. The initial
   staging step uses the overlay to reach spark-b from gx10. Rank 0 comes via
   spark-a's export0 directory. Rank 1 comes directly from spark-b. Each new
   copy is checked against cut.sha256 before rename.
4. Migrating a running SSHFS installation requires staging the numbered DSWs
   first. Verify their hashes against cut.sha256, then stop the service.
   On each GX10 replace only the old remote link with a link to its local
   numbered file and run `fusermount3 -u ~/dsgb10/w1214/remote`. Existing
   export files can remain as backups. The engine reads the numbered files
   in fleet/1214.conf directly. No SSHFS setup is needed at start.
5. Install dsw_load in B on each node. On gx10 from the configuration directory
   run `FLEET=$PWD/fleet/1214.conf OWNER=ckpt-1214-crc engine/server/ring.sh bash tools/1214/load-verify.sh`.
   Require matching device CRCs on every rank.

## Optimised rank binary

Keep the ckpt-1214 checkout (w1214-src) and its bin1214/dsgb10_rank for rollback.
Build the new rank from this configuration directory on gx10, then install it separately.

```bash
cmake -S engine -B engine/build
cmake --build engine/build --target dsgb10_rank -j4
install -Dm755 engine/build/server/dsgb10_rank ~/dsgb10/bin1214opt/rank-release
```

The 1214 wrapper opts into `--short-prefill` for small chunks. It uses the existing
split mHC boundary up to 192 rows and 16 by 16 router tiles up to 64 rows,
keeping the K accumulation order.
The normed GEMVs for up to eight rows issue another immutable weight read
before the dependency wait on FP8 projections and the BF16 router.
The wrapper also uses `--spec-cost 16,2.5,3` to choose how
many DSpark proposals to verify. The main model still decides every token.
The option affects the verification schedule only.
The front end, model files and sampling implementation are unchanged.

To revert, stop the unit, install the wrapper from the ckpt-1214 checkout
on gx10 and start again. Either change of binary makes the first turn cold.

```bash
systemctl --user stop dsgb10-1214
install -m755 ~/dsgb10/w1214-src/ds41f-4xgx10-switchless/tools/1214/serve1214.sh ~/dsgb10/w1214/
systemctl --user start dsgb10-1214
```

## Boot and operation

The SSH aliases gx10-b, spark-b and spark-a on gx10 use the tailnet. Bootstrap
and RDMA still use the ConnectX links. The service does not depend on the
temporary routed overlay. The user unit waits for /data (the shared lock),
the workers and s1ubuntu. service.sh handles retries and lending. A failed
supervisor still needs investigation and a manual start. Use only one
supervisor on port 8888. With user lingering enabled on gx10, from the
configuration directory while stopped, run

```bash
install -m755 tools/1214/serve1214.sh ~/dsgb10/w1214/
install -Dm644 tools/1214/dsgb10-1214.service ~/.config/systemd/user/dsgb10-1214.service
systemctl --user daemon-reload
systemctl --user enable --now dsgb10-1214.service
~/dsgb10/w1214/serve1214.sh status
```

Use `systemctl --user stop dsgb10-1214` or `systemctl --user start dsgb10-1214`.
Disable with `systemctl --user disable --now dsgb10-1214` before switching
models. For manual operation the same wrapper accepts start, stop and status.

## Measured results and decommission (2026-12-18 to 2026-12-21)

With local NVMe rank files on all four GB10s and the `opt-1214` binary (`--short-prefill --spec-cost 16,2.5,3`):

- Cold engine startup: **20 s** (down from 201 s over SSHFS).
- Single-stream greedy decode (512 tokens, thinking off): **79.2 prose / 121.7 code / 105.2 agentic / 146.4 JSON tok/s** (+0.95% geomean vs stock 1214), TTFT **112-129 ms** (-12.3% median), 25.6k cold prefill **9.79k tok/s**.
- Precision: bit-exact against stock 1214 across 2,223 token records (max logit/logprob delta 0; top-20 IDs and scores identical).

Decommissioned from the live GB10 ring on 2026-12-21 (`dsgb10-1214.service` disabled and removed, per-node `~/dsgb10/w1214` cuts removed to reclaim NVMe space). The raw checkpoint remains archived at `s1ubuntu:/mnt/18T/models/DeepSeek-V4.1-Flash-1214`; follow steps 1-5 above to cut and serve it again.
