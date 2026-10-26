#!/usr/bin/env python3
"""The vision tower's tensors of a checkpoint in one safetensors file (docs/vision.md), for --vision.

    vision_cut.py CHECKPOINT_DIR OUT.safetensors

Takes vision.*, aligner.* and image_start / image_end / image_newline from the checkpoint's shards (the
rank files leave them out: plan.cpp), as they are (BF16), and writes them in name order. Every rank loads
the whole file and keeps its share (model/vision.cu). Standard library only.
"""
import json
import os
import struct
import sys

PREFIXES = ("vision.", "aligner.")
NAMES = {"image_start", "image_end", "image_newline"}


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = sys.argv[1], sys.argv[2]
    found = {}  # name -> (shard path, data start, header entry)
    for fn in sorted(os.listdir(src)):
        if not fn.endswith(".safetensors"):
            continue
        path = os.path.join(src, fn)
        h, base = header(path)
        for k, v in h.items():
            if k != "__metadata__" and (k.startswith(PREFIXES) or k in NAMES):
                if k in found:
                    sys.exit(f"{k} in two shards")
                found[k] = (path, base, v)
    missing = NAMES - found.keys()
    if missing or not any(k.startswith("vision.") for k in found) or not any(k.startswith("aligner.") for k in found):
        sys.exit(f"{src}: no vision tower (missing {sorted(missing) or 'vision.* / aligner.*'})")
    meta, off = {}, 0
    for k in sorted(found):
        v = found[k][2]
        if v["dtype"] != "BF16":
            sys.exit(f"{k} is {v['dtype']}, not BF16")
        n = v["data_offsets"][1] - v["data_offsets"][0]
        meta[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + n]}
        off += n
    hb = json.dumps(meta, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    tmp = out + ".tmp"
    with open(tmp, "wb") as o:
        o.write(struct.pack("<Q", len(hb)) + hb)
        for k in sorted(found):
            path, base, v = found[k]
            a, b = v["data_offsets"]
            with open(path, "rb") as f:
                f.seek(base + a)
                data = f.read(b - a)
            if len(data) != b - a:
                sys.exit(f"{path}: short read of {k}")
            o.write(data)
    os.replace(tmp, out)
    print(f"{out}: {len(meta)} tensors, {off / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
