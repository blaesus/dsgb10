#!/usr/bin/env python3
"""The reference's span of an image, for `dsgb10_rank --mode vision` (docs/vision.md).

    vision_golden.py VISION.safetensors IMAGE_FILE OUT_DIR [--device cuda|cpu]

Preprocesses IMAGE_FILE as ref/inference/image_processor.py load_image does, runs ref/inference/vision.py's
ViT and Aligner on it in bf16 (generate.py's default dtype) with the weights of vision_cut.py's file, and
assembles the span as model.py merge_image_embeddings does (IMAGE_START, each aligner row followed per
grid row by IMAGE_NEW_LINE, IMAGE_END). Writes OUT_DIR/image.bin (u32 width, u32 height, RGB rows: the
preprocessed pixels) and OUT_DIR/span.f32 ([span][5120] float32). Needs torch, Pillow, numpy, safetensors.
"""
import argparse
import os
import struct
import sys

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref", "inference"))
import image_processor as ip  # noqa: E402
from vision import Aligner, ViT  # noqa: E402


class Args:
    dim = 5120
    vision_n_layers = 32
    vision_dim = 1024
    vision_n_heads = 16
    vision_inter_dim = 2816
    vision_patch_size = 14
    vision_rope_theta = 10000.0
    vision_downsample_ratio = 3
    vision_max_n_token = 1024
    vision_min_pixels = 544 * 544
    vision_max_wh_ratio = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp32", action="store_true", help="the tower in float32 (a yardstick for bf16 runs), not bf16")
    a = ap.parse_args()
    args = Args()
    patches, vh, vw, lh, lw = ip.load_image({"url": a.image}, args)
    # the pixels the patches come from (load_image's steps), as the engine takes them
    from PIL import Image, ImageOps

    with Image.open(a.image) as src:
        im = src.convert("RGB")
    _, _, bh, bw = ip.plan_image_grid(im.width, im.height, args)
    im = ImageOps.pad(im, (bw, bh), color=(127, 127, 127))
    assert (bw, bh) == (vw * args.vision_patch_size, vh * args.vision_patch_size)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "image.bin"), "wb") as f:
        f.write(struct.pack("<II", bw, bh))
        f.write(im.tobytes())

    torch.set_default_dtype(torch.float32 if a.fp32 else torch.bfloat16)
    torch.set_default_device(a.device)  # as generate.py: the RoPE tables are made where the model runs
    w = load_file(a.weights, device=a.device)
    if a.fp32:
        w = {k: v.float() for k, v in w.items()}
    vit, aligner = ViT(args), Aligner(args)
    vit.load_state_dict({k[len("vision."):]: v for k, v in w.items() if k.startswith("vision.")})
    aligner.load_state_dict({k[len("aligner."):]: v for k, v in w.items() if k.startswith("aligner.")})
    vit, aligner = vit.to(a.device).eval(), aligner.to(a.device).eval()
    with torch.inference_mode():
        rows = aligner(vit(patches.to(a.device).to(torch.get_default_dtype()), vh, vw), vh, vw).float().cpu()
    assert rows.shape == (lh * lw, args.dim), rows.shape
    types = ip.image_token_types(lh, lw)
    types = types.cpu()
    span = torch.empty(types.numel(), args.dim, device="cpu", dtype=torch.float32)
    span[types == ip.IMAGE_START] = w["image_start"].float().cpu()
    span[types == ip.IMAGE_END] = w["image_end"].float().cpu()
    span[types == ip.IMAGE_NEW_LINE] = w["image_newline"].float().cpu()
    span[types == ip.IMAGE] = rows if a.fp32 else rows.to(torch.bfloat16).float()  # merge_image_embeddings casts to h's dtype
    span.numpy().tofile(os.path.join(a.out, "span.f32"))
    print(f"{a.image}: {bw} x {bh} pixels, {vh} x {vw} patches, span {types.numel()} -> {a.out}")


if __name__ == "__main__":
    main()
