#!/usr/bin/env python3
"""
Download the official Hugging Face Diffusers FLUX LoRA benchmark dataset
(diffusers/dog-example, Unsplash open-use photography by Alvan Nee),
normalize to lossless RGB PNGs, and write paired .txt captions for
`make t2i-cache` / `make t2i-finetune`.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request

DATASET_REPO = "diffusers/dog-example"
FILES = [
    ("alvan-nee-9M0tSjb-cpA-unsplash.jpeg", "01_corgi_camera",   "a photo of sks dog looking at the camera"),
    ("alvan-nee-Id1DBHv4fbg-unsplash.jpeg", "02_corgi_outdoors", "a photo of sks dog sitting outdoors"),
    ("alvan-nee-bQaAJCbNq3g-unsplash.jpeg", "03_corgi_grass",    "a photo of sks dog standing on grass"),
    ("alvan-nee-brFsZ7qszSY-unsplash.jpeg", "04_corgi_portrait", "a photo of sks dog portrait"),
    ("alvan-nee-eoqnr8ikwFE-unsplash.jpeg", "05_corgi_playing",  "a photo of sks dog playing outside"),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Download diffusers/dog-example for RCRE FLUX LoRA fine-tuning.")
    ap.add_argument(
        "--out",
        default=os.path.expanduser("~/.cache/rcre/datasets/dog-example"),
        help="Destination directory for paired PNG + .txt files",
    )
    ap.add_argument(
        "--trigger",
        default="sks dog",
        help="Trigger phrase used in captions (default: 'sks dog')",
    )
    ap.add_argument(
        "--size",
        type=int,
        default=1024,
        help="Max square PNG resolution for lossless normalized storage (default: 1024)",
    )
    args = ap.parse_args()

    try:
        from PIL import Image, ImageOps
    except ImportError:
        print("Error: Pillow is required to convert progressive JPEGs to lossless PNG.", file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)
    base_url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main"

    # Remove any legacy raw .jpeg files in destination so cache sees clean PNG pairs
    for fn in os.listdir(args.out):
        if fn.lower().endswith((".jpeg", ".jpg")):
            os.remove(os.path.join(args.out, fn))
            stem = os.path.splitext(fn)[0]
            old_txt = os.path.join(args.out, stem + ".txt")
            if os.path.exists(old_txt):
                os.remove(old_txt)

    manifest = []
    for raw_name, stem, default_cap in FILES:
        dst_png = os.path.join(args.out, stem + ".png")
        dst_txt = os.path.join(args.out, stem + ".txt")
        caption = default_cap.replace("sks dog", args.trigger)

        if not os.path.exists(dst_png):
            tmp_jpg = os.path.join(args.out, ".tmp_" + raw_name)
            url = f"{base_url}/{raw_name}"
            print(f"[RCRE DATASET] Downloading {raw_name} -> {stem}.png ...")
            urllib.request.urlretrieve(url, tmp_jpg)
            with Image.open(tmp_jpg) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((args.size, args.size), Image.Resampling.LANCZOS)
                im.save(dst_png, format="PNG")
            os.remove(tmp_jpg)
        else:
            print(f"[RCRE DATASET] Cached {stem}.png")

        with open(dst_txt, "w", encoding="utf-8") as f:
            f.write(caption + "\n")

        manifest.append({
            "file": stem + ".png",
            "source_file": raw_name,
            "caption": caption,
            "sha256": sha256_file(dst_png),
            "bytes": os.path.getsize(dst_png),
        })

    info = {
        "dataset": DATASET_REPO,
        "source": f"https://huggingface.co/datasets/{DATASET_REPO}",
        "license": "Unsplash License (free for commercial and non-commercial use)",
        "trigger_word": args.trigger,
        "samples": manifest,
    }
    with open(os.path.join(args.out, "dataset_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"[RCRE DATASET] Ready: {len(manifest)} lossless PNG+caption pairs in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
