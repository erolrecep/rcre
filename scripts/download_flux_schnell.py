#!/usr/bin/env python3
"""
SHA-256-Verified Downloader for Apache-2.0 FLUX.1-schnell GGUF & Tokenizer Files.
Downloads strictly GGUF/JSON/TXT artifacts (zero pickle files) into ~/.cache/rcre/models/flux1-schnell/.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

FILES = [
    ("second-state/FLUX.1-schnell-GGUF", "ae-f16.gguf", "ae-f16.gguf"),
    ("second-state/FLUX.1-schnell-GGUF", "clip_l-f16.gguf", "clip_l-f16.gguf"),
    ("openai/clip-vit-large-patch14", "vocab.json", "clip_vocab.json"),
    ("openai/clip-vit-large-patch14", "merges.txt", "clip_merges.txt"),
    ("cocktailpeanut/xulf-s", "tokenizer_2/tokenizer.json", "t5_tokenizer.json"),
    ("second-state/FLUX.1-schnell-GGUF", "t5xxl-Q4_0.gguf", "t5xxl-Q4_0.gguf"),
    ("second-state/FLUX.1-schnell-GGUF", "flux1-schnell-Q4_0.gguf", "flux1-schnell-Q4_0.gguf"),
]


def get_hf_file_info(repo: str, filename: str):
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "rcre-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read())
    for s in data.get("siblings", []):
        if s.get("rfilename") == filename:
            lfs = s.get("lfs") or {}
            return s.get("size", 0), lfs.get("sha256")
    raise RuntimeError(f"{filename} not found in {repo}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(repo: str, rfilename: str, dst: Path, expected_size: int, expected_sha: str | None):
    if dst.exists() and (expected_size == 0 or dst.stat().st_size == expected_size):
        if expected_sha:
            got = sha256_file(dst)
            if got == expected_sha:
                print(f"✓ [CACHED & VERIFIED] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
                return
            print(f"! Checksum mismatch for cached {dst.name}, re-downloading...", flush=True)
        else:
            print(f"✓ [CACHED] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
            return

    url = f"https://huggingface.co/{repo}/resolve/main/{rfilename}"
    part = dst.with_suffix(dst.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": "rcre-downloader/1.0"}
    if existing > 0 and expected_size > 0 and existing < expected_size:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
    else:
        existing = 0
        mode = "wb"

    req = urllib.request.Request(url, headers=headers)
    print(f"↓ Downloading {dst.name} from {repo} ({expected_size / 1e6:.1f} MB)...", flush=True)
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, mode) as out:
        if existing > 0 and resp.status != 206:
            # Server ignored Range; restart from 0
            out.close()
            existing = 0
            out = open(part, "wb")
        done = existing
        last_pct = -5
        while True:
            buf = resp.read(2 * 1024 * 1024)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if expected_size > 0:
                pct = int(done * 100 / expected_size)
                if pct >= last_pct + 10:
                    print(f"  {dst.name}: {pct:3d}% ({done / 1e6:.1f}/{expected_size / 1e6:.1f} MB)", flush=True)
                    last_pct = pct

    if expected_sha:
        got = sha256_file(part)
        if got != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {dst.name}: expected {expected_sha}, got {got}")
        print(f"✓ [SHA-256 OK] {dst.name} ({part.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"✓ [OK] {dst.name} ({part.stat().st_size / 1e6:.1f} MB)", flush=True)
    part.rename(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path.home() / ".cache" / "rcre" / "models" / "flux1-schnell"))
    args = ap.parse_args()
    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Target model cache: {out_dir}", flush=True)

    meta_cache = {}
    for repo, rf, local_name in FILES:
        if repo not in meta_cache:
            url = f"https://huggingface.co/api/models/{repo}?blobs=true"
            req = urllib.request.Request(url, headers={"User-Agent": "rcre-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                meta_cache[repo] = json.loads(resp.read())
        size, sha = 0, None
        for s in meta_cache[repo].get("siblings", []):
            if s.get("rfilename") == rf:
                size = s.get("size", 0)
                sha = (s.get("lfs") or {}).get("sha256")
                break
        download_file(repo, rf, out_dir / local_name, size, sha)

    print("\n✅ All FLUX.1-schnell GGUF weights and tokenizers ready!", flush=True)


if __name__ == "__main__":
    main()
