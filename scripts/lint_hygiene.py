#!/usr/bin/env python3
"""
RCRE Brand & Naming Hygiene Linter (Phase 0 Governance Gate)

Enforces the 3-tier naming policy defined in docs/ARCHITECTURE.md:
  - Fails on any Tier A third-party library brand in filenames, directory names,
    source code, public headers, build/CI files, tests, docs, web UI, projects,
    or RCRE agent skills (.agents/skills/rcre-*).
  - Preserves Tier B open wire-format identifiers (.npy, .safetensors, GGUF,
    Zarr, DLPack, Arrow, ONNX) and mathematical compounds (eigenvalue,
    eigenvector, eigensystem, eigendecomposition, eigenpair, GMRES, etc.).
  - Allows `numpy` strictly inside bindings/python/ and
    tests/test_python_bindings.py for Python FFI array-protocol interop.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

RCRE_ROOT = Path(__file__).resolve().parent.parent
SKILLS_ROOT = RCRE_ROOT.parent.parent / ".agents" / "skills"

SKIP_DIRS = {
    ".git",
    "build",
    ".venv",
    "__pycache__",
    "node_modules",
    "obj",
    "lib",
    "bin",
    "data",
    "models",
    "dist",
}

SKIP_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".wasm",
    ".o",
    ".a",
    ".so",
    ".dylib",
    ".dll",
    ".pdf",
    ".f32",
    ".rgq1",
    ".rcre_lsh",
    ".lock",
    ".bin",
    ".woff",
    ".woff2",
    ".ttf",
    ".gz",
    ".zip",
    ".tar",
    ".safetensors",
    ".gguf",
    ".npy",
}

# Tier A banned third-party library brands (word-boundary, case-insensitive).
# Note: `\beigen\b` does NOT match eigenvalue/eigenvector/eigensystem/eigenpair/eigendecomposition.
TIER_A_WORDS = [
    "opencv",
    "cv2",
    "scikit-learn",
    "scikit_learn",
    "sklearn",
    "scipy",
    "numpy",
    "pytorch",
    "torch",
    "tensorflow",
    "keras",
    "jax",
    "xgboost",
    "lightgbm",
    "catboost",
    "graphicsmagick",
    "imagemagick",
    "magick",
    "faiss",
    "hnswlib",
    "mlx",
    "llama.cpp",
    "openblas",
    "lapack",
    "pandas",
    "matplotlib",
    "pillow",
    "onednn",
    "cudnn",
    "ncnn",
    "tinygrad",
    "ggml",
    "eigen",
]

TIER_A_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(re.escape(w) for w in TIER_A_WORDS) + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Extra filename substrings caught even when surrounded by underscores
# (e.g., rcre_xgb, resize_gm, test_gm_conformance, rcre_magick).
FILENAME_BANNED = [
    "opencv",
    "cv2",
    "scikit",
    "sklearn",
    "scipy",
    "numpy",
    "pytorch",
    "torch",
    "xgboost",
    "lightgbm",
    "catboost",
    "graphicsmagick",
    "imagemagick",
    "magick",
    "faiss",
    "hnswlib",
    "openblas",
    "lapack",
    "tinygrad",
    "ggml",
    "rcre_xgb",
    "xgb_",
    "resize_gm",
    "test_gm_",
]

SELF_PATH = Path(__file__).resolve()


def is_numpy_allowlisted(path: Path) -> bool:
    try:
        rel = path.resolve().relative_to(RCRE_ROOT).as_posix()
    except ValueError:
        return False
    return rel.startswith("bindings/python/") or rel == "tests/test_python_bindings.py"


def check_name(path: Path, violations: list[str]) -> None:
    name_low = path.name.lower()
    if path.resolve() == SELF_PATH:
        return
    allow_np = is_numpy_allowlisted(path)
    for token in FILENAME_BANNED:
        if token == "numpy" and allow_np:
            continue
        if token in name_low:
            violations.append(f"NAME  {path}: matched '{token}'")
            return


def check_file(path: Path, violations: list[str]) -> None:
    if path.resolve() == SELF_PATH:
        return
    if path.suffix.lower() in SKIP_EXTS:
        return
    allow_np = is_numpy_allowlisted(path)
    try:
        raw = path.read_bytes()
    except OSError:
        return
    if b"\x00" in raw[:4096]:
        return
    text = raw.decode("utf-8", errors="ignore")
    for lineno, line in enumerate(text.splitlines(), 1):
        for match in TIER_A_PATTERN.finditer(line):
            kw = match.group(1).lower()
            if kw == "numpy" and allow_np:
                continue
            snippet = line.strip()
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            violations.append(f"TEXT  {path}:{lineno}: '{kw}' -> {snippet}")


def walk_root(root: Path, violations: list[str], skills_only: bool = False) -> None:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        if skills_only and dp == root:
            dirnames[:] = sorted(d for d in dirnames if d.startswith("rcre-"))
            filenames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for d in dirnames:
            check_name(dp / d, violations)
        for fn in sorted(filenames):
            fp = dp / fn
            check_name(fp, violations)
            check_file(fp, violations)


def main() -> int:
    violations: list[str] = []
    walk_root(RCRE_ROOT, violations, skills_only=False)
    walk_root(SKILLS_ROOT, violations, skills_only=True)

    if violations:
        print(f"Hygiene check FAILED with {len(violations)} violation(s):")
        for v in violations:
            print(f"  {v}")
        return 1

    print("Hygiene check PASSED: 0 Tier A library brand violations found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
