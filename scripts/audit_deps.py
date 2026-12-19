#!/usr/bin/env python3
"""Strict Acyclic Header Dependency Auditor for RCRE.

Enforces the 4-layer public header architecture:
  Layer 0: rcre_core.h
  Layer 1: rcre_str.h, rcre_rng.h, rcre_math.h, rcre_zarr.h, rcre_io.h, rcre_prof.h
  Layer 2: rcre_cv.h, rcre_linalg.h, rcre_hpc.h, rcre_ml.h, rcre_codec.h,
           rcre_df.h, rcre_stat.h, rcre_prep.h, rcre_metric.h, rcre_vis_ds.h,
           rcre_sparse.h, rcre_nlp.h
  Layer 3: rcre_autograd.h, rcre_transformer.h, rcre_llm.h, rcre_gen.h, rcre_flux.h
  Layer 4: extras/*.h
  Umbrella: rcre.h (may include Layers 0..3; NOTHING may include rcre.h!)
"""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
INC = ROOT / "include"

LAYERS = {
    "rcre_core.h": 0,
    "rcre_str.h": 1,
    "rcre_rng.h": 1,
    "rcre_math.h": 1,
    "rcre_zarr.h": 1,
    "rcre_io.h": 1,
    "rcre_prof.h": 1,
    "rcre_cv.h": 2,
    "rcre_linalg.h": 2,
    "rcre_hpc.h": 2,
    "rcre_ml.h": 2,
    "rcre_codec.h": 2,
    "rcre_df.h": 2,
    "rcre_stat.h": 2,
    "rcre_prep.h": 2,
    "rcre_metric.h": 2,
    "rcre_vis_ds.h": 2,
    "rcre_sparse.h": 2,
    "rcre_nlp.h": 2,
    "rcre_autograd.h": 3,
    "rcre_transformer.h": 3,
    "rcre_llm.h": 3,
    "rcre_gen.h": 3,
    "rcre_flux.h": 3,
    "extras/rcre_cam.h": 4,
    "extras/rcre_gpu.h": 4,
    "extras/rcre_http.h": 4,
    "extras/rcre_mpi.h": 4,
    "extras/rcre_ringbuf.h": 4,
    "extras/rcre_window.h": 4,
}

INCLUDE_RE = re.compile(r'^\s*#include\s*"([^"]+)"', re.MULTILINE)

def main() -> int:
    headers = sorted(list(INC.glob("*.h")) + list((INC / "extras").glob("*.h")))
    errors = []
    graph: dict[str, list[str]] = {}

    for p in headers:
        rel = p.relative_to(INC).as_posix()
        txt = p.read_text(encoding="utf-8")
        deps = INCLUDE_RE.findall(txt)
        graph[rel] = deps

        if rel == "rcre.h":
            continue
        if rel not in LAYERS:
            errors.append(f"Unregistered public header: {rel} (assign a layer in scripts/audit_deps.py)")
            continue
        my_layer = LAYERS[rel]
        for d in deps:
            if d == "rcre.h":
                errors.append(f"Umbrella violation: {rel} includes rcre.h (must include rcre_core.h)")
                continue
            if d not in LAYERS:
                errors.append(f"Unknown local include: {rel} -> {d}")
                continue
            dep_layer = LAYERS[d]
            if dep_layer > my_layer:
                errors.append(f"Upward layer violation: {rel} (L{my_layer}) -> {d} (L{dep_layer})")
            elif dep_layer == my_layer and my_layer in (0, 1):
                errors.append(f"Same-layer dependency violation: {rel} (L{my_layer}) -> {d} (L{dep_layer})")

    # Cycle detection (DFS)
    color: dict[str, int] = {}
    def dfs(u: str, stack: list[str]) -> None:
        color[u] = 1
        for v in graph.get(u, []):
            if v not in graph:
                continue
            if color.get(v, 0) == 1:
                errors.append(f"Cycle detected: {' -> '.join(stack + [v])}")
            elif color.get(v, 0) == 0:
                dfs(v, stack + [v])
        color[u] = 2

    for node in sorted(graph):
        if color.get(node, 0) == 0:
            dfs(node, [node])

    if errors:
        print("❌ Header dependency audit FAILED:")
        for e in errors:
            print(f"  ✗ {e}")
        return 1

    print(f"✅ Header DAG audit passed: {len(LAYERS)} layered headers + umbrella rcre.h (0 cycles, 0 umbrella leaks)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
