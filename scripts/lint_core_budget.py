#!/usr/bin/env python3
"""
RCRE Tiny Core LOC Budget & Standalone Compile Gate (Phase 2)

Verifies that:
  1. dist/rcre_core.h exists and stays strictly <= 15,000 lines.
  2. dist/rcre_core.h compiles cleanly standalone in a temp directory with
     strict ISO C23 flags (-std=c2x -Wall -Wextra -Wpedantic -O2) and executes
     a minimal ShapeTracker + lazy UOp fusion smoke test.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RCRE_ROOT = Path(__file__).resolve().parent.parent
CORE_HEADER = RCRE_ROOT / "dist" / "rcre_core.h"
MAX_CORE_LINES = 15000

SMOKE_C = r"""
#define RCRE_IMPLEMENTATION
#include "rcre_core.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    rcre_hal_init();
    RCRE_Arena* a = rcre_arena_create(1024 * 1024);
    if (!a) return 1;
    RCRE_IRGraph* g = rcre_ir_graph_create(a, 64);
    float xd[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    size_t sh[1] = {4};
    int32_t x = rcre_ir_buffer(g, xd, sh, 1, RCRE_DTYPE_F32, false, "x");
    int32_t y = rcre_ir_relu(g, rcre_ir_binary(g, RCRE_UOP_ADD,
        rcre_ir_binary(g, RCRE_UOP_MUL, x, rcre_ir_const_scalar(g, 2.0f)),
        rcre_ir_const_scalar(g, -3.0f)));
    RCRE_Device dev;
    if (rcre_device_open(&dev, RCRE_DEV_CPU_SIMD, NULL) != RCRE_OK) return 2;
    RCRE_RealizeStats st;
    if (rcre_ir_realize(&dev, g, &y, 1, a, &st) != RCRE_OK) return 3;
    float* out = rcre_ir_data_f32(g, y);
    if (!out || fabsf(out[0] - 0.0f) > 1e-5f || fabsf(out[3] - 5.0f) > 1e-5f) return 4;
    if (st.num_kernels != 1) return 5;
    rcre_device_close(&dev);
    rcre_arena_destroy(a);
    printf("core-smoke OK: kernels=%zu fused=%zu peak=%zuB eager=%zuB\n",
           st.num_kernels, st.fused_ops, st.peak_arena_bytes, st.eager_equiv_bytes);
    return 0;
}
"""


def main() -> int:
    if not CORE_HEADER.exists():
        print(f"FAIL: {CORE_HEADER} does not exist. Run `make core` first.")
        return 1

    lines = sum(1 for _ in CORE_HEADER.open("r", encoding="utf-8", errors="ignore"))
    print(f"dist/rcre_core.h line count: {lines} / {MAX_CORE_LINES} ceiling")
    if lines > MAX_CORE_LINES:
        print(f"FAIL: Tiny Core exceeded {MAX_CORE_LINES} LOC ceiling by {lines - MAX_CORE_LINES} lines.")
        return 1

    cc = os.environ.get("CC", "cc")
    with tempfile.TemporaryDirectory(prefix="rcre_core_gate_") as td:
        td_path = Path(td)
        shutil.copy2(CORE_HEADER, td_path / "rcre_core.h")
        smoke_c = td_path / "smoke.c"
        smoke_bin = td_path / "smoke"
        smoke_c.write_text(SMOKE_C, encoding="utf-8")

        t0 = time.perf_counter()
        comp = subprocess.run(
            [cc, "-std=c2x", "-Wall", "-Wextra", "-Wpedantic", "-O2", "-ffp-contract=off",
             str(smoke_c), "-lm", "-lpthread", "-o", str(smoke_bin)],
            capture_output=True,
            text=True,
        )
        compile_ms = (time.perf_counter() - t0) * 1000.0
        if comp.returncode != 0:
            print("FAIL: standalone compile of dist/rcre_core.h failed:")
            print(comp.stderr)
            return 1

        run = subprocess.run([str(smoke_bin)], capture_output=True, text=True)
        if run.returncode != 0:
            print(f"FAIL: core smoke test exited {run.returncode}")
            print(run.stdout, run.stderr)
            return 1
        print(f"Standalone compile: {compile_ms:.1f} ms | {run.stdout.strip()}")

    print("Tiny Core budget gate PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
