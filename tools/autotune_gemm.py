#!/usr/bin/env python3
"""Offline BLIS GEMM tile autotuner for RCRE.

Strictly an offline developer tool (lives in tools/, never linked into librcre
or dist/rcre.h). Sweeps static (MC, NC, KC) candidates by recompiling only the
host SIMD kernel translation unit against lib/librcre.a, compares against the
analytical RCRE_CpuTopology cache-model baseline, and prints/emits static #define
presets for src/hal/gemm_presets.h.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HARNESS_C = r"""
#include "rcre.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_d(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double median_gf(double* arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), cmp_d);
    return arr[n / 2];
}

int main(void) {
    rcre_hal_init();
    RCRE_CpuTopology t = rcre_cpu_get_topology();
    RCRE_Arena* arena = rcre_arena_create(64u * 1024u * 1024u);
    if (!arena) return 1;

    int sizes[] = { SIZES_LIST };
    int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    int samples = SAMPLES_COUNT;

    double f32_sum = 0.0;
    double f64_sum = 0.0;
    printf("{\"cpu\":\"%s\",\"l1d\":%u,\"l2\":%u,\"l3\":%u,\"line\":%u,\"f32\":{",
           rcre_cpu_get_brand(), t.l1d_bytes, t.l2_bytes, t.l3_bytes, t.cache_line_bytes);

    for (int si = 0; si < nsizes; ++si) {
        size_t N = (size_t)sizes[si];
        rcre_arena_reset(arena);
        float* A = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        float* B = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        float* C = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        for (size_t i = 0; i < N * N; ++i) {
            A[i] = (float)((int)(i % 17) - 8) * 0.01f;
            B[i] = (float)((int)(i % 13) - 6) * 0.01f;
            C[i] = 0.0f;
        }
        double flops = 2.0 * (double)N * (double)N * (double)N * 1e-9;
        rcre_linalg_gemm_f32_ex(false, false, N, N, N, 1.0f, A, N, B, N, 0.0f, C, N, arena);
        double vals[64];
        int ns = samples > 64 ? 64 : samples;
        for (int s = 0; s < ns; ++s) {
            double t0 = now_sec();
            rcre_linalg_gemm_f32_ex(false, false, N, N, N, 1.0f, A, N, B, N, 0.0f, C, N, arena);
            vals[s] = flops / (now_sec() - t0);
        }
        double gf = median_gf(vals, ns);
        f32_sum += gf;
        printf("%s\"%zu\":%.3f", si ? "," : "", N, gf);
    }
    printf("},\"f32_avg\":%.3f,\"f64\":{", f32_sum / (double)nsizes);

    for (int si = 0; si < nsizes; ++si) {
        size_t N = (size_t)sizes[si];
        rcre_arena_reset(arena);
        double* A = (double*)rcre_arena_alloc(arena, N * N * sizeof(double), 64);
        double* B = (double*)rcre_arena_alloc(arena, N * N * sizeof(double), 64);
        double* C = (double*)rcre_arena_alloc(arena, N * N * sizeof(double), 64);
        for (size_t i = 0; i < N * N; ++i) {
            A[i] = (double)((int)(i % 17) - 8) * 0.01;
            B[i] = (double)((int)(i % 13) - 6) * 0.01;
            C[i] = 0.0;
        }
        double flops = 2.0 * (double)N * (double)N * (double)N * 1e-9;
        rcre_linalg_gemm_f64_ex(false, false, N, N, N, 1.0, A, N, B, N, 0.0, C, N, arena);
        double vals[64];
        int ns = samples > 64 ? 64 : samples;
        for (int s = 0; s < ns; ++s) {
            double t0 = now_sec();
            rcre_linalg_gemm_f64_ex(false, false, N, N, N, 1.0, A, N, B, N, 0.0f, C, N, arena);
            vals[s] = flops / (now_sec() - t0);
        }
        double gf = median_gf(vals, ns);
        f64_sum += gf;
        printf("%s\"%zu\":%.3f", si ? "," : "", N, gf);
    }
    printf("},\"f64_avg\":%.3f}\n", f64_sum / (double)nsizes);
    rcre_arena_destroy(arena);
    return 0;
}
"""

F32_CANDIDATES = [
    (96, 144, 128),
    (96, 192, 256),
    (144, 192, 256),
    (144, 288, 256),
    (192, 192, 256),
    (192, 288, 256),
    (192, 384, 256),
    (144, 192, 384),
    (192, 288, 384),
    (240, 288, 256),
    (240, 384, 256),
    (192, 288, 512),
    (240, 288, 512),
    (288, 384, 256),
]

F64_CANDIDATES = [
    (48, 64, 128),
    (48, 96, 192),
    (72, 96, 128),
    (72, 96, 192),
    (96, 96, 128),
    (96, 96, 192),
    (96, 128, 192),
    (96, 192, 192),
    (96, 192, 256),
    (120, 128, 192),
    (120, 192, 192),
    (96, 96, 256),
    (144, 144, 192),
    (120, 160, 256),
]


def detect_kernel_tu():
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return ROOT / "src" / "hal" / "kernels_neon.c", [], "arm64_neon"
    if machine in ("x86_64", "amd64"):
        return ROOT / "src" / "hal" / "kernels_avx2.c", ["-mavx2", "-mfma"], "x86_64_avx2"
    raise RuntimeError(f"Unsupported architecture for autotuning: {machine}")


def build_and_run(cc, kernel_tu, extra_flags, harness_c, lib_path, tmpdir, defines):
    kernel_o = tmpdir / "kernel_cand.o"
    bin_path = tmpdir / "bench_cand"
    base_flags = [
        "-std=c2x", "-O3", "-ffp-contract=off", "-fPIC",
        f"-I{ROOT / 'include'}", f"-I{ROOT / 'src' / 'hal'}",
        f"-I{ROOT / 'src' / 'core'}", f"-I{ROOT / 'src' / 'ml'}",
    ]
    if sys.platform.startswith("linux"):
        base_flags.append("-D_GNU_SOURCE")
    def_flags = [f"-D{k}={v}" if v is not None else f"-D{k}" for k, v in defines.items()]
    subprocess.run([cc, *base_flags, *extra_flags, *def_flags, "-c", str(kernel_tu), "-o", str(kernel_o)],
                   check=True)
    subprocess.run([cc, *base_flags, str(harness_c), str(kernel_o), str(lib_path), "-lm", "-lpthread",
                    "-o", str(bin_path)], check=True)
    out = subprocess.check_output([str(bin_path)], text=True)
    return json.loads(out.strip())


def main() -> int:
    default_cc = "clang" if sys.platform == "darwin" else "gcc"
    parser = argparse.ArgumentParser(description="Offline BLIS GEMM tile autotuner for RCRE.")
    parser.add_argument("--cc", default=default_cc, help=f"C compiler (default: {default_cc}).")
    parser.add_argument("--sizes", default="512,1024", help="Comma-separated square sizes (default: 512,1024).")
    parser.add_argument("--samples", type=int, default=7, help="Samples per size (default: 7).")
    parser.add_argument("--arch-tag", help="Override architecture tag.")
    parser.add_argument("--emit-header", help="Optional path to write generated standalone preset snippet.")
    parser.add_argument("--json-out", help="Optional path to save full sweep JSON.")
    args = parser.parse_args()

    lib_path = ROOT / "lib" / "librcre.a"
    if not lib_path.exists():
        print(f"ERROR: {lib_path} not found. Build lib/librcre.a first.", file=sys.stderr)
        return 1

    kernel_tu, extra_flags, detected_tag = detect_kernel_tu()
    arch_tag = args.arch_tag or detected_tag
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]

    tmpdir = Path(tempfile.mkdtemp(prefix="rcre_autotune_"))
    try:
        harness_c = tmpdir / "harness.c"
        src = (HARNESS_C
               .replace("SIZES_LIST", ", ".join(sizes))
               .replace("SAMPLES_COUNT", str(max(3, min(64, args.samples)))))
        harness_c.write_text(src, encoding="utf-8")

        # 1. Analytical cache-model baseline
        model_res = build_and_run(
            args.cc, kernel_tu, extra_flags, harness_c, lib_path, tmpdir,
            {"RCRE_BLIS_FORCE_CACHE_MODEL": None},
        )
        cpu = model_res["cpu"].strip()
        print(f"CPU: {cpu} | tag={arch_tag} | L1D={model_res['l1d']}B L2={model_res['l2']}B "
              f"L3={model_res['l3']}B line={model_res['line']}B")
        print(f"Cache-model baseline: F32 avg={model_res['f32_avg']:.2f} GF/s {model_res['f32']} | "
              f"F64 avg={model_res['f64_avg']:.2f} GF/s {model_res['f64']}")

        # 2. Sweep F32 candidates
        f32_results = []
        print("\nSweeping F32 (MC, NC, KC):")
        for mc, nc, kc in F32_CANDIDATES:
            r = build_and_run(
                args.cc, kernel_tu, extra_flags, harness_c, lib_path, tmpdir,
                {
                    "RCRE_BLIS_PRESET_F32_MC": f"{mc}U",
                    "RCRE_BLIS_PRESET_F32_NC": f"{nc}U",
                    "RCRE_BLIS_PRESET_F32_KC": f"{kc}U",
                    "RCRE_BLIS_PRESET_F64_MC": "96U",
                    "RCRE_BLIS_PRESET_F64_NC": "96U",
                    "RCRE_BLIS_PRESET_F64_KC": "192U",
                },
            )
            f32_results.append({"mc": mc, "nc": nc, "kc": kc, "avg_gf": r["f32_avg"], "sizes": r["f32"]})
            print(f"  ({mc:3d}, {nc:3d}, {kc:3d}) -> avg {r['f32_avg']:6.2f} GF/s {r['f32']}")

        # 3. Sweep F64 candidates
        f64_results = []
        print("\nSweeping F64 (MC, NC, KC):")
        for mc, nc, kc in F64_CANDIDATES:
            r = build_and_run(
                args.cc, kernel_tu, extra_flags, harness_c, lib_path, tmpdir,
                {
                    "RCRE_BLIS_PRESET_F32_MC": "144U",
                    "RCRE_BLIS_PRESET_F32_NC": "192U",
                    "RCRE_BLIS_PRESET_F32_KC": "256U",
                    "RCRE_BLIS_PRESET_F64_MC": f"{mc}U",
                    "RCRE_BLIS_PRESET_F64_NC": f"{nc}U",
                    "RCRE_BLIS_PRESET_F64_KC": f"{kc}U",
                },
            )
            f64_results.append({"mc": mc, "nc": nc, "kc": kc, "avg_gf": r["f64_avg"], "sizes": r["f64"]})
            print(f"  ({mc:3d}, {nc:3d}, {kc:3d}) -> avg {r['f64_avg']:6.2f} GF/s {r['f64']}")

        best_f32 = max(f32_results, key=lambda x: x["avg_gf"])
        best_f64 = max(f64_results, key=lambda x: x["avg_gf"])

        print("\n=== BEST STATIC PRESETS ===")
        print(f"F32: MC={best_f32['mc']} NC={best_f32['nc']} KC={best_f32['kc']} "
              f"-> {best_f32['avg_gf']:.2f} GF/s (vs cache model {model_res['f32_avg']:.2f} GF/s)")
        print(f"F64: MC={best_f64['mc']} NC={best_f64['nc']} KC={best_f64['kc']} "
              f"-> {best_f64['avg_gf']:.2f} GF/s (vs cache model {model_res['f64_avg']:.2f} GF/s)")

        snippet = (
            f"/* Generated by tools/autotune_gemm.py on {cpu} ({arch_tag}) */\n"
            f"/* L1D={model_res['l1d']} L2={model_res['l2']} L3={model_res['l3']} line={model_res['line']} */\n"
            f"#define RCRE_BLIS_PRESET_F32_MC {best_f32['mc']}U\n"
            f"#define RCRE_BLIS_PRESET_F32_NC {best_f32['nc']}U\n"
            f"#define RCRE_BLIS_PRESET_F32_KC {best_f32['kc']}U\n"
            f"#define RCRE_BLIS_PRESET_F64_MC {best_f64['mc']}U\n"
            f"#define RCRE_BLIS_PRESET_F64_NC {best_f64['nc']}U\n"
            f"#define RCRE_BLIS_PRESET_F64_KC {best_f64['kc']}U\n"
        )
        print("\n" + snippet)

        if args.emit_header:
            Path(args.emit_header).write_text(snippet, encoding="utf-8")
        if args.json_out:
            payload = {
                "arch_tag": arch_tag,
                "cpu": cpu,
                "cache": {
                    "l1d_bytes": model_res["l1d"],
                    "l2_bytes": model_res["l2"],
                    "l3_bytes": model_res["l3"],
                    "cache_line_bytes": model_res["line"],
                },
                "cache_model_baseline": model_res,
                "best_f32": best_f32,
                "best_f64": best_f64,
                "f32_sweep": f32_results,
                "f64_sweep": f64_results,
            }
            Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
