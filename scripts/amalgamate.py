#!/usr/bin/env python3
"""
RCRE Single-Header Amalgamation Script (Phase 6 Packaging)

Bundles the public C23 header and selected subsystem implementations into a
single standalone header file.

Usage:
    python3 scripts/amalgamate.py                     # full -> dist/rcre.h
    python3 scripts/amalgamate.py --profile=core      # core -> dist/rcre_core.h
    python3 scripts/amalgamate.py --profile=cv        # cv   -> dist/rcre_cv.h
    python3 scripts/amalgamate.py --profile=ds        # ds   -> dist/rcre_ds.h
    python3 scripts/amalgamate.py --profile=full --out path/to/rcre.h
"""

import argparse
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = ROOT / "include"
SRC_DIR = ROOT / "src"
DIST_DIR = ROOT / "dist"

IR_FILES = [
    SRC_DIR / "ir" / "shapetracker.c",
    SRC_DIR / "ir" / "uop.c",
    SRC_DIR / "ir" / "autograd_ir.c",
    SRC_DIR / "ir" / "schedule.c",
    SRC_DIR / "ir" / "exec_cpu.c",
    SRC_DIR / "ir" / "renderer.c",
    SRC_DIR / "ir" / "device.c",
]

CORE_FILES = [
    SRC_DIR / "hal" / "kernels_scalar.c",
    SRC_DIR / "hal" / "kernels_neon.c",
    SRC_DIR / "hal" / "kernels_avx2.c",
    SRC_DIR / "hal" / "kernels_avx512.c",
    SRC_DIR / "hal" / "kernels_wasm.c",
    SRC_DIR / "hal" / "cpu_probe.c",
    SRC_DIR / "hal" / "hal_dispatch.c",
    SRC_DIR / "core" / "arena.c",
    SRC_DIR / "core" / "tensor.c",
    SRC_DIR / "core" / "linalg.c",
    SRC_DIR / "core" / "reduce.c",
    SRC_DIR / "core" / "threadpool.c",
] + IR_FILES

CORE_SHARED_EXTRAS = [
    SRC_DIR / "core" / "slice.c",
    SRC_DIR / "core" / "str.c",
    SRC_DIR / "core" / "sf.c",
    SRC_DIR / "core" / "rng.c",
    SRC_DIR / "core" / "adapt.c",
    SRC_DIR / "core" / "prof.c",
]

CV_EXTRA_FILES = CORE_SHARED_EXTRAS + [
    SRC_DIR / "core" / "io.c",
    SRC_DIR / "cv" / "color.c",
    SRC_DIR / "cv" / "geom.c",
    SRC_DIR / "cv" / "resize_windowed.c",
    SRC_DIR / "cv" / "strip_pipeline.c",
    SRC_DIR / "cv" / "filter.c",
    SRC_DIR / "cv" / "fft.c",
    SRC_DIR / "cv" / "features.c",
    SRC_DIR / "cv" / "homography.c",
    SRC_DIR / "cv" / "optical_flow.c",
    SRC_DIR / "cv" / "nn.c",
    SRC_DIR / "cv" / "codec.c",
    SRC_DIR / "cv" / "onnx_subset.c",
]

DS_EXTRA_FILES = CORE_SHARED_EXTRAS + [
    SRC_DIR / "core" / "io.c",
    SRC_DIR / "core" / "df.c",
    SRC_DIR / "core" / "sparse.c",
    SRC_DIR / "core" / "fft.c",
    SRC_DIR / "core" / "direct.c",
    SRC_DIR / "core" / "krylov.c",
    SRC_DIR / "core" / "stream.c",
    SRC_DIR / "core" / "opt.c",
    SRC_DIR / "ml" / "linear.c",
    SRC_DIR / "ml" / "cluster.c",
    SRC_DIR / "ml" / "e_means.c",
    SRC_DIR / "ml" / "gbdt_infer.c",
    SRC_DIR / "ml" / "forest.c",
    SRC_DIR / "ml" / "hnsw.c",
    SRC_DIR / "ml" / "stat.c",
    SRC_DIR / "ml" / "prep.c",
    SRC_DIR / "ml" / "metric.c",
    SRC_DIR / "nn" / "vis_ds.c",
]

C_FILES = [
    SRC_DIR / "hal" / "kernels_scalar.c",
    SRC_DIR / "hal" / "kernels_neon.c",
    SRC_DIR / "hal" / "kernels_avx2.c",
    SRC_DIR / "hal" / "kernels_avx512.c",
    SRC_DIR / "hal" / "kernels_wasm.c",
    SRC_DIR / "hal" / "cpu_probe.c",
    SRC_DIR / "hal" / "hal_dispatch.c",
    SRC_DIR / "core" / "arena.c",
    SRC_DIR / "core" / "slice.c",
    SRC_DIR / "core" / "str.c",
    SRC_DIR / "core" / "tensor.c",
    SRC_DIR / "core" / "linalg.c",
    SRC_DIR / "core" / "reduce.c",
    SRC_DIR / "core" / "sf.c",
    SRC_DIR / "core" / "rng.c",
    SRC_DIR / "core" / "fft.c",
] + IR_FILES + [
    SRC_DIR / "core" / "direct.c",
    SRC_DIR / "core" / "krylov.c",
    SRC_DIR / "core" / "multigrid.c",
    SRC_DIR / "core" / "chunked.c",
    SRC_DIR / "core" / "pde.c",      # H7 domain layer: PDE solvers (2.4.0)
    SRC_DIR / "core" / "nbody.c",    # H7 domain layer: Barnes-Hut gravity (2.4.0)
    SRC_DIR / "core" / "mcmc.c",     # H7 domain layer: MH/HMC/NUTS + QMC (2.4.0)
    SRC_DIR / "core" / "stream.c",   # H7 domain layer: streaming stats + bootstrap (2.4.0)
    SRC_DIR / "core" / "opt.c",      # H8 optimization: L-BFGS/FISTA/CD-LASSO/SPSA (2.5.0)
    SRC_DIR / "extras" / "gpu_ctx.c",  # H6 bridge registry + cpu backend (zero-dep)
    SRC_DIR / "core" / "dist.c",       # H9 distributed ops (SpMV/halo stencil) on the MPI shim
    SRC_DIR / "extras" / "mpi_ctx.c",  # H9 MPI shim registry + loopback backend (zero-dep)
    SRC_DIR / "extras" / "mpi_real.c", # H9 optional real-MPI backend TU (empty unless RCRE_HAVE_MPI)
    SRC_DIR / "core" / "adapt.c",
    SRC_DIR / "core" / "threadpool.c",
    SRC_DIR / "core" / "prof.c",
    SRC_DIR / "core" / "sparse.c",
    SRC_DIR / "core" / "nlp.c",
    SRC_DIR / "core" / "io.c",
    SRC_DIR / "core" / "df.c",
    SRC_DIR / "cv" / "color.c",
    SRC_DIR / "cv" / "geom.c",
    SRC_DIR / "cv" / "resize_windowed.c",
    SRC_DIR / "cv" / "strip_pipeline.c",
    SRC_DIR / "cv" / "filter.c",
    SRC_DIR / "cv" / "fft.c",
    SRC_DIR / "cv" / "features.c",
    SRC_DIR / "cv" / "homography.c",
    SRC_DIR / "cv" / "optical_flow.c",
    SRC_DIR / "cv" / "nn.c",
    SRC_DIR / "cv" / "codec.c",
    SRC_DIR / "cv" / "onnx_subset.c",
    SRC_DIR / "ml" / "linear.c",
    SRC_DIR / "ml" / "cluster.c",
    SRC_DIR / "ml" / "e_means.c",
    SRC_DIR / "ml" / "gbdt_infer.c",
    SRC_DIR / "ml" / "forest.c",
    SRC_DIR / "ml" / "hnsw.c",
    SRC_DIR / "ml" / "stat.c",
    SRC_DIR / "ml" / "prep.c",
    SRC_DIR / "ml" / "metric.c",
    SRC_DIR / "autograd" / "scalar_autograd.c",
    SRC_DIR / "autograd" / "tensor_autograd.c",
    SRC_DIR / "nn" / "loss.c",
    SRC_DIR / "nn" / "optim.c",
    SRC_DIR / "nn" / "data.c",
    SRC_DIR / "nn" / "vis.c",
    SRC_DIR / "nn" / "vis_ds.c",
    SRC_DIR / "nn" / "unet.c",
    SRC_DIR / "transformer" / "nn.c",
    SRC_DIR / "transformer" / "model.c",
    SRC_DIR / "transformer" / "kv_cache.c",
    SRC_DIR / "transformer" / "tokenizer.c",
    SRC_DIR / "transformer" / "dataset.c",
    SRC_DIR / "transformer" / "optim.c",
    SRC_DIR / "transformer" / "generate.c",
    SRC_DIR / "transformer" / "gguf.c",
    SRC_DIR / "transformer" / "llm.c",
    SRC_DIR / "transformer" / "bitnet.c",
    SRC_DIR / "gen" / "ae.c",
    SRC_DIR / "gen" / "vae.c",
    SRC_DIR / "gen" / "diffusion.c",
    SRC_DIR / "gen" / "vit_dit.c",
    SRC_DIR / "gen" / "text_dit.c",
    SRC_DIR / "gen" / "lifecycle.c",
    SRC_DIR / "recon" / "recon_ops.c",
    SRC_DIR / "recon" / "deconv.c",
    SRC_DIR / "recon" / "denoise.c",
    SRC_DIR / "recon" / "inpaint.c",
    SRC_DIR / "recon" / "mfsr.c",
    SRC_DIR / "recon" / "pnp.c",
    SRC_DIR / "recon" / "dip.c",
    SRC_DIR / "recon" / "unrolled.c",
    SRC_DIR / "recon" / "diff_recon.c",
]

PROFILES = {
    "core": {
        "default_out": DIST_DIR / "rcre_core.h",
        "inline_headers": [],
        "append_headers": [
            ("Minimal IR, Multi-View ShapeTracker, Lazy Fusion & Unified Device (rcre_ir)", INCLUDE_DIR / "rcre_ir.h"),
        ],
        "internals": ["hal"],
        "c_files": CORE_FILES,
    },
    "cv": {
        "default_out": DIST_DIR / "rcre_cv.h",
        "inline_headers": ["rcre_str.h", "rcre_io.h", "rcre_codec.h"],
        "append_headers": [
            ("Minimal IR, Multi-View ShapeTracker, Lazy Fusion & Unified Device (rcre_ir)", INCLUDE_DIR / "rcre_ir.h"),
            ("Profiling & Telemetry Subsystem (rcre_prof)", INCLUDE_DIR / "rcre_prof.h"),
        ],
        "internals": ["hal", "rng"],
        "c_files": CORE_FILES + CV_EXTRA_FILES,
    },
    "ds": {
        "default_out": DIST_DIR / "rcre_ds.h",
        "inline_headers": [
            "rcre_str.h", "rcre_io.h", "rcre_df.h",
            "rcre_stat.h", "rcre_prep.h", "rcre_metric.h", "rcre_vis_ds.h",
        ],
        "append_headers": [
            ("Minimal IR, Multi-View ShapeTracker, Lazy Fusion & Unified Device (rcre_ir)", INCLUDE_DIR / "rcre_ir.h"),
            ("Profiling & Telemetry Subsystem (rcre_prof)", INCLUDE_DIR / "rcre_prof.h"),
            ("Sparse Matrix & Pruning Engine (rcre_sparse)", INCLUDE_DIR / "rcre_sparse.h"),
        ],
        "internals": ["hal", "ml", "emeans", "rng"],
        "c_files": CORE_FILES + DS_EXTRA_FILES,
    },
    "full": {
        "default_out": DIST_DIR / "rcre.h",
        "inline_headers": [
            "rcre_str.h", "rcre_autograd.h", "rcre_transformer.h", "rcre_io.h",
            "rcre_llm.h", "rcre_codec.h", "rcre_df.h", "rcre_stat.h",
            "rcre_prep.h", "rcre_metric.h", "rcre_vis_ds.h", "rcre_gen.h",
            "rcre_recon.h", "rcre_unet.h",
        ],
        "append_headers": [
            ("Minimal IR, Multi-View ShapeTracker, Lazy Fusion & Unified Device (rcre_ir)", INCLUDE_DIR / "rcre_ir.h"),
            ("Profiling & Telemetry Subsystem (rcre_prof)", INCLUDE_DIR / "rcre_prof.h"),
            ("H6 GPU Bridge (rcre_gpu; cpu backend bundled, cuda is an opt-in TU)", INCLUDE_DIR / "extras" / "rcre_gpu.h"),
            ("H9 MPI shim (rcre_mpi; loopback bundled, real MPI is an opt-in TU)", INCLUDE_DIR / "extras" / "rcre_mpi.h"),
            ("Sparse Matrix & Pruning Engine (rcre_sparse)", INCLUDE_DIR / "rcre_sparse.h"),
            ("HPC Natural Language Processing Engine (rcre_nlp)", INCLUDE_DIR / "rcre_nlp.h"),
        ],
        "internals": ["hal", "ml", "emeans", "rng", "transformer", "gen"],
        "c_files": C_FILES,
    },
}

ALL_INLINE_HEADERS = [
    "rcre_ir.h", "rcre_str.h", "rcre_autograd.h", "rcre_transformer.h", "rcre_io.h",
    "rcre_llm.h", "rcre_codec.h", "rcre_df.h", "rcre_stat.h",
    "rcre_prep.h", "rcre_metric.h", "rcre_vis_ds.h", "rcre_gen.h",
    "rcre_recon.h", "rcre_unet.h",
]

def clean_file_content(content: str) -> str:
    """Removes local includes that are redundant in amalgamated file."""
    lines = []
    for line in content.splitlines():
        # P4: also strip PATH-QUALIFIED local includes (e.g. "../core/rcre_rng.h")
        # that previously leaked into dist/rcre.h and broke out-of-tree builds.
        if re.match(r'^\s*#include\s*["<]((?:\.\./)?(?:core|hal|ml|ir|transformer|extras)/)?(rcre\.h|rcre_ir\.h|rcre_str\.h|rcre_nlp\.h|rcre_prof\.h|rcre_autograd\.h|rcre_transformer\.h|rcre_sparse\.h|rcre_io\.h|rcre_llm\.h|rcre_codec\.h|rcre_df\.h|rcre_stat\.h|rcre_prep\.h|rcre_metric\.h|rcre_vis_ds\.h|rcre_gen\.h|rcre_recon\.h|rcre_unet\.h|transformer_internal\.h|gen_diff_sample_int\.h|rcre_rng\.h|hal_internal\.h|gemm_presets\.h|gemm_blis\.h|ml_internal\.h|e_means_internal\.h|rcre_gpu\.h|rcre_mpi\.h|rng_pcg_table\.h|rng_sobol_table\.h)[">]', line):
            continue
        lines.append(line)
    return "\n".join(lines)

def verify_symbol_uniqueness(c_files):
    """Ensures no un-namespaced colliding static function symbols exist.

    Declaration lines (signature ending in ';' before the body) are
    skipped — only definitions (signature followed by '{') count, so a
    forward declaration + its definition does not flag as a duplicate."""
    seen_funcs = {}
    for c_file in c_files:
        text = c_file.read_text(encoding="utf-8")
        for m in re.finditer(r"^(?:static\s+(?:inline\s+)?[\w\s\*]+?)\s+([a-zA-Z0-9_]+)\s*\(", text, re.MULTILINE):
            rest = text[m.end():]
            # find the end of the parameter list: the first ';' or '{' after
            # the balanced parens
            depth = 1
            semi_before_brace = False
            for ch in rest:
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth == 0:
                        tail = rest[rest.index(')') + 1:] if ')' in rest else ''
                        for tch in tail.lstrip():
                            if tch == ';':
                                semi_before_brace = True
                            break
                        break
                elif ch == '{' and depth == 0:
                    break
            if semi_before_brace:
                continue  # forward declaration, not a definition
            name = m.group(1)
            seen_funcs.setdefault(name, []).append(c_file.name)
    duplicates = {k: v for k, v in seen_funcs.items() if len(v) > 1}
    if duplicates:
        raise ValueError(f"Duplicate static symbols detected during amalgamation: {duplicates}")

def main():
    parser = argparse.ArgumentParser(
        description="Amalgamate RCRE into a standalone single-header C23 release."
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="full",
        help="Subsystem bundle profile: core, cv, ds, or full (default: full)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output header path (defaults to dist/rcre.h for full, dist/rcre_<profile>.h otherwise)",
    )
    args = parser.parse_args()

    spec = PROFILES[args.profile]
    out_file = args.out if args.out is not None else spec["default_out"]
    out_file.parent.mkdir(parents=True, exist_ok=True)

    c_files = spec["c_files"]
    inline_set = set(spec["inline_headers"])

    print(f"📦 Amalgamating RCRE [profile={args.profile}] into {out_file}...")

    verify_symbol_uniqueness(c_files)

    header_content = (INCLUDE_DIR / "rcre.h").read_text(encoding="utf-8")
    for hdr_name in ALL_INLINE_HEADERS:
        directive = f'#include "{hdr_name}"'
        if hdr_name in inline_set:
            hdr_text = (INCLUDE_DIR / hdr_name).read_text(encoding="utf-8")
            header_content = header_content.replace(directive, clean_file_content(hdr_text))
        else:
            header_content = header_content.replace(
                directive,
                f"/* [{hdr_name} omitted in --profile={args.profile}] */",
            )

    for title, hdr_path in spec["append_headers"]:
        hdr_text = hdr_path.read_text(encoding="utf-8")
        header_content += f"\n/* --- {title} --- */\n" + clean_file_content(hdr_text) + "\n"

    internals = set(spec["internals"])
    internal_blocks = []
    if "hal" in internals:
        internal_blocks.append(("Internal Hardware Abstraction Layer Declarations", SRC_DIR / "hal" / "hal_internal.h"))
        internal_blocks.append(("Internal Static Per-Arch GEMM Tile Presets", SRC_DIR / "hal" / "gemm_presets.h"))
        internal_blocks.append(("Internal BLIS GEMM Packing & Macro-Kernel Driver", SRC_DIR / "hal" / "gemm_blis.h"))
    if "ml" in internals:
        internal_blocks.append(("Internal Machine Learning Mathematical Primitives", SRC_DIR / "ml" / "ml_internal.h"))
    if "emeans" in internals:
        internal_blocks.append(("e-means State Machine (test-visible internals)", SRC_DIR / "ml" / "e_means_internal.h"))
    if "rng" in internals:
        internal_blocks.append(("Internal Random Number Generation", SRC_DIR / "core" / "rcre_rng.h"))
        internal_blocks.append(("PCG64 Skip-Ahead Jump Table (H1)", SRC_DIR / "core" / "rng_pcg_table.h"))
        internal_blocks.append(("Sobol' Direction Numbers (H1)", SRC_DIR / "core" / "rng_sobol_table.h"))
    if "transformer" in internals:
        internal_blocks.append(("Internal Transformer Definitions & Helpers", SRC_DIR / "transformer" / "transformer_internal.h"))
    if "gen" in internals:
        internal_blocks.append(("Generative Diffusion Sampler Steppers (shared DDPM/DDIM)", SRC_DIR / "gen" / "gen_diff_sample_int.h"))

    out_lines = []
    out_lines.append("/* ========================================================================= */")
    out_lines.append(f"/* RCRE — Recep's Code Run Everywhere (Single-Header C23, profile={args.profile}) */")
    out_lines.append("/* License: GNU AGPLv3 / Commercial | Auto-generated by amalgamate.py        */")
    out_lines.append("/* ========================================================================= */")
    out_lines.append(f"#define RCRE_AMALGAMATED_PROFILE_{args.profile.upper()} 1")
    out_lines.append("")
    out_lines.append(header_content)
    out_lines.append("")
    out_lines.append("#ifdef RCRE_IMPLEMENTATION")
    out_lines.append("")

    for title, path in internal_blocks:
        out_lines.append(f"/* --- {title} --- */")
        out_lines.append(clean_file_content(path.read_text(encoding="utf-8")))
        out_lines.append("")

    for c_file in c_files:
        print(f"  -> Bundling {c_file.relative_to(ROOT)}...")
        out_lines.append(f"/* --- Source: {c_file.name} --- */")
        code = clean_file_content(c_file.read_text(encoding="utf-8"))
        out_lines.append(code)
        out_lines.append("")

    out_lines.append("#endif /* RCRE_IMPLEMENTATION */")
    out_lines.append("")

    full_amalgamated = "\n".join(out_lines)
    leaked = [
        (idx + 1, ln.strip())
        for idx, ln in enumerate(full_amalgamated.splitlines())
        if re.match(r'^\s*#include\s*"', ln)
    ]
    if leaked:
        raise ValueError(f"Un-inlined local #include directives leaked into {out_file}: {leaked[:10]}")
    out_file.write_text(full_amalgamated, encoding="utf-8")

    file_size_kb = len(full_amalgamated.encode('utf-8')) / 1024
    line_count = len(full_amalgamated.splitlines())
    print(f"✅ Generated single-header release: {out_file} ({file_size_kb:.1f} KB, {line_count} lines)")

if __name__ == "__main__":
    main()
