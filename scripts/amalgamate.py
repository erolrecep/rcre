#!/usr/bin/env python3
"""
RCRE Single-Header Amalgamation Script (Monolithic Profiles + Composable Modules)

Usage:
    python3 scripts/amalgamate.py                     # full -> dist/rcre.h
    python3 scripts/amalgamate.py --profile=core      # core -> dist/rcre_core.h
    python3 scripts/amalgamate.py --profile=cv        # cv   -> dist/rcre_cv.h
    python3 scripts/amalgamate.py --profile=ds        # ds   -> dist/rcre_ds.h
    python3 scripts/amalgamate.py --composable        # -> dist/modules/rcre_*.h
    python3 scripts/amalgamate.py --module=cv         # -> dist/modules/rcre_cv.h
"""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = ROOT / "include"
SRC_DIR = ROOT / "src"
DIST_DIR = ROOT / "dist"
MODULES_DIR = DIST_DIR / "modules"

CORE_FILES = [
    SRC_DIR / "hal" / "kernels_scalar.c",
    SRC_DIR / "hal" / "kernels_neon.c",
    SRC_DIR / "hal" / "kernels_avx2.c",
    SRC_DIR / "hal" / "kernels_avx512.c",
    SRC_DIR / "hal" / "kernels_wasm.c",
    SRC_DIR / "hal" / "cpu_probe.c",
    SRC_DIR / "hal" / "hal_dispatch.c",
    SRC_DIR / "core" / "arena.c",
    SRC_DIR / "core" / "slice.c",
    SRC_DIR / "core" / "tensor.c",
    SRC_DIR / "core" / "adapt.c",
    SRC_DIR / "core" / "threadpool.c",
    SRC_DIR / "core" / "prof.c",
]

STR_FILES = [
    SRC_DIR / "core" / "str.c",
]

RNG_FILES = [
    SRC_DIR / "core" / "rng.c",
]

MATH_FILES = [
    SRC_DIR / "core" / "linalg.c",
    SRC_DIR / "core" / "reduce.c",
    SRC_DIR / "core" / "sf.c",
    SRC_DIR / "core" / "fft.c",
    SRC_DIR / "cv" / "fft.c",
]

IO_FILES = [
    SRC_DIR / "core" / "io.c",
]

CV_FILES = [
    SRC_DIR / "cv" / "color.c",
    SRC_DIR / "cv" / "geom.c",
    SRC_DIR / "cv" / "resize_gm.c",
    SRC_DIR / "cv" / "filter.c",
    SRC_DIR / "cv" / "features.c",
    SRC_DIR / "cv" / "homography.c",
    SRC_DIR / "cv" / "optical_flow.c",
    SRC_DIR / "cv" / "nn.c",
]

LINALG_FILES = [
    SRC_DIR / "core" / "sparse.c",
    SRC_DIR / "core" / "direct.c",
    SRC_DIR / "core" / "krylov.c",
    SRC_DIR / "core" / "multigrid.c",
]

ML_FILES = [
    SRC_DIR / "ml" / "linear.c",
    SRC_DIR / "ml" / "cluster.c",
    SRC_DIR / "ml" / "e_means.c",
    SRC_DIR / "ml" / "gbdt_infer.c",
    SRC_DIR / "ml" / "forest.c",
    SRC_DIR / "ml" / "hnsw.c",
]

CORE_PROFILE_FILES = CORE_FILES + STR_FILES + RNG_FILES + [
    SRC_DIR / "core" / "linalg.c",
    SRC_DIR / "core" / "reduce.c",
    SRC_DIR / "core" / "sf.c",
]

CV_EXTRA_FILES = IO_FILES + CV_FILES + [
    SRC_DIR / "cv" / "fft.c",
    SRC_DIR / "cv" / "codec.c",
    SRC_DIR / "cv" / "onnx_subset.c",
]

DS_EXTRA_FILES = IO_FILES + [
    SRC_DIR / "core" / "df.c",
    SRC_DIR / "core" / "sparse.c",
    SRC_DIR / "core" / "fft.c",
    SRC_DIR / "core" / "direct.c",
    SRC_DIR / "core" / "krylov.c",
    SRC_DIR / "core" / "stream.c",
    SRC_DIR / "core" / "opt.c",
] + ML_FILES + [
    SRC_DIR / "ml" / "stat.c",
    SRC_DIR / "ml" / "prep.c",
    SRC_DIR / "ml" / "metric.c",
    SRC_DIR / "nn" / "vis_ds.c",
]

C_FILES = (
    CORE_FILES
    + STR_FILES
    + [
        SRC_DIR / "core" / "linalg.c",
        SRC_DIR / "core" / "reduce.c",
        SRC_DIR / "core" / "sf.c",
        SRC_DIR / "core" / "rng.c",
        SRC_DIR / "core" / "fft.c",
        SRC_DIR / "core" / "direct.c",
        SRC_DIR / "core" / "krylov.c",
        SRC_DIR / "core" / "multigrid.c",
        SRC_DIR / "core" / "chunked.c",
        SRC_DIR / "core" / "pde.c",
        SRC_DIR / "core" / "nbody.c",
        SRC_DIR / "core" / "mcmc.c",
        SRC_DIR / "core" / "stream.c",
        SRC_DIR / "core" / "opt.c",
        SRC_DIR / "extras" / "gpu_ctx.c",
        SRC_DIR / "core" / "dist.c",
        SRC_DIR / "extras" / "mpi_ctx.c",
        SRC_DIR / "extras" / "mpi_real.c",
        SRC_DIR / "core" / "sparse.c",
        SRC_DIR / "core" / "nlp.c",
        SRC_DIR / "core" / "io.c",
        SRC_DIR / "core" / "df.c",
    ]
    + CV_FILES
    + [
        SRC_DIR / "cv" / "fft.c",
        SRC_DIR / "cv" / "codec.c",
        SRC_DIR / "cv" / "onnx_subset.c",
    ]
    + ML_FILES
    + [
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
        SRC_DIR / "transformer" / "nn.c",
        SRC_DIR / "transformer" / "model.c",
        SRC_DIR / "transformer" / "kv_cache.c",
        SRC_DIR / "transformer" / "tokenizer.c",
        SRC_DIR / "transformer" / "dataset.c",
        SRC_DIR / "transformer" / "optim.c",
        SRC_DIR / "transformer" / "generate.c",
        SRC_DIR / "transformer" / "gguf.c",
        SRC_DIR / "transformer" / "llm.c",
        SRC_DIR / "gen" / "ae.c",
        SRC_DIR / "gen" / "vae.c",
        SRC_DIR / "gen" / "diffusion.c",
        SRC_DIR / "gen" / "vit_dit.c",
        SRC_DIR / "gen" / "text_dit.c",
        SRC_DIR / "gen" / "lifecycle.c",
    ]
)

ALL_INLINE_HEADERS = [
    "rcre_core.h",
    "rcre_str.h", "rcre_rng.h", "rcre_math.h", "rcre_zarr.h", "rcre_io.h",
    "rcre_cv.h", "rcre_linalg.h", "rcre_hpc.h", "rcre_ml.h",
    "rcre_codec.h", "rcre_df.h", "rcre_stat.h", "rcre_prep.h",
    "rcre_metric.h", "rcre_vis_ds.h",
    "rcre_autograd.h", "rcre_transformer.h", "rcre_llm.h", "rcre_gen.h",
]

PROFILES = {
    "core": {
        "default_out": DIST_DIR / "rcre_core.h",
        "inline_headers": ["rcre_core.h", "rcre_str.h", "rcre_rng.h", "rcre_math.h"],
        "append_headers": [
            ("Profiling & Telemetry Subsystem (rcre_prof)", INCLUDE_DIR / "rcre_prof.h"),
        ],
        "internals": ["hal", "rng"],
        "c_files": CORE_PROFILE_FILES,
    },
    "cv": {
        "default_out": DIST_DIR / "rcre_cv.h",
        "inline_headers": ["rcre_core.h", "rcre_str.h", "rcre_rng.h", "rcre_math.h", "rcre_io.h", "rcre_cv.h", "rcre_codec.h"],
        "append_headers": [
            ("Profiling & Telemetry Subsystem (rcre_prof)", INCLUDE_DIR / "rcre_prof.h"),
        ],
        "internals": ["hal", "rng"],
        "c_files": CORE_PROFILE_FILES + CV_EXTRA_FILES,
    },
    "ds": {
        "default_out": DIST_DIR / "rcre_ds.h",
        "inline_headers": [
            "rcre_core.h", "rcre_str.h", "rcre_rng.h", "rcre_math.h", "rcre_io.h",
            "rcre_linalg.h", "rcre_ml.h", "rcre_df.h", "rcre_stat.h",
            "rcre_prep.h", "rcre_metric.h", "rcre_vis_ds.h",
        ],
        "append_headers": [
            ("Profiling & Telemetry Subsystem (rcre_prof)", INCLUDE_DIR / "rcre_prof.h"),
            ("Sparse Matrix & Pruning Engine (rcre_sparse)", INCLUDE_DIR / "rcre_sparse.h"),
        ],
        "internals": ["hal", "ml", "emeans", "rng"],
        "c_files": CORE_PROFILE_FILES + DS_EXTRA_FILES,
    },
    "full": {
        "default_out": DIST_DIR / "rcre.h",
        "inline_headers": ALL_INLINE_HEADERS,
        "append_headers": [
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

# Composable stb/sokol-style modules written to dist/modules/rcre_<name>.h
COMPOSABLE_MODULES = {
    "core": {
        "header": "rcre_core.h",
        "extra_headers": ["rcre_str.h", "rcre_prof.h"],
        "impl_macro": "RCRE_CORE_IMPLEMENTATION",
        "extra_macros": ["RCRE_IMPLEMENTATION"],
        "deps": [],
        "internals": ["hal"],
        "c_files": CORE_FILES + STR_FILES,
    },
    "rng": {
        "header": "rcre_rng.h",
        "impl_macro": "RCRE_RNG_IMPLEMENTATION",
        "deps": ["rcre_core.h"],
        "internals": ["rng"],
        "c_files": RNG_FILES,
    },
    "math": {
        "header": "rcre_math.h",
        "impl_macro": "RCRE_MATH_IMPLEMENTATION",
        "deps": ["rcre_core.h"],
        "internals": [],
        "c_files": MATH_FILES,
    },
    "io": {
        "header": "rcre_io.h",
        "impl_macro": "RCRE_IO_IMPLEMENTATION",
        "deps": ["rcre_core.h"],
        "internals": [],
        "c_files": IO_FILES,
    },
    "cv": {
        "header": "rcre_cv.h",
        "impl_macro": "RCRE_CV_IMPLEMENTATION",
        "deps": ["rcre_core.h"],
        "internals": [],
        "c_files": CV_FILES,
    },
    "ml": {
        "header": "rcre_ml.h",
        "impl_macro": "RCRE_ML_IMPLEMENTATION",
        "deps": ["rcre_core.h"],
        "internals": ["ml", "emeans"],
        "c_files": ML_FILES,
    },
    "linalg": {
        "header": "rcre_linalg.h",
        "impl_macro": "RCRE_LINALG_IMPLEMENTATION",
        "deps": ["rcre_core.h", "rcre_math.h"],
        "internals": [],
        "c_files": LINALG_FILES,
    },
}

LOCAL_HEADER_PATTERN = re.compile(
    r'^\s*#include\s*["<]((?:\.\./)?(?:core|hal|ml|transformer|extras)/)?'
    r'(rcre\.h|rcre_core\.h|rcre_str\.h|rcre_rng\.h|rcre_math\.h|rcre_zarr\.h|'
    r'rcre_cv\.h|rcre_linalg\.h|rcre_hpc\.h|rcre_ml\.h|rcre_nlp\.h|rcre_prof\.h|'
    r'rcre_autograd\.h|rcre_transformer\.h|rcre_sparse\.h|rcre_io\.h|rcre_llm\.h|'
    r'rcre_codec\.h|rcre_df\.h|rcre_stat\.h|rcre_prep\.h|rcre_metric\.h|'
    r'rcre_vis_ds\.h|rcre_gen\.h|transformer_internal\.h|gen_diff_sample_int\.h|'
    r'hal_internal\.h|ml_internal\.h|e_means_internal\.h|rcre_gpu\.h|rcre_mpi\.h|'
    r'rng_internal\.h|rng_pcg_table\.h|rng_sobol_table\.h)[">]'
)

def clean_file_content(content: str, keep_includes: set[str] | None = None) -> str:
    """Removes local includes that are redundant in amalgamated output."""
    keep_includes = keep_includes or set()
    lines = []
    for line in content.splitlines():
        m = LOCAL_HEADER_PATTERN.match(line)
        if m:
            if m.group(2) in keep_includes and not m.group(1):
                lines.append(line)
            continue
        lines.append(line)
    return "\n".join(lines)

def internal_header_blocks(internals: set[str]) -> list[tuple[str, Path]]:
    blocks = []
    if "hal" in internals:
        blocks.append(("Internal Hardware Abstraction Layer Declarations", SRC_DIR / "hal" / "hal_internal.h"))
    if "ml" in internals:
        blocks.append(("Internal Machine Learning Mathematical Primitives", SRC_DIR / "ml" / "ml_internal.h"))
    if "emeans" in internals:
        blocks.append(("e-means State Machine (test-visible internals)", SRC_DIR / "ml" / "e_means_internal.h"))
    if "rng" in internals:
        blocks.append(("Internal Random Number Generation", SRC_DIR / "core" / "rng_internal.h"))
        blocks.append(("PCG64 Skip-Ahead Jump Table (H1)", SRC_DIR / "core" / "rng_pcg_table.h"))
        blocks.append(("Sobol' Direction Numbers (H1)", SRC_DIR / "core" / "rng_sobol_table.h"))
    if "transformer" in internals:
        blocks.append(("Internal Transformer Definitions & Helpers", SRC_DIR / "transformer" / "transformer_internal.h"))
    if "gen" in internals:
        blocks.append(("Generative Diffusion Sampler Steppers (shared DDPM/DDIM)", SRC_DIR / "gen" / "gen_diff_sample_int.h"))
    return blocks

def verify_symbol_uniqueness(c_files):
    """Ensures no un-namespaced colliding static function symbols exist."""
    seen_funcs = {}
    for c_file in c_files:
        text = c_file.read_text(encoding="utf-8")
        for m in re.finditer(r"^(?:static\s+(?:inline\s+)?[\w\s\*]+?)\s+([a-zA-Z0-9_]+)\s*\(", text, re.MULTILINE):
            rest = text[m.end():]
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
                continue
            name = m.group(1)
            seen_funcs.setdefault(name, []).append(c_file.name)
    duplicates = {k: v for k, v in seen_funcs.items() if len(v) > 1}
    if duplicates:
        raise ValueError(f"Duplicate static symbols detected during amalgamation: {duplicates}")

def build_profile(profile: str, out_file: Path | None) -> None:
    spec = PROFILES[profile]
    out_file = out_file if out_file is not None else spec["default_out"]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    c_files = spec["c_files"]
    inline_set = set(spec["inline_headers"])

    print(f"📦 Amalgamating RCRE [profile={profile}] into {out_file}...")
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
                f"/* [{hdr_name} omitted in --profile={profile}] */",
            )

    for title, hdr_path in spec["append_headers"]:
        hdr_text = hdr_path.read_text(encoding="utf-8")
        header_content += f"\n/* --- {title} --- */\n" + clean_file_content(hdr_text) + "\n"

    out_lines = [
        "/* ========================================================================= */",
        f"/* RCRE — Recep's Code Run Everywhere (Single-Header, profile={profile})      */",
        "/* License: GNU AGPLv3 / Commercial | Auto-generated by amalgamate.py        */",
        "/* ========================================================================= */",
        f"#define RCRE_AMALGAMATED_PROFILE_{profile.upper()} 1",
        "",
        header_content,
        "",
        "#ifdef RCRE_IMPLEMENTATION",
        "",
        "#if !defined(__cplusplus) && (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 202311L)",
        "#ifndef constexpr",
        "#define constexpr static const",
        "#endif",
        "#endif",
        "",
    ]

    for title, path in internal_header_blocks(set(spec["internals"])):
        out_lines.append(f"/* --- {title} --- */")
        out_lines.append(clean_file_content(path.read_text(encoding="utf-8")))
        out_lines.append("")

    for c_file in c_files:
        print(f"  -> Bundling {c_file.relative_to(ROOT)}...")
        out_lines.append(f"/* --- Source: {c_file.name} --- */")
        out_lines.append(clean_file_content(c_file.read_text(encoding="utf-8")))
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

    kb = len(full_amalgamated.encode("utf-8")) / 1024
    lc = len(full_amalgamated.splitlines())
    print(f"✅ Generated {out_file} ({kb:.1f} KB, {lc} lines)")

def build_composable_module(mod_name: str, out_dir: Path = MODULES_DIR) -> None:
    spec = COMPOSABLE_MODULES[mod_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / spec["header"]
    keep = set(spec["deps"])
    impl_guard_cond = " || ".join(
        f"defined({m})" for m in [spec["impl_macro"], *spec.get("extra_macros", [])]
    )

    verify_symbol_uniqueness(spec["c_files"])
    hdr_parts = [clean_file_content((INCLUDE_DIR / spec["header"]).read_text(encoding="utf-8"), keep_includes=keep)]
    for extra_h in spec.get("extra_headers", []):
        hdr_parts.append(f"\n/* --- Bundled Core Sub-Header: {extra_h} --- */")
        hdr_parts.append(clean_file_content((INCLUDE_DIR / extra_h).read_text(encoding="utf-8"), keep_includes=keep))
    hdr_text = "\n".join(hdr_parts)

    out_lines = [
        "/* ========================================================================= */",
        f"/* RCRE Composable Single-Header Module: {spec['header']:<36s} */",
        f"/* Activate implementation with: #define {spec['impl_macro']:<33s} */",
        "/* License: GNU AGPLv3 / Commercial | Auto-generated by amalgamate.py        */",
        "/* ========================================================================= */",
        "",
        hdr_text,
        "",
        f"#if {impl_guard_cond}",
        f"#ifndef RCRE_IMPL_GUARD_{mod_name.upper()}",
        f"#define RCRE_IMPL_GUARD_{mod_name.upper()}",
        "",
    ]

    for title, path in internal_header_blocks(set(spec["internals"])):
        out_lines.append(f"/* --- {title} --- */")
        out_lines.append(clean_file_content(path.read_text(encoding="utf-8")))
        out_lines.append("")

    for c_file in spec["c_files"]:
        out_lines.append(f"/* --- Source: {c_file.name} --- */")
        out_lines.append(clean_file_content(c_file.read_text(encoding="utf-8")))
        out_lines.append("")

    out_lines.append(f"#endif /* RCRE_IMPL_GUARD_{mod_name.upper()} */")
    out_lines.append(f"#endif /* {spec['impl_macro']} */")
    out_lines.append("")

    text = "\n".join(out_lines)
    # Only declared module dependencies may remain as local #includes
    for idx, ln in enumerate(text.splitlines(), 1):
        m = re.match(r'^\s*#include\s*"([^"]+)"', ln)
        if m and m.group(1) not in keep:
            raise ValueError(f"Unexpected local #include '{m.group(1)}' in {out_file}:{idx}")

    out_file.write_text(text, encoding="utf-8")
    kb = len(text.encode("utf-8")) / 1024
    lc = len(text.splitlines())
    print(f"  ✅ Composable module {out_file.relative_to(ROOT)} ({kb:.1f} KB, {lc} lines)")

def main():
    parser = argparse.ArgumentParser(
        description="Amalgamate RCRE into standalone profiles or composable stb-style module headers."
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="full",
        help="Monolithic bundle profile: core, cv, ds, or full (default: full)",
    )
    parser.add_argument(
        "--composable",
        action="store_true",
        help="Emit all composable single-header modules into dist/modules/",
    )
    parser.add_argument(
        "--module",
        choices=sorted(COMPOSABLE_MODULES.keys()),
        default=None,
        help="Emit a single composable module into dist/modules/",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output header path (monolithic profile mode only)",
    )
    args = parser.parse_args()

    if args.composable:
        print(f"📦 Emitting composable single-header modules into {MODULES_DIR}...")
        for mod in COMPOSABLE_MODULES:
            build_composable_module(mod)
    elif args.module:
        build_composable_module(args.module)
    else:
        build_profile(args.profile, args.out)

if __name__ == "__main__":
    main()
