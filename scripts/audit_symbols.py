#!/usr/bin/env python3
"""Shared-library ABI Symbol Export Auditor for RCRE.

Verifies that lib/librcre.dylib (macOS) or lib/librcre.so (Linux) built with
-fvisibility=hidden -DRCRE_BUILD_SHARED exports ONLY public `rcre_*` symbols
(ignoring macOS Objective-C runtime metadata symbols emitted by .m backends).
"""

from pathlib import Path
import platform
import subprocess
import sys

def exported_symbols(lib_path: Path) -> list[str]:
    system = platform.system()
    if system == "Darwin":
        cmd = ["nm", "-gU", "--defined-only", str(lib_path)]
    else:
        cmd = ["nm", "-D", "--defined-only", str(lib_path)]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    syms = []
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        sym = parts[-1]
        if system == "Darwin" and sym.startswith("_"):
            sym = sym[1:]
        syms.append(sym)
    return syms

def is_allowed_runtime_sym(sym: str) -> bool:
    return (
        sym.startswith("OBJC_CLASS_$_")
        or sym.startswith("OBJC_METACLASS_$_")
        or sym.startswith("OBJC_IVAR_$_")
        or sym.startswith("___block_")
        or sym in ("_mh_dylib_header",)
    )

def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: audit_symbols.py <path-to-dylib-or-so>")
        return 2
    lib = Path(sys.argv[1])
    if not lib.exists():
        print(f"❌ Missing shared library: {lib}")
        return 1

    syms = exported_symbols(lib)
    rcre_syms = [s for s in syms if s.startswith("rcre_")]
    leaked = [s for s in syms if not s.startswith("rcre_") and not is_allowed_runtime_sym(s)]

    if not rcre_syms:
        print(f"❌ Symbol audit FAILED: 0 rcre_* symbols exported by {lib}")
        return 1
    if leaked:
        print(f"❌ Symbol audit FAILED: {len(leaked)} unexpected non-rcre_* exported symbols in {lib}:")
        for s in leaked[:30]:
            print(f"  ✗ {s}")
        return 1

    print(f"✅ Symbol audit passed: {len(rcre_syms)} public rcre_* symbols exported (0 leaks)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
