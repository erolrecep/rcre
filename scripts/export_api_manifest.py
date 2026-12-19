#!/usr/bin/env python3
"""Exports a machine-readable api/rcre_api.json manifest from RCRE public headers.

Used by bindings (Python, Rust bindgen, Zig, Go, Swift, C#, etc.) and porting
guides to discover every module's layer, header dependencies, public types, and
RCRE_API-exported C function signatures.
"""

from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
INC = ROOT / "include"
OUT = ROOT / "api" / "rcre_api.json"

sys.path.insert(0, str(ROOT / "scripts"))
import audit_deps  # reuse canonical LAYERS table

VER_RE = re.compile(r"^#define\s+RCRE_VERSION_(MAJOR|MINOR|PATCH)\s+(\d+)", re.MULTILINE)
ABI_RE = re.compile(r"^#define\s+RCRE_ABI_VERSION\s+(0x[0-9A-Fa-f]+U?)", re.MULTILINE)
INC_RE = re.compile(r'^\s*#include\s*"([^"]+)"', re.MULTILINE)
API_RE = re.compile(
    r"^\s*RCRE_API\s+(?:RCRE_NODISCARD\s+)?([^;{}]+?)\s*;",
    re.MULTILINE,
)
FUNC_NAME_RE = re.compile(r"\b(rcre_\w+)\s*\(")
EXTERN_VAR_RE = re.compile(r"extern\s+.*\b(rcre_\w+)\s*$")
TYPE_RE = re.compile(r"}\s*(RCRE_\w+)\s*;")
OPAQUE_RE = re.compile(r"^\s*typedef\s+struct\s+(RCRE_\w+)\s+\1\s*;", re.MULTILINE)

def parse_version() -> tuple[str, str]:
    txt = (INC / "rcre_core.h").read_text(encoding="utf-8")
    parts = dict(VER_RE.findall(txt))
    version = f"{parts['MAJOR']}.{parts['MINOR']}.{parts['PATCH']}"
    abi = ABI_RE.search(txt).group(1).rstrip("Uu")
    return version, abi

def main() -> int:
    version, abi = parse_version()
    modules = {}
    total_fns = 0

    for rel, layer in sorted(audit_deps.LAYERS.items(), key=lambda kv: (kv[1], kv[0])):
        path = INC / rel
        if not path.exists():
            continue
        txt = path.read_text(encoding="utf-8")
        # Strip comments for cleaner signature extraction
        clean = re.sub(r"/\*.*?\*/", "", txt, flags=re.DOTALL)
        clean = re.sub(r"//.*", "", clean)

        deps = INC_RE.findall(txt)
        functions = []
        variables = []
        for m in API_RE.finditer(clean):
            decl = " ".join(m.group(1).split())
            fm = FUNC_NAME_RE.search(decl)
            if fm:
                functions.append({"name": fm.group(1), "signature": decl})
            else:
                vm = EXTERN_VAR_RE.search(decl)
                if vm:
                    variables.append({"name": vm.group(1), "declaration": decl})

        types = sorted(set(TYPE_RE.findall(clean)) | set(OPAQUE_RE.findall(clean)))
        total_fns += len(functions)
        modules[rel] = {
            "layer": layer,
            "depends_on": deps,
            "types": types,
            "variables": variables,
            "functions": functions,
        }

    manifest = {
        "name": "rcre",
        "version": version,
        "abi_version": abi,
        "c_header_standard": "C99 / C11 / C23 / C++17",
        "module_count": len(modules),
        "exported_function_count": total_fns,
        "modules": modules,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"✅ Exported {OUT.relative_to(ROOT)} ({len(modules)} modules, {total_fns} RCRE_API functions)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
