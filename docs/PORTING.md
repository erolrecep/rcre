# RCRE Developer & Multi-Language Porting Guide

RCRE separates its **ISO C23 implementation** (`src/*.c`) from a **strictly acyclic, FFI-clean C99 / C++17 public header surface** (`include/`). Every feature sits in its own modular header layered cleanly on top of a standalone core (`include/rcre_core.h`), making it easy to embed, bind, or port individual subsystems to other languages.

---

## 1. Layered Header Architecture (Strict DAG)

Enforced mechanically by `make audit-deps` (`scripts/audit_deps.py`):

| Layer | Headers | Purpose |
| :--- | :--- | :--- |
| **Layer 0 (Core)** | `rcre_core.h` | Version/ABI, `RCRE_API`, `rcre_strerror()`, `RCRE_Arena`, `RCRE_Slice`, `RCRE_Tensor`, `RCRE_ThreadPool`, `rcre_hal`, Arrow structs. Zero `<stdatomic.h>`, freestanding-safe. |
| **Layer 1 (Primitives)** | `rcre_str.h`, `rcre_rng.h`, `rcre_math.h`, `rcre_zarr.h`, `rcre_io.h`, `rcre_prof.h` | Depend **only** on `rcre_core.h`. |
| **Layer 2 (Domains)** | `rcre_cv.h`, `rcre_linalg.h`, `rcre_hpc.h`, `rcre_ml.h`, `rcre_codec.h`, `rcre_df.h`, `rcre_stat.h`, `rcre_prep.h`, `rcre_metric.h`, `rcre_vis_ds.h`, `rcre_sparse.h`, `rcre_nlp.h` | Depend on `rcre_core.h` + explicit Layer 1 headers only. |
| **Layer 3 (AI / GenAI)** | `rcre_autograd.h`, `rcre_transformer.h`, `rcre_llm.h`, `rcre_gen.h`, `rcre_flux.h` | Autograd, Transformers/GGUF, diffusion, FLUX.1-schnell. |
| **Layer 4 (Extras)** | `extras/rcre_{cam,gpu,http,mpi,ringbuf,window}.h` | Isolated OS/hardware companions (never in freestanding builds). |
| **Umbrella** | `rcre.h` | Thin compatibility meta-header including Layers 0–3. **Nothing inside `include/` may include `rcre.h`.** |

---

## 2. Three Ways to Consume RCRE

### A. Modular Headers + Static/Shared Libraries (Recommended for Apps & FFI)
```c
#include "rcre_core.h"
#include "rcre_cv.h"   /* only the module you need */
```
Build via `make all` (`lib/librcre_core.a`, `lib/librcre.a`, `lib/librcre.dylib`), `pkg-config` (`make pkgconfig` → `lib/rcre.pc`, `lib/rcre-core.pc`), or CMake (`rcre::core`, `rcre::cv`, `rcre::ml`, `rcre::math`, `rcre::io`, `rcre::ai`, `rcre::rcre`).

### B. Composable stb/sokol-Style Single Headers (`dist/modules/`)
Run `make dist-modules` to emit composable single headers. Combine any subset with zero duplicate symbols:
```c
#define RCRE_CORE_IMPLEMENTATION
#define RCRE_CV_IMPLEMENTATION
#include "rcre_core.h"
#include "rcre_cv.h"
```

### C. All-in-One Amalgamated Drop (`dist/rcre.h`)
```c
#define RCRE_IMPLEMENTATION
#include "rcre.h"
```
Monolithic profiles remain available via `scripts/amalgamate.py --profile=core|cv|ds|full`.

---

## 3. FFI & ABI Contract

Every public header satisfies these invariants (enforced in CI):
- **C99 + C++17 clean**: `make audit-ffi-headers` compiles all headers standalone with `-std=c99 -Wall -Wextra -Wpedantic -Werror` and `-std=c++17 -Wall -Wextra -Werror`.
- **`extern "C"` & `RCRE_API`**: Shared libraries compile with `-fvisibility=hidden -DRCRE_BUILD_SHARED`; `make audit-symbols` verifies only public `rcre_*` symbols are exported.
- **Stable status codes**: Negative `RCRE_Status` values map to static strings via `rcre_strerror(int status)`.
- **ABI handshake**: Dynamic callers should assert `rcre_abi_version() == RCRE_ABI_VERSION`.
- **Machine-readable manifest**: Run `make api-manifest` to regenerate `api/rcre_api.json` with every module's dependencies, types, and exported function signatures.

---

## 4. Language Quick Starts

| Language | Header / Artifact | Notes |
| :--- | :--- | :--- |
| **C99 / C23** | `rcre_core.h` + `librcre_core.a` (or `rcre.h` + `librcre.a`) | Zero OS frameworks needed for `librcre_core.a`. |
| **C++17+** | `rcre_core.h` + `rcre_<mod>.h` | Every header is wrapped in `extern "C"` and compiles warning-free. |
| **Go (`cgo`)** | `bindings/go/` (`#include "rcre_core.h"`) | Pure C99, links only `librcre_core.a -lm -lpthread`. Verify: `go test -v ./...`. |
| **Swift** | `bindings/swift/module.modulemap` | `import RCRECore` with `-Ibindings/swift -Llib`. |
| **Python** | `bindings/python/` (`librcre.dylib` / `librcre.so`) | Verified against OpenCV/SciPy/scikit-learn via `make test-parity`. |
| **Rust (`bindgen`)** | `bindings/rust/` (`rcre_core.h` + `librcre_core.a`) | Generate FFI bindings directly from `rcre_core.h` + selected `rcre_<mod>.h`. |
| **Zig (`@cImport`)** | `bindings/zig/rcre.zig` | Imports `rcre_core.h` cleanly with zero C23-only syntax. |

---

## 5. Verification Gates

```sh
make audit-tests         # Every tests/test_*.c is wired into build & run gates
make audit-deps          # Strict Layer 0..4 header DAG (no cycles, no umbrella leaks)
make audit-ffi-headers   # All 31 headers clean under C99 -Wpedantic and C++17 -Werror
make audit-symbols       # Shared library exports only RCRE_API public rcre_* symbols
make test-portable       # Standalone dist/rcre.h + composable dist/modules/*.h (C23 + C++17)
```
