# RCRE Architecture (v3.0.0)

**RCRE — Recep's Code Run Everywhere** is a self-contained, zero-dependency ISO C23 compute engine for edge, HPC, and WebAssembly.

This document defines the architectural invariants and naming policy enforced across the repository starting in v3.0.0.

---

## 1. Design Principles

RCRE adopts a radical-minimalism, compiler-inspired engineering model while keeping deterministic arena memory as its signature invariant:

1. **Zero Heap Allocations in Hot Paths (`RCRE_Arena`)**
   All runtime buffers, scratchpads, and intermediate tensors are allocated from 64-byte aligned linear memory arenas (`RCRE_Arena`) with $\mathcal{O}(1)$ scoped rewinding (`rcre_arena_temp_begin` / `rcre_arena_temp_end`). Freestanding builds (`-DRCRE_FREESTANDING`) compile without `malloc`.

2. **Radical Minimalism & Core LOC Ceiling**
   - **Tiny Core Engine (`dist/rcre_core.h`, `lib/librcre_core.a`):** **13,365 lines** of ISO C23 (enforced `<= 15,000` lines by [`scripts/lint_core_budget.py`](../scripts/lint_core_budget.py) via `make core lint-core-budget`) covering `RCRE_Arena`, HAL dispatch (`scalar`/`NEON`/`AVX2`/`AVX-512`/`WASM`), `RCRE_Tensor`, linear algebra/reductions, thread pool, multi-view `RCRE_ShapeTracker`, 26-op `RCRE_UOp` IR, primitive reverse-mode autograd, lazy scheduler/fusion, zero-malloc SIMD CPU executor (with row-broadcast fast-path), 4-target source renderer + cached POSIX C-JIT, and unified `RCRE_Device` with live GPU driver registration hooks.
   - **Opt-In Domain Modules:** Computer vision, classical ML, NLP, HPC solvers, codecs, Zarr/NPY/SafeTensors I/O, transformers, and generative models live as cleanly separated modules built *on top of* the core — never bloating core invariants.
   - **Standalone Projects (`projects/`):** Turnkey applications live outside the core build matrix.

3. **Single Tensor Type, Algebraic Views**
   There is exactly one tensor abstraction (`RCRE_Tensor`). Movement, slicing, transposition, padding, and broadcasting are zero-copy stride/view metadata operations.

4. **Minimal Primitive Basis & Lazy Graph Fusion (Phases 2–5 Complete)**
   - **Phase 2 (Standalone Tiny Core):** Carved out `make core` (`lib/librcre_core.a` and standalone `dist/rcre_core.h`, **13,365 / 15,000 lines**, HAL decoupled from string utilities), gated in CI with `scripts/lint_core_budget.py`.
   - **Phase 3 (ShapeTracker, 26-Op UOp IR & Primitive Autograd):** Implemented fixed-capacity multi-view `RCRE_ShapeTracker` (`RCRE_MAX_VIEWS = 4`, `src/ir/shapetracker.c`), a 26-op `RCRE_UOp` IR with declarative algebraic rewriting and CSE (`src/ir/uop.c`), and primitive reverse-mode autograd (`src/ir/autograd_ir.c`) declared in [`include/rcre_ir.h`](../include/rcre_ir.h).
   - **Phase 4 (Lazy Scheduler, Fusion, 4-Target Renderer & Unified Device):** Implemented lazy `rcre_ir_realize()` scheduling with producer-consumer fusion, 2D GEMM fast-path matching, and arena liveness slot reuse (`src/ir/schedule.c`), a zero-malloc SIMD CPU executor (`src/ir/exec_cpu.c`), a 4-target kernel source renderer (`C`, `MSL`, `CUDA`, `WGSL`) with POSIX `dlopen` C-JIT (`src/ir/renderer.c`), and the unified `RCRE_Device` interface (`src/ir/device.c`).
   - **Phase 5 (Schedule Reuse, Cached C-JIT, Live Metal/CUDA Bridges & Model Migration):** Split `rcre_ir_schedule()` + `rcre_ir_exec_schedule()`, added a 64-slot in-process C-JIT handle cache (`4.03×` faster than eager on 6-op 256K elementwise), added SIMD 2D row-broadcast fast-path (`MatMul+Bias+SiLU` `1.885 ms → 0.226 ms`), fixed MSL math intrinsics & float literal formatting, wired live Metal (`Metal-Live-JIT` PSO cache + shared buffers) and CUDA (`CUDA-Live-GEMM`) driver bridges via `RCRE_IRGpuDriver`, migrated `examples/mlp_autograd_train.c` onto `RCRE_UOp` IR (`960 B` vs `8,172 B` eager arena), added a pre-norm Transformer block IR autograd test, and deduplicated 11 elementwise ops in `src/autograd/tensor_autograd.c` (`−146` lines).

5. **Deterministic, Reproducible Execution**
   Fixed seed streams (`PCG64-DXSM`, `Philox-4x32-10`), Kahan–Neumaier compensated reductions, fixed reduction ordering across thread-pool slabs, and `-ffp-contract=off` guarantee repeatable numerical results.

---

## 2. Three-Tier Naming & Hygiene Policy

RCRE is defined strictly by **mathematics, open standards, and wire formats** — never by third-party software brands. Automated CI enforcement lives in [`scripts/lint_hygiene.py`](../scripts/lint_hygiene.py) (`make lint-hygiene`).

### Tier A — Strictly Banned Everywhere
Third-party library and framework brand names are forbidden in filenames, directory names, C identifiers, build scripts, CI workflows, comments, documentation, web pages, and agent skills.

The canonical, machine-enforced list lives in [`scripts/lint_hygiene.py`](../scripts/lint_hygiene.py) (`TIER_A_WORDS` and `FILENAME_BANNED`) — single source of truth — covering:
- Third-party computer vision, raster CLI, and image codec wrapper libraries
- Third-party ML, array, dataframe, plotting, and deep learning frameworks
- Third-party GBDT, approximate nearest-neighbor, BLAS, dense-factorization, and neural inference runtimes
- C++ linear algebra library brand names *(mathematical compounds such as `eigenvalue`, `eigenvector`, `eigensystem`, `eigenpair`, and `eigendecomposition` are allowed)*

*Narrow exception:* `bindings/python/` and `tests/test_python_bindings.py` may use the Python array-protocol package solely for FFI buffer bridging.

Replace every Tier A mention with its underlying mathematical or algorithmic specification:
- *"ITU-R BT.601 15-bit fixed-point luma"*
- *"windowed continuous resampling (16 filter kernels)"*
- *"right-aligned multidimensional broadcasting"*
- *"second-order regularized GBDT"*
- *"Joe & Kuo Sobol' direction numbers"*
- *"Armijo backtracking L-BFGS / L-BFGS-B stopping criteria"*
- *"PCG64-DXSM (128-bit LCG)"*

### Tier B — Allowed Strictly as Open Wire Formats & Standard Math Terms
- **Open interchange/wire formats:** `.npy`, `.safetensors`, `GGUF`, `Zarr v3`, `DLPack v1.0`, `Apache Arrow C Data Interface`, `ONNX` protobuf, `PNG` / `JPEG` / `BMP` / `PPM` / `TIFF` / `WebP`.
- **Standard mathematical / algorithmic terminology:** `eigenvalue`, `eigenvector`, `eigensystem`, `eigendecomposition`, `eigenpair`, `GMRES`, `Lanczos`, `Sobol'`, `Halton`, `PCG64`, `Philox`, `L-BFGS`, `FISTA`, `SPSA`, `BM25`, `HNSW`, `GBDT`, `Rec.601`, `ITU-R BT.601`, `Myers`, `Aho-Corasick`, `LeGall 5/3`.

### Tier C — Self-Contained Verification
CI conformance tests verify RCRE directly against **mathematical invariants, closed-form analytical solutions, finite-difference gradient checks, $\mathcal{O}(N^2)$ naive C23 reference oracles, and frozen golden vectors** — never by installing third-party vision or ML libraries.
