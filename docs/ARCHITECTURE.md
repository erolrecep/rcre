# RCRE Architecture (v3.0.0)

**RCRE — Recep's Code Run Everywhere** is a self-contained, zero-dependency ISO C23 compute engine for edge, HPC, and WebAssembly.

This document defines the architectural invariants and naming policy enforced across the repository starting in v3.0.0.

---

## 1. Design Principles

RCRE adopts a radical-minimalism, compiler-inspired engineering model while keeping deterministic arena memory as its signature invariant:

1. **Zero Heap Allocations in Hot Paths (`RCRE_Arena`)**
   All runtime buffers, scratchpads, and intermediate tensors are allocated from 64-byte aligned linear memory arenas (`RCRE_Arena`) with $\mathcal{O}(1)$ scoped rewinding (`rcre_arena_temp_begin` / `rcre_arena_temp_end`). Freestanding builds (`-DRCRE_FREESTANDING`) compile without `malloc`.

2. **Radical Minimalism & Core LOC Ceiling**
   - **Core Engine (Phases 2–4 target):** $\le 15{,}000$ lines of ISO C23 covering `RCRE_Arena`, multi-view `ShapeTracker`, `RCRE_Tensor`, minimal primitive `UOp` IR, lazy scheduler/fusion, reverse-mode autograd, and unified device execution.
   - **Opt-In Domain Modules:** Computer vision, classical ML, NLP, HPC solvers, codecs, Zarr/NPY/SafeTensors I/O, transformers, and generative models live as cleanly separated modules built *on top of* the core — never bloating core invariants.
   - **Standalone Projects (`projects/`):** Turnkey applications live outside the core build matrix.

3. **Single Tensor Type, Algebraic Views**
   There is exactly one tensor abstraction (`RCRE_Tensor`). Movement, slicing, transposition, padding, and broadcasting are zero-copy stride/view metadata operations.

4. **Roadmap: Minimal Primitive Basis & Lazy Graph Fusion**
   - **Phase 2:** Carve out the standalone `core/` target (`dist/rcre_core.h`, $\le 15\text{k}$ LOC) from domain modules.
   - **Phase 3:** Upgrade single-view strides to a fixed-capacity multi-view `ShapeTracker` (`RCRE_MAX_VIEWS = 4`) and express differentiable ops over a compact `~26` primitive `UOp` basis with declarative pattern rewriting.
   - **Phase 4:** Introduce a lazy `rcre_realize()` scheduler with producer-consumer fusion and unify CPU SIMD / native / GPU execution behind a single `RCRE_Device` contract.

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
