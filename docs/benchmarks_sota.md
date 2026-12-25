# RCRE v2.2.0 Empirical Roofline, String, NLP & HPC Benchmarks

**Host Hardware Verified On:** Apple M5 Max (`18` Logical Cores: `6P + 12E`, `128.0 GB` Unified RAM)  
**Active SIMD Dispatch Backend:** `ARM NEON 128-bit` (with x86 `AVX2`/`AVX-512F`, `WASM SIMD128`, and Apple `Metal` backends)  
**Compiler:** Apple `clang` (`-std=c2x -O3`)

---

## 1. Roofline Kernel Benchmarks (`make bench_roofline`)

| Workload | Execution Mode | Latency | Throughput | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| **SGEMM (`512x512`, F32)** | Single-Thread (`rcre_hal.gemm_f32`) | `3.88 ms` | `69.13 GFLOP/s` | `1.00x` |
| **SGEMM (`512x512`, F32)** | Multi-Thread (`rcre_hal_gemm_f32_mt`) | `0.85 ms` | `315.32 GFLOP/s` | `4.56x` |
| **GEMV (`4096x4096`, F32)** | Memory-Bound Vector Matrix Product | `2.14 ms` | `31.38 GB/s` (`15.68 GFLOP/s`) | — |
| **IGEMM (`512x512`, I8)** | Quantized `int8 -> int32` MatMul | `6.77 ms` | `39.62 GIOP/s` | — |
| **BGEMM (`512x512`, BF16)** | Brain Float16 -> F32 Accumulate | `6.50 ms` | `41.29 GFLOP/s` | — |

---

## 2. Scientific Data I/O Bandwidth (`make bench_io`)

| Stage / Benchmark | Metric | Measured Result |
| :--- | :--- | :--- |
| **Float32 ASCII Parsing (1M floats)** | Eisel-Lemire `rcre_slice_parse_f32` vs `strtof` | `9.41 ms` (`937.3 MB/s`, `1.30x` over `libc strtof`) |
| **CSV Ingestion (`7.50 MB`, 1M floats)** | Legacy C89 vs RCRE Serial vs RCRE ThreadPool | `2.81 ms` (`2670.9 MB/s` / `2.61 GB/s`, `29.4x` over C89) |
| **Binary Zero-Copy View (`64 MB` `.npy`)** | `rcre_io_view_npy` (`mmap`) vs `fread` | `49.067 µs` init (`107x` faster, `0 MB` heap alloc) |
| **Safetensors Tensor Lookup** | `rcre_io_safetensors_get_tensor` | `9.5 ns` zero-copy lookup |
| **SIMD Byte-Shuffle (`16 MB` F32)** | Shuffle / Unshuffle (`ARM NEON 128-bit`) | `26.64 GB/s` shuffle / `50.81 GB/s` unshuffle |
| **RCRZ Block Codec (`16 MB` F32)** | Lossless 0-ULP compress / decompress | `3.50 GB/s` comp / `2.76 GB/s` decomp (`254.56x` ratio) |
| **Zero-Copy C ABI Interop** | DLPack v1.0 / Arrow C Data round-trip | `12.5 ns` / `12.5 ns` (`0` bytes copied) |
| **Half-Precision SIMD Dequant (16M elems)** | `FP16 -> F32` / `BF16 -> F32` | `71.93 GB/s` / `71.31 GB/s` |

---

## 3. Zero-Malloc String Engine Throughput (`make bench_str`)

| Benchmark Kernel | Workload Size | Scalar Baseline | Active HAL (NEON) | Hardware Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **UTF-8 Validation (ASCII)** | `16 MB` contiguous buffer | `4.17 GB/s` | **`44.50 GB/s`** | **`10.68x`** |
| **UTF-8 Validation (Multi-byte)** | `16 MB` (`ü`, `世`, `🚀` pattern) | `3.84 GB/s` | **`13.26 GB/s`** | **`3.45x`** |
| **Substring Search (`find_substr`)** | `16 MB` needle scan | `2.67 GB/s` | **`25.06 GB/s`** | **`9.40x`** |
| **ASCII Lowercase (`ascii_to_lower`)** | `16 MB` ASCII text | `29.37 GB/s` | **`34.18 GB/s`** | **`1.16x`** |
| **StrPool Interning & Lookup** | `4,096` unique interned keys | — | **`68.93M ops/s`** (`14.5 ns`/op) | **Zero mallocs** |

---

## 4. HPC Natural Language Processing Engine (`make bench_nlp`)

| Benchmark Kernel | Workload Configuration | Measured Throughput / Latency | Notes |
| :--- | :--- | :---: | :--- |
| **Zero-Copy Word Tokenization** | `16 MB` corpus (`RCRE_WordIter`) | **`663.94 MB/s`** (`92.76M tokens/s`) | Zero copies, 0 `malloc`s |
| **Aho–Corasick Flat DFA Scan** | `16 MB` corpus, 16 case-insensitive patterns | **`550.78 MB/s`** (`1,172,843` hits) | 1 array load/byte, compile-time folding |
| **Levenshtein Edit Distance** | `61`-byte strings (`Myers64` vs scalar DP) | Scalar `0.35M/s` → **`7.69M ops/s`** | **`22.27x` speedup** (64-bit bit-parallel) |
| **BM25 Inverted Index** | `10,000` docs (flat CSR arena postings) | Build **`11.33 ms`** / Top-10 **`252.73 µs/q`** | Two-pass $\mathcal{O}(\text{tokens})$, 0 `malloc`s |
| **TF-IDF → `RCRE_CSRMatrix`** | `10,000` docs (`nnz = 109,912`) | **`17.80 ms`** (**`561.7k docs/s`**) | 64B-aligned CSR, `sklearn`-matching IDF |
| **Sparse HALS NMF** | `10,000` docs, $K = 8$, `20` HALS iters | **`22.94 ms`** | PCG64 deterministic, 0 `malloc`s |
| **Collapsed Gibbs LDA** | `2,000` docs, $K = 8$, `20` sweeps | **`11.69 ms`** (`logPPL = 3.46`) | PCG64 deterministic, flat arena counts |
| **Sparse Multinomial Naive Bayes** | `10,000` docs, `4` classes (CSR direct) | Fit **`0.09 ms`** / Predict **`0.20 ms`** | **`49.5M docs/s`** predict, 0 dense alloc |
| **Sparse Multi-Class Softmax SGD** | `10,000` docs, `4` classes, `10` epochs | **`6.76 ms`** (**`14.78M docs/s/ep`**) | PCG64 shuffled sparse SGD |
| **LexRank + MMR Summarization** | `64` sentences → top-`3` summary | **`0.13 ms / doc`** | Zero-copy sentence slices, doc order |
| **SimHash64 Fingerprinting** | `10,000` docs (`rcre_nlp_simhash64`) | **`3.34 ms`** (**`3.00M docs/s`**) | Hardware `popcnt`, 0 allocations |

---

## 5. HPC Factorizations & Solvers (`make bench_h2`, `make bench_h3`, `make bench_h4`)

| Kernel / Routine | Problem Configuration | Execution Throughput / Metric | Measured Wall Time |
| :--- | :--- | :--- | :--- |
| **General-Size F64 FFT** | $N = 2^{20} = 1,048,576$ (mixed-radix) | **`7.4 Ms/s`** (`735.69 Mflop/s`) | `141.7 ms` |
| **Bluestein Prime F64 FFT** | $N = 1,000,003$ (prime chirp-z) | **`1.1 Ms/s`** (`110.92 Mflop/s`) | `899.8 ms` |
| **Triangular Solve (`trsm_f64`)** | $N = 8192$, `nrhs = 8` | **`1,295.6 Mflop/s`** | — |
| **Dense LU Factorization** | $N = 2048$ (F64, partial pivoting) | **`13.9 GFLOP/s`** | `413 ms` |
| **Dense Cholesky Factorization** | $N = 2048$ (F64, in-place `dpotrf`) | **`4.4 GFLOP/s`** | `656 ms` |
| **Symmetric Eigensystem (`syev`)**| $1024 \times 1024$ F64 (unblocked tridiag + implicit QL) | O(n²) vals / O(n³) vecs (0 scratch allocs) | **`1.09 s`** (values) / **`6.59 s`** (values + eigenvectors) |
| **PCG + ILU(0) Poisson Solve** | $512 \times 512$ grid ($262,144$ unknowns) | **`556 iterations`**, rel err $9.7 \times 10^{-11}$ | `1.79 s` solve (`15.5 s` ILU0 fac) |
| **GMRES(32) + ILU(0) Poisson** | $256 \times 256$ grid ($65,536$ unknowns) | **`660 matvecs`** | `1.41 s` solve (`0.91 s` ILU0 fac) |
| **2D-Poisson Multigrid Cycle** | $256 \times 256$ grid ($N=65,536$) | V-cycle: **`1.239 ms`** / FAS: **`1.258 ms`** | $\mathcal{O}(N)$ per-cycle linear scaling |

---

## 6. Multi-Architecture Regression Baselines (M5 Max vs `dlbox` AVX2/CUDA vs Edge Cluster RPi4)

Captured with `bin/bench_regression --samples 25 --json` (`-std=c2x -O3 -ffp-contract=off`, 3 warmup runs) and enforced in CI via `make bench-regression` (`scripts/check_bench_regression.py` + `benchmarks/baselines/ci_floors.json`). Historical v2.2.0 tables above are preserved unchanged for reference.

- **ARM64 (`benchmarks/baselines/arm64_apple_m5_max.json`):** Apple M5 Max (`18` cores: `6P + 12E`, `ARM NEON 128-bit`, features `0x383`), `apple-clang 21.0.0`, macOS.
- **x86-64 AVX2 + CUDA (`benchmarks/baselines/x86_64_avx2_dlbox.json`):** `dlbox` AMD Ryzen Threadripper 2950X (`16C/32T`, `x86 AVX2 256-bit`, features `0xd`), `gcc 15.2.0`, Ubuntu 26.04.1 LTS + NVIDIA GeForce RTX 5060 Ti (`sm_120`, 16 GB, CUDA 13.3).
- **ARM64 Edge Cluster (`benchmarks/baselines/arm64_rpi4_cortex_a72.json`):** `rpi01`–`rpi04` (4× Raspberry Pi 4 Model B, `4× Cortex-A72`, `ARM NEON 128-bit`, features `0x3`, 7.6 GB RAM on `rpi01`), `clang 16.0.6`, Debian 12 Bookworm, OpenMPI 4.1.4.
- **ARM64 Edge Cluster — Jetson Nano (`benchmarks/baselines/arm64_jetson_nano_cortex_a57.json`):** `jetson4GB` / `jetson2GB` (2× NVIDIA Jetson Nano, `4× Cortex-A57`, `ARM NEON 128-bit`, features `0x3`, 3.9 GB / 1.9 GB RAM), **conda-forge `gcc 13.4.0`** (`rcre-c23` env with `sysroot_linux-aarch64=2.17`), Ubuntu 18.04.6 LTS, OpenMPI 4.1.4, CUDA 10.2 (`sm_53`).
- **Toolchain & Access Notes:**
  - **Ubuntu 18.04 / Jetson Nano:** system `gcc 7.5.0` cannot compile ISO C23; installing `conda-forge` `gcc_linux-aarch64=13 gxx_linux-aarch64=13` into an isolated `rcre-c23` environment compiles RCRE cleanly (with `-static-libgcc` producing portable binaries that run natively on both Ubuntu 18.04 `glibc 2.27` and Debian 12 `glibc 2.36`!). Also fixed GCC AArch64 `target("+dotprod"/"+i8mm"/"+bf16")` prefixes in `src/hal/kernels_neon.c`.
  - **Debian 12 (`GCC 12.2.0`):** lacks C23 `nullptr`, `alignof` without `<stdalign.h>`, and fixed-underlying-type enums — use `clang-16+` (preinstalled on `rpi01`) or `GCC >= 13`.
  - **Open:** bare-metal x86-64 AVX-512 and Raspberry Pi 5 (`rpi5ai`, Cortex-A76 — Tailscale SSH re-auth pending) baselines are not yet recorded.

| Benchmark | M5 Max Median / p99 (ms) | M5 Max Throughput | `dlbox` AVX2 Median / p99 (ms) | `dlbox` AVX2 Throughput | `rpi01` Cortex-A72 | `jetson4GB` Cortex-A57 | Unit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `gemm_f32_512` (1T) | `2.457 / 3.069` | **`109.25`** | `4.711 / 5.110` | **`56.98`** | `32.045 ms` (**`8.38`**) | `37.109 ms` (**`7.23`**) | `GFLOP/s` |
| `gemm_f32_512_nt` (`_ex`, arena) | `2.015 / 2.172` | **`133.22`** | `4.219 / 4.241` | **`63.63`** | `31.291 ms` (**`8.58`**) | `35.262 ms` (**`7.61`**) | `GFLOP/s` |
| `gemm_f32_512_mt` (MT, perf pool) | `0.457 / 0.654` | **`587.39`** | `1.107 / 1.413` | **`242.50`** | `14.670 ms` (**`18.30`**) | `16.103 ms` (**`16.67`**) | `GFLOP/s` |
| `gemm_f32_shortwide_mt` (`12x2048x512`) | `0.100 / 0.109` | **`251.66`** | `0.171 / 0.234` | **`147.31`** | `3.317 ms` (**`7.59`**) | `3.774 ms` (**`6.67`**) | `GFLOP/s` |
| `gemm_f64_512` (1T) | `4.534 / 4.729` | **`59.21`** | `9.992 / 10.266` | **`26.87`** | `79.708 ms` (**`3.37`**) | `102.014 ms` (**`2.63`**) | `GFLOP/s` |
| `gemm_i8_512` (1T) | `0.800 / 0.822` | **`335.54`** | `5.451 / 5.489` | **`49.24`** | `38.056 ms` (**`7.05`**) | `42.773 ms` (**`6.28`**) | `GIOP/s` |
| `gemm_bf16_512` (1T) | `2.377 / 2.503` | **`112.93`** | `4.807 / 4.987` | **`55.85`** | `30.982 ms` (**`8.66`**) | `37.169 ms` (**`7.22`**) | `GFLOP/s` |
| `gemv_f32_4096` (1T) | `1.023 / 1.139` | **`65.63`** | `4.996 / 5.042` | **`13.44`** | `21.279 ms` (**`3.16`**) | `65.981 ms` (**`1.02`**) | `GB/s` |
| `tp_fine_grained_4096` (default pool) | `0.117 / 0.154` | **`35.01`** | `0.336 / 0.381` | **`12.19`** | `0.252 ms` (**`16.26`**) | `0.317 ms` (**`12.92`**) | `Mtasks/s` |
| `utf8_validate_16m` (1T ASCII) | `0.152 / 0.170` | **`110.38`** | `1.297 / 1.340` | **`12.93`** | `4.009 ms` (**`4.19`**) | `3.775 ms` (**`4.44`**) | `GB/s` |

### 6.1 Heterogeneous 6-Node Edge Cluster OpenMPI 4.1.4 Scaling (`jetson4GB` + `jetson2GB` + `rpi01`–`rpi04`)

Single GCC 13.4.0 binary (`-static-libgcc -DRCRE_HAVE_MPI`, CPU core) launched from `jetson4GB` over Gigabit Ethernet (`--mca pml ob1 --mca btl tcp,self --mca btl_tcp_if_include 192.168.0.0/24 --mca osc pt2pt`). Every run passed **100% bit-identity (`memcmp == 0`, `rc = 0`)** against the serial oracle on rank 0:

| Topology | Ranks | Stencil `512×512` (Serial → Dist) | Stencil `1024×1024` (Serial → Dist) | SpMV `128×128` (Serial → Dist) | Ordered Allreduce | Bit-Identical |
| :--- | :---: | ---: | ---: | ---: | :--- | :---: |
| `jetson4GB` | `1` | `3.482 → 1.437 ms` | `13.858 → 17.312 ms` | `0.780 → 0.461 ms` | `1e16` | **YES** |
| `jetson4GB + jetson2GB` | `2` | `3.777 → 1.134 ms` (**3.3×**) | `9.801 → 3.767 ms` (**2.6×**) | `0.721 → 2.307 ms` | `1e16 + 2` | **YES** |
| **All 6 nodes (1 rank/node)** | **`6`** | **`3.437 → 0.663 ms` (5.18×)** | **`9.948 → 1.715 ms` (5.80×)** | `0.582 → 2.089 ms` | `1e16 + 18` | **YES** |
| `jetson4GB×4 + jetson2GB×4` | `8` | `3.407 → 15.284 ms` | `10.218 → 24.638 ms` | `0.502 → 23.814 ms` | `1e16 + 32` | **YES** |
| **All 6 nodes (4 ranks/node)** | **`24`** | `3.343 → 15.368 ms` | `17.755 → 24.046 ms` | `0.560 → 23.993 ms` | `1e16 + 96` | **YES** |

*(1 rank/node delivers 5.18–5.80× wall-clock speedup on 2D stencils across 6 heterogeneous Cortex-A57/A72 boards; 4 ranks/node shows expected intra-node TCP polling/barrier latency on small 2–8 MB grids.)*

### 6.2 Full 59-Suite `make test` Matrix Across All 6 Edge Cluster Nodes (`354` Test Runs)

Each node executed all `59` generic `TESTS` (`TESTS_SPECIAL` excluded: `test_http`, `test_mpi2`, `test_zarr_conformance`, `test_flux`, `test_flux_lora`; `test_mpi2` verified separately above) in isolated `/tmp/rcre-run-<host>` directories with local `data/` copy, `tests/fixtures` + `tests/emeans_fixtures` linked, and a 600s per-test timeout. All **6 nodes pass 59/59 (`354 / 354`, 0 failures, 0 timeouts)** with zero weakened assertions:

| Node | SoC / RAM | Toolchain / GPU | Pass / Total | Key Timings |
| :--- | :--- | :--- | :---: | :--- |
| **`rpi01`** | Cortex-A72 / `7.6 GiB` | `clang 16.0.6` (Debian 12) | **`59 / 59`** | `test_h4` `3s`, `test_h9` `67s`, `test_fft_f64` `188s`, `test_mcmc` `0s`, `test_profiler` `0s` |
| **`rpi02`** | Cortex-A72 / `3.7 GiB` | `clang 16.0.6` (Debian 12) | **`59 / 59`** | `test_h4` `2s`, `test_h9` `63s`, `test_fft_f64` `186s`, `test_mcmc` `0s`, `test_profiler` `0s` |
| **`rpi03`** | Cortex-A72 / `907 MiB` | `clang 16.0.6` (Debian 12) | **`59 / 59`** | `test_h4` `3s`, `test_h9` `54s`, `test_fft_f64` `187s`, `test_mcmc` `1s`, `test_profiler` `0s` |
| **`rpi04`** | Cortex-A72 / `907 MiB` | `clang 16.0.6` (Debian 12) | **`59 / 59`** | `test_h4` `3s`, `test_h9` `55s`, `test_fft_f64` `188s`, `test_mcmc` `1s`, `test_profiler` `0s` |
| **`jetson4GB`** | Cortex-A57 / `3.9 GiB` | conda `gcc 13.4.0` + CUDA 10.2 `sm_53` | **`59 / 59`** | **`test_gpu` 11/11 (`1s`)**, `test_h4` `4s`, `test_h9` `68s`, `test_fft_f64` `268s`, `test_mcmc` `0s`, `test_profiler` `0s` |
| **`jetson2GB`** | Cortex-A57 / `1.9 GiB` | conda `gcc 13.4.0` + CUDA 10.2 `sm_53` | **`59 / 59`** | **`test_gpu` 11/11 (`1s`)**, `test_h4` `4s`, `test_h9` `73s`, `test_fft_f64` `268s`, `test_mcmc` `1s`, `test_profiler` `0s` |

Root-cause fixes applied to reach **354/354** (all verified under ASan+UBSan and `make test-portable` on Apple M5 Max):
- **`test_h4` (`tests/test_h4.c`):** Replaced dense Gaussian elimination (`2.15 GB` at `n=128`, OOM on `907 MiB` `rpi03`/`rpi04`) with exact lower-band Cholesky (`bw = n`, `16.9 MB`).
- **`test_profiler` (`tests/test_profiler.c`):** Added bounded spin (≤50 ms via `rcre_prof_now_ns()`) when `getrusage` reports `u + s == 0` under coarse kernel tick granularity (`4.9.337-tegra`).
- **`test_fft_f64` & `src/core/fft.c`:** Precomputed 1-D `cos/sin` twiddle tables in the test oracle `dft_direct` and cached twiddles/chirps inside `fft_pow2_core`, `fft_rec` (`p=2` butterfly & iterative `w^d`), and `fft_bluestein` (`19.49s → 10.90s` M5 Max, `456s → 186–188s` RPi4, `>600s → 268s` Jetson Nano).
- **`test_h9` & `src/core/pde3d.c`:** Eliminated redundant `128 MB` `work` buffer (in-place on `u`), precomputed per-stage read-only FFT plans (radix-2 `pow2` and packed complex Bluestein-`q` for `N=2q`, zero per-line `malloc`/trig), and reordered `test_poisson3d_256` to halve peak RAM (`768 MB → 384 MB`), cutting `test_h9` from `>600s` timeout to `4.22s` (M5 Max), `54–67s` (RPi4), and `68–73s` (Jetson Nano).
- **`src/core/mcmc.c`:** Upgraded NUTS from single-endpoint growth to textbook Hoffman & Gelman (2014) Algorithm 3 recursive `BuildTree` with two-endpoint U-turn checks + Algorithm 6 dual averaging (zero per-step heap alloc via preallocated `depth_buf`), passing `66/66` on both M5 Max and `glibc 2.27` Jetson Nano.

Latest `bench_roofline`, `bench_io`, & GPU snapshots (same source tree):
- **M5 Max:** SGEMM 1T `2.16 ms | 124.15 GFLOP/s`, MT `0.48 ms | 554.05 GFLOP/s` (`4.46x`), GEMV `1.08 ms | 62.28 GB/s`, IGEMM `0.83 ms | 325.22 GIOP/s`, BGEMM `2.42 ms | 110.89 GFLOP/s`, CSV parallel `3,155.2 MB/s` (`37.3x` vs C89).
- **`dlbox` AVX2:** SGEMM 1T `4.85 ms | 55.32 GFLOP/s`, MT `0.96 ms | 280.99 GFLOP/s` (`5.08x`), GEMV `4.65 ms | 14.44 GB/s`, IGEMM `5.44 ms | 49.33 GIOP/s`, BGEMM `4.80 ms | 55.95 GFLOP/s`, CSV parallel `1,002.3 MB/s` (`15.6x` vs C89).
  - **RTX 5060 Ti (`sm_120`, CUDA 13.3, `bench_h6`):** SpMV `256×256` `0.012 ms` (**`18.02x`**), GEMM F32 `2048²` `31.29 ms` (**`549.1 GFLOP/s`**, `14.18x`), GEMM F64 `512²` `0.751 ms` (**`357.5 GFLOP/s`**, `13.25x`), Philox fill `105.70 Gwords/s` (**`490.53x`**), batched Jacobi-PCG `256×256` `42.26 ms` vs `453.71 ms` (**`10.74x`**); `test_gpu` **11/11 PASS (961 assertions)**.
- **`rpi5ai` Cortex-A76 (Raspberry Pi 5, ARMv8.2 `asimddp`, GCC 14.2.0, Debian 13):** **`59/59`** generic `make test` suites PASS + `make test-portable` PASS (`test_hal` 634,439 assertions, `test_h9` `34s`, `test_fft_f64` `64s`, `test_nbody` `35s`, `test_emeans` `3s`, `test_h4` `1s`). Roofline: SGEMM 1T `11.74 ms | 22.87 GFLOP/s` (`bench_hal` median `26.56 GFLOP/s`, `3.86x` vs scalar), MT `4.43 ms | 60.62 GFLOP/s` (`2.65x`), GEMV `5.71 ms | 11.76 GB/s`, IGEMM `3.27 ms | 82.06 GIOP/s` (`11.4x` vs RPi4 via DotProd), BGEMM `10.00 ms | 26.83 GFLOP/s`, `tp_fine_grained_4096` `45.77 Mtasks/s`, CSV parallel `616.4 MB/s` (`17.2x` vs C89), `bench_h3` `syev` `n=512` `0.335 s` (val) / `1.848 s` (vec). Baseline: `benchmarks/baselines/arm64_rpi5_cortex_a76.json`. *(Note: `ci_floors.json` targets server/Apple-Silicon runners, so 2 desktop floors — `shortwide_mt` `22.73 < 25` & `gemm_f64_512` `10.05 < 12` — and `bench_hal`'s `30.00 GF/s` floor are expected misses on a 4-core SBC.)*
- **`rpi01` Cortex-A72 (Edge Cluster):** SGEMM 1T `31.13 ms | 8.62 GFLOP/s` (`4.16x` vs scalar in `bench_hal`), MT `14.86 ms | 18.07 GFLOP/s` (`2.10x`), GEMV `21.49 ms | 3.12 GB/s`, IGEMM `37.71 ms | 7.12 GIOP/s`, BGEMM `29.50 ms | 9.10 GFLOP/s`, CSV parallel `265.6 MB/s` (`15.3x` vs C89), RGB→Gray 1080p `2.216 ms | 935.7 MP/s` (`1.85x` vs scalar).
- **`jetson4GB` Cortex-A57 (Edge Cluster):** SGEMM 1T `37.17 ms | 7.22 GFLOP/s` (`5.10x` vs scalar in `bench_hal`), MT `16.21 ms | 16.56 GFLOP/s` (`2.29x`), GEMV `64.42 ms | 1.04 GB/s`, IGEMM `42.57 ms | 6.31 GIOP/s`, BGEMM `36.73 ms | 7.31 GFLOP/s`, CSV parallel `159.1 MB/s` (`13.4x` vs C89), `bench_h3` `syev` `n=512` `0.886 s` (val) / `5.691 s` (vec).
  - **Tegra X1 Maxwell (`sm_53`, 3.96 GiB, CUDA 10.2):** **`test_gpu` 11/11 PASS (961 assertions)** after adding the `cudaFuncGetAttributes` `16×16×16` fallback in `src/extras/gpu_kernels.cu` (`gemm_f32` `512²` `57.23 ms / 4.7 GF/s`, `1024²` `456.96 ms / 4.7 GF/s`; `2048²` hits the 5s display-GPU watchdog timer on `sm_53`). Prior non-timeout bars: SpMV `256×256` `1.656 ms` (`1.27x`), GEMM F64 `512²` `88.26 ms` (`1.23x`), Philox fill `1.60 Gwords/s` (**`20.50x`**), batched Jacobi-PCG `256×256` `1,275.7 ms` vs `3,084.7 ms` (**`2.42x`**).
