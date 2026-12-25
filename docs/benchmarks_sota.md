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
- **ARM64 Edge Cluster (`benchmarks/baselines/arm64_rpi4_cortex_a72.json`):** `rpi01`–`rpi04` (4× Raspberry Pi 4 Model B, `4× Cortex-A72`, `ARM NEON 128-bit`, features `0x3`, 7.6 GB RAM on `rpi01`), `clang 16.0.6`, Debian 12 Bookworm, OpenMPI 4.1 (`rpi01` local, `rpi01+rpi02`, `rpi03+rpi04` all 6/6 bit-identical!).
- **Toolchain & Access Notes:**
  - **Debian 12 (`GCC 12.2.0`):** lacks C23 `nullptr`, `alignof` without `<stdalign.h>`, and fixed-underlying-type enums — use `clang-16+` (preinstalled on `rpi01`) or `GCC >= 13`.
  - **Jetson Nano (`jetson4GB` / `jetson2GB`, Cortex-A57, Ubuntu 18.04.6 LTS, GCC 7.5.0, CUDA 10.2):** GCC 7.5.0 rejects `-std=c2x` and lacks `__has_c_attribute` / fixed-underlying-type enums even under `-std=gnu11` (minimum C23 toolchain: `GCC >= 13` or `Clang >= 16`).
  - **Open:** bare-metal x86-64 AVX-512 and Raspberry Pi 5 (`rpi5ai`, Cortex-A76 — Tailscale SSH re-auth pending) baselines are not yet recorded.

| Benchmark | M5 Max Median / p99 (ms) | M5 Max Throughput | `dlbox` AVX2 Median / p99 (ms) | `dlbox` AVX2 Throughput | `rpi01` Cortex-A72 Median / p99 (ms) | `rpi01` Throughput | Unit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `gemm_f32_512` (1T) | `2.457 / 3.069` | **`109.25`** | `4.711 / 5.110` | **`56.98`** | `32.045 / 32.903` | **`8.38`** | `GFLOP/s` |
| `gemm_f32_512_nt` (`_ex`, arena) | `2.015 / 2.172` | **`133.22`** | `4.219 / 4.241` | **`63.63`** | `31.291 / 33.684` | **`8.58`** | `GFLOP/s` |
| `gemm_f32_512_mt` (MT, perf pool) | `0.457 / 0.654` | **`587.39`** | `1.107 / 1.413` | **`242.50`** | `14.670 / 14.757` | **`18.30`** | `GFLOP/s` |
| `gemm_f32_shortwide_mt` (`12x2048x512`) | `0.100 / 0.109` | **`251.66`** | `0.171 / 0.234` | **`147.31`** | `3.317 / 3.423` | **`7.59`** | `GFLOP/s` |
| `gemm_f64_512` (1T) | `4.534 / 4.729` | **`59.21`** | `9.992 / 10.266` | **`26.87`** | `79.708 / 80.123` | **`3.37`** | `GFLOP/s` |
| `gemm_i8_512` (1T) | `0.800 / 0.822` | **`335.54`** | `5.451 / 5.489` | **`49.24`** | `38.056 / 38.506` | **`7.05`** | `GIOP/s` |
| `gemm_bf16_512` (1T) | `2.377 / 2.503` | **`112.93`** | `4.807 / 4.987` | **`55.85`** | `30.982 / 31.322` | **`8.66`** | `GFLOP/s` |
| `gemv_f32_4096` (1T) | `1.023 / 1.139` | **`65.63`** | `4.996 / 5.042` | **`13.44`** | `21.279 / 21.394` | **`3.16`** | `GB/s` |
| `tp_fine_grained_4096` (default pool) | `0.117 / 0.154` | **`35.01`** | `0.336 / 0.381` | **`12.19`** | `0.252 / 0.279` | **`16.26`** | `Mtasks/s` |
| `utf8_validate_16m` (1T ASCII) | `0.152 / 0.170` | **`110.38`** | `1.297 / 1.340` | **`12.93`** | `4.009 / 4.018` | **`4.19`** | `GB/s` |

Latest `bench_roofline` & `bench_io` snapshots (same source tree):
- **M5 Max:** SGEMM 1T `2.16 ms | 124.15 GFLOP/s`, MT `0.48 ms | 554.05 GFLOP/s` (`4.46x`), GEMV `1.08 ms | 62.28 GB/s`, IGEMM `0.83 ms | 325.22 GIOP/s`, BGEMM `2.42 ms | 110.89 GFLOP/s`, CSV parallel `3,155.2 MB/s` (`37.3x` vs C89).
- **`dlbox` AVX2:** SGEMM 1T `4.85 ms | 55.32 GFLOP/s`, MT `0.96 ms | 280.99 GFLOP/s` (`5.08x`), GEMV `4.65 ms | 14.44 GB/s`, IGEMM `5.44 ms | 49.33 GIOP/s`, BGEMM `4.80 ms | 55.95 GFLOP/s`, CSV parallel `1,002.3 MB/s` (`15.6x` vs C89).
  - **RTX 5060 Ti (`sm_120`, CUDA 13.3, `bench_h6`):** SpMV `256×256` `0.012 ms` (**`18.34x`**), GEMM F32 `2048²` `31.37 ms` (**`547.7 GFLOP/s`**, `14.26x`), GEMM F64 `512²` `0.752 ms` (**`357.1 GFLOP/s`**, `13.60x`), Philox fill `105.66 Gwords/s` (**`511.42x`**), batched Jacobi-PCG `256×256` `42.36 ms` vs `473.63 ms` (**`11.18x`**); `test_gpu` **11/11 PASS (961 assertions)**.
- **`rpi01` Cortex-A72 (Edge Cluster):** SGEMM 1T `31.13 ms | 8.62 GFLOP/s` (`4.16x` vs scalar in `bench_hal`), MT `14.86 ms | 18.07 GFLOP/s` (`2.10x`), GEMV `21.49 ms | 3.12 GB/s`, IGEMM `37.71 ms | 7.12 GIOP/s`, BGEMM `29.50 ms | 9.10 GFLOP/s`, CSV parallel `265.6 MB/s` (`15.3x` vs C89), RGB→Gray 1080p `2.216 ms | 935.7 MP/s` (`1.85x` vs scalar).
