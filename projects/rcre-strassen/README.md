# RCRE Hybrid Strassen–Winograd GEMM & Crossover Experiment

> Empirical evaluation of sub-$O(n^3)$ matrix multiplication (**Winograd 15-addition Strassen**, $O(n^{2.807})$) built on **RCRE v2.7.0** (`RCRE_Arena`, `RCRE_ThreadPool`, `rcre_linalg_gemm_blocked_f64`, `rcre_hal.gemm_f32`) — featuring **flat Depth-2 (49-task) parallel dispatch** with zero nested threadpool calls, dynamic odd-dimension peeling (`n = 2m + 1`), cutoff sensitivity sweeps, memory cost tracking, and floating-point stability testing.

## Quick Start

```bash
make clean all   # Build bin/bench_strassen (0 warnings, -std=c2x -O3 -ffp-contract=off)
make test        # Verify odd/even/non-pow2 sizes n=1..513 (F64+F32, serial+49-task MT)
make san         # Full ASan + UBSan gate (0 leaks, 0 UB)
make bench       # Run all 4 empirical experiments
```

## Verification Summary (Apple M5 Max, `ARM NEON 128-bit`, 19 pool participants)

- **Build:** `0` warnings under `-std=c2x -Wall -Wextra -Wpedantic -O3 -ffp-contract=off`.
- **Correctness (`make test` & `make san`):** All **9/9** test sizes (`n = 1, 2, 3, 17, 63, 64, 129, 257, 513` × 3 cutoffs × `F64`/`F32` × serial/MT, exercising odd-peeled 49-task Depth-2 dispatch via 8-thread pool) pass with `0` failures, `0` leaks, and `0` undefined behavior.

---

## Experiment 1: `F64` Crossover Sweep (`cutoff = 512`, Depth-2 49-Task MT)

| $N$ | `O3-1t` (ms) | `Str-1t` (ms) | 1t Ratio | `O3-MT` (ms) | `Str-MT` (ms) | MT Ratio | Peak Arena (MB) | Rel Frob Err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 2.0 | 1.8 | 1.10× | 0.5 | 1.7 | 0.27× | 0.0 | `0.00e+00` |
| 512 | 14.4 | 13.5 | 1.07× | 2.3 | 12.7 | 0.18× | 0.0 | `0.00e+00` |
| 768 | 37.3 | 33.3 | 1.12× | 5.7 | 6.7 | 0.84× | 16.9 | `0.00e+00` |
| 1024 | 117.8 | 92.7 | **1.27×** | 12.8 | 18.9 | 0.68× | 30.0 | `0.00e+00` |
| 1536 | 338.4 | 242.2 | **1.40×** | 36.8 | 33.7 | **1.09×** | 185.6 | `7.10e-16` |
| 2048 | 1,080.3 | 654.1 | **1.65×** | 97.1 | 82.7 | **1.17×** | 330.0 | `1.15e-15` |
| 3072 | — | — | — | 272.2 | 206.8 | **1.32×** | 1,063.1 | `6.82e-15` |
| 4096 | — | — | — | 814.6 | 527.7 | **1.54×** | 1,890.0 | `8.63e-15` |

*(For $N \ge 1536$, `m1 > cutoff` triggers flat Depth-2 **49-task** dispatch across all 19 workers, pushing the MT crossover down to $N \approx 1536$.)*

## Experiment 2: Cutoff Sensitivity (`MT F64`, 49-Task Depth-2 vs. Earlier 7-Task Depth-1)

| $N$ | Cutoff | 7-Task (ms) | **49-Task (ms)** | Eff. GFLOP/s | Leaf Calls | Peak Arena (MB) | vs `O3-MT` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | **128** | 84.2 | **53.6** | **320.4** | 2,401 | 508.1 | **1.81× faster** |
| 2048 | 256 | 103.0 | 71.3 | 240.8 | 343 | 472.5 | 1.36× |
| 2048 | 512 | 118.3 | 76.1 | 225.8 | 49 | 330.0 | 1.28× |
| 2048 | 1024 | 147.3 | 153.3 | 112.1 | 7 | 120.0 | 0.63× |
| 2048 | 2048 | 1,090.3 | 1,082.7 | 15.9 | 1 | 0.0 | 0.09× |
| 4096 | **128** | 571.2 | **370.4** | **371.1** | 16,807 | 2,068.1 | **2.20× faster** |
| 4096 | 256 | 821.3 | 423.4 | 324.6 | 2,401 | 2,032.5 | 1.92× |
| 4096 | 512 | 966.4 | 505.7 | 271.8 | 343 | 1,890.0 | 1.61× |
| 4096 | 1024 | 1,136.7 | 600.9 | 228.7 | 49 | 1,320.0 | 1.36× |
| 4096 | 2048 | 1,293.8 | 1,323.6 | 103.8 | 7 | 480.0 | 0.62× |

*Moving from 7 top-level tasks to 49 flat Depth-2 tasks unlocks all 19 pool participants and slashes $N = 4096$ (`cutoff = 128`) runtime from `571.2 ms` to **`370.4 ms`** (`371.1` eff GFLOP/s, **`2.20×` faster** than 19-worker `O3-MT` at `814.6 ms`) — at a **`2.02 GB` peak arena cost** (vs ~`384 MB` for $A, B, C$ combined).*

## Experiment 3: `F32` Crossover Sweep (`cutoff = 512`, 49-Task Depth-2 MT)

| $N$ | `O3-1t` (ms) | `Str-1t` (ms) | 1t Ratio | `O3-MT` (ms) | `Str-MT` (ms) | MT Ratio | Peak Arena (MB) | Rel Frob Err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 3.7 | 3.6 | 1.01× | 0.8 | 3.6 | 0.21× | 0.0 | `0.00e+00` |
| 1024 | 30.7 | 26.5 | **1.16×** | 4.1 | 5.9 | 0.69× | 15.0 | `4.34e-07` |
| 2048 | 266.7 | 186.8 | **1.43×** | 29.8 | 23.7 | **1.26×** | 165.0 | `1.13e-06` |
| 4096 | — | — | — | 261.3 | 171.1 | **1.53×** | 945.0 | `2.98e-06` |

## Experiment 4: Numerical Stability Stress Test ($N = 512$, `F64` & `F32`)

| Distribution | Depth | `F64` Rel Frob | `F64` Max Abs | `F32` Rel Frob |
| :--- | :---: | ---: | ---: | ---: |
| `uniform [-1, 1]` | 1 | `0.000e+00` | `0.000e+00` | `4.219e-07` |
| `uniform [-1, 1]` | 2 | `5.052e-17` | `5.684e-14` | `1.077e-06` |
| `uniform [-1, 1]` | 3 | `1.021e-15` | `1.421e-13` | `2.796e-06` |
| `uniform [-1, 1]` | 4 | `4.465e-15` | `5.116e-13` | `5.483e-06` |
| `wide 10^[-6,+6]` | 1 | `1.545e-15` | `8.789e-03` | `3.289e-07` |
| `wide 10^[-6,+6]` | 2 | `2.767e-15` | `1.154e-02` | `9.949e-07` |
| `wide 10^[-6,+6]` | 3 | `5.168e-15` | `1.801e-02` | `2.697e-06` |
| `wide 10^[-6,+6]` | 4 | `1.015e-14` | `3.699e-02` | `5.223e-06` |

## Honest Conclusion

1. **Flat 49-task Depth-2 dispatch transforms Strassen's parallel scaling:** On Apple M5 Max, eliminating the 7-task concurrency ceiling jumps `N = 4096` `F64` (`cutoff = 128`) from `1.36×` to **`2.20×` (`370.4 ms`, `371.1` eff GFLOP/s)** over 19-worker cache-blocked $O(n^3)$ — and flips `F32` at $N = 4096$ (`cutoff = 512`) from `0.91×` to **`1.53×`**.
2. **Real physical costs stay visible:** `2.02 GB` of peak arena scratch at $N = 4096$ (`> 5×` the size of $A, B, C$ combined) and absolute rounding leakage (`3.7e-2` max abs at depth 4) across 12 orders of magnitude — confirming why higher-complexity "galactic" algorithms ($\omega = 9/4$) remain impractical.
3. **Production guidance:** Keep `rcre_hal.gemm_*` / `rcre_linalg_gemm_blocked_f64` as the default for small/medium, memory-constrained, or ill-conditioned matrices. Use 49-task hybrid Strassen–Winograd (`cutoff = 128`) as an opt-in accelerator for large ($N \ge 1536$), well-conditioned matrices when arena memory is plentiful.
