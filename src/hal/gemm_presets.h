/**
 * @file gemm_presets.h
 * @brief Static per-architecture BLIS GEMM tile presets (generated offline).
 *
 * Generated and validated by `tools/autotune_gemm.py` (never autotuned at
 * runtime inside librcre or dist/rcre.h). Architectures without an explicit
 * preset — or builds defining `-DRCRE_BLIS_FORCE_CACHE_MODEL` — fall back to
 * the analytical L1D/L2/L3 cache-size model in `gemm_blis.h` driven by
 * `rcre_cpu_get_topology()`.
 */

#ifndef RCRE_GEMM_PRESETS_H
#define RCRE_GEMM_PRESETS_H

#if !defined(RCRE_BLIS_FORCE_CACHE_MODEL)

#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
  /* Apple M5 Max (arm64_neon, clang 21.0.0) — L1D=128K L2=16M L3=0 line=128
   * Measured (512/1024 avg): F32 115.91 GF/s, F64 61.20 GF/s */
  #ifndef RCRE_BLIS_PRESET_F32_MC
  #define RCRE_BLIS_PRESET_F32_MC 192U
  #endif
  #ifndef RCRE_BLIS_PRESET_F32_NC
  #define RCRE_BLIS_PRESET_F32_NC 288U
  #endif
  #ifndef RCRE_BLIS_PRESET_F32_KC
  #define RCRE_BLIS_PRESET_F32_KC 512U
  #endif

  #ifndef RCRE_BLIS_PRESET_F64_MC
  #define RCRE_BLIS_PRESET_F64_MC 96U
  #endif
  #ifndef RCRE_BLIS_PRESET_F64_NC
  #define RCRE_BLIS_PRESET_F64_NC 192U
  #endif
  #ifndef RCRE_BLIS_PRESET_F64_KC
  #define RCRE_BLIS_PRESET_F64_KC 256U
  #endif
#elif (defined(__x86_64__) || defined(_M_X64)) && !defined(__AVX512F__)
  /* AMD Ryzen Threadripper 2950X (x86_64_avx2, gcc 15.2.0) — L1D=32K L2=512K L3=8M line=64
   * Measured (512/1024 avg): F32 62.47 GF/s, F64 29.95 GF/s */
  #ifndef RCRE_BLIS_PRESET_F32_MC
  #define RCRE_BLIS_PRESET_F32_MC 240U
  #endif
  #ifndef RCRE_BLIS_PRESET_F32_NC
  #define RCRE_BLIS_PRESET_F32_NC 288U
  #endif
  #ifndef RCRE_BLIS_PRESET_F32_KC
  #define RCRE_BLIS_PRESET_F32_KC 512U
  #endif

  #ifndef RCRE_BLIS_PRESET_F64_MC
  #define RCRE_BLIS_PRESET_F64_MC 96U
  #endif
  #ifndef RCRE_BLIS_PRESET_F64_NC
  #define RCRE_BLIS_PRESET_F64_NC 192U
  #endif
  #ifndef RCRE_BLIS_PRESET_F64_KC
  #define RCRE_BLIS_PRESET_F64_KC 256U
  #endif
#endif

#endif /* !RCRE_BLIS_FORCE_CACHE_MODEL */

#endif /* RCRE_GEMM_PRESETS_H */
