/**
 * @file rcre_strassen.h
 * @brief Hybrid Strassen-Winograd GEMM (15-addition schedule) & Crossover Benchmark.
 *
 * Built on RCRE v2.7.0 (RCRE_Arena scoped rewinds, RCRE_ThreadPool, HAL GEMM).
 * Computes C = A * B (row-major square n x n) with odd-dimension dynamic peeling,
 * dropping into RCRE's cache-blocked O(n^3) HAL kernels once n <= cutoff.
 */

#ifndef RCRE_STRASSEN_H
#define RCRE_STRASSEN_H

#include "rcre.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RCRE_StrassenStats {
    size_t leaf_calls;
    size_t peak_arena_bytes;
    size_t max_depth_reached;
} RCRE_StrassenStats;

/** Returns a safe arena byte capacity for running Strassen-Winograd on n x n. */
RCRE_NODISCARD size_t rcre_strassen_arena_estimate(size_t n, size_t elem_size, size_t cutoff);

/**
 * @brief Serial hybrid Strassen-Winograd F64 matrix multiply: C = A * B.
 *        Uses dynamic odd-dimension peeling (n = 2m + 1) and scoped RCRE_Arena scratch.
 *        Falls back to rcre_linalg_gemm_blocked_f64 when n <= cutoff.
 */
RCRE_NODISCARD int rcre_strassen_gemm_f64(size_t n,
                                          const double* A, size_t lda,
                                          const double* B, size_t ldb,
                                          double* C, size_t ldc,
                                          size_t cutoff,
                                          RCRE_Arena* arena,
                                          RCRE_StrassenStats* stats);

/**
 * @brief Multi-threaded top-level hybrid Strassen-Winograd F64: dispatches the
 *        7 Winograd sub-products P1..P7 in parallel over RCRE_ThreadPool using
 *        per-task private arenas.
 */
RCRE_NODISCARD int rcre_strassen_gemm_f64_mt(RCRE_ThreadPool* pool,
                                             size_t n,
                                             const double* A, size_t lda,
                                             const double* B, size_t ldb,
                                             double* C, size_t ldc,
                                             size_t cutoff,
                                             RCRE_StrassenStats* stats);

/**
 * @brief Serial hybrid Strassen-Winograd F32 matrix multiply: C = A * B.
 *        Falls back to rcre_hal.gemm_f32 when n <= cutoff.
 */
RCRE_NODISCARD int rcre_strassen_gemm_f32(size_t n,
                                          const float* A, size_t lda,
                                          const float* B, size_t ldb,
                                          float* C, size_t ldc,
                                          size_t cutoff,
                                          RCRE_Arena* arena,
                                          RCRE_StrassenStats* stats);

/**
 * @brief Multi-threaded top-level hybrid Strassen-Winograd F32.
 */
RCRE_NODISCARD int rcre_strassen_gemm_f32_mt(RCRE_ThreadPool* pool,
                                             size_t n,
                                             const float* A, size_t lda,
                                             const float* B, size_t ldb,
                                             float* C, size_t ldc,
                                             size_t cutoff,
                                             RCRE_StrassenStats* stats);

/**
 * @brief Fair row-slab multi-threaded O(n^3) baseline using rcre_linalg_gemm_blocked_f64.
 */
void rcre_baseline_gemm_f64_mt(RCRE_ThreadPool* pool,
                               size_t n,
                               const double* A, size_t lda,
                               const double* B, size_t ldb,
                               double* C, size_t ldc);

/**
 * @brief Fair row-slab multi-threaded O(n^3) baseline using rcre_hal.gemm_f32.
 */
void rcre_baseline_gemm_f32_mt(RCRE_ThreadPool* pool,
                               size_t n,
                               const float* A, size_t lda,
                               const float* B, size_t ldb,
                               float* C, size_t ldc);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_STRASSEN_H */
