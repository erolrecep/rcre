/**
 * @file gemm_blis.h
 * @brief Shared BLIS-style Packing & 5-Loop Macro-Kernel Driver (Internal)
 *
 * Header-only internal module included by HAL kernel backends (NEON, AVX2,
 * AVX-512). All helpers are uniquely prefixed `rcre_blis_*` so single-header
 * amalgamation (`scripts/amalgamate.py`) stays collision-free.
 *
 * Design invariants:
 *  - Zero malloc: uses caller-supplied RCRE_Arena* scratch (restored via
 *    rcre_arena_temp_end) for L2-sized panels, falling back transparently to
 *    a bounded 64-byte-aligned stack buffer (<= 60 KB hosted, <= 24 KB
 *    freestanding).
 *  - Zero NaN leakage when beta == 0: C is never read on beta == 0 paths.
 *  - Deterministic: tiny/packed dispatch thresholds depend solely on (M,N,K).
 */

#ifndef RCRE_GEMM_BLIS_H
#define RCRE_GEMM_BLIS_H

#include "rcre.h"
#include "gemm_presets.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

typedef void (*rcre_blis_ukernel_f32_fn)(
    size_t kc, float alpha,
    const float* restrict packA, const float* restrict packB,
    float beta, float* restrict C, size_t ldc);

typedef void (*rcre_blis_ukernel_f64_fn)(
    size_t kc, double alpha,
    const double* restrict packA, const double* restrict packB,
    double beta, double* restrict C, size_t ldc);

/* Deterministic threshold for skipping panel packing overhead */
#define RCRE_BLIS_TINY_OPS 4096ULL

/* Maximum MR*NR supported by edge-tile stack staging buffer */
#define RCRE_BLIS_MAX_TMP_F32 384U  /* >= 12 * 32 (AVX-512) */
#define RCRE_BLIS_MAX_TMP_F64 128U  /* >=  8 * 16 (AVX-512) */

#ifdef RCRE_FREESTANDING
  #define RCRE_BLIS_STACK_F32_CAP 5120U  /* 20 KB */
  #define RCRE_BLIS_STACK_F32_MC  24U
  #define RCRE_BLIS_STACK_F32_NC  36U
  #define RCRE_BLIS_STACK_F32_KC  64U
  #define RCRE_BLIS_STACK_F64_CAP 3072U  /* 24 KB */
  #define RCRE_BLIS_STACK_F64_MC  24U
  #define RCRE_BLIS_STACK_F64_NC  24U
  #define RCRE_BLIS_STACK_F64_KC  64U
#else
  #define RCRE_BLIS_STACK_F32_CAP 15360U /* 60 KB */
  #define RCRE_BLIS_STACK_F32_MC  48U
  #define RCRE_BLIS_STACK_F32_NC  72U
  #define RCRE_BLIS_STACK_F32_KC  128U
  #define RCRE_BLIS_STACK_F64_CAP 7680U  /* 60 KB */
  #define RCRE_BLIS_STACK_F64_MC  32U
  #define RCRE_BLIS_STACK_F64_NC  48U
  #define RCRE_BLIS_STACK_F64_KC  96U
#endif

static inline size_t rcre_blis_min_sz(size_t a, size_t b) {
    return (a < b) ? a : b;
}

static inline size_t rcre_blis_round_down(size_t v, size_t mult) {
    if (mult == 0) return v;
    return (v / mult) * mult;
}

static inline size_t rcre_blis_clamp_sz(size_t v, size_t lo, size_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline void rcre_blis_select_tiles(size_t elem_size, size_t MR, size_t NR,
                                          size_t* out_mc, size_t* out_nc, size_t* out_kc) {
    RCRE_CpuTopology topo = rcre_cpu_get_topology();
    size_t l1d = topo.l1d_bytes ? (size_t)topo.l1d_bytes : 32768U;
    size_t l2  = topo.l2_bytes  ? (size_t)topo.l2_bytes  : 262144U;
    size_t l3  = topo.l3_bytes  ? (size_t)topo.l3_bytes  : l2;

    size_t kc_raw = (l1d / 2U) / ((MR + NR) * elem_size);
    size_t kc_lo  = (elem_size == 4U) ? 128U : 96U;
    size_t kc_hi  = (elem_size == 4U) ? 512U : 384U;
    size_t kc = rcre_blis_clamp_sz(rcre_blis_round_down(kc_raw, 16U), kc_lo, kc_hi);

    size_t l2_budget = rcre_blis_min_sz(l2 / 4U, 512U * 1024U);
    size_t mc_raw = l2_budget / (kc * elem_size);
    size_t mc = rcre_blis_clamp_sz(rcre_blis_round_down(mc_raw, MR), MR * 8U, MR * 48U);

    size_t l3_budget = rcre_blis_min_sz(l3 / 4U, 2048U * 1024U);
    size_t nc_raw = l3_budget / (kc * elem_size);
    size_t nc = rcre_blis_clamp_sz(rcre_blis_round_down(nc_raw, NR), NR * 8U, NR * 64U);

#if !defined(RCRE_BLIS_FORCE_CACHE_MODEL)
    if (elem_size == 4U) {
#if defined(RCRE_BLIS_PRESET_F32_MC) && defined(RCRE_BLIS_PRESET_F32_NC) && defined(RCRE_BLIS_PRESET_F32_KC)
        mc = rcre_blis_round_down((size_t)(RCRE_BLIS_PRESET_F32_MC), MR);
        nc = rcre_blis_round_down((size_t)(RCRE_BLIS_PRESET_F32_NC), NR);
        kc = (size_t)(RCRE_BLIS_PRESET_F32_KC);
#endif
    } else if (elem_size == 8U) {
#if defined(RCRE_BLIS_PRESET_F64_MC) && defined(RCRE_BLIS_PRESET_F64_NC) && defined(RCRE_BLIS_PRESET_F64_KC)
        mc = rcre_blis_round_down((size_t)(RCRE_BLIS_PRESET_F64_MC), MR);
        nc = rcre_blis_round_down((size_t)(RCRE_BLIS_PRESET_F64_NC), NR);
        kc = (size_t)(RCRE_BLIS_PRESET_F64_KC);
#endif
    }
#endif

    if (mc == 0) mc = MR;
    if (nc == 0) nc = NR;
    if (kc == 0) kc = 64U;
    *out_mc = mc;
    *out_nc = nc;
    *out_kc = kc;
}

/* Overflow-safe tiny-problem check: M * N * K <= RCRE_BLIS_TINY_OPS */
static inline bool rcre_blis_is_tiny(size_t M, size_t N, size_t K) {
    if (M > RCRE_BLIS_TINY_OPS || N > RCRE_BLIS_TINY_OPS || K > RCRE_BLIS_TINY_OPS) {
        return false;
    }
    uint64_t mn = (uint64_t)M * (uint64_t)N;
    if (mn > RCRE_BLIS_TINY_OPS) return false;
    return (mn * (uint64_t)K) <= RCRE_BLIS_TINY_OPS;
}

/* ---- C scaling helpers (NaN-safe for beta == 0) ------------------------- */

static inline void rcre_blis_scale_c_f32(size_t M, size_t N, float beta,
                                         float* restrict C, size_t ldc) {
    if (beta == 1.0f) return;
    if (beta == 0.0f) {
        for (size_t i = 0; i < M; ++i) {
            float* row = C + i * ldc;
            for (size_t j = 0; j < N; ++j) row[j] = 0.0f;
        }
    } else {
        for (size_t i = 0; i < M; ++i) {
            float* row = C + i * ldc;
            for (size_t j = 0; j < N; ++j) row[j] *= beta;
        }
    }
}

static inline void rcre_blis_scale_c_f64(size_t M, size_t N, double beta,
                                         double* restrict C, size_t ldc) {
    if (beta == 1.0) return;
    if (beta == 0.0) {
        for (size_t i = 0; i < M; ++i) {
            double* row = C + i * ldc;
            for (size_t j = 0; j < N; ++j) row[j] = 0.0;
        }
    } else {
        for (size_t i = 0; i < M; ++i) {
            double* row = C + i * ldc;
            for (size_t j = 0; j < N; ++j) row[j] *= beta;
        }
    }
}

/* ---- Direct tiny GEMM (handles all 4 transpose modes, no packing) ------- */

static inline void rcre_blis_tiny_gemm_f32(bool transA, bool transB,
                                           size_t M, size_t N, size_t K, float alpha,
                                           const float* A, size_t lda,
                                           const float* B, size_t ldb,
                                           float beta, float* C, size_t ldc) {
    if (!transA && !transB) {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    acc += A[i * lda + k] * B[k * ldb + j];
                }
                C[i * ldc + j] = (beta == 0.0f) ? (alpha * acc)
                                                : (beta * C[i * ldc + j] + alpha * acc);
            }
        }
    } else if (!transA && transB) {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    acc += A[i * lda + k] * B[j * ldb + k];
                }
                C[i * ldc + j] = (beta == 0.0f) ? (alpha * acc)
                                                : (beta * C[i * ldc + j] + alpha * acc);
            }
        }
    } else if (transA && !transB) {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    acc += A[k * lda + i] * B[k * ldb + j];
                }
                C[i * ldc + j] = (beta == 0.0f) ? (alpha * acc)
                                                : (beta * C[i * ldc + j] + alpha * acc);
            }
        }
    } else {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    acc += A[k * lda + i] * B[j * ldb + k];
                }
                C[i * ldc + j] = (beta == 0.0f) ? (alpha * acc)
                                                : (beta * C[i * ldc + j] + alpha * acc);
            }
        }
    }
}

static inline void rcre_blis_tiny_gemm_f64(bool transA, bool transB,
                                           size_t M, size_t N, size_t K, double alpha,
                                           const double* A, size_t lda,
                                           const double* B, size_t ldb,
                                           double beta, double* C, size_t ldc) {
    if (!transA && !transB) {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                double acc = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    acc += A[i * lda + k] * B[k * ldb + j];
                }
                C[i * ldc + j] = (beta == 0.0) ? (alpha * acc)
                                               : (beta * C[i * ldc + j] + alpha * acc);
            }
        }
    } else if (!transA && transB) {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                double acc = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    acc += A[i * lda + k] * B[j * ldb + k];
                }
                C[i * ldc + j] = (beta == 0.0) ? (alpha * acc)
                                               : (beta * C[i * ldc + j] + alpha * acc);
            }
        }
    } else if (transA && !transB) {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                double acc = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    acc += A[k * lda + i] * B[k * ldb + j];
                }
                C[i * ldc + j] = (beta == 0.0) ? (alpha * acc)
                                               : (beta * C[i * ldc + j] + alpha * acc);
            }
        }
    } else {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                double acc = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    acc += A[k * lda + i] * B[j * ldb + k];
                }
                C[i * ldc + j] = (beta == 0.0) ? (alpha * acc)
                                               : (beta * C[i * ldc + j] + alpha * acc);
            }
        }
    }
}

/* ---- Micro-panel packing helpers (zero-padded tails) -------------------- */

static inline void rcre_blis_pack_a_f32(bool transA, size_t mc, size_t kc,
                                        const float* restrict A, size_t lda,
                                        float* restrict packA, size_t MR) {
    for (size_t ir = 0; ir < mc; ir += MR) {
        size_t mr = rcre_blis_min_sz(MR, mc - ir);
        float* dst = packA + ir * kc;
        if (mr == MR) {
            if (!transA) {
                for (size_t k = 0; k < kc; ++k) {
                    float* d = dst + k * MR;
                    for (size_t r = 0; r < MR; ++r) {
                        d[r] = A[(ir + r) * lda + k];
                    }
                }
            } else {
                for (size_t k = 0; k < kc; ++k) {
                    float* d = dst + k * MR;
                    const float* s = A + k * lda + ir;
                    for (size_t r = 0; r < MR; ++r) {
                        d[r] = s[r];
                    }
                }
            }
        } else {
            for (size_t k = 0; k < kc; ++k) {
                float* d = dst + k * MR;
                size_t r = 0;
                if (!transA) {
                    for (; r < mr; ++r) d[r] = A[(ir + r) * lda + k];
                } else {
                    const float* s = A + k * lda + ir;
                    for (; r < mr; ++r) d[r] = s[r];
                }
                for (; r < MR; ++r) d[r] = 0.0f;
            }
        }
    }
}

static inline void rcre_blis_pack_b_f32(bool transB, size_t kc, size_t nc,
                                        const float* restrict B, size_t ldb,
                                        float* restrict packB, size_t NR) {
    for (size_t jr = 0; jr < nc; jr += NR) {
        size_t nr = rcre_blis_min_sz(NR, nc - jr);
        float* dst = packB + jr * kc;
        if (nr == NR) {
            if (!transB) {
                for (size_t k = 0; k < kc; ++k) {
                    float* d = dst + k * NR;
                    const float* s = B + k * ldb + jr;
                    for (size_t c = 0; c < NR; ++c) {
                        d[c] = s[c];
                    }
                }
            } else {
                for (size_t k = 0; k < kc; ++k) {
                    float* d = dst + k * NR;
                    for (size_t c = 0; c < NR; ++c) {
                        d[c] = B[(jr + c) * ldb + k];
                    }
                }
            }
        } else {
            for (size_t k = 0; k < kc; ++k) {
                float* d = dst + k * NR;
                size_t c = 0;
                if (!transB) {
                    const float* s = B + k * ldb + jr;
                    for (; c < nr; ++c) d[c] = s[c];
                } else {
                    for (; c < nr; ++c) d[c] = B[(jr + c) * ldb + k];
                }
                for (; c < NR; ++c) d[c] = 0.0f;
            }
        }
    }
}

static inline void rcre_blis_pack_a_f64(bool transA, size_t mc, size_t kc,
                                        const double* restrict A, size_t lda,
                                        double* restrict packA, size_t MR) {
    for (size_t ir = 0; ir < mc; ir += MR) {
        size_t mr = rcre_blis_min_sz(MR, mc - ir);
        double* dst = packA + ir * kc;
        if (mr == MR) {
            if (!transA) {
                for (size_t k = 0; k < kc; ++k) {
                    double* d = dst + k * MR;
                    for (size_t r = 0; r < MR; ++r) {
                        d[r] = A[(ir + r) * lda + k];
                    }
                }
            } else {
                for (size_t k = 0; k < kc; ++k) {
                    double* d = dst + k * MR;
                    const double* s = A + k * lda + ir;
                    for (size_t r = 0; r < MR; ++r) {
                        d[r] = s[r];
                    }
                }
            }
        } else {
            for (size_t k = 0; k < kc; ++k) {
                double* d = dst + k * MR;
                size_t r = 0;
                if (!transA) {
                    for (; r < mr; ++r) d[r] = A[(ir + r) * lda + k];
                } else {
                    const double* s = A + k * lda + ir;
                    for (; r < mr; ++r) d[r] = s[r];
                }
                for (; r < MR; ++r) d[r] = 0.0;
            }
        }
    }
}

static inline void rcre_blis_pack_b_f64(bool transB, size_t kc, size_t nc,
                                        const double* restrict B, size_t ldb,
                                        double* restrict packB, size_t NR) {
    for (size_t jr = 0; jr < nc; jr += NR) {
        size_t nr = rcre_blis_min_sz(NR, nc - jr);
        double* dst = packB + jr * kc;
        if (nr == NR) {
            if (!transB) {
                for (size_t k = 0; k < kc; ++k) {
                    double* d = dst + k * NR;
                    const double* s = B + k * ldb + jr;
                    for (size_t c = 0; c < NR; ++c) {
                        d[c] = s[c];
                    }
                }
            } else {
                for (size_t k = 0; k < kc; ++k) {
                    double* d = dst + k * NR;
                    for (size_t c = 0; c < NR; ++c) {
                        d[c] = B[(jr + c) * ldb + k];
                    }
                }
            }
        } else {
            for (size_t k = 0; k < kc; ++k) {
                double* d = dst + k * NR;
                size_t c = 0;
                if (!transB) {
                    const double* s = B + k * ldb + jr;
                    for (; c < nr; ++c) d[c] = s[c];
                } else {
                    for (; c < nr; ++c) d[c] = B[(jr + c) * ldb + k];
                }
                for (; c < NR; ++c) d[c] = 0.0;
            }
        }
    }
}

/* ---- 5-loop BLIS macro-kernel drivers ----------------------------------- */

static inline void rcre_blis_gemm_f32_driver(
    bool transA, bool transB,
    size_t M, size_t N, size_t K, float alpha,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float beta, float* C, size_t ldc,
    RCRE_Arena* scratch,
    rcre_blis_ukernel_f32_fn ukernel,
    size_t MR, size_t NR)
{
    if (M == 0 || N == 0) return;
    if (K == 0 || alpha == 0.0f) {
        rcre_blis_scale_c_f32(M, N, beta, C, ldc);
        return;
    }
    if (rcre_blis_is_tiny(M, N, K)) {
        rcre_blis_tiny_gemm_f32(transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    _Alignas(64) float stack_buf[RCRE_BLIS_STACK_F32_CAP];
    _Alignas(64) float c_tmp[RCRE_BLIS_MAX_TMP_F32];

    size_t MC = (RCRE_BLIS_STACK_F32_MC / MR) * MR;
    size_t NC = (RCRE_BLIS_STACK_F32_NC / NR) * NR;
    size_t KC = RCRE_BLIS_STACK_F32_KC;
    if (MC == 0) MC = MR;
    if (NC == 0) NC = NR;

    float* packA = stack_buf;
    float* packB = stack_buf + MC * KC;

    bool used_arena = false;
    RCRE_ArenaTemp tmp = { nullptr, 0 };
    if (scratch != nullptr && scratch->buffer != nullptr && scratch->capacity >= scratch->offset) {
        size_t mc_a = 0, nc_a = 0, kc_a = 0;
        rcre_blis_select_tiles(sizeof(float), MR, NR, &mc_a, &nc_a, &kc_a);
        size_t rem = scratch->capacity - scratch->offset;
        size_t pad = 128U; /* up to two 64B alignments */
        while (rem < (mc_a * kc_a + kc_a * nc_a) * sizeof(float) + pad && nc_a > NR) {
            nc_a = (nc_a > 2U * NR) ? rcre_blis_round_down(nc_a / 2U, NR) : NR;
        }
        while (rem < (mc_a * kc_a + kc_a * nc_a) * sizeof(float) + pad && mc_a > MR) {
            mc_a = (mc_a > 2U * MR) ? rcre_blis_round_down(mc_a / 2U, MR) : MR;
        }
        if (rem >= (mc_a * kc_a + kc_a * nc_a) * sizeof(float) + pad) {
            tmp = rcre_arena_temp_begin(scratch);
            float* a_ptr = (float*)rcre_arena_alloc(scratch, mc_a * kc_a * sizeof(float), 64);
            float* b_ptr = (a_ptr != nullptr)
                ? (float*)rcre_arena_alloc(scratch, kc_a * nc_a * sizeof(float), 64)
                : nullptr;
            if (a_ptr != nullptr && b_ptr != nullptr) {
                packA = a_ptr;
                packB = b_ptr;
                MC = mc_a;
                NC = nc_a;
                KC = kc_a;
                used_arena = true;
            } else {
                rcre_arena_temp_end(tmp);
            }
        }
    }

    for (size_t jc = 0; jc < N; jc += NC) {
        size_t nc = rcre_blis_min_sz(NC, N - jc);
        for (size_t pc = 0; pc < K; pc += KC) {
            size_t kc = rcre_blis_min_sz(KC, K - pc);
            float beta_cur = (pc == 0) ? beta : 1.0f;

            const float* B_panel = transB ? (B + jc * ldb + pc) : (B + pc * ldb + jc);
            rcre_blis_pack_b_f32(transB, kc, nc, B_panel, ldb, packB, NR);

            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = rcre_blis_min_sz(MC, M - ic);
                const float* A_panel = transA ? (A + pc * lda + ic) : (A + ic * lda + pc);
                rcre_blis_pack_a_f32(transA, mc, kc, A_panel, lda, packA, MR);

                for (size_t jr = 0; jr < nc; jr += NR) {
                    size_t nr = rcre_blis_min_sz(NR, nc - jr);
                    const float* b_strip = packB + jr * kc;

                    for (size_t ir = 0; ir < mc; ir += MR) {
                        size_t mr = rcre_blis_min_sz(MR, mc - ir);
                        const float* a_strip = packA + ir * kc;
                        float* c_tile = C + (ic + ir) * ldc + (jc + jr);

                        if (mr == MR && nr == NR) {
                            ukernel(kc, alpha, a_strip, b_strip, beta_cur, c_tile, ldc);
                        } else {
                            ukernel(kc, alpha, a_strip, b_strip, 0.0f, c_tmp, NR);
                            if (beta_cur == 0.0f) {
                                for (size_t r = 0; r < mr; ++r) {
                                    for (size_t c = 0; c < nr; ++c) {
                                        c_tile[r * ldc + c] = c_tmp[r * NR + c];
                                    }
                                }
                            } else if (beta_cur == 1.0f) {
                                for (size_t r = 0; r < mr; ++r) {
                                    for (size_t c = 0; c < nr; ++c) {
                                        c_tile[r * ldc + c] += c_tmp[r * NR + c];
                                    }
                                }
                            } else {
                                for (size_t r = 0; r < mr; ++r) {
                                    for (size_t c = 0; c < nr; ++c) {
                                        c_tile[r * ldc + c] = beta_cur * c_tile[r * ldc + c] + c_tmp[r * NR + c];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (used_arena) {
        rcre_arena_temp_end(tmp);
    }
}

static inline void rcre_blis_gemm_f64_driver(
    bool transA, bool transB,
    size_t M, size_t N, size_t K, double alpha,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double beta, double* C, size_t ldc,
    RCRE_Arena* scratch,
    rcre_blis_ukernel_f64_fn ukernel,
    size_t MR, size_t NR)
{
    if (M == 0 || N == 0) return;
    if (K == 0 || alpha == 0.0) {
        rcre_blis_scale_c_f64(M, N, beta, C, ldc);
        return;
    }
    if (rcre_blis_is_tiny(M, N, K)) {
        rcre_blis_tiny_gemm_f64(transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    _Alignas(64) double stack_buf[RCRE_BLIS_STACK_F64_CAP];
    _Alignas(64) double c_tmp[RCRE_BLIS_MAX_TMP_F64];

    size_t MC = (RCRE_BLIS_STACK_F64_MC / MR) * MR;
    size_t NC = (RCRE_BLIS_STACK_F64_NC / NR) * NR;
    size_t KC = RCRE_BLIS_STACK_F64_KC;
    if (MC == 0) MC = MR;
    if (NC == 0) NC = NR;

    double* packA = stack_buf;
    double* packB = stack_buf + MC * KC;

    bool used_arena = false;
    RCRE_ArenaTemp tmp = { nullptr, 0 };
    if (scratch != nullptr && scratch->buffer != nullptr && scratch->capacity >= scratch->offset) {
        size_t mc_a = 0, nc_a = 0, kc_a = 0;
        rcre_blis_select_tiles(sizeof(double), MR, NR, &mc_a, &nc_a, &kc_a);
        size_t rem = scratch->capacity - scratch->offset;
        size_t pad = 128U;
        while (rem < (mc_a * kc_a + kc_a * nc_a) * sizeof(double) + pad && nc_a > NR) {
            nc_a = (nc_a > 2U * NR) ? rcre_blis_round_down(nc_a / 2U, NR) : NR;
        }
        while (rem < (mc_a * kc_a + kc_a * nc_a) * sizeof(double) + pad && mc_a > MR) {
            mc_a = (mc_a > 2U * MR) ? rcre_blis_round_down(mc_a / 2U, MR) : MR;
        }
        if (rem >= (mc_a * kc_a + kc_a * nc_a) * sizeof(double) + pad) {
            tmp = rcre_arena_temp_begin(scratch);
            double* a_ptr = (double*)rcre_arena_alloc(scratch, mc_a * kc_a * sizeof(double), 64);
            double* b_ptr = (a_ptr != nullptr)
                ? (double*)rcre_arena_alloc(scratch, kc_a * nc_a * sizeof(double), 64)
                : nullptr;
            if (a_ptr != nullptr && b_ptr != nullptr) {
                packA = a_ptr;
                packB = b_ptr;
                MC = mc_a;
                NC = nc_a;
                KC = kc_a;
                used_arena = true;
            } else {
                rcre_arena_temp_end(tmp);
            }
        }
    }

    for (size_t jc = 0; jc < N; jc += NC) {
        size_t nc = rcre_blis_min_sz(NC, N - jc);
        for (size_t pc = 0; pc < K; pc += KC) {
            size_t kc = rcre_blis_min_sz(KC, K - pc);
            double beta_cur = (pc == 0) ? beta : 1.0;

            const double* B_panel = transB ? (B + jc * ldb + pc) : (B + pc * ldb + jc);
            rcre_blis_pack_b_f64(transB, kc, nc, B_panel, ldb, packB, NR);

            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = rcre_blis_min_sz(MC, M - ic);
                const double* A_panel = transA ? (A + pc * lda + ic) : (A + ic * lda + pc);
                rcre_blis_pack_a_f64(transA, mc, kc, A_panel, lda, packA, MR);

                for (size_t jr = 0; jr < nc; jr += NR) {
                    size_t nr = rcre_blis_min_sz(NR, nc - jr);
                    const double* b_strip = packB + jr * kc;

                    for (size_t ir = 0; ir < mc; ir += MR) {
                        size_t mr = rcre_blis_min_sz(MR, mc - ir);
                        const double* a_strip = packA + ir * kc;
                        double* c_tile = C + (ic + ir) * ldc + (jc + jr);

                        if (mr == MR && nr == NR) {
                            ukernel(kc, alpha, a_strip, b_strip, beta_cur, c_tile, ldc);
                        } else {
                            ukernel(kc, alpha, a_strip, b_strip, 0.0, c_tmp, NR);
                            if (beta_cur == 0.0) {
                                for (size_t r = 0; r < mr; ++r) {
                                    for (size_t c = 0; c < nr; ++c) {
                                        c_tile[r * ldc + c] = c_tmp[r * NR + c];
                                    }
                                }
                            } else if (beta_cur == 1.0) {
                                for (size_t r = 0; r < mr; ++r) {
                                    for (size_t c = 0; c < nr; ++c) {
                                        c_tile[r * ldc + c] += c_tmp[r * NR + c];
                                    }
                                }
                            } else {
                                for (size_t r = 0; r < mr; ++r) {
                                    for (size_t c = 0; c < nr; ++c) {
                                        c_tile[r * ldc + c] = beta_cur * c_tile[r * ldc + c] + c_tmp[r * NR + c];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (used_arena) {
        rcre_arena_temp_end(tmp);
    }
}

#endif /* RCRE_GEMM_BLIS_H */
