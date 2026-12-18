/**
 * @file strassen.c
 * @brief Hybrid Strassen-Winograd 15-addition GEMM (F64 & F32) with dynamic
 *        odd-dimension peeling, scoped RCRE_Arena memory, and flat Depth-1 (7-task)
 *        / Depth-2 (49-task) RCRE_ThreadPool concurrency (zero nested pooling).
 */

#include "rcre_strassen.h"

#include <stdlib.h>
#include <string.h>

static void stats_update_arena(RCRE_StrassenStats* stats, const RCRE_Arena* arena) {
    if (!stats || !arena) return;
    if (arena->offset > stats->peak_arena_bytes) {
        stats->peak_arena_bytes = arena->offset;
    }
    if (arena->high_watermark > stats->peak_arena_bytes) {
        stats->peak_arena_bytes = arena->high_watermark;
    }
}

size_t rcre_strassen_arena_estimate(size_t n, size_t elem_size, size_t cutoff) {
    if (cutoff == 0) cutoff = 64;
    size_t total = 0;
    size_t cur = n;
    while (cur > cutoff) {
        size_t m = cur / 2;
        size_t q = m * m * elem_size + 64;
        total += 16 * q + 4096;
        cur = m;
    }
    return total + 65536;
}

/* ========================================================================= */
/* F64 Matrix Helpers                                                        */
/* ========================================================================= */

static void mat_add_f64(size_t m, const double* A, size_t lda,
                        const double* B, size_t ldb, double* C, size_t ldc) {
    for (size_t i = 0; i < m; ++i) {
        const double* ar = A + i * lda;
        const double* br = B + i * ldb;
        double* cr       = C + i * ldc;
        for (size_t j = 0; j < m; ++j) cr[j] = ar[j] + br[j];
    }
}

static void mat_sub_f64(size_t m, const double* A, size_t lda,
                        const double* B, size_t ldb, double* C, size_t ldc) {
    for (size_t i = 0; i < m; ++i) {
        const double* ar = A + i * lda;
        const double* br = B + i * ldb;
        double* cr       = C + i * ldc;
        for (size_t j = 0; j < m; ++j) cr[j] = ar[j] - br[j];
    }
}

static void odd_peel_fixup_f64(size_t n, size_t e,
                               const double* A, size_t lda,
                               const double* B, size_t ldb,
                               double* C, size_t ldc) {
    for (size_t i = 0; i < e; ++i) {
        double aie = A[i * lda + e];
        double* cr = C + i * ldc;
        const double* br = B + e * ldb;
        for (size_t j = 0; j < e; ++j) cr[j] += aie * br[j];
    }
    for (size_t i = 0; i < n; ++i) {
        const double* ar = A + i * lda;
        double sum = 0.0;
        for (size_t k = 0; k < n; ++k) sum += ar[k] * B[k * ldb + e];
        C[i * ldc + e] = sum;
    }
    double* clast = C + e * ldc;
    for (size_t j = 0; j < e; ++j) clast[j] = 0.0;
    for (size_t k = 0; k < n; ++k) {
        double aek = A[e * lda + k];
        const double* br = B + k * ldb;
        for (size_t j = 0; j < e; ++j) clast[j] += aek * br[j];
    }
}

static int strassen_rec_f64(size_t n,
                            const double* A, size_t lda,
                            const double* B, size_t ldb,
                            double* C, size_t ldc,
                            size_t cutoff, size_t depth,
                            RCRE_Arena* arena,
                            RCRE_StrassenStats* stats) {
    if (stats && depth > stats->max_depth_reached) stats->max_depth_reached = depth;
    if (n == 0) return RCRE_OK;
    if (n <= cutoff || n < 2) {
        if (stats) stats->leaf_calls++;
        rcre_linalg_gemm_blocked_f64(n, n, n, 1.0, A, lda, B, ldb, 0.0, C, ldc);
        return RCRE_OK;
    }

    const bool odd = (n & 1U) != 0U;
    const size_t e = odd ? (n - 1U) : n;
    const size_t m = e / 2U;
    const size_t q_bytes = m * m * sizeof(double);

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(arena);
    double* S1 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* S2 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* S3 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* S4 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* T1 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* T2 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* T3 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* T4 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* P1 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* P2 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* P3 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* P4 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* P5 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* P6 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    double* P7 = (double*)rcre_arena_alloc(arena, q_bytes, 64);
    if (!S1 || !S2 || !S3 || !S4 || !T1 || !T2 || !T3 || !T4 ||
        !P1 || !P2 || !P3 || !P4 || !P5 || !P6 || !P7) {
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    stats_update_arena(stats, arena);

    const double* A11 = A;
    const double* A12 = A + m;
    const double* A21 = A + m * lda;
    const double* A22 = A + m * lda + m;
    const double* B11 = B;
    const double* B12 = B + m;
    const double* B21 = B + m * ldb;
    const double* B22 = B + m * ldb + m;

    mat_add_f64(m, A21, lda, A22, lda, S1, m);
    mat_sub_f64(m, S1, m, A11, lda, S2, m);
    mat_sub_f64(m, A11, lda, A21, lda, S3, m);
    mat_sub_f64(m, A12, lda, S2, m, S4, m);

    mat_sub_f64(m, B12, ldb, B11, ldb, T1, m);
    mat_sub_f64(m, B22, ldb, T1, m, T2, m);
    mat_sub_f64(m, B22, ldb, B12, ldb, T3, m);
    mat_sub_f64(m, T2, m, B21, ldb, T4, m);

    int rc = RCRE_OK;
    if (rc == RCRE_OK) rc = strassen_rec_f64(m, A11, lda, B11, ldb, P1, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f64(m, A12, lda, B21, ldb, P2, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f64(m, S4,  m,   B22, ldb, P3, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f64(m, A22, lda, T4,  m,   P4, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f64(m, S1,  m,   T1,  m,   P5, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f64(m, S2,  m,   T2,  m,   P6, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f64(m, S3,  m,   T3,  m,   P7, m, cutoff, depth + 1, arena, stats);
    if (rc != RCRE_OK) {
        rcre_arena_temp_end(tmp);
        return rc;
    }

    double* C11 = C;
    double* C12 = C + m;
    double* C21 = C + m * ldc;
    double* C22 = C + m * ldc + m;

    mat_add_f64(m, P1, m, P2, m, C11, ldc);
    mat_add_f64(m, P1, m, P6, m, S1, m);
    mat_add_f64(m, S1, m, P7, m, S2, m);
    mat_add_f64(m, S1, m, P5, m, S3, m);
    mat_add_f64(m, S3, m, P3, m, C12, ldc);
    mat_sub_f64(m, S2, m, P4, m, C21, ldc);
    mat_add_f64(m, S2, m, P5, m, C22, ldc);

    stats_update_arena(stats, arena);
    rcre_arena_temp_end(tmp);

    if (odd) odd_peel_fixup_f64(n, e, A, lda, B, ldb, C, ldc);
    return RCRE_OK;
}

int rcre_strassen_gemm_f64(size_t n,
                           const double* A, size_t lda,
                           const double* B, size_t ldb,
                           double* C, size_t ldc,
                           size_t cutoff,
                           RCRE_Arena* arena,
                           RCRE_StrassenStats* stats) {
    if (!A || !B || !C || !arena) return RCRE_ERR_INVALID_ARG;
    if (stats) memset(stats, 0, sizeof(*stats));
    if (cutoff == 0) cutoff = 512;
    return strassen_rec_f64(n, A, lda, B, ldb, C, ldc, cutoff, 0, arena, stats);
}

/* Depth-1 (7-task) context */
typedef struct {
    size_t m;
    const double* A[7]; size_t lda[7];
    const double* B[7]; size_t ldb[7];
    double* P[7];
    size_t cutoff;
    size_t worker_arena_cap;
    int rc[7];
    RCRE_StrassenStats st[7];
} P7CtxF64;

static void p7_task_f64(void* arg, size_t i) {
    P7CtxF64* c = (P7CtxF64*)arg;
    RCRE_Arena* ar = rcre_arena_create(c->worker_arena_cap);
    if (!ar) { c->rc[i] = RCRE_ERR_OUT_OF_MEMORY; return; }
    memset(&c->st[i], 0, sizeof(c->st[i]));
    c->rc[i] = strassen_rec_f64(c->m, c->A[i], c->lda[i], c->B[i], c->ldb[i],
                                c->P[i], c->m, c->cutoff, 1, ar, &c->st[i]);
    rcre_arena_destroy(ar);
}

/* Depth-2 (49-task flat) context — saturates up to 49 cores with zero nested pooling */
typedef struct {
    size_t m1, e1, m2;
    bool odd1;
    const double* A1[7]; size_t lda1[7];
    const double* B1[7]; size_t ldb1[7];
    double* P1[7];
    double* S2[7][4];
    double* T2[7][4];
    double* P2[49];
    size_t cutoff;
    RCRE_Arena** worker_arenas;
    int rc[49];
    RCRE_StrassenStats st[49];
} P49CtxF64;

static void prep_lvl1_f64(void* arg, size_t i) {
    P49CtxF64* c = (P49CtxF64*)arg;
    const size_t m2 = c->m2;
    const size_t lda = c->lda1[i], ldb = c->ldb1[i];
    const double* A11 = c->A1[i];
    const double* A12 = A11 + m2;
    const double* A21 = A11 + m2 * lda;
    const double* A22 = A21 + m2;
    const double* B11 = c->B1[i];
    const double* B12 = B11 + m2;
    const double* B21 = B11 + m2 * ldb;
    const double* B22 = B21 + m2;

    mat_add_f64(m2, A21, lda, A22, lda, c->S2[i][0], m2);
    mat_sub_f64(m2, c->S2[i][0], m2, A11, lda, c->S2[i][1], m2);
    mat_sub_f64(m2, A11, lda, A21, lda, c->S2[i][2], m2);
    mat_sub_f64(m2, A12, lda, c->S2[i][1], m2, c->S2[i][3], m2);

    mat_sub_f64(m2, B12, ldb, B11, ldb, c->T2[i][0], m2);
    mat_sub_f64(m2, B22, ldb, c->T2[i][0], m2, c->T2[i][1], m2);
    mat_sub_f64(m2, B22, ldb, B12, ldb, c->T2[i][2], m2);
    mat_sub_f64(m2, c->T2[i][1], m2, B21, ldb, c->T2[i][3], m2);
}

static void p49_task_f64(void* arg, size_t task_id, size_t worker_id) {
    P49CtxF64* c = (P49CtxF64*)arg;
    const size_t i = task_id / 7U;
    const size_t j = task_id % 7U;
    const size_t m2 = c->m2;
    const size_t lda = c->lda1[i], ldb = c->ldb1[i];
    const double* A11 = c->A1[i];
    const double* A12 = A11 + m2;
    const double* A21 = A11 + m2 * lda;
    const double* A22 = A21 + m2;
    const double* B11 = c->B1[i];
    const double* B21 = B11 + m2 * ldb;
    const double* B22 = B21 + m2;

    const double* subA; size_t sub_lda;
    const double* subB; size_t sub_ldb;
    switch (j) {
    case 0: subA = A11;         sub_lda = lda; subB = B11;         sub_ldb = ldb; break;
    case 1: subA = A12;         sub_lda = lda; subB = B21;         sub_ldb = ldb; break;
    case 2: subA = c->S2[i][3]; sub_lda = m2;  subB = B22;         sub_ldb = ldb; break;
    case 3: subA = A22;         sub_lda = lda; subB = c->T2[i][3]; sub_ldb = m2;  break;
    case 4: subA = c->S2[i][0]; sub_lda = m2;  subB = c->T2[i][0]; sub_ldb = m2;  break;
    case 5: subA = c->S2[i][1]; sub_lda = m2;  subB = c->T2[i][1]; sub_ldb = m2;  break;
    default:subA = c->S2[i][2]; sub_lda = m2;  subB = c->T2[i][2]; sub_ldb = m2;  break;
    }

    RCRE_Arena* ar = c->worker_arenas[worker_id];
    rcre_arena_reset(ar);
    memset(&c->st[task_id], 0, sizeof(c->st[task_id]));
    c->rc[task_id] = strassen_rec_f64(m2, subA, sub_lda, subB, sub_ldb,
                                      c->P2[task_id], m2, c->cutoff, 2,
                                      ar, &c->st[task_id]);
}

static void combine_lvl1_f64(void* arg, size_t i) {
    P49CtxF64* c = (P49CtxF64*)arg;
    const size_t m1 = c->m1, m2 = c->m2;
    double* const* p = &c->P2[i * 7U];
    double* U2 = c->S2[i][0];
    double* U3 = c->S2[i][1];
    double* U4 = c->S2[i][2];
    double* C11 = c->P1[i];
    double* C12 = C11 + m2;
    double* C21 = C11 + m2 * m1;
    double* C22 = C21 + m2;

    mat_add_f64(m2, p[0], m2, p[1], m2, C11, m1);
    mat_add_f64(m2, p[0], m2, p[5], m2, U2, m2);
    mat_add_f64(m2, U2,   m2, p[6], m2, U3, m2);
    mat_add_f64(m2, U2,   m2, p[4], m2, U4, m2);
    mat_add_f64(m2, U4,   m2, p[2], m2, C12, m1);
    mat_sub_f64(m2, U3,   m2, p[3], m2, C21, m1);
    mat_add_f64(m2, U3,   m2, p[4], m2, C22, m1);
    if (c->odd1) {
        odd_peel_fixup_f64(m1, c->e1, c->A1[i], c->lda1[i], c->B1[i], c->ldb1[i], c->P1[i], m1);
    }
}

int rcre_strassen_gemm_f64_mt(RCRE_ThreadPool* pool,
                              size_t n,
                              const double* A, size_t lda,
                              const double* B, size_t ldb,
                              double* C, size_t ldc,
                              size_t cutoff,
                              RCRE_StrassenStats* stats) {
    if (!A || !B || !C) return RCRE_ERR_INVALID_ARG;
    if (stats) memset(stats, 0, sizeof(*stats));
    if (cutoff == 0) cutoff = 512;

    if (!pool || n <= cutoff || n < 2) {
        RCRE_Arena* ar = rcre_arena_create(rcre_strassen_arena_estimate(n, sizeof(double), cutoff));
        if (!ar) return RCRE_ERR_OUT_OF_MEMORY;
        int rc = rcre_strassen_gemm_f64(n, A, lda, B, ldb, C, ldc, cutoff, ar, stats);
        rcre_arena_destroy(ar);
        return rc;
    }

    const bool odd0 = (n & 1U) != 0U;
    const size_t e0 = odd0 ? (n - 1U) : n;
    const size_t m1 = e0 / 2U;
    const size_t q1_bytes = m1 * m1 * sizeof(double);

    const bool use_d2 = (m1 > cutoff && m1 >= 2 && rcre_threadpool_worker_count(pool) > 7);
    const bool odd1 = (m1 & 1U) != 0U;
    const size_t e1 = odd1 ? (m1 - 1U) : m1;
    const size_t m2 = e1 / 2U;
    const size_t q2_bytes = m2 * m2 * sizeof(double);

    size_t top_cap = 16 * (q1_bytes + 64) + 65536;
    if (use_d2) top_cap += (7 * 8 + 49) * (q2_bytes + 64) + 65536;

    RCRE_Arena* top = rcre_arena_create(top_cap);
    if (!top) return RCRE_ERR_OUT_OF_MEMORY;

    double* S1 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* S2 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* S3 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* S4 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* T1 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* T2 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* T3 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* T4 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* P1 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* P2 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* P3 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* P4 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* P5 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* P6 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    double* P7 = (double*)rcre_arena_alloc(top, q1_bytes, 64);
    if (!S1 || !S2 || !S3 || !S4 || !T1 || !T2 || !T3 || !T4 ||
        !P1 || !P2 || !P3 || !P4 || !P5 || !P6 || !P7) {
        rcre_arena_destroy(top);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    const double* A11 = A;
    const double* A12 = A + m1;
    const double* A21 = A + m1 * lda;
    const double* A22 = A + m1 * lda + m1;
    const double* B11 = B;
    const double* B12 = B + m1;
    const double* B21 = B + m1 * ldb;
    const double* B22 = B + m1 * ldb + m1;

    mat_add_f64(m1, A21, lda, A22, lda, S1, m1);
    mat_sub_f64(m1, S1, m1, A11, lda, S2, m1);
    mat_sub_f64(m1, A11, lda, A21, lda, S3, m1);
    mat_sub_f64(m1, A12, lda, S2, m1, S4, m1);

    mat_sub_f64(m1, B12, ldb, B11, ldb, T1, m1);
    mat_sub_f64(m1, B22, ldb, T1, m1, T2, m1);
    mat_sub_f64(m1, B22, ldb, B12, ldb, T3, m1);
    mat_sub_f64(m1, T2, m1, B21, ldb, T4, m1);

    int rc = RCRE_OK;
    if (!use_d2) {
        P7CtxF64 ctx = {
            .m = m1,
            .A = { A11, A12, S4,  A22, S1, S2, S3 },
            .lda = { lda, lda, m1, lda, m1, m1, m1 },
            .B = { B11, B21, B22, T4,  T1, T2, T3 },
            .ldb = { ldb, ldb, ldb, m1, m1, m1, m1 },
            .P = { P1, P2, P3, P4, P5, P6, P7 },
            .cutoff = cutoff,
            .worker_arena_cap = rcre_strassen_arena_estimate(m1, sizeof(double), cutoff)
        };
        rcre_threadpool_parallel_for(pool, 7, p7_task_f64, &ctx);
        size_t wpeak = 0;
        for (int i = 0; i < 7; ++i) {
            if (ctx.rc[i] != RCRE_OK) rc = ctx.rc[i];
            if (stats) {
                stats->leaf_calls += ctx.st[i].leaf_calls;
                if (ctx.st[i].max_depth_reached > stats->max_depth_reached)
                    stats->max_depth_reached = ctx.st[i].max_depth_reached;
                wpeak += ctx.st[i].peak_arena_bytes;
            }
        }
        if (stats) stats->peak_arena_bytes = top->high_watermark + wpeak;
    } else {
        size_t nw = rcre_threadpool_worker_count(pool);
        P49CtxF64 ctx49 = {
            .m1 = m1, .e1 = e1, .m2 = m2, .odd1 = odd1,
            .A1 = { A11, A12, S4,  A22, S1, S2, S3 },
            .lda1 = { lda, lda, m1, lda, m1, m1, m1 },
            .B1 = { B11, B21, B22, T4,  T1, T2, T3 },
            .ldb1 = { ldb, ldb, ldb, m1, m1, m1, m1 },
            .P1 = { P1, P2, P3, P4, P5, P6, P7 },
            .cutoff = cutoff
        };
        for (int i = 0; i < 7; ++i) {
            for (int k = 0; k < 4; ++k) {
                ctx49.S2[i][k] = (double*)rcre_arena_alloc(top, q2_bytes, 64);
                ctx49.T2[i][k] = (double*)rcre_arena_alloc(top, q2_bytes, 64);
                if (!ctx49.S2[i][k] || !ctx49.T2[i][k]) {
                    rcre_arena_destroy(top);
                    return RCRE_ERR_OUT_OF_MEMORY;
                }
            }
        }
        for (int t = 0; t < 49; ++t) {
            ctx49.P2[t] = (double*)rcre_arena_alloc(top, q2_bytes, 64);
            if (!ctx49.P2[t]) {
                rcre_arena_destroy(top);
                return RCRE_ERR_OUT_OF_MEMORY;
            }
        }

        size_t wcap = rcre_strassen_arena_estimate(m2, sizeof(double), cutoff);
        ctx49.worker_arenas = (RCRE_Arena**)calloc(nw, sizeof(RCRE_Arena*));
        if (!ctx49.worker_arenas) { rcre_arena_destroy(top); return RCRE_ERR_OUT_OF_MEMORY; }
        for (size_t w = 0; w < nw; ++w) {
            ctx49.worker_arenas[w] = rcre_arena_create(wcap);
            if (!ctx49.worker_arenas[w]) {
                for (size_t j = 0; j < w; ++j) rcre_arena_destroy(ctx49.worker_arenas[j]);
                free(ctx49.worker_arenas);
                rcre_arena_destroy(top);
                return RCRE_ERR_OUT_OF_MEMORY;
            }
        }

        rcre_threadpool_parallel_for(pool, 7, prep_lvl1_f64, &ctx49);
        rcre_threadpool_parallel_for_indexed(pool, 49, p49_task_f64, &ctx49);
        rcre_threadpool_parallel_for(pool, 7, combine_lvl1_f64, &ctx49);

        size_t wpeak = 0;
        for (size_t w = 0; w < nw; ++w) {
            wpeak += ctx49.worker_arenas[w]->high_watermark;
            rcre_arena_destroy(ctx49.worker_arenas[w]);
        }
        free(ctx49.worker_arenas);

        for (int t = 0; t < 49; ++t) {
            if (ctx49.rc[t] != RCRE_OK) rc = ctx49.rc[t];
            if (stats) {
                stats->leaf_calls += ctx49.st[t].leaf_calls;
                if (ctx49.st[t].max_depth_reached > stats->max_depth_reached)
                    stats->max_depth_reached = ctx49.st[t].max_depth_reached;
            }
        }
        if (stats) stats->peak_arena_bytes = top->high_watermark + wpeak;
    }

    if (rc == RCRE_OK) {
        double* C11 = C;
        double* C12 = C + m1;
        double* C21 = C + m1 * ldc;
        double* C22 = C + m1 * ldc + m1;
        mat_add_f64(m1, P1, m1, P2, m1, C11, ldc);
        mat_add_f64(m1, P1, m1, P6, m1, S1, m1);
        mat_add_f64(m1, S1, m1, P7, m1, S2, m1);
        mat_add_f64(m1, S1, m1, P5, m1, S3, m1);
        mat_add_f64(m1, S3, m1, P3, m1, C12, ldc);
        mat_sub_f64(m1, S2, m1, P4, m1, C21, ldc);
        mat_add_f64(m1, S2, m1, P5, m1, C22, ldc);
        if (odd0) odd_peel_fixup_f64(n, e0, A, lda, B, ldb, C, ldc);
    }

    rcre_arena_destroy(top);
    return rc;
}

/* ========================================================================= */
/* F32 Matrix Helpers                                                        */
/* ========================================================================= */

static void mat_add_f32(size_t m, const float* A, size_t lda,
                        const float* B, size_t ldb, float* C, size_t ldc) {
    for (size_t i = 0; i < m; ++i) {
        const float* ar = A + i * lda;
        const float* br = B + i * ldb;
        float* cr       = C + i * ldc;
        for (size_t j = 0; j < m; ++j) cr[j] = ar[j] + br[j];
    }
}

static void mat_sub_f32(size_t m, const float* A, size_t lda,
                        const float* B, size_t ldb, float* C, size_t ldc) {
    for (size_t i = 0; i < m; ++i) {
        const float* ar = A + i * lda;
        const float* br = B + i * ldb;
        float* cr       = C + i * ldc;
        for (size_t j = 0; j < m; ++j) cr[j] = ar[j] - br[j];
    }
}

static void odd_peel_fixup_f32(size_t n, size_t e,
                               const float* A, size_t lda,
                               const float* B, size_t ldb,
                               float* C, size_t ldc) {
    for (size_t i = 0; i < e; ++i) {
        float aie = A[i * lda + e];
        float* cr = C + i * ldc;
        const float* br = B + e * ldb;
        for (size_t j = 0; j < e; ++j) cr[j] += aie * br[j];
    }
    for (size_t i = 0; i < n; ++i) {
        const float* ar = A + i * lda;
        float sum = 0.0f;
        for (size_t k = 0; k < n; ++k) sum += ar[k] * B[k * ldb + e];
        C[i * ldc + e] = sum;
    }
    float* clast = C + e * ldc;
    for (size_t j = 0; j < e; ++j) clast[j] = 0.0f;
    for (size_t k = 0; k < n; ++k) {
        float aek = A[e * lda + k];
        const float* br = B + k * ldb;
        for (size_t j = 0; j < e; ++j) clast[j] += aek * br[j];
    }
}

static int strassen_rec_f32(size_t n,
                            const float* A, size_t lda,
                            const float* B, size_t ldb,
                            float* C, size_t ldc,
                            size_t cutoff, size_t depth,
                            RCRE_Arena* arena,
                            RCRE_StrassenStats* stats) {
    if (stats && depth > stats->max_depth_reached) stats->max_depth_reached = depth;
    if (n == 0) return RCRE_OK;
    if (n <= cutoff || n < 2) {
        if (stats) stats->leaf_calls++;
        rcre_hal.gemm_f32(n, n, n, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
        return RCRE_OK;
    }

    const bool odd = (n & 1U) != 0U;
    const size_t e = odd ? (n - 1U) : n;
    const size_t m = e / 2U;
    const size_t q_bytes = m * m * sizeof(float);

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(arena);
    float* S1 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* S2 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* S3 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* S4 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* T1 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* T2 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* T3 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* T4 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* P1 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* P2 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* P3 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* P4 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* P5 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* P6 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    float* P7 = (float*)rcre_arena_alloc(arena, q_bytes, 64);
    if (!S1 || !S2 || !S3 || !S4 || !T1 || !T2 || !T3 || !T4 ||
        !P1 || !P2 || !P3 || !P4 || !P5 || !P6 || !P7) {
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    stats_update_arena(stats, arena);

    const float* A11 = A;
    const float* A12 = A + m;
    const float* A21 = A + m * lda;
    const float* A22 = A + m * lda + m;
    const float* B11 = B;
    const float* B12 = B + m;
    const float* B21 = B + m * ldb;
    const float* B22 = B + m * ldb + m;

    mat_add_f32(m, A21, lda, A22, lda, S1, m);
    mat_sub_f32(m, S1, m, A11, lda, S2, m);
    mat_sub_f32(m, A11, lda, A21, lda, S3, m);
    mat_sub_f32(m, A12, lda, S2, m, S4, m);

    mat_sub_f32(m, B12, ldb, B11, ldb, T1, m);
    mat_sub_f32(m, B22, ldb, T1, m, T2, m);
    mat_sub_f32(m, B22, ldb, B12, ldb, T3, m);
    mat_sub_f32(m, T2, m, B21, ldb, T4, m);

    int rc = RCRE_OK;
    if (rc == RCRE_OK) rc = strassen_rec_f32(m, A11, lda, B11, ldb, P1, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f32(m, A12, lda, B21, ldb, P2, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f32(m, S4,  m,   B22, ldb, P3, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f32(m, A22, lda, T4,  m,   P4, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f32(m, S1,  m,   T1,  m,   P5, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f32(m, S2,  m,   T2,  m,   P6, m, cutoff, depth + 1, arena, stats);
    if (rc == RCRE_OK) rc = strassen_rec_f32(m, S3,  m,   T3,  m,   P7, m, cutoff, depth + 1, arena, stats);
    if (rc != RCRE_OK) {
        rcre_arena_temp_end(tmp);
        return rc;
    }

    float* C11 = C;
    float* C12 = C + m;
    float* C21 = C + m * ldc;
    float* C22 = C + m * ldc + m;

    mat_add_f32(m, P1, m, P2, m, C11, ldc);
    mat_add_f32(m, P1, m, P6, m, S1, m);
    mat_add_f32(m, S1, m, P7, m, S2, m);
    mat_add_f32(m, S1, m, P5, m, S3, m);
    mat_add_f32(m, S3, m, P3, m, C12, ldc);
    mat_sub_f32(m, S2, m, P4, m, C21, ldc);
    mat_add_f32(m, S2, m, P5, m, C22, ldc);

    stats_update_arena(stats, arena);
    rcre_arena_temp_end(tmp);

    if (odd) odd_peel_fixup_f32(n, e, A, lda, B, ldb, C, ldc);
    return RCRE_OK;
}

int rcre_strassen_gemm_f32(size_t n,
                           const float* A, size_t lda,
                           const float* B, size_t ldb,
                           float* C, size_t ldc,
                           size_t cutoff,
                           RCRE_Arena* arena,
                           RCRE_StrassenStats* stats) {
    if (!A || !B || !C || !arena) return RCRE_ERR_INVALID_ARG;
    if (stats) memset(stats, 0, sizeof(*stats));
    if (cutoff == 0) cutoff = 512;
    return strassen_rec_f32(n, A, lda, B, ldb, C, ldc, cutoff, 0, arena, stats);
}

typedef struct {
    size_t m;
    const float* A[7]; size_t lda[7];
    const float* B[7]; size_t ldb[7];
    float* P[7];
    size_t cutoff;
    size_t worker_arena_cap;
    int rc[7];
    RCRE_StrassenStats st[7];
} P7CtxF32;

static void p7_task_f32(void* arg, size_t i) {
    P7CtxF32* c = (P7CtxF32*)arg;
    RCRE_Arena* ar = rcre_arena_create(c->worker_arena_cap);
    if (!ar) { c->rc[i] = RCRE_ERR_OUT_OF_MEMORY; return; }
    memset(&c->st[i], 0, sizeof(c->st[i]));
    c->rc[i] = strassen_rec_f32(c->m, c->A[i], c->lda[i], c->B[i], c->ldb[i],
                                c->P[i], c->m, c->cutoff, 1, ar, &c->st[i]);
    rcre_arena_destroy(ar);
}

typedef struct {
    size_t m1, e1, m2;
    bool odd1;
    const float* A1[7]; size_t lda1[7];
    const float* B1[7]; size_t ldb1[7];
    float* P1[7];
    float* S2[7][4];
    float* T2[7][4];
    float* P2[49];
    size_t cutoff;
    RCRE_Arena** worker_arenas;
    int rc[49];
    RCRE_StrassenStats st[49];
} P49CtxF32;

static void prep_lvl1_f32(void* arg, size_t i) {
    P49CtxF32* c = (P49CtxF32*)arg;
    const size_t m2 = c->m2;
    const size_t lda = c->lda1[i], ldb = c->ldb1[i];
    const float* A11 = c->A1[i];
    const float* A12 = A11 + m2;
    const float* A21 = A11 + m2 * lda;
    const float* A22 = A21 + m2;
    const float* B11 = c->B1[i];
    const float* B12 = B11 + m2;
    const float* B21 = B11 + m2 * ldb;
    const float* B22 = B21 + m2;

    mat_add_f32(m2, A21, lda, A22, lda, c->S2[i][0], m2);
    mat_sub_f32(m2, c->S2[i][0], m2, A11, lda, c->S2[i][1], m2);
    mat_sub_f32(m2, A11, lda, A21, lda, c->S2[i][2], m2);
    mat_sub_f32(m2, A12, lda, c->S2[i][1], m2, c->S2[i][3], m2);

    mat_sub_f32(m2, B12, ldb, B11, ldb, c->T2[i][0], m2);
    mat_sub_f32(m2, B22, ldb, c->T2[i][0], m2, c->T2[i][1], m2);
    mat_sub_f32(m2, B22, ldb, B12, ldb, c->T2[i][2], m2);
    mat_sub_f32(m2, c->T2[i][1], m2, B21, ldb, c->T2[i][3], m2);
}

static void p49_task_f32(void* arg, size_t task_id, size_t worker_id) {
    P49CtxF32* c = (P49CtxF32*)arg;
    const size_t i = task_id / 7U;
    const size_t j = task_id % 7U;
    const size_t m2 = c->m2;
    const size_t lda = c->lda1[i], ldb = c->ldb1[i];
    const float* A11 = c->A1[i];
    const float* A12 = A11 + m2;
    const float* A21 = A11 + m2 * lda;
    const float* A22 = A21 + m2;
    const float* B11 = c->B1[i];
    const float* B21 = B11 + m2 * ldb;
    const float* B22 = B21 + m2;

    const float* subA; size_t sub_lda;
    const float* subB; size_t sub_ldb;
    switch (j) {
    case 0: subA = A11;         sub_lda = lda; subB = B11;         sub_ldb = ldb; break;
    case 1: subA = A12;         sub_lda = lda; subB = B21;         sub_ldb = ldb; break;
    case 2: subA = c->S2[i][3]; sub_lda = m2;  subB = B22;         sub_ldb = ldb; break;
    case 3: subA = A22;         sub_lda = lda; subB = c->T2[i][3]; sub_ldb = m2;  break;
    case 4: subA = c->S2[i][0]; sub_lda = m2;  subB = c->T2[i][0]; sub_ldb = m2;  break;
    case 5: subA = c->S2[i][1]; sub_lda = m2;  subB = c->T2[i][1]; sub_ldb = m2;  break;
    default:subA = c->S2[i][2]; sub_lda = m2;  subB = c->T2[i][2]; sub_ldb = m2;  break;
    }

    RCRE_Arena* ar = c->worker_arenas[worker_id];
    rcre_arena_reset(ar);
    memset(&c->st[task_id], 0, sizeof(c->st[task_id]));
    c->rc[task_id] = strassen_rec_f32(m2, subA, sub_lda, subB, sub_ldb,
                                      c->P2[task_id], m2, c->cutoff, 2,
                                      ar, &c->st[task_id]);
}

static void combine_lvl1_f32(void* arg, size_t i) {
    P49CtxF32* c = (P49CtxF32*)arg;
    const size_t m1 = c->m1, m2 = c->m2;
    float* const* p = &c->P2[i * 7U];
    float* U2 = c->S2[i][0];
    float* U3 = c->S2[i][1];
    float* U4 = c->S2[i][2];
    float* C11 = c->P1[i];
    float* C12 = C11 + m2;
    float* C21 = C11 + m2 * m1;
    float* C22 = C21 + m2;

    mat_add_f32(m2, p[0], m2, p[1], m2, C11, m1);
    mat_add_f32(m2, p[0], m2, p[5], m2, U2, m2);
    mat_add_f32(m2, U2,   m2, p[6], m2, U3, m2);
    mat_add_f32(m2, U2,   m2, p[4], m2, U4, m2);
    mat_add_f32(m2, U4,   m2, p[2], m2, C12, m1);
    mat_sub_f32(m2, U3,   m2, p[3], m2, C21, m1);
    mat_add_f32(m2, U3,   m2, p[4], m2, C22, m1);
    if (c->odd1) {
        odd_peel_fixup_f32(m1, c->e1, c->A1[i], c->lda1[i], c->B1[i], c->ldb1[i], c->P1[i], m1);
    }
}

int rcre_strassen_gemm_f32_mt(RCRE_ThreadPool* pool,
                              size_t n,
                              const float* A, size_t lda,
                              const float* B, size_t ldb,
                              float* C, size_t ldc,
                              size_t cutoff,
                              RCRE_StrassenStats* stats) {
    if (!A || !B || !C) return RCRE_ERR_INVALID_ARG;
    if (stats) memset(stats, 0, sizeof(*stats));
    if (cutoff == 0) cutoff = 512;

    if (!pool || n <= cutoff || n < 2) {
        RCRE_Arena* ar = rcre_arena_create(rcre_strassen_arena_estimate(n, sizeof(float), cutoff));
        if (!ar) return RCRE_ERR_OUT_OF_MEMORY;
        int rc = rcre_strassen_gemm_f32(n, A, lda, B, ldb, C, ldc, cutoff, ar, stats);
        rcre_arena_destroy(ar);
        return rc;
    }

    const bool odd0 = (n & 1U) != 0U;
    const size_t e0 = odd0 ? (n - 1U) : n;
    const size_t m1 = e0 / 2U;
    const size_t q1_bytes = m1 * m1 * sizeof(float);

    const bool use_d2 = (m1 > cutoff && m1 >= 2 && rcre_threadpool_worker_count(pool) > 7);
    const bool odd1 = (m1 & 1U) != 0U;
    const size_t e1 = odd1 ? (m1 - 1U) : m1;
    const size_t m2 = e1 / 2U;
    const size_t q2_bytes = m2 * m2 * sizeof(float);

    size_t top_cap = 16 * (q1_bytes + 64) + 65536;
    if (use_d2) top_cap += (7 * 8 + 49) * (q2_bytes + 64) + 65536;

    RCRE_Arena* top = rcre_arena_create(top_cap);
    if (!top) return RCRE_ERR_OUT_OF_MEMORY;

    float* S1 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* S2 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* S3 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* S4 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* T1 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* T2 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* T3 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* T4 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* P1 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* P2 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* P3 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* P4 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* P5 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* P6 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    float* P7 = (float*)rcre_arena_alloc(top, q1_bytes, 64);
    if (!S1 || !S2 || !S3 || !S4 || !T1 || !T2 || !T3 || !T4 ||
        !P1 || !P2 || !P3 || !P4 || !P5 || !P6 || !P7) {
        rcre_arena_destroy(top);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    const float* A11 = A;
    const float* A12 = A + m1;
    const float* A21 = A + m1 * lda;
    const float* A22 = A + m1 * lda + m1;
    const float* B11 = B;
    const float* B12 = B + m1;
    const float* B21 = B + m1 * ldb;
    const float* B22 = B + m1 * ldb + m1;

    mat_add_f32(m1, A21, lda, A22, lda, S1, m1);
    mat_sub_f32(m1, S1, m1, A11, lda, S2, m1);
    mat_sub_f32(m1, A11, lda, A21, lda, S3, m1);
    mat_sub_f32(m1, A12, lda, S2, m1, S4, m1);

    mat_sub_f32(m1, B12, ldb, B11, ldb, T1, m1);
    mat_sub_f32(m1, B22, ldb, T1, m1, T2, m1);
    mat_sub_f32(m1, B22, ldb, B12, ldb, T3, m1);
    mat_sub_f32(m1, T2, m1, B21, ldb, T4, m1);

    int rc = RCRE_OK;
    if (!use_d2) {
        P7CtxF32 ctx = {
            .m = m1,
            .A = { A11, A12, S4,  A22, S1, S2, S3 },
            .lda = { lda, lda, m1, lda, m1, m1, m1 },
            .B = { B11, B21, B22, T4,  T1, T2, T3 },
            .ldb = { ldb, ldb, ldb, m1, m1, m1, m1 },
            .P = { P1, P2, P3, P4, P5, P6, P7 },
            .cutoff = cutoff,
            .worker_arena_cap = rcre_strassen_arena_estimate(m1, sizeof(float), cutoff)
        };
        rcre_threadpool_parallel_for(pool, 7, p7_task_f32, &ctx);
        size_t wpeak = 0;
        for (int i = 0; i < 7; ++i) {
            if (ctx.rc[i] != RCRE_OK) rc = ctx.rc[i];
            if (stats) {
                stats->leaf_calls += ctx.st[i].leaf_calls;
                if (ctx.st[i].max_depth_reached > stats->max_depth_reached)
                    stats->max_depth_reached = ctx.st[i].max_depth_reached;
                wpeak += ctx.st[i].peak_arena_bytes;
            }
        }
        if (stats) stats->peak_arena_bytes = top->high_watermark + wpeak;
    } else {
        size_t nw = rcre_threadpool_worker_count(pool);
        P49CtxF32 ctx49 = {
            .m1 = m1, .e1 = e1, .m2 = m2, .odd1 = odd1,
            .A1 = { A11, A12, S4,  A22, S1, S2, S3 },
            .lda1 = { lda, lda, m1, lda, m1, m1, m1 },
            .B1 = { B11, B21, B22, T4,  T1, T2, T3 },
            .ldb1 = { ldb, ldb, ldb, m1, m1, m1, m1 },
            .P1 = { P1, P2, P3, P4, P5, P6, P7 },
            .cutoff = cutoff
        };
        for (int i = 0; i < 7; ++i) {
            for (int k = 0; k < 4; ++k) {
                ctx49.S2[i][k] = (float*)rcre_arena_alloc(top, q2_bytes, 64);
                ctx49.T2[i][k] = (float*)rcre_arena_alloc(top, q2_bytes, 64);
                if (!ctx49.S2[i][k] || !ctx49.T2[i][k]) {
                    rcre_arena_destroy(top);
                    return RCRE_ERR_OUT_OF_MEMORY;
                }
            }
        }
        for (int t = 0; t < 49; ++t) {
            ctx49.P2[t] = (float*)rcre_arena_alloc(top, q2_bytes, 64);
            if (!ctx49.P2[t]) {
                rcre_arena_destroy(top);
                return RCRE_ERR_OUT_OF_MEMORY;
            }
        }

        size_t wcap = rcre_strassen_arena_estimate(m2, sizeof(float), cutoff);
        ctx49.worker_arenas = (RCRE_Arena**)calloc(nw, sizeof(RCRE_Arena*));
        if (!ctx49.worker_arenas) { rcre_arena_destroy(top); return RCRE_ERR_OUT_OF_MEMORY; }
        for (size_t w = 0; w < nw; ++w) {
            ctx49.worker_arenas[w] = rcre_arena_create(wcap);
            if (!ctx49.worker_arenas[w]) {
                for (size_t j = 0; j < w; ++j) rcre_arena_destroy(ctx49.worker_arenas[j]);
                free(ctx49.worker_arenas);
                rcre_arena_destroy(top);
                return RCRE_ERR_OUT_OF_MEMORY;
            }
        }

        rcre_threadpool_parallel_for(pool, 7, prep_lvl1_f32, &ctx49);
        rcre_threadpool_parallel_for_indexed(pool, 49, p49_task_f32, &ctx49);
        rcre_threadpool_parallel_for(pool, 7, combine_lvl1_f32, &ctx49);

        size_t wpeak = 0;
        for (size_t w = 0; w < nw; ++w) {
            wpeak += ctx49.worker_arenas[w]->high_watermark;
            rcre_arena_destroy(ctx49.worker_arenas[w]);
        }
        free(ctx49.worker_arenas);

        for (int t = 0; t < 49; ++t) {
            if (ctx49.rc[t] != RCRE_OK) rc = ctx49.rc[t];
            if (stats) {
                stats->leaf_calls += ctx49.st[t].leaf_calls;
                if (ctx49.st[t].max_depth_reached > stats->max_depth_reached)
                    stats->max_depth_reached = ctx49.st[t].max_depth_reached;
            }
        }
        if (stats) stats->peak_arena_bytes = top->high_watermark + wpeak;
    }

    if (rc == RCRE_OK) {
        float* C11 = C;
        float* C12 = C + m1;
        float* C21 = C + m1 * ldc;
        float* C22 = C + m1 * ldc + m1;
        mat_add_f32(m1, P1, m1, P2, m1, C11, ldc);
        mat_add_f32(m1, P1, m1, P6, m1, S1, m1);
        mat_add_f32(m1, S1, m1, P7, m1, S2, m1);
        mat_add_f32(m1, S1, m1, P5, m1, S3, m1);
        mat_add_f32(m1, S3, m1, P3, m1, C12, ldc);
        mat_sub_f32(m1, S2, m1, P4, m1, C21, ldc);
        mat_add_f32(m1, S2, m1, P5, m1, C22, ldc);
        if (odd0) odd_peel_fixup_f32(n, e0, A, lda, B, ldb, C, ldc);
    }

    rcre_arena_destroy(top);
    return rc;
}

/* ========================================================================= */
/* Fair Multi-Threaded O(n^3) Baselines                                      */
/* ========================================================================= */

typedef struct {
    size_t n, chunk;
    const double* A; size_t lda;
    const double* B; size_t ldb;
    double* C; size_t ldc;
} BaseCtxF64;

static void base_task_f64(void* arg, size_t task_id) {
    BaseCtxF64* c = (BaseCtxF64*)arg;
    size_t i0 = task_id * c->chunk;
    size_t rows = (i0 + c->chunk <= c->n) ? c->chunk : (c->n - i0);
    rcre_linalg_gemm_blocked_f64(rows, c->n, c->n, 1.0,
                                 c->A + i0 * c->lda, c->lda,
                                 c->B, c->ldb,
                                 0.0, c->C + i0 * c->ldc, c->ldc);
}

void rcre_baseline_gemm_f64_mt(RCRE_ThreadPool* pool,
                               size_t n,
                               const double* A, size_t lda,
                               const double* B, size_t ldb,
                               double* C, size_t ldc) {
    if (!pool || n < 64) {
        rcre_linalg_gemm_blocked_f64(n, n, n, 1.0, A, lda, B, ldb, 0.0, C, ldc);
        return;
    }
    size_t chunk = 64;
    size_t tasks = (n + chunk - 1U) / chunk;
    BaseCtxF64 ctx = { n, chunk, A, lda, B, ldb, C, ldc };
    rcre_threadpool_parallel_for(pool, tasks, base_task_f64, &ctx);
}

typedef struct {
    size_t n, chunk;
    const float* A; size_t lda;
    const float* B; size_t ldb;
    float* C; size_t ldc;
} BaseCtxF32;

static void base_task_f32(void* arg, size_t task_id) {
    BaseCtxF32* c = (BaseCtxF32*)arg;
    size_t i0 = task_id * c->chunk;
    size_t rows = (i0 + c->chunk <= c->n) ? c->chunk : (c->n - i0);
    rcre_hal.gemm_f32(rows, c->n, c->n, 1.0f,
                      c->A + i0 * c->lda, c->lda,
                      c->B, c->ldb,
                      0.0f, c->C + i0 * c->ldc, c->ldc);
}

void rcre_baseline_gemm_f32_mt(RCRE_ThreadPool* pool,
                               size_t n,
                               const float* A, size_t lda,
                               const float* B, size_t ldb,
                               float* C, size_t ldc) {
    if (!pool || n < 64) {
        rcre_hal.gemm_f32(n, n, n, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
        return;
    }
    size_t chunk = 64;
    size_t tasks = (n + chunk - 1U) / chunk;
    BaseCtxF32 ctx = { n, chunk, A, lda, B, ldb, C, ldc };
    rcre_threadpool_parallel_for(pool, tasks, base_task_f32, &ctx);
}
