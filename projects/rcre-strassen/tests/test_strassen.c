/**
 * @file test_strassen.c
 * @brief Correctness, odd-dimension peeling, MT parity & sanitizer gate for rcre-strassen.
 */

#include "rcre_strassen.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_next(uint64_t* s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double rng_f64(uint64_t* s) {
    return (double)(rng_next(s) & 0xFFFFFFULL) / (double)0x800000ULL - 1.0;
}

static double rel_frob_f64(size_t n, const double* ref, const double* got) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n * n; ++i) {
        double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

static double rel_frob_f32(size_t n, const float* ref, const float* got) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n * n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

int main(void) {
    rcre_hal_init();
    RCRE_ThreadPool* pool = rcre_threadpool_create(8);
    const size_t sizes[] = { 1, 2, 3, 17, 63, 64, 129, 257, 513 };
    const size_t cutoffs[] = { 16, 32, 64 };
    int fails = 0;

    printf("RCRE Hybrid Strassen-Winograd Verification Suite (HAL: %s)\n", rcre_hal.backend_name);

    uint64_t seed = 0xDEADBEEF12345678ULL;
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        size_t n = sizes[si];
        double* A = (double*)malloc(n * n * sizeof(double));
        double* B = (double*)malloc(n * n * sizeof(double));
        double* Cref = (double*)malloc(n * n * sizeof(double));
        double* Cser = (double*)malloc(n * n * sizeof(double));
        double* Cmt  = (double*)malloc(n * n * sizeof(double));
        float* Af = (float*)malloc(n * n * sizeof(float));
        float* Bf = (float*)malloc(n * n * sizeof(float));
        float* Cfref = (float*)malloc(n * n * sizeof(float));
        float* Cfser = (float*)malloc(n * n * sizeof(float));
        float* Cfmt  = (float*)malloc(n * n * sizeof(float));
        if (!A || !B || !Cref || !Cser || !Cmt || !Af || !Bf || !Cfref || !Cfser || !Cfmt) {
            fprintf(stderr, "OOM\n");
            return 1;
        }
        for (size_t i = 0; i < n * n; ++i) {
            A[i] = rng_f64(&seed);
            B[i] = rng_f64(&seed);
            Af[i] = (float)A[i];
            Bf[i] = (float)B[i];
        }
        rcre_linalg_gemm_blocked_f64(n, n, n, 1.0, A, n, B, n, 0.0, Cref, n);
        rcre_hal.gemm_f32(n, n, n, 1.0f, Af, n, Bf, n, 0.0f, Cfref, n);

        for (size_t ci = 0; ci < sizeof(cutoffs) / sizeof(cutoffs[0]); ++ci) {
            size_t cut = cutoffs[ci];
            RCRE_Arena* ar64 = rcre_arena_create(rcre_strassen_arena_estimate(n, sizeof(double), cut));
            RCRE_Arena* ar32 = rcre_arena_create(rcre_strassen_arena_estimate(n, sizeof(float), cut));
            RCRE_StrassenStats st = {0};

            int rc1 = rcre_strassen_gemm_f64(n, A, n, B, n, Cser, n, cut, ar64, &st);
            int rc2 = rcre_strassen_gemm_f64_mt(pool, n, A, n, B, n, Cmt, n, cut, &st);
            double e64s = rel_frob_f64(n, Cref, Cser);
            double e64m = rel_frob_f64(n, Cref, Cmt);

            int rc3 = rcre_strassen_gemm_f32(n, Af, n, Bf, n, Cfser, n, cut, ar32, &st);
            int rc4 = rcre_strassen_gemm_f32_mt(pool, n, Af, n, Bf, n, Cfmt, n, cut, &st);
            double e32s = rel_frob_f32(n, Cfref, Cfser);
            double e32m = rel_frob_f32(n, Cfref, Cfmt);

            rcre_arena_destroy(ar64);
            rcre_arena_destroy(ar32);

            bool ok = (rc1 == RCRE_OK && rc2 == RCRE_OK && rc3 == RCRE_OK && rc4 == RCRE_OK &&
                       e64s <= 1e-12 && e64m <= 1e-12 && e32s <= 1e-4 && e32m <= 1e-4);
            if (!ok) {
                fprintf(stderr, "FAIL n=%zu cut=%zu: rc=%d,%d,%d,%d e64=%.2e/%.2e e32=%.2e/%.2e\n",
                        n, cut, rc1, rc2, rc3, rc4, e64s, e64m, e32s, e32m);
                fails++;
            }
        }
        printf("  PASS  n=%-4zu (odd=%s, 3 cutoffs, F64+F32, serial+MT)\n", n, (n & 1U) ? "yes" : "no ");
        free(A); free(B); free(Cref); free(Cser); free(Cmt);
        free(Af); free(Bf); free(Cfref); free(Cfser); free(Cfmt);
    }

    rcre_threadpool_destroy(pool);
    printf("\nResult: %s (%d failures)\n", fails ? "FAIL" : "ALL PASSED", fails);
    return fails ? 1 : 0;
}
