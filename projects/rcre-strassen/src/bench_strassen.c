/**
 * @file bench_strassen.c
 * @brief Empirical Crossover, Cutoff Sensitivity, F32 SIMD & Numerical Stability
 *        Experiment for Hybrid Strassen-Winograd vs Cache-Blocked O(n^3) in RCRE.
 */

#include "rcre_strassen.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t rng_next(uint64_t* s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

static double rng_uniform(uint64_t* s) {
    return (double)(rng_next(s) & 0xFFFFFFULL) / (double)0x800000ULL - 1.0;
}

static double rng_wide(uint64_t* s) {
    double exp10 = rng_uniform(s) * 6.0; /* 10^-6 .. 10^+6 */
    double sign = (rng_next(s) & 1ULL) ? 1.0 : -1.0;
    return sign * pow(10.0, exp10);
}

static double rel_frob_f64(size_t n, const double* ref, const double* got, double* out_max) {
    double num = 0.0, den = 0.0, mx = 0.0;
    for (size_t i = 0; i < n * n; ++i) {
        double d = fabs(got[i] - ref[i]);
        if (d > mx) mx = d;
        num += d * d;
        den += ref[i] * ref[i];
    }
    if (out_max) *out_max = mx;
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
    RCRE_ThreadPool* pool = rcre_threadpool_create(0);
    size_t nw = pool ? rcre_threadpool_worker_count(pool) : 1;

    printf("==========================================================================\n");
    printf("RCRE Hybrid Strassen-Winograd vs O(n^3) Empirical Crossover Experiment\n");
    printf("HAL Backend: %s | Pool Participants: %zu | -O3 -ffp-contract=off\n",
           rcre_hal.backend_name, nw);
    printf("==========================================================================\n\n");

    uint64_t seed = 0x123456789ABCDEF0ULL;

    /* --------------------------------------------------------------------- */
    /* Experiment 1: F64 Serial & MT Crossover Sweep (cutoff = 512)          */
    /* --------------------------------------------------------------------- */
    printf("## Experiment 1: F64 Crossover Sweep (cutoff = 512)\n");
    printf("%-6s %10s %10s %7s %10s %10s %7s %9s %10s\n",
           "N", "O3-1t(ms)", "Str-1t", "Ratio", "O3-MT(ms)", "Str-MT", "Ratio", "Arena(MB)", "RelFrob");
    printf("-------------------------------------------------------------------------------------\n");

    const size_t f64_sizes[] = { 256, 512, 768, 1024, 1536, 2048, 3072, 4096 };
    for (size_t si = 0; si < sizeof(f64_sizes) / sizeof(f64_sizes[0]); ++si) {
        size_t n = f64_sizes[si];
        double* A = (double*)malloc(n * n * sizeof(double));
        double* B = (double*)malloc(n * n * sizeof(double));
        double* Cbase = (double*)malloc(n * n * sizeof(double));
        double* Cstr  = (double*)malloc(n * n * sizeof(double));
        for (size_t i = 0; i < n * n; ++i) { A[i] = rng_uniform(&seed); B[i] = rng_uniform(&seed); }

        double t_o3_1 = 0, t_st_1 = 0, t_o3_m = 0, t_st_m = 0;
        RCRE_StrassenStats st = {0};

        if (n <= 2048) {
            double t0 = now_ms();
            rcre_linalg_gemm_blocked_f64(n, n, n, 1.0, A, n, B, n, 0.0, Cbase, n);
            t_o3_1 = now_ms() - t0;

            RCRE_Arena* ar = rcre_arena_create(rcre_strassen_arena_estimate(n, sizeof(double), 512));
            t0 = now_ms();
            (void)rcre_strassen_gemm_f64(n, A, n, B, n, Cstr, n, 512, ar, &st);
            t_st_1 = now_ms() - t0;
            rcre_arena_destroy(ar);
        }

        double t0 = now_ms();
        rcre_baseline_gemm_f64_mt(pool, n, A, n, B, n, Cbase, n);
        t_o3_m = now_ms() - t0;

        t0 = now_ms();
        (void)rcre_strassen_gemm_f64_mt(pool, n, A, n, B, n, Cstr, n, 512, &st);
        t_st_m = now_ms() - t0;

        double err = rel_frob_f64(n, Cbase, Cstr, nullptr);
        if (n <= 2048) {
            printf("%-6zu %10.1f %10.1f %6.2fx %10.1f %10.1f %6.2fx %9.1f %10.2e\n",
                   n, t_o3_1, t_st_1, t_o3_1 / t_st_1,
                   t_o3_m, t_st_m, t_o3_m / t_st_m,
                   (double)st.peak_arena_bytes / 1048576.0, err);
        } else {
            printf("%-6zu %10s %10s %7s %10.1f %10.1f %6.2fx %9.1f %10.2e\n",
                   n, "(skip)", "(skip)", "-",
                   t_o3_m, t_st_m, t_o3_m / t_st_m,
                   (double)st.peak_arena_bytes / 1048576.0, err);
        }
        fflush(stdout);
        free(A); free(B); free(Cbase); free(Cstr);
    }

    /* --------------------------------------------------------------------- */
    /* Experiment 2: Cutoff Sensitivity (N = 2048 & 4096, MT)                */
    /* --------------------------------------------------------------------- */
    printf("\n## Experiment 2: Cutoff Sensitivity (MT F64)\n");
    printf("%-6s %-8s %10s %10s %10s %10s\n",
           "N", "Cutoff", "Time(ms)", "EffGF/s", "LeafCalls", "Arena(MB)");
    printf("-------------------------------------------------------------\n");
    const size_t cut_sizes[] = { 2048, 4096 };
    const size_t cut_vals[]  = { 128, 256, 512, 1024, 2048 };
    for (size_t si = 0; si < 2; ++si) {
        size_t n = cut_sizes[si];
        double* A = (double*)malloc(n * n * sizeof(double));
        double* B = (double*)malloc(n * n * sizeof(double));
        double* C = (double*)malloc(n * n * sizeof(double));
        for (size_t i = 0; i < n * n; ++i) { A[i] = rng_uniform(&seed); B[i] = rng_uniform(&seed); }
        double flops = 2.0 * (double)n * (double)n * (double)n;
        for (size_t ci = 0; ci < sizeof(cut_vals) / sizeof(cut_vals[0]); ++ci) {
            size_t cut = cut_vals[ci];
            if (cut > n) continue;
            RCRE_StrassenStats st = {0};
            double t0 = now_ms();
            (void)rcre_strassen_gemm_f64_mt(pool, n, A, n, B, n, C, n, cut, &st);
            double dt = now_ms() - t0;
            printf("%-6zu %-8zu %10.1f %10.1f %10zu %10.1f\n",
                   n, cut, dt, (flops / (dt * 1e-3)) / 1e9, st.leaf_calls,
                   (double)st.peak_arena_bytes / 1048576.0);
            fflush(stdout);
        }
        free(A); free(B); free(C);
    }

    /* --------------------------------------------------------------------- */
    /* Experiment 3: F32 Crossover Sweep (cutoff = 512)                      */
    /* --------------------------------------------------------------------- */
    printf("\n## Experiment 3: F32 Crossover Sweep (cutoff = 512)\n");
    printf("%-6s %10s %10s %7s %10s %10s %7s %9s %10s\n",
           "N", "O3-1t(ms)", "Str-1t", "Ratio", "O3-MT(ms)", "Str-MT", "Ratio", "Arena(MB)", "RelFrob");
    printf("-------------------------------------------------------------------------------------\n");
    const size_t f32_sizes[] = { 512, 1024, 2048, 4096 };
    for (size_t si = 0; si < sizeof(f32_sizes) / sizeof(f32_sizes[0]); ++si) {
        size_t n = f32_sizes[si];
        float* A = (float*)malloc(n * n * sizeof(float));
        float* B = (float*)malloc(n * n * sizeof(float));
        float* Cbase = (float*)malloc(n * n * sizeof(float));
        float* Cstr  = (float*)malloc(n * n * sizeof(float));
        for (size_t i = 0; i < n * n; ++i) { A[i] = (float)rng_uniform(&seed); B[i] = (float)rng_uniform(&seed); }

        double t_o3_1 = 0, t_st_1 = 0;
        RCRE_StrassenStats st = {0};
        if (n <= 2048) {
            double t0 = now_ms();
            rcre_hal.gemm_f32(n, n, n, 1.0f, A, n, B, n, 0.0f, Cbase, n);
            t_o3_1 = now_ms() - t0;

            RCRE_Arena* ar = rcre_arena_create(rcre_strassen_arena_estimate(n, sizeof(float), 512));
            t0 = now_ms();
            (void)rcre_strassen_gemm_f32(n, A, n, B, n, Cstr, n, 512, ar, &st);
            t_st_1 = now_ms() - t0;
            rcre_arena_destroy(ar);
        }

        double t0 = now_ms();
        rcre_baseline_gemm_f32_mt(pool, n, A, n, B, n, Cbase, n);
        double t_o3_m = now_ms() - t0;

        t0 = now_ms();
        (void)rcre_strassen_gemm_f32_mt(pool, n, A, n, B, n, Cstr, n, 512, &st);
        double t_st_m = now_ms() - t0;

        double err = rel_frob_f32(n, Cbase, Cstr);
        if (n <= 2048) {
            printf("%-6zu %10.1f %10.1f %6.2fx %10.1f %10.1f %6.2fx %9.1f %10.2e\n",
                   n, t_o3_1, t_st_1, t_o3_1 / t_st_1,
                   t_o3_m, t_st_m, t_o3_m / t_st_m,
                   (double)st.peak_arena_bytes / 1048576.0, err);
        } else {
            printf("%-6zu %10s %10s %7s %10.1f %10.1f %6.2fx %9.1f %10.2e\n",
                   n, "(skip)", "(skip)", "-",
                   t_o3_m, t_st_m, t_o3_m / t_st_m,
                   (double)st.peak_arena_bytes / 1048576.0, err);
        }
        fflush(stdout);
        free(A); free(B); free(Cbase); free(Cstr);
    }

    /* --------------------------------------------------------------------- */
    /* Experiment 4: Numerical Stability vs Recursion Depth (N = 512)        */
    /* --------------------------------------------------------------------- */
    printf("\n## Experiment 4: Numerical Stability Stress Test (N = 512, F64 & F32)\n");
    printf("%-16s %-7s %12s %12s %12s\n",
           "Distribution", "Depth", "F64 RelFrob", "F64 MaxAbs", "F32 RelFrob");
    printf("------------------------------------------------------------------\n");
    {
        size_t n = 512;
        double* A = (double*)malloc(n * n * sizeof(double));
        double* B = (double*)malloc(n * n * sizeof(double));
        double* Cref = (double*)malloc(n * n * sizeof(double));
        double* Cgot = (double*)malloc(n * n * sizeof(double));
        float* Af = (float*)malloc(n * n * sizeof(float));
        float* Bf = (float*)malloc(n * n * sizeof(float));
        float* Cfref = (float*)malloc(n * n * sizeof(float));
        float* Cfgot = (float*)malloc(n * n * sizeof(float));

        const size_t depths[] = { 1, 2, 3, 4 };
        for (int dist = 0; dist < 2; ++dist) {
            const char* dname = dist ? "wide 10^[-6,+6]" : "uniform [-1,1]";
            for (size_t i = 0; i < n * n; ++i) {
                A[i] = dist ? rng_wide(&seed) : rng_uniform(&seed);
                B[i] = dist ? rng_wide(&seed) : rng_uniform(&seed);
                Af[i] = (float)A[i];
                Bf[i] = (float)B[i];
            }
            rcre_linalg_gemm_blocked_f64(n, n, n, 1.0, A, n, B, n, 0.0, Cref, n);
            rcre_hal.gemm_f32(n, n, n, 1.0f, Af, n, Bf, n, 0.0f, Cfref, n);

            for (size_t di = 0; di < 4; ++di) {
                size_t d = depths[di];
                size_t cut = n >> d;
                RCRE_Arena* ar64 = rcre_arena_create(rcre_strassen_arena_estimate(n, sizeof(double), cut));
                RCRE_Arena* ar32 = rcre_arena_create(rcre_strassen_arena_estimate(n, sizeof(float), cut));
                RCRE_StrassenStats st = {0};
                (void)rcre_strassen_gemm_f64(n, A, n, B, n, Cgot, n, cut, ar64, &st);
                (void)rcre_strassen_gemm_f32(n, Af, n, Bf, n, Cfgot, n, cut, ar32, &st);
                double mx = 0.0;
                double e64 = rel_frob_f64(n, Cref, Cgot, &mx);
                double e32 = rel_frob_f32(n, Cfref, Cfgot);
                printf("%-16s %-7zu %12.3e %12.3e %12.3e\n", dname, d, e64, mx, e32);
                rcre_arena_destroy(ar64);
                rcre_arena_destroy(ar32);
            }
        }
        free(A); free(B); free(Cref); free(Cgot);
        free(Af); free(Bf); free(Cfref); free(Cfgot);
    }

    rcre_threadpool_destroy(pool);
    return 0;
}
