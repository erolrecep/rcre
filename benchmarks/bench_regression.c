/**
 * @file bench_regression.c
 * @brief Multi-architecture regression benchmark suite (median, p99, min, max, throughput).
 *
 * Usage:
 *   ./bin/bench_regression [--json] [--samples N]
 *
 * Environment:
 *   RCRE_BENCH_SAMPLES   Default sample count per benchmark (default: 25)
 */

#include "rcre.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BENCH_WARMUP_RUNS 3
#define BENCH_DEFAULT_SAMPLES 25
#define BENCH_MIN_SAMPLES 3
#define BENCH_MAX_SAMPLES 500
#define BENCH_COUNT 10

typedef struct {
    const char* name;
    const char* unit;
    double min_ms;
    double median_ms;
    double p99_ms;
    double max_ms;
    double throughput;
} BenchResult;

typedef struct {
    uint32_t* out;
} TpFineCtx;

static volatile uint64_t g_sink = 0;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static void summarize_samples(BenchResult* res, const char* name, const char* unit,
                              double* samples, size_t n, double work_units) {
    qsort(samples, n, sizeof(double), cmp_double);
    double min_ms = samples[0];
    double max_ms = samples[n - 1];
    double median_ms;
    if ((n & 1u) == 1u) {
        median_ms = samples[n / 2u];
    } else {
        median_ms = 0.5 * (samples[n / 2u - 1u] + samples[n / 2u]);
    }
    size_t p99_idx = (size_t)ceil(0.99 * (double)n);
    if (p99_idx > 0u) p99_idx -= 1u;
    if (p99_idx >= n) p99_idx = n - 1u;
    double p99_ms = samples[p99_idx];
    double throughput = (median_ms > 0.0) ? (work_units / (median_ms * 1e-3)) : 0.0;

    res->name = name;
    res->unit = unit;
    res->min_ms = min_ms;
    res->median_ms = median_ms;
    res->p99_ms = p99_ms;
    res->max_ms = max_ms;
    res->throughput = throughput;
}

static void print_json_escaped(const char* s) {
    putchar('"');
    for (const unsigned char* p = (const unsigned char*)s; p && *p; ++p) {
        unsigned char c = *p;
        if (c == '"') {
            fputs("\\\"", stdout);
        } else if (c == '\\') {
            fputs("\\\\", stdout);
        } else if (c == '\b') {
            fputs("\\b", stdout);
        } else if (c == '\f') {
            fputs("\\f", stdout);
        } else if (c == '\n') {
            fputs("\\n", stdout);
        } else if (c == '\r') {
            fputs("\\r", stdout);
        } else if (c == '\t') {
            fputs("\\t", stdout);
        } else if (c < 0x20u) {
            printf("\\u%04x", (unsigned int)c);
        } else {
            putchar((int)c);
        }
    }
    putchar('"');
}

static const char* host_arch(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__wasm32__) || defined(__wasm64__)
    return "wasm";
#else
    return "unknown";
#endif
}

static const char* host_os(void) {
#if defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#elif defined(_WIN32)
    return "windows";
#else
    return "unknown";
#endif
}

static const char* host_profile_key(uint32_t features) {
#if defined(__x86_64__) || defined(_M_X64)
    if (features & RCRE_CPU_FEAT_AVX512F) return "x86_64_avx512";
    if (features & RCRE_CPU_FEAT_AVX2) return "x86_64_avx2";
    return "generic_scalar";
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (features & RCRE_CPU_FEAT_NEON) return "arm64_neon";
    return "generic_scalar";
#else
    (void)features;
    return "generic_scalar";
#endif
}

static void host_compiler(char* buf, size_t cap) {
#if defined(__clang__)
#if defined(__apple_build_version__)
    snprintf(buf, cap, "apple-clang %d.%d.%d",
             __clang_major__, __clang_minor__, __clang_patchlevel__);
#else
    snprintf(buf, cap, "clang %d.%d.%d",
             __clang_major__, __clang_minor__, __clang_patchlevel__);
#endif
#elif defined(__GNUC__)
    snprintf(buf, cap, "gcc %d.%d.%d",
             __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#else
    snprintf(buf, cap, "unknown");
#endif
}

static void tp_fine_task(void* arg, size_t task_id) {
    TpFineCtx* ctx = (TpFineCtx*)arg;
    ctx->out[task_id] = (uint32_t)(task_id * 2654435761u + 1u);
}

static size_t parse_samples(int argc, char** argv, bool* out_json) {
    size_t samples = BENCH_DEFAULT_SAMPLES;
    const char* env = getenv("RCRE_BENCH_SAMPLES");
    if (env && env[0]) {
        long v = strtol(env, NULL, 10);
        if (v > 0) samples = (size_t)v;
    }

    *out_json = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--json") == 0) {
            *out_json = true;
        } else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0) samples = (size_t)v;
        }
    }

    if (samples < BENCH_MIN_SAMPLES) samples = BENCH_MIN_SAMPLES;
    if (samples > BENCH_MAX_SAMPLES) samples = BENCH_MAX_SAMPLES;
    return samples;
}

int main(int argc, char** argv) {
    bool json_mode = false;
    size_t num_samples = parse_samples(argc, argv, &json_mode);

    rcre_hal_init();
    RCRE_CpuTopology topo = rcre_cpu_get_topology();
    uint32_t feats = rcre_hal.cpu_features;
    const char* arch = host_arch();
    const char* os = host_os();
    const char* profile_key = host_profile_key(feats);
    const char* cpu_brand = rcre_cpu_get_brand();
    const char* backend = rcre_hal.backend_name ? rcre_hal.backend_name : "unknown";

    char compiler[64];
    host_compiler(compiler, sizeof(compiler));

    char features_hex[16];
    snprintf(features_hex, sizeof(features_hex), "0x%x", feats);

    RCRE_Arena* arena = rcre_arena_create(128u * 1024u * 1024u);
    RCRE_ThreadPool* perf_pool = rcre_threadpool_create_ex(0, RCRE_QOS_PERF);
    RCRE_ThreadPool* default_pool = rcre_threadpool_create(0);
    double* samples = (double*)malloc(num_samples * sizeof(double));
    if (!arena || !perf_pool || !default_pool || !samples) {
        fprintf(stderr, "bench_regression: allocation failed\n");
        free(samples);
        if (default_pool) rcre_threadpool_destroy(default_pool);
        if (perf_pool) rcre_threadpool_destroy(perf_pool);
        if (arena) rcre_arena_destroy(arena);
        return 1;
    }

    BenchResult results[BENCH_COUNT];
    size_t ri = 0;

    /* 1. gemm_f32_512 */
    {
        rcre_arena_reset(arena);
        const size_t N = 512;
        float* A = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        float* B = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        float* C = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        for (size_t i = 0; i < N * N; ++i) {
            A[i] = (float)((int)(i % 17) - 8) * 0.01f;
            B[i] = (float)((int)(i % 13) - 6) * 0.01f;
            C[i] = 0.0f;
        }
        double work = 2.0 * (double)N * (double)N * (double)N * 1e-9;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            rcre_hal.gemm_f32(N, N, N, 1.0f, A, N, B, N, 0.0f, C, N);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            rcre_hal.gemm_f32(N, N, N, 1.0f, A, N, B, N, 0.0f, C, N);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)C[0];
        summarize_samples(&results[ri++], "gemm_f32_512", "GFLOP/s", samples, num_samples, work);
    }

    /* 2. gemm_f32_512_nt */
    {
        rcre_arena_reset(arena);
        const size_t N = 512;
        float* A = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        float* B = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        float* C = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        for (size_t i = 0; i < N * N; ++i) {
            A[i] = (float)((int)(i % 19) - 9) * 0.01f;
            B[i] = (float)((int)(i % 11) - 5) * 0.01f;
            C[i] = 0.0f;
        }
        double work = 2.0 * (double)N * (double)N * (double)N * 1e-9;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            rcre_linalg_gemm_f32_ex(false, true, N, N, N, 1.0f, A, N, B, N, 0.0f, C, N, arena);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            rcre_linalg_gemm_f32_ex(false, true, N, N, N, 1.0f, A, N, B, N, 0.0f, C, N, arena);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)C[0];
        summarize_samples(&results[ri++], "gemm_f32_512_nt", "GFLOP/s", samples, num_samples, work);
    }

    /* 3. gemm_f32_512_mt */
    {
        rcre_arena_reset(arena);
        const size_t N = 512;
        float* A = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        float* B = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        float* C = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        for (size_t i = 0; i < N * N; ++i) {
            A[i] = (float)((int)(i % 17) - 8) * 0.01f;
            B[i] = (float)((int)(i % 13) - 6) * 0.01f;
            C[i] = 0.0f;
        }
        double work = 2.0 * (double)N * (double)N * (double)N * 1e-9;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            rcre_hal_gemm_f32_mt(perf_pool, N, N, N, 1.0f, A, N, B, N, 0.0f, C, N);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            rcre_hal_gemm_f32_mt(perf_pool, N, N, N, 1.0f, A, N, B, N, 0.0f, C, N);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)C[0];
        summarize_samples(&results[ri++], "gemm_f32_512_mt", "GFLOP/s", samples, num_samples, work);
    }

    /* 4. gemm_f32_shortwide_mt (12 x 2048 x 512) */
    {
        rcre_arena_reset(arena);
        const size_t M = 12, N = 2048, K = 512;
        float* A = (float*)rcre_arena_alloc(arena, M * K * sizeof(float), 64);
        float* B = (float*)rcre_arena_alloc(arena, K * N * sizeof(float), 64);
        float* C = (float*)rcre_arena_alloc(arena, M * N * sizeof(float), 64);
        for (size_t i = 0; i < M * K; ++i) A[i] = (float)((int)(i % 13) - 6) * 0.01f;
        for (size_t i = 0; i < K * N; ++i) B[i] = (float)((int)(i % 17) - 8) * 0.01f;
        for (size_t i = 0; i < M * N; ++i) C[i] = 0.0f;
        double work = 2.0 * (double)M * (double)N * (double)K * 1e-9;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            rcre_hal_gemm_f32_mt(perf_pool, M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            rcre_hal_gemm_f32_mt(perf_pool, M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)C[0];
        summarize_samples(&results[ri++], "gemm_f32_shortwide_mt", "GFLOP/s", samples, num_samples, work);
    }

    /* 5. gemm_f64_512 */
    {
        rcre_arena_reset(arena);
        const size_t N = 512;
        double* A = (double*)rcre_arena_alloc(arena, N * N * sizeof(double), 64);
        double* B = (double*)rcre_arena_alloc(arena, N * N * sizeof(double), 64);
        double* C = (double*)rcre_arena_alloc(arena, N * N * sizeof(double), 64);
        for (size_t i = 0; i < N * N; ++i) {
            A[i] = (double)((int)(i % 17) - 8) * 0.01;
            B[i] = (double)((int)(i % 13) - 6) * 0.01;
            C[i] = 0.0;
        }
        double work = 2.0 * (double)N * (double)N * (double)N * 1e-9;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            rcre_hal.gemm_f64(N, N, N, 1.0, A, N, B, N, 0.0, C, N);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            rcre_hal.gemm_f64(N, N, N, 1.0, A, N, B, N, 0.0, C, N);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)C[0];
        summarize_samples(&results[ri++], "gemm_f64_512", "GFLOP/s", samples, num_samples, work);
    }

    /* 6. gemm_i8_512 */
    {
        rcre_arena_reset(arena);
        const size_t N = 512;
        int8_t* A = (int8_t*)rcre_arena_alloc(arena, N * N, 64);
        int8_t* B = (int8_t*)rcre_arena_alloc(arena, N * N, 64);
        int32_t* C = (int32_t*)rcre_arena_alloc(arena, N * N * sizeof(int32_t), 64);
        for (size_t i = 0; i < N * N; ++i) {
            A[i] = (int8_t)((int)(i % 15) - 7);
            B[i] = (int8_t)((int)(i % 11) - 5);
            C[i] = 0;
        }
        double work = 2.0 * (double)N * (double)N * (double)N * 1e-9;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            rcre_hal.gemm_i8(N, N, N, A, N, B, N, C, N);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            rcre_hal.gemm_i8(N, N, N, A, N, B, N, C, N);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)(uint32_t)C[0];
        summarize_samples(&results[ri++], "gemm_i8_512", "GIOP/s", samples, num_samples, work);
    }

    /* 7. gemm_bf16_512 */
    {
        rcre_arena_reset(arena);
        const size_t N = 512;
        uint16_t* A = (uint16_t*)rcre_arena_alloc(arena, N * N * sizeof(uint16_t), 64);
        uint16_t* B = (uint16_t*)rcre_arena_alloc(arena, N * N * sizeof(uint16_t), 64);
        float* C = (float*)rcre_arena_alloc(arena, N * N * sizeof(float), 64);
        for (size_t i = 0; i < N * N; ++i) {
            A[i] = 0x3F80U;
            B[i] = 0x3F00U;
            C[i] = 0.0f;
        }
        double work = 2.0 * (double)N * (double)N * (double)N * 1e-9;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            rcre_hal.gemm_bf16(N, N, N, 1.0f, A, N, B, N, 0.0f, C, N);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            rcre_hal.gemm_bf16(N, N, N, 1.0f, A, N, B, N, 0.0f, C, N);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)C[0];
        summarize_samples(&results[ri++], "gemm_bf16_512", "GFLOP/s", samples, num_samples, work);
    }

    /* 8. gemv_f32_4096 */
    {
        rcre_arena_reset(arena);
        const size_t M = 4096, K = 4096;
        float* A = (float*)rcre_arena_alloc(arena, M * K * sizeof(float), 64);
        float* x = (float*)rcre_arena_alloc(arena, K * sizeof(float), 64);
        float* y = (float*)rcre_arena_alloc(arena, M * sizeof(float), 64);
        for (size_t i = 0; i < M * K; ++i) A[i] = 0.001f;
        for (size_t i = 0; i < K; ++i) x[i] = 1.0f;
        for (size_t i = 0; i < M; ++i) y[i] = 0.0f;
        double work = (double)(M * K + K + M) * (double)sizeof(float) * 1e-9;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            rcre_hal.gemv_f32(M, K, 1.0f, A, K, x, 0.0f, y);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            rcre_hal.gemv_f32(M, K, 1.0f, A, K, x, 0.0f, y);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)y[0];
        summarize_samples(&results[ri++], "gemv_f32_4096", "GB/s", samples, num_samples, work);
    }

    /* 9. tp_fine_grained_4096 */
    {
        rcre_arena_reset(arena);
        const size_t TASKS = 4096;
        uint32_t* out = (uint32_t*)rcre_arena_alloc(arena, TASKS * sizeof(uint32_t), 64);
        TpFineCtx ctx = { .out = out };
        double work = (double)TASKS * 1e-6;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            rcre_threadpool_parallel_for(default_pool, TASKS, tp_fine_task, &ctx);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            rcre_threadpool_parallel_for(default_pool, TASKS, tp_fine_task, &ctx);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)out[TASKS - 1u];
        summarize_samples(&results[ri++], "tp_fine_grained_4096", "Mtasks/s", samples, num_samples, work);
    }

    /* 10. utf8_validate_16m */
    {
        rcre_arena_reset(arena);
        const size_t LEN = 16u * 1024u * 1024u;
        uint8_t* buf = (uint8_t*)rcre_arena_alloc(arena, LEN, 64);
        memset(buf, 'A', LEN);
        double work = (double)LEN * 1e-9;
        bool ok = true;
        for (size_t w = 0; w < BENCH_WARMUP_RUNS; ++w) {
            ok = ok && rcre_hal.utf8_validate(buf, LEN);
        }
        for (size_t s = 0; s < num_samples; ++s) {
            double t0 = now_ms();
            ok = ok && rcre_hal.utf8_validate(buf, LEN);
            samples[s] = now_ms() - t0;
        }
        g_sink ^= (uint64_t)(ok ? 1u : 0u);
        summarize_samples(&results[ri++], "utf8_validate_16m", "GB/s", samples, num_samples, work);
    }

    if (json_mode) {
        printf("{\n");
        printf("  \"schema_version\": 1,\n");
        printf("  \"host\": {\n");
        printf("    \"arch\": "); print_json_escaped(arch); printf(",\n");
        printf("    \"os\": "); print_json_escaped(os); printf(",\n");
        printf("    \"cpu\": "); print_json_escaped(cpu_brand); printf(",\n");
        printf("    \"backend\": "); print_json_escaped(backend); printf(",\n");
        printf("    \"profile_key\": "); print_json_escaped(profile_key); printf(",\n");
        printf("    \"features_hex\": "); print_json_escaped(features_hex); printf(",\n");
        printf("    \"logical_cores\": %u,\n", topo.logical_cores);
        printf("    \"perf_cores\": %u,\n", topo.perf_cores);
        printf("    \"compiler\": "); print_json_escaped(compiler); printf(",\n");
        printf("    \"samples\": %zu\n", num_samples);
        printf("  },\n");
        printf("  \"benchmarks\": {\n");
        for (size_t i = 0; i < ri; ++i) {
            const BenchResult* r = &results[i];
            printf("    ");
            print_json_escaped(r->name);
            printf(": {\n");
            printf("      \"median_ms\": %.6f,\n", r->median_ms);
            printf("      \"p99_ms\": %.6f,\n", r->p99_ms);
            printf("      \"min_ms\": %.6f,\n", r->min_ms);
            printf("      \"max_ms\": %.6f,\n", r->max_ms);
            printf("      \"throughput\": %.4f,\n", r->throughput);
            printf("      \"unit\": "); print_json_escaped(r->unit); printf("\n");
            printf("    }%s\n", (i + 1u < ri) ? "," : "");
        }
        printf("  }\n");
        printf("}\n");
    } else {
        printf("================================================================================\n");
        printf("RCRE Regression Benchmark Suite (samples=%zu, warmup=%d)\n",
               num_samples, BENCH_WARMUP_RUNS);
        printf("Host: %s | %s/%s | Backend: %s | Profile: %s | Features: %s\n",
               cpu_brand, os, arch, backend, profile_key, features_hex);
        printf("Cores: %u logical (%u perf) | Compiler: %s\n",
               topo.logical_cores, topo.perf_cores, compiler);
        printf("================================================================================\n");
        printf("%-24s %9s %9s %9s %9s %10s %-8s\n",
               "Benchmark", "Min(ms)", "Med(ms)", "p99(ms)", "Max(ms)", "Throughput", "Unit");
        printf("--------------------------------------------------------------------------------\n");
        for (size_t i = 0; i < ri; ++i) {
            const BenchResult* r = &results[i];
            printf("%-24s %9.3f %9.3f %9.3f %9.3f %10.2f %-8s\n",
                   r->name, r->min_ms, r->median_ms, r->p99_ms, r->max_ms,
                   r->throughput, r->unit);
        }
        printf("================================================================================\n");
    }

    free(samples);
    rcre_threadpool_destroy(default_pool);
    rcre_threadpool_destroy(perf_pool);
    rcre_arena_destroy(arena);
    return 0;
}
