/**
 * @file test_hal.c
 * @brief Unit tests for RCRE Hardware Abstraction Layer & SIMD Micro-Kernels
 */

#include "rcre.h"
#include "hal_internal.h"
#include "test_framework.h"
#include <math.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#define EPSILON 1e-4f

static void test_cpu_probe_and_backend(void) {
    rcre_hal_init();

    uint32_t feats = rcre_cpu_get_features();
    const char* brand = rcre_cpu_get_brand();
    ASSERT_TRUE(feats & RCRE_CPU_FEAT_SCALAR);
    ASSERT_NOT_NULL(brand);
    ASSERT_TRUE(brand[0] != '\0');

#if defined(__ARM_NEON) || defined(__aarch64__)
    ASSERT_TRUE(feats & RCRE_CPU_FEAT_NEON);
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    ASSERT_TRUE(feats & RCRE_CPU_FEAT_AVX2);
#endif

#if defined(__wasm_simd128__)
    ASSERT_TRUE(feats & RCRE_CPU_FEAT_WASM_SIMD);
#endif
}

static void test_hal_dot_f32(void) {
    const size_t test_sizes[] = {1, 3, 4, 7, 8, 15, 16, 23, 32, 63, 64, 127, 256, 1024};
    const size_t num_sizes = sizeof(test_sizes) / sizeof(test_sizes[0]);

    for (size_t s = 0; s < num_sizes; ++s) {
        size_t n = test_sizes[s];
        float* x = (float*)malloc(n * sizeof(float));
        float* y = (float*)malloc(n * sizeof(float));
        ASSERT_NOT_NULL(x);
        ASSERT_NOT_NULL(y);

        float scalar_truth = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            x[i] = (float)((int)(i % 17) - 8) * 0.25f;
            y[i] = (float)((int)(i % 13) - 6) * 0.5f;
            scalar_truth += x[i] * y[i];
        }

        float simd_result = rcre_hal.dot_f32(x, y, n);
        float diff = fabsf(simd_result - scalar_truth);
        float tolerance = (fabsf(scalar_truth) + 1.0f) * EPSILON;
        ASSERT_TRUE(diff <= tolerance);

        free(x);
        free(y);
    }
}

static void test_hal_axpy_f32(void) {
    const size_t n = 250; /* Non-multiple of 16 */
    float* x = (float*)malloc(n * sizeof(float));
    float* y_simd = (float*)malloc(n * sizeof(float));
    float* y_ref = (float*)malloc(n * sizeof(float));
    ASSERT_NOT_NULL(x);
    ASSERT_NOT_NULL(y_simd);
    ASSERT_NOT_NULL(y_ref);

    float alpha = 2.5f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = (float)(i + 1) * 0.1f;
        y_simd[i] = (float)(i % 7) * 0.5f;
        y_ref[i] = y_simd[i];
    }

    /* Compute reference */
    for (size_t i = 0; i < n; ++i) {
        y_ref[i] += alpha * x[i];
    }

    rcre_hal.axpy_f32(n, alpha, x, y_simd);
    ASSERT_FLOAT_ARRAY_NEAR(y_ref, y_simd, n, EPSILON);

    free(x);
    free(y_simd);
    free(y_ref);
}

static void test_hal_gemm_f32(void) {
    /* Test non-multiple dimensions: M=37, N=43, K=29 */
    const size_t M = 37;
    const size_t N = 43;
    const size_t K = 29;

    const size_t lda = K + 4;
    const size_t ldb = N + 2;
    const size_t ldc = N + 3;

    float* A = (float*)malloc(M * lda * sizeof(float));
    float* B = (float*)malloc(K * ldb * sizeof(float));
    float* C_simd = (float*)malloc(M * ldc * sizeof(float));
    float* C_ref  = (float*)malloc(M * ldc * sizeof(float));
    ASSERT_NOT_NULL(A);
    ASSERT_NOT_NULL(B);
    ASSERT_NOT_NULL(C_simd);
    ASSERT_NOT_NULL(C_ref);

    for (size_t i = 0; i < M * lda; ++i) A[i] = (float)((int)(i % 11) - 5) * 0.2f;
    for (size_t i = 0; i < K * ldb; ++i) B[i] = (float)((int)(i % 7) - 3) * 0.3f;
    for (size_t i = 0; i < M * ldc; ++i) {
        C_simd[i] = (float)(i % 5) * 0.1f;
        C_ref[i]  = C_simd[i];
    }

    float alpha = 1.5f;
    float beta  = 0.75f;

    /* Compute reference C_ref = alpha * A * B + beta * C */
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                sum += A[i * lda + k] * B[k * ldb + j];
            }
            C_ref[i * ldc + j] = alpha * sum + beta * C_ref[i * ldc + j];
        }
    }

    rcre_hal.gemm_f32(M, N, K, alpha, A, lda, B, ldb, beta, C_simd, ldc);
    ASSERT_FLOAT_ARRAY_NEAR(C_ref, C_simd, M * ldc, 1e-3f);

    free(A);
    free(B);
    free(C_simd);
    free(C_ref);
}

static void test_hal_rgb_to_gray_u8(void) {
    const size_t num_pixels = 345; /* Non-multiple of 16 */
    uint8_t* rgb = (uint8_t*)malloc(num_pixels * 3);
    uint8_t* gray_simd = (uint8_t*)malloc(num_pixels);
    uint8_t* gray_ref  = (uint8_t*)malloc(num_pixels);
    ASSERT_NOT_NULL(rgb);
    ASSERT_NOT_NULL(gray_simd);
    ASSERT_NOT_NULL(gray_ref);

    for (size_t i = 0; i < num_pixels * 3; ++i) {
        rgb[i] = (uint8_t)(i * 37 + 13);
    }

    /* Scalar 15-bit fixed point reference */
    for (size_t i = 0; i < num_pixels; ++i) {
        uint32_t r = rgb[i * 3 + 0];
        uint32_t g = rgb[i * 3 + 1];
        uint32_t b = rgb[i * 3 + 2];
        gray_ref[i] = (uint8_t)((9798 * r + 19235 * g + 3735 * b + 16384) >> 15);
    }

    rcre_hal.rgb_to_gray_u8(rgb, gray_simd, num_pixels);
    ASSERT_MEM_EQ(gray_ref, gray_simd, num_pixels); /* Exact bit match */

    free(rgb);
    free(gray_simd);
    free(gray_ref);
}

static void test_hal_simd_byte_scanners(void) {
    /* Large buffer (> 255 * 64 = 16,320 bytes) to exercise uint8 lane overflow batching */
    const size_t N = 40019;
    uint8_t* buf = (uint8_t*)malloc(N);
    ASSERT_NOT_NULL(buf);
    memset(buf, '.', N);

    /* Test find_byte at every SIMD lane alignment & boundary */
    const size_t positions[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 511, 16384, 40018};
    for (size_t p = 0; p < sizeof(positions) / sizeof(positions[0]); ++p) {
        size_t pos = positions[p];
        buf[pos] = '\n';
        /* Also test unaligned base pointer (+1, +3, +7) */
        for (size_t skew = 0; skew <= 7 && skew <= pos; ++skew) {
            size_t found = rcre_hal.find_byte(buf + skew, N - skew, '\n');
            ASSERT_UINT_EQ(pos - skew, found);
        }
        buf[pos] = '.';
    }
    ASSERT_UINT_EQ(RCRE_NPOS, rcre_hal.find_byte(buf, N, '\n'));

    /* Test dense count_byte (every byte matches -> tests >255 uint8 accumulator saturation safety) */
    ASSERT_UINT_EQ(N, rcre_hal.count_byte(buf, N, '.'));
    ASSERT_UINT_EQ(0, rcre_hal.count_byte(buf, N, '\n'));

    /* Sparse pseudo-random pattern parity vs scalar */
    size_t expected_nl = 0;
    for (size_t i = 0; i < N; ++i) {
        if ((i * 131 + 17) % 29 == 0) {
            buf[i] = '\n';
            expected_nl++;
        }
    }
    ASSERT_UINT_EQ(expected_nl, rcre_hal.count_byte(buf, N, '\n'));

    free(buf);
}

static void test_cpu_topology_and_pressure(void) {
    RCRE_CpuTopology topo = rcre_cpu_get_topology();
    ASSERT_TRUE(topo.logical_cores >= 1);
    ASSERT_TRUE(topo.perf_cores >= 1);
    ASSERT_TRUE(topo.effective_quota_cores >= 1);
    ASSERT_TRUE(topo.effective_quota_cores <= topo.logical_cores);
    ASSERT_TRUE(topo.l1d_bytes >= 16384U);
    ASSERT_TRUE(topo.l2_bytes >= 65536U);
    ASSERT_TRUE(topo.cache_line_bytes == 64U || topo.cache_line_bytes == 128U);

    int pressure = rcre_cpu_get_memory_pressure();
    ASSERT_TRUE(pressure >= 0 && pressure <= 2);

    /* Verify cache-derived BLIS driver shrinks tiles gracefully on small scratch arena */
    const size_t N = 96;
    RCRE_Arena* small = rcre_arena_create(64U * 1024U);
    RCRE_Arena* large = rcre_arena_create(16U * 1024U * 1024U);
    ASSERT_NOT_NULL(small);
    ASSERT_NOT_NULL(large);
    float *A = malloc(N * N * 4), *B = malloc(N * N * 4),
          *C1 = calloc(N * N, 4), *C2 = calloc(N * N, 4);
    for (size_t i = 0; i < N * N; ++i) {
        A[i] = (float)((int)(i % 13) - 6) * 0.05f;
        B[i] = (float)((int)(i % 11) - 5) * 0.05f;
    }
    rcre_linalg_gemm_f32_ex(false, false, N, N, N, 1.0f, A, N, B, N, 0.0f, C1, N, small);
    rcre_linalg_gemm_f32_ex(false, false, N, N, N, 1.0f, A, N, B, N, 0.0f, C2, N, large);
    ASSERT_TRUE(small->offset == 0U);
    ASSERT_TRUE(large->offset == 0U);
    for (size_t i = 0; i < N * N; ++i) {
        ASSERT_FLOAT_NEAR(C2[i], C1[i], 1e-4f);
    }
    free(A); free(B); free(C1); free(C2);
    rcre_arena_destroy(small);
    rcre_arena_destroy(large);
}

static void hal_mt_init_task(void* arg, size_t task_id) {
    atomic_size_t* ok_count = (atomic_size_t*)arg;
    rcre_hal_init();
    float a[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float b[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    float d = rcre_hal.dot_f32(a, b, 8);
    if (fabsf(d - 36.0f) < 1e-4f && rcre_hal.backend_name != nullptr) {
        (void)task_id;
        atomic_fetch_add(ok_count, 1);
    }
}

static void test_hal_concurrent_init_and_dispatch(void) {
    RCRE_ThreadPool* pool = rcre_threadpool_create(8);
    ASSERT_NOT_NULL(pool);
    atomic_size_t ok_count = 0;
    rcre_threadpool_parallel_for(pool, 64, hal_mt_init_task, &ok_count);
    ASSERT_UINT_EQ(64, atomic_load(&ok_count));
    rcre_threadpool_destroy(pool);
}

static void test_hal_gemm_f32_ex_and_edge_cases(void) {
    struct { size_t M, N, K; } shapes[] = {
        {1, 1, 1}, {3, 5, 7}, {7, 11, 13}, {8, 12, 16}, {9, 13, 17},
        {37, 43, 29}, {65, 73, 131}, {129, 97, 65},
    };
    RCRE_Arena* big_arena = rcre_arena_create(2 * 1024 * 1024);
    RCRE_Arena* tiny_arena = rcre_arena_create(128);
    ASSERT_NOT_NULL(big_arena);
    ASSERT_NOT_NULL(tiny_arena);

    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
        size_t M = shapes[s].M, N = shapes[s].N, K = shapes[s].K;
        for (int transA = 0; transA < 2; ++transA) {
            for (int transB = 0; transB < 2; ++transB) {
                size_t a_rows = transA ? K : M, a_cols = transA ? M : K;
                size_t b_rows = transB ? N : K, b_cols = transB ? K : N;
                size_t lda = a_cols + 3, ldb = b_cols + 2, ldc = N + 5;
                float* A = (float*)malloc(a_rows * lda * sizeof(float));
                float* B = (float*)malloc(b_rows * ldb * sizeof(float));
                float* C0 = (float*)malloc(M * ldc * sizeof(float));
                float* C_ref = (float*)malloc(M * ldc * sizeof(float));
                float* C_stk = (float*)malloc(M * ldc * sizeof(float));
                float* C_arn = (float*)malloc(M * ldc * sizeof(float));
                float* C_tny = (float*)malloc(M * ldc * sizeof(float));
                ASSERT_TRUE(A && B && C0 && C_ref && C_stk && C_arn && C_tny);

                for (size_t i = 0; i < a_rows * lda; ++i) A[i] = (float)((int)(i % 19) - 9) * 0.1f;
                for (size_t i = 0; i < b_rows * ldb; ++i) B[i] = (float)((int)(i % 17) - 8) * 0.1f;
                for (size_t i = 0; i < M * ldc; ++i) C0[i] = (float)((int)(i % 11) - 5) * 0.2f;

                /* General alpha/beta */
                float alpha = -1.5f, beta = 0.5f;
                memcpy(C_ref, C0, M * ldc * sizeof(float));
                memcpy(C_stk, C0, M * ldc * sizeof(float));
                memcpy(C_arn, C0, M * ldc * sizeof(float));
                memcpy(C_tny, C0, M * ldc * sizeof(float));

                size_t off_before = big_arena->offset;
                rcre_scalar_gemm_f32_ex(transA != 0, transB != 0, M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc, nullptr);
                rcre_linalg_gemm_f32_ex(transA != 0, transB != 0, M, N, K, alpha, A, lda, B, ldb, beta, C_stk, ldc, nullptr);
                rcre_linalg_gemm_f32_ex(transA != 0, transB != 0, M, N, K, alpha, A, lda, B, ldb, beta, C_arn, ldc, big_arena);
                rcre_linalg_gemm_f32_ex(transA != 0, transB != 0, M, N, K, alpha, A, lda, B, ldb, beta, C_tny, ldc, tiny_arena);
                ASSERT_UINT_EQ(off_before, big_arena->offset);

                float tol = 1e-3f * (float)(K > 16 ? (double)K / 16.0 : 1.0);
                for (size_t i = 0; i < M; ++i) {
                    for (size_t j = 0; j < N; ++j) {
                        size_t idx = i * ldc + j;
                        ASSERT_TRUE(fabsf(C_stk[idx] - C_ref[idx]) <= tol);
                        ASSERT_TRUE(fabsf(C_arn[idx] - C_ref[idx]) <= tol);
                        ASSERT_TRUE(fabsf(C_tny[idx] - C_ref[idx]) <= tol);
                    }
                }

                /* NaN-safe beta == 0 */
                for (size_t i = 0; i < M * ldc; ++i) C_stk[i] = NAN;
                rcre_linalg_gemm_f32_ex(transA != 0, transB != 0, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C_stk, ldc, nullptr);
                for (size_t i = 0; i < M; ++i) {
                    for (size_t j = 0; j < N; ++j) {
                        ASSERT_TRUE(!isnan(C_stk[i * ldc + j]));
                    }
                }

                /* alpha == 0 */
                memcpy(C_stk, C0, M * ldc * sizeof(float));
                rcre_linalg_gemm_f32_ex(transA != 0, transB != 0, M, N, K, 0.0f, A, lda, B, ldb, 0.5f, C_stk, ldc, nullptr);
                for (size_t i = 0; i < M; ++i)
                    for (size_t j = 0; j < N; ++j)
                        ASSERT_TRUE(C_stk[i * ldc + j] == C0[i * ldc + j] * 0.5f);

                /* K == 0 */
                memcpy(C_stk, C0, M * ldc * sizeof(float));
                rcre_linalg_gemm_f32_ex(transA != 0, transB != 0, M, N, 0, 2.0f, A, lda, B, ldb, 0.0f, C_stk, ldc, nullptr);
                for (size_t i = 0; i < M; ++i)
                    for (size_t j = 0; j < N; ++j)
                        ASSERT_TRUE(C_stk[i * ldc + j] == 0.0f);

                free(A); free(B); free(C0); free(C_ref); free(C_stk); free(C_arn); free(C_tny);
            }
        }
    }

    /* Bitwise run-to-run determinism check */
    {
        const size_t M = 73, N = 85, K = 69;
        float* A = (float*)malloc(M * K * sizeof(float));
        float* B = (float*)malloc(K * N * sizeof(float));
        float* C1 = (float*)malloc(M * N * sizeof(float));
        float* C2 = (float*)malloc(M * N * sizeof(float));
        for (size_t i = 0; i < M * K; ++i) A[i] = (float)((int)(i % 23) - 11) * 0.05f;
        for (size_t i = 0; i < K * N; ++i) B[i] = (float)((int)(i % 29) - 14) * 0.05f;
        rcre_hal.gemm_f32(M, N, K, 1.0f, A, K, B, N, 0.0f, C1, N);
        rcre_hal.gemm_f32(M, N, K, 1.0f, A, K, B, N, 0.0f, C2, N);
        ASSERT_MEM_EQ(C1, C2, M * N * sizeof(float));
        free(A); free(B); free(C1); free(C2);
    }

    rcre_arena_destroy(big_arena);
    rcre_arena_destroy(tiny_arena);
}

static void test_hal_gemm_i8_and_bf16(void) {
    const size_t sizes[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 33, 64, 71};
    const size_t ns = sizeof(sizes) / sizeof(sizes[0]);

    for (size_t s = 0; s < ns; ++s) {
        size_t M = sizes[s];
        size_t N = sizes[(s + 3) % ns];
        size_t K = sizes[(s + 5) % ns];
        size_t lda = K + 3, ldb = N + 2, ldc = N + 4;

        /* INT8 exact int32 parity (including full -128..127 extremes) */
        int8_t* A8 = (int8_t*)malloc(M * lda);
        int8_t* B8 = (int8_t*)malloc(K * ldb);
        int32_t* C8 = (int32_t*)malloc(M * ldc * sizeof(int32_t));
        int32_t* C8_ref = (int32_t*)malloc(M * ldc * sizeof(int32_t));
        ASSERT_TRUE(A8 && B8 && C8 && C8_ref);
        for (size_t i = 0; i < M * lda; ++i) A8[i] = (int8_t)((int)(i * 37) % 256 - 128);
        for (size_t i = 0; i < K * ldb; ++i) B8[i] = (int8_t)((int)(i * 53) % 256 - 128);
        memset(C8, 0x5A, M * ldc * sizeof(int32_t));
        memset(C8_ref, 0xA5, M * ldc * sizeof(int32_t));
        rcre_hal.gemm_i8(M, N, K, A8, lda, B8, ldb, C8, ldc);
        rcre_scalar_gemm_i8(M, N, K, A8, lda, B8, ldb, C8_ref, ldc);
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
                ASSERT_INT_EQ(C8_ref[i * ldc + j], C8[i * ldc + j]);
#if defined(__ARM_NEON) || defined(__aarch64__)
        rcre_neon_gemm_i8(M, N, K, A8, lda, B8, ldb, C8, ldc);
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
                ASSERT_INT_EQ(C8_ref[i * ldc + j], C8[i * ldc + j]);
#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9))
        if (rcre_cpu_get_features() & RCRE_CPU_FEAT_ARM_DOTPROD) {
            rcre_neon_gemm_i8_sdot(M, N, K, A8, lda, B8, ldb, C8, ldc);
            for (size_t i = 0; i < M; ++i)
                for (size_t j = 0; j < N; ++j)
                    ASSERT_INT_EQ(C8_ref[i * ldc + j], C8[i * ldc + j]);
        }
#endif
#endif
        free(A8); free(B8); free(C8); free(C8_ref);

        /* BF16 parity against scalar (beta=0 NaN-safe + beta=-0.5) */
        uint16_t* Abf = (uint16_t*)malloc(M * lda * sizeof(uint16_t));
        uint16_t* Bbf = (uint16_t*)malloc(K * ldb * sizeof(uint16_t));
        float* fA = (float*)malloc(M * lda * sizeof(float));
        float* fB = (float*)malloc(K * ldb * sizeof(float));
        float* Cbf = (float*)malloc(M * ldc * sizeof(float));
        float* Cbf_ref = (float*)malloc(M * ldc * sizeof(float));
        ASSERT_TRUE(Abf && Bbf && fA && fB && Cbf && Cbf_ref);
        for (size_t i = 0; i < M * lda; ++i) fA[i] = (float)((int)(i % 13) - 6) * 0.25f;
        for (size_t i = 0; i < K * ldb; ++i) fB[i] = (float)((int)(i % 11) - 5) * 0.25f;
        rcre_f32_to_bf16(fA, Abf, M * lda);
        rcre_f32_to_bf16(fB, Bbf, K * ldb);

        /* beta = 0 with NaN-filled C */
        for (size_t i = 0; i < M * ldc; ++i) Cbf[i] = NAN;
        for (size_t i = 0; i < M * ldc; ++i) Cbf_ref[i] = 0.0f;
        rcre_hal.gemm_bf16(M, N, K, 1.5f, Abf, lda, Bbf, ldb, 0.0f, Cbf, ldc);
        rcre_scalar_gemm_bf16(M, N, K, 1.5f, Abf, lda, Bbf, ldb, 0.0f, Cbf_ref, ldc);
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                float ref = Cbf_ref[i * ldc + j];
                float got = Cbf[i * ldc + j];
                ASSERT_TRUE(!isnan(got));
                ASSERT_TRUE(fabsf(got - ref) <= 1e-4f * (fabsf(ref) + 1.0f));
            }
        }

        /* beta = -0.5 */
        for (size_t i = 0; i < M * ldc; ++i) Cbf[i] = Cbf_ref[i] = (float)((int)(i % 9) - 4) * 0.5f;
        rcre_hal.gemm_bf16(M, N, K, 1.5f, Abf, lda, Bbf, ldb, -0.5f, Cbf, ldc);
        rcre_scalar_gemm_bf16(M, N, K, 1.5f, Abf, lda, Bbf, ldb, -0.5f, Cbf_ref, ldc);
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                float ref = Cbf_ref[i * ldc + j];
                float got = Cbf[i * ldc + j];
                ASSERT_TRUE(fabsf(got - ref) <= 1e-4f * (fabsf(ref) + 1.0f));
            }
        }

#if defined(__aarch64__) && (defined(__ARM_FEATURE_BF16) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 10))
        /* Explicitly test BFMMLA kernel even on Apple Silicon (where widen+8x12 is dispatched) */
        if (rcre_cpu_get_features() & RCRE_CPU_FEAT_ARM_BF16) {
            for (size_t i = 0; i < M * ldc; ++i) Cbf[i] = NAN;
            rcre_neon_gemm_bf16_bfmmla(M, N, K, 1.5f, Abf, lda, Bbf, ldb, 0.0f, Cbf, ldc);
            rcre_scalar_gemm_bf16(M, N, K, 1.5f, Abf, lda, Bbf, ldb, 0.0f, Cbf_ref, ldc);
            for (size_t i = 0; i < M; ++i) {
                for (size_t j = 0; j < N; ++j) {
                    float ref = Cbf_ref[i * ldc + j];
                    float got = Cbf[i * ldc + j];
                    ASSERT_TRUE(!isnan(got));
                    ASSERT_TRUE(fabsf(got - ref) <= 1e-4f * (fabsf(ref) + 1.0f));
                }
            }
        }
#endif

        free(Abf); free(Bbf); free(fA); free(fB); free(Cbf); free(Cbf_ref);
    }

    /* Check runtime ARM64 feature flags on Apple Silicon */
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    uint32_t feats = rcre_cpu_get_features();
    ASSERT_TRUE(feats & RCRE_CPU_FEAT_NEON);
    ASSERT_TRUE(feats & RCRE_CPU_FEAT_ARM_DOTPROD);
    /* BF16 and I8MM are ARMv8.6 features: present on M2 and later, absent on
     * M1. The probe must mirror what the OS reports, not assume a chip
     * generation. */
    {
        int has_bf16 = 0, has_i8mm = 0;
        size_t sz = sizeof(int);
        if (sysctlbyname("hw.optional.arm.FEAT_BF16", &has_bf16, &sz, nullptr, 0) != 0) has_bf16 = 0;
        sz = sizeof(int);
        if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &has_i8mm, &sz, nullptr, 0) != 0) has_i8mm = 0;
        ASSERT_TRUE(((feats & RCRE_CPU_FEAT_ARM_BF16) != 0) == (has_bf16 != 0));
        ASSERT_TRUE(((feats & RCRE_CPU_FEAT_ARM_I8MM) != 0) == (has_i8mm != 0));
    }
#endif
}

typedef struct {
    RCRE_ThreadPool* pool;
    const float*     A;
    const float*     B;
    const float*     C_ref;
    size_t           M, N, K;
    atomic_size_t    ok_count;
} NestedGemmCtx;

static void nested_gemm_mt_task(void* arg, size_t task_id) {
    NestedGemmCtx* ctx = (NestedGemmCtx*)arg;
    float C_local[16 * 128];
    (void)task_id;
    memset(C_local, 0, sizeof(C_local));
    rcre_hal_gemm_f32_mt(ctx->pool, ctx->M, ctx->N, ctx->K,
                         1.0f, ctx->A, ctx->K, ctx->B, ctx->N,
                         0.0f, C_local, ctx->N);
    bool ok = true;
    for (size_t i = 0; i < ctx->M * ctx->N; ++i) {
        if (fabsf(C_local[i] - ctx->C_ref[i]) > 1e-3f) {
            ok = false;
            break;
        }
    }
    if (ok) atomic_fetch_add(&ctx->ok_count, 1);
}

static void test_hal_gemm_f32_mt_aspect_ratios_and_nested(void) {
    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    ASSERT_NOT_NULL(pool);

    struct { size_t M, N, K; } shapes[] = {
        {128, 128, 64}, /* square, M-split */
        {256, 13, 64},  /* tall-skinny, M-split */
        {7, 256, 64},   /* short-wide, N-split */
        {11, 300, 64},  /* short-wide, N-split */
        {73, 97, 53},   /* non-multiples, N-split */
        {97, 73, 53},   /* non-multiples, M-split */
    };

    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
        size_t M = shapes[s].M, N = shapes[s].N, K = shapes[s].K;
        size_t lda = K + 3, ldb = N + 5, ldc = N + 4;
        float* A = (float*)malloc(M * lda * sizeof(float));
        float* B = (float*)malloc(K * ldb * sizeof(float));
        float* C0 = (float*)malloc(M * ldc * sizeof(float));
        float* C_ref = (float*)malloc(M * ldc * sizeof(float));
        float* C_mt = (float*)malloc(M * ldc * sizeof(float));
        ASSERT_TRUE(A && B && C0 && C_ref && C_mt);

        for (size_t i = 0; i < M * lda; ++i) A[i] = (float)((int)(i % 17) - 8) * 0.1f;
        for (size_t i = 0; i < K * ldb; ++i) B[i] = (float)((int)(i % 13) - 6) * 0.1f;
        for (size_t i = 0; i < M * ldc; ++i) C0[i] = (float)((int)(i % 11) - 5) * 0.2f;

        /* General alpha/beta */
        memcpy(C_ref, C0, M * ldc * sizeof(float));
        memcpy(C_mt, C0, M * ldc * sizeof(float));
        rcre_hal.gemm_f32(M, N, K, -1.5f, A, lda, B, ldb, 0.5f, C_ref, ldc);
        rcre_hal_gemm_f32_mt(pool, M, N, K, -1.5f, A, lda, B, ldb, 0.5f, C_mt, ldc);
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                ASSERT_TRUE(fabsf(C_mt[i * ldc + j] - C_ref[i * ldc + j]) <= 1e-3f);
            }
        }

        /* NaN-safe beta == 0 */
        for (size_t i = 0; i < M * ldc; ++i) C_mt[i] = NAN;
        rcre_hal.gemm_f32(M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C_ref, ldc);
        rcre_hal_gemm_f32_mt(pool, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C_mt, ldc);
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                ASSERT_TRUE(!isnan(C_mt[i * ldc + j]));
                ASSERT_TRUE(fabsf(C_mt[i * ldc + j] - C_ref[i * ldc + j]) <= 1e-3f);
            }
        }

        free(A); free(B); free(C0); free(C_ref); free(C_mt);
    }

    /* Nested MT GEMM inside a worker task on the same pool must not deadlock */
    {
        const size_t M = 16, N = 128, K = 32;
        float A[16 * 32], B[32 * 128], C_ref[16 * 128];
        for (size_t i = 0; i < M * K; ++i) A[i] = (float)((int)(i % 15) - 7) * 0.05f;
        for (size_t i = 0; i < K * N; ++i) B[i] = (float)((int)(i % 11) - 5) * 0.05f;
        rcre_hal.gemm_f32(M, N, K, 1.0f, A, K, B, N, 0.0f, C_ref, N);
        NestedGemmCtx ctx = {
            .pool = pool, .A = A, .B = B, .C_ref = C_ref,
            .M = M, .N = N, .K = K, .ok_count = 0
        };
        rcre_threadpool_parallel_for(pool, 16, nested_gemm_mt_task, &ctx);
        ASSERT_UINT_EQ(16, atomic_load(&ctx.ok_count));
    }

    rcre_threadpool_destroy(pool);
}

int main(void) {
    test_suite_begin("RCRE Hardware Abstraction Layer & SIMD (HAL-REQ-01 to 04)");
    TEST_RUN(test_cpu_probe_and_backend);
    TEST_RUN(test_hal_dot_f32);
    TEST_RUN(test_hal_axpy_f32);
    TEST_RUN(test_hal_gemm_f32);
    TEST_RUN(test_hal_gemm_f32_ex_and_edge_cases);
    TEST_RUN(test_hal_gemm_i8_and_bf16);
    TEST_RUN(test_hal_rgb_to_gray_u8);
    TEST_RUN(test_hal_simd_byte_scanners);
    TEST_RUN(test_cpu_topology_and_pressure);
    TEST_RUN(test_hal_concurrent_init_and_dispatch);
    TEST_RUN(test_hal_gemm_f32_mt_aspect_ratios_and_nested);
    return test_suite_report();
}
