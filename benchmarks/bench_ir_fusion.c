/**
 * @file bench_ir_fusion.c
 * @brief Compares lazy fused RCRE_IR execution vs unfused eager multi-pass loops.
 */

#include "rcre_ir.h"
#include <math.h>
#include <stdio.h>
#include <time.h>

static double bench_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

int main(void) {
    rcre_hal_init();
    RCRE_Arena* arena = rcre_arena_create(64 * 1024 * 1024);
    RCRE_Device dev;
    if (rcre_device_open(&dev, RCRE_DEV_CPU_SIMD, nullptr) != RCRE_OK) return 1;

    printf("===================================================================\n");
    printf("  RCRE Lazy Fusion Benchmark (CPU-SIMD Fused vs Eager Multi-Pass) \n");
    printf("===================================================================\n");

    /* 1. 6-op elementwise chain (262,144 floats) */
    {
        const size_t N = 262144;
        const int iters = 40;
        float* x = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        float* b = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        float* t1 = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        float* t2 = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        float* t3 = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        float* t4 = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        float* t5 = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        float* out = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        for (size_t i = 0; i < N; ++i) { x[i] = (float)(i % 64) * 0.05f - 1.5f; b[i] = 0.25f; }

        double t0 = bench_ms();
        for (int it = 0; it < iters; ++it) {
            for (size_t i = 0; i < N; ++i) t1[i] = x[i] * 1.5f;
            for (size_t i = 0; i < N; ++i) t2[i] = t1[i] + b[i];
            for (size_t i = 0; i < N; ++i) t3[i] = t2[i] > 0.0f ? t2[i] : 0.0f;
            for (size_t i = 0; i < N; ++i) t4[i] = t3[i] + 1.0f;
            for (size_t i = 0; i < N; ++i) t5[i] = sqrtf(t4[i]);
            for (size_t i = 0; i < N; ++i) out[i] = t5[i] * 2.0f;
        }
        double eager_ms = (bench_ms() - t0) / iters;

        RCRE_ArenaTemp tmp = rcre_arena_temp_begin(arena);
        double f_sum = 0.0;
        RCRE_RealizeStats st = {0};
        for (int it = 0; it < iters; ++it) {
            rcre_arena_temp_end(tmp);
            RCRE_IRGraph* g = rcre_ir_graph_create(arena, 64);
            int32_t X = rcre_ir_buffer(g, x, (size_t[1]){N}, 1, RCRE_DTYPE_F32, false, "x");
            int32_t B = rcre_ir_buffer(g, b, (size_t[1]){N}, 1, RCRE_DTYPE_F32, false, "b");
            int32_t y = rcre_ir_binary(g, RCRE_UOP_MUL,
                rcre_ir_unary(g, RCRE_UOP_SQRT,
                    rcre_ir_binary(g, RCRE_UOP_ADD,
                        rcre_ir_relu(g, rcre_ir_binary(g, RCRE_UOP_ADD,
                            rcre_ir_binary(g, RCRE_UOP_MUL, X, rcre_ir_const_scalar(g, 1.5f)), B)),
                        rcre_ir_const_scalar(g, 1.0f))),
                rcre_ir_const_scalar(g, 2.0f));
            double ft0 = bench_ms();
            if (rcre_ir_realize(&dev, g, &y, 1, arena, &st) != RCRE_OK) {
                fprintf(stderr, "ERROR: 6-op elementwise rcre_ir_realize failed\n");
                return 1;
            }
            f_sum += bench_ms() - ft0;
            if (it == 0) {
                const float* yptr = rcre_ir_data_f32(g, y);
                if (!yptr) { fprintf(stderr, "ERROR: null output ptr\n"); return 1; }
                for (size_t i = 0; i < N; i += 4099) {
                    if (fabsf(yptr[i] - out[i]) > 1e-4f) {
                        fprintf(stderr, "ERROR: mismatch at %zu: %f vs %f\n", i, yptr[i], out[i]);
                        return 1;
                    }
                }
            }
        }
        double fused_ms = f_sum / iters;
        printf("6-Op Elementwise (%zuK): eager=%.3f ms  fused=%.3f ms (%.2fx) | mem: %.2f MB vs %.2f MB (%.1fx less) | kernels=%zu\n",
               N / 1024, eager_ms, fused_ms, eager_ms / fused_ms,
               (double)st.peak_arena_bytes / (1024.0 * 1024.0),
               (double)st.eager_equiv_bytes / (1024.0 * 1024.0),
               st.peak_arena_bytes ? (double)st.eager_equiv_bytes / (double)st.peak_arena_bytes : 1.0,
               st.num_kernels);
        rcre_arena_temp_end(tmp);
    }

    /* 2. MatMul + Bias + SiLU (128x256 @ 256x256) */
    {
        const size_t M = 128, K = 256, N = 256;
        float* A = RCRE_ARENA_PUSH_ARRAY(arena, float, M * K);
        float* B = RCRE_ARENA_PUSH_ARRAY(arena, float, K * N);
        float* bias = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        for (size_t i = 0; i < M * K; ++i) A[i] = 0.01f * (float)(i % 17);
        for (size_t i = 0; i < K * N; ++i) B[i] = 0.01f * (float)(i % 13);
        for (size_t i = 0; i < N; ++i) bias[i] = 0.1f;

        RCRE_ArenaTemp tmp = rcre_arena_temp_begin(arena);
        RCRE_IRGraph* g = rcre_ir_graph_create(arena, 128);
        int32_t gA = rcre_ir_buffer(g, A, (size_t[2]){M, K}, 2, RCRE_DTYPE_F32, false, "A");
        int32_t gB = rcre_ir_buffer(g, B, (size_t[2]){K, N}, 2, RCRE_DTYPE_F32, false, "B");
        int32_t gb = rcre_ir_buffer(g, bias, (size_t[2]){1, N}, 2, RCRE_DTYPE_F32, false, "bias");
        int32_t y = rcre_ir_silu(g, rcre_ir_binary(g, RCRE_UOP_ADD, rcre_ir_matmul(g, gA, gB), gb));
        RCRE_RealizeStats st = {0};
        if (rcre_ir_realize(&dev, g, &y, 1, arena, &st) != RCRE_OK) {
            fprintf(stderr, "ERROR: MatMul+Bias+SiLU rcre_ir_realize failed\n");
            return 1;
        }
        const float* yptr = rcre_ir_data_f32(g, y);
        if (!yptr || !isfinite(yptr[0]) || !isfinite(yptr[M * N - 1])) {
            fprintf(stderr, "ERROR: MatMul+Bias+SiLU produced invalid output\n");
            return 1;
        }
        printf("MatMul+Bias+SiLU (128x256x256): %.3f ms | mem: %.2f MB vs %.2f MB (%.1fx less) | kernels=%zu fused=%zu\n",
               st.elapsed_ms,
               (double)st.peak_arena_bytes / (1024.0 * 1024.0),
               (double)st.eager_equiv_bytes / (1024.0 * 1024.0),
               st.peak_arena_bytes ? (double)st.eager_equiv_bytes / (double)st.peak_arena_bytes : 1.0,
               st.num_kernels, st.fused_ops);
        rcre_arena_temp_end(tmp);
    }

    rcre_device_close(&dev);
    rcre_arena_destroy(arena);
    return 0;
}
