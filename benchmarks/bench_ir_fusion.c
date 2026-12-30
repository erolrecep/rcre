/**
 * @file bench_ir_fusion.c
 * @brief Compares eager multi-pass C loops vs RCRE_IR CPU-SIMD, cached C-JIT & live Metal GPU.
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

static bool check_parity(const char* label, const float* got, const float* ref,
                         size_t n, float tol) {
    if (!got || !ref) {
        fprintf(stderr, "ERROR: %s null pointer\n", label);
        return false;
    }
    for (size_t i = 0; i < n; i += 257) {
        if (!isfinite(got[i]) || fabsf(got[i] - ref[i]) > tol) {
            fprintf(stderr, "ERROR: %s mismatch at %zu: got=%f ref=%f\n",
                    label, i, got[i], ref[i]);
            return false;
        }
    }
    return true;
}

int main(void) {
    rcre_hal_init();
    RCRE_Arena* arena = rcre_arena_create(128 * 1024 * 1024);
    RCRE_Device d_simd, d_jit, d_mtl;
    if (rcre_device_open(&d_simd, RCRE_DEV_CPU_SIMD, nullptr) != RCRE_OK ||
        rcre_device_open(&d_jit, RCRE_DEV_CPU_C_JIT, nullptr) != RCRE_OK) {
        return 1;
    }
    bool has_metal = rcre_ir_gpu_driver_available(RCRE_DEV_METAL);
    if (has_metal && rcre_device_open(&d_mtl, RCRE_DEV_METAL, nullptr) != RCRE_OK) {
        has_metal = false;
    }

    printf("===========================================================================\n");
    printf("  RCRE Phase 5 Lazy Fusion Benchmark (Eager vs SIMD vs C-JIT vs Metal)\n");
    printf("===========================================================================\n");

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
        float* ref = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        for (size_t i = 0; i < N; ++i) { x[i] = (float)(i % 64) * 0.05f - 1.5f; b[i] = 0.25f; }

        double t0 = bench_ms();
        for (int it = 0; it < iters; ++it) {
            for (size_t i = 0; i < N; ++i) t1[i] = x[i] * 1.5f;
            for (size_t i = 0; i < N; ++i) t2[i] = t1[i] + b[i];
            for (size_t i = 0; i < N; ++i) t3[i] = t2[i] > 0.0f ? t2[i] : 0.0f;
            for (size_t i = 0; i < N; ++i) t4[i] = t3[i] + 1.0f;
            for (size_t i = 0; i < N; ++i) t5[i] = sqrtf(t4[i]);
            for (size_t i = 0; i < N; ++i) ref[i] = t5[i] * 2.0f;
        }
        double eager_ms = (bench_ms() - t0) / iters;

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
        RCRE_Schedule sched;
        if (rcre_ir_schedule(g, &y, 1, arena, &sched) != RCRE_OK) return 1;

        RCRE_ArenaTemp tmp = rcre_arena_temp_begin(arena);
        RCRE_RealizeStats st = {0};

        /* CPU-SIMD steady-state (reused schedule) */
        double simd_sum = 0.0;
        for (int it = 0; it < iters; ++it) {
            rcre_arena_temp_end(tmp);
            if (rcre_ir_exec_schedule(&d_simd, g, &sched, arena, &st) != RCRE_OK) return 1;
            if (it == 0 && !check_parity("elem-simd", rcre_ir_data_f32(g, y), ref, N, 1e-4f)) return 1;
            simd_sum += st.elapsed_ms;
        }
        double simd_ms = simd_sum / iters;

        /* CPU-C-JIT warm cache */
        rcre_arena_temp_end(tmp);
        if (rcre_ir_exec_schedule(&d_jit, g, &sched, arena, &st) != RCRE_OK) return 1; /* compile once */
        double jit_sum = 0.0;
        size_t jit_hits = 0;
        for (int it = 0; it < iters; ++it) {
            rcre_arena_temp_end(tmp);
            if (rcre_ir_exec_schedule(&d_jit, g, &sched, arena, &st) != RCRE_OK) return 1;
            if (it == 0 && !check_parity("elem-cjit", rcre_ir_data_f32(g, y), ref, N, 1e-4f)) return 1;
            jit_sum += st.elapsed_ms;
            jit_hits += st.jit_cache_hits;
        }
        double jit_ms = jit_sum / iters;

        printf("6-Op Elementwise (%zuK) | mem: %.2f MB vs %.2f MB (%.1fx less) | kernels=%zu\n",
               N / 1024,
               (double)st.peak_arena_bytes / (1024.0 * 1024.0),
               (double)st.eager_equiv_bytes / (1024.0 * 1024.0),
               st.peak_arena_bytes ? (double)st.eager_equiv_bytes / (double)st.peak_arena_bytes : 1.0,
               st.num_kernels);
        printf("  Eager multi-pass : %.3f ms (1.00x)\n", eager_ms);
        printf("  CPU-SIMD (sched) : %.3f ms (%.2fx vs eager)\n", simd_ms, eager_ms / simd_ms);
        printf("  CPU-C-JIT cached : %.3f ms (%.2fx vs eager, hits=%zu/%d)\n",
               jit_ms, eager_ms / jit_ms, jit_hits, iters);

        if (has_metal) {
            rcre_arena_temp_end(tmp);
            if (rcre_ir_exec_schedule(&d_mtl, g, &sched, arena, &st) != RCRE_OK) return 1; /* warm PSO */
            double mtl_sum = 0.0;
            size_t g_kerns = 0;
            for (int it = 0; it < iters; ++it) {
                rcre_arena_temp_end(tmp);
                if (rcre_ir_exec_schedule(&d_mtl, g, &sched, arena, &st) != RCRE_OK) return 1;
                if (it == 0 && !check_parity("elem-metal", rcre_ir_data_f32(g, y), ref, N, 1e-4f)) return 1;
                mtl_sum += st.elapsed_ms;
                g_kerns = st.gpu_kernels;
            }
            double mtl_ms = mtl_sum / iters;
            printf("  Metal-Live-JIT   : %.3f ms (%.2fx vs eager, gpu_kernels=%zu)\n",
                   mtl_ms, eager_ms / mtl_ms, g_kerns);
        }
        rcre_arena_temp_end(tmp);
    }

    /* 2. MatMul + Bias + SiLU (128x256 @ 256x256) */
    {
        const size_t M = 128, K = 256, N = 256;
        const int iters = 20;
        float* A = RCRE_ARENA_PUSH_ARRAY(arena, float, M * K);
        float* B = RCRE_ARENA_PUSH_ARRAY(arena, float, K * N);
        float* bias = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
        float* ref_mm = RCRE_ARENA_PUSH_ARRAY(arena, float, M * N);
        float* ref = RCRE_ARENA_PUSH_ARRAY(arena, float, M * N);
        for (size_t i = 0; i < M * K; ++i) A[i] = 0.01f * (float)(i % 17);
        for (size_t i = 0; i < K * N; ++i) B[i] = 0.01f * (float)(i % 13);
        for (size_t i = 0; i < N; ++i) bias[i] = 0.1f;

        double t0 = bench_ms();
        for (int it = 0; it < iters; ++it) {
            rcre_hal.gemm_f32(M, N, K, 1.0f, A, K, B, N, 0.0f, ref_mm, N);
            for (size_t r = 0; r < M; ++r) {
                for (size_t c = 0; c < N; ++c) {
                    float v = ref_mm[r * N + c] + bias[c];
                    ref[r * N + c] = v / (1.0f + expf(-v));
                }
            }
        }
        double eager_ms = (bench_ms() - t0) / iters;

        RCRE_IRGraph* g = rcre_ir_graph_create(arena, 128);
        int32_t gA = rcre_ir_buffer(g, A, (size_t[2]){M, K}, 2, RCRE_DTYPE_F32, false, "A");
        int32_t gB = rcre_ir_buffer(g, B, (size_t[2]){K, N}, 2, RCRE_DTYPE_F32, false, "B");
        int32_t gb = rcre_ir_buffer(g, bias, (size_t[2]){1, N}, 2, RCRE_DTYPE_F32, false, "bias");
        int32_t y = rcre_ir_silu(g, rcre_ir_binary(g, RCRE_UOP_ADD, rcre_ir_matmul(g, gA, gB), gb));

        RCRE_Schedule sched;
        if (rcre_ir_schedule(g, &y, 1, arena, &sched) != RCRE_OK) return 1;
        RCRE_ArenaTemp tmp = rcre_arena_temp_begin(arena);
        RCRE_RealizeStats st = {0};

        double simd_sum = 0.0;
        for (int it = 0; it < iters; ++it) {
            rcre_arena_temp_end(tmp);
            if (rcre_ir_exec_schedule(&d_simd, g, &sched, arena, &st) != RCRE_OK) return 1;
            if (it == 0 && !check_parity("mm-simd", rcre_ir_data_f32(g, y), ref, M * N, 1e-4f)) return 1;
            simd_sum += st.elapsed_ms;
        }
        double simd_ms = simd_sum / iters;

        rcre_arena_temp_end(tmp);
        if (rcre_ir_exec_schedule(&d_jit, g, &sched, arena, &st) != RCRE_OK) return 1;
        double jit_sum = 0.0;
        size_t jit_hits = 0;
        for (int it = 0; it < iters; ++it) {
            rcre_arena_temp_end(tmp);
            if (rcre_ir_exec_schedule(&d_jit, g, &sched, arena, &st) != RCRE_OK) return 1;
            if (it == 0 && !check_parity("mm-cjit", rcre_ir_data_f32(g, y), ref, M * N, 1e-4f)) return 1;
            jit_sum += st.elapsed_ms;
            jit_hits += st.jit_cache_hits;
        }
        double jit_ms = jit_sum / iters;

        printf("\nMatMul+Bias+SiLU (128x256x256) | mem: %.2f MB vs %.2f MB (%.1fx less) | kernels=%zu fused=%zu\n",
               (double)st.peak_arena_bytes / (1024.0 * 1024.0),
               (double)st.eager_equiv_bytes / (1024.0 * 1024.0),
               st.peak_arena_bytes ? (double)st.eager_equiv_bytes / (double)st.peak_arena_bytes : 1.0,
               st.num_kernels, st.fused_ops);
        printf("  Eager GEMM+epil  : %.3f ms (1.00x)\n", eager_ms);
        printf("  CPU-SIMD (sched) : %.3f ms (%.2fx vs eager)\n", simd_ms, eager_ms / simd_ms);
        printf("  CPU-C-JIT cached : %.3f ms (%.2fx vs eager, hits=%zu/%d)\n",
               jit_ms, eager_ms / jit_ms, jit_hits, iters);

        if (has_metal) {
            rcre_arena_temp_end(tmp);
            if (rcre_ir_exec_schedule(&d_mtl, g, &sched, arena, &st) != RCRE_OK) return 1;
            double mtl_sum = 0.0;
            size_t g_kerns = 0;
            for (int it = 0; it < iters; ++it) {
                rcre_arena_temp_end(tmp);
                if (rcre_ir_exec_schedule(&d_mtl, g, &sched, arena, &st) != RCRE_OK) return 1;
                if (it == 0 && !check_parity("mm-metal", rcre_ir_data_f32(g, y), ref, M * N, 1e-3f)) return 1;
                mtl_sum += st.elapsed_ms;
                g_kerns = st.gpu_kernels;
            }
            double mtl_ms = mtl_sum / iters;
            printf("  Metal-Live-JIT   : %.3f ms (%.2fx vs eager, gpu_kernels=%zu)\n",
                   mtl_ms, eager_ms / mtl_ms, g_kerns);
        }
        rcre_arena_temp_end(tmp);
    }

    if (has_metal) rcre_device_close(&d_mtl);
    rcre_device_close(&d_jit);
    rcre_device_close(&d_simd);
    rcre_arena_destroy(arena);
    return 0;
}
