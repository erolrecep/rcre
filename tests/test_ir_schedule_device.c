/**
 * @file test_ir_schedule_device.c
 * @brief Tests lazy fusion, arena reuse, 4-target renderer, cached C-JIT, pooling & Metal GPU.
 */

#include "rcre_ir.h"
#include "test_framework.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static void test_fusion_and_arena_reuse(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    const size_t N = 4096;
    float* xd = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
    float* bd = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
    for (size_t i = 0; i < N; ++i) { xd[i] = (float)(i % 32) * 0.1f - 1.5f; bd[i] = 0.25f; }

    RCRE_IRGraph* g = rcre_ir_graph_create(arena, 128);
    size_t sh[1] = {N};
    int32_t x = rcre_ir_buffer(g, xd, sh, 1, RCRE_DTYPE_F32, false, "x");
    int32_t b = rcre_ir_buffer(g, bd, sh, 1, RCRE_DTYPE_F32, false, "b");
    /* 6-op chain -> MUST fuse into 1 kernel */
    int32_t t1 = rcre_ir_binary(g, RCRE_UOP_MUL, x, rcre_ir_const_scalar(g, 1.5f));
    int32_t t2 = rcre_ir_binary(g, RCRE_UOP_ADD, t1, b);
    int32_t t3 = rcre_ir_relu(g, t2);
    int32_t t4 = rcre_ir_binary(g, RCRE_UOP_ADD, t3, rcre_ir_const_scalar(g, 1.0f));
    int32_t t5 = rcre_ir_unary(g, RCRE_UOP_SQRT, t4);
    int32_t y  = rcre_ir_binary(g, RCRE_UOP_MUL, t5, rcre_ir_const_scalar(g, 2.0f));

    RCRE_Device dev;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&dev, RCRE_DEV_CPU_SIMD, nullptr));
    RCRE_RealizeStats st;
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_realize(&dev, g, &y, 1, arena, &st));
    ASSERT_UINT_EQ(1, st.num_kernels);
    ASSERT_TRUE(st.fused_ops >= 4);
    ASSERT_TRUE(st.peak_arena_bytes < st.eager_equiv_bytes);

    float* out = rcre_ir_data_f32(g, y);
    for (size_t i = 0; i < N; ++i) {
        float v = xd[i] * 1.5f + bd[i];
        v = (v > 0.0f ? v : 0.0f) + 1.0f;
        float ref = sqrtf(v) * 2.0f;
        ASSERT_FLOAT_NEAR(ref, out[i], 1e-5f);
    }

    rcre_device_close(&dev);
    rcre_arena_destroy(arena);
}

static void test_pool_bit_identity_and_reduce_fusion(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    const size_t R = 128, C = 64;
    float* xd = RCRE_ARENA_PUSH_ARRAY(arena, float, R * C);
    for (size_t i = 0; i < R * C; ++i) xd[i] = sinf((float)i * 0.07f);

    /* Serial */
    RCRE_IRGraph* g1 = rcre_ir_graph_create(arena, 128);
    int32_t x1 = rcre_ir_buffer(g1, xd, (size_t[2]){R, C}, 2, RCRE_DTYPE_F32, false, "x");
    int32_t y1 = rcre_ir_reduce(g1, RCRE_UOP_REDUCE_SUM, rcre_ir_relu(g1,
        rcre_ir_binary(g1, RCRE_UOP_MUL, x1, x1)), 1, false);
    RCRE_Device d_ser;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&d_ser, RCRE_DEV_CPU_SIMD, nullptr));
    RCRE_RealizeStats s1;
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_realize(&d_ser, g1, &y1, 1, arena, &s1));
    ASSERT_UINT_EQ(1, s1.num_kernels); /* Elementwise producer fused into reduce! */

    /* Pooled (4 threads) */
    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    RCRE_IRGraph* g2 = rcre_ir_graph_create(arena, 128);
    int32_t x2 = rcre_ir_buffer(g2, xd, (size_t[2]){R, C}, 2, RCRE_DTYPE_F32, false, "x");
    int32_t y2 = rcre_ir_reduce(g2, RCRE_UOP_REDUCE_SUM, rcre_ir_relu(g2,
        rcre_ir_binary(g2, RCRE_UOP_MUL, x2, x2)), 1, false);
    RCRE_Device d_par;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&d_par, RCRE_DEV_CPU_SIMD, pool));
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_realize(&d_par, g2, &y2, 1, arena, nullptr));

    ASSERT_MEM_EQ(rcre_ir_data_f32(g1, y1), rcre_ir_data_f32(g2, y2), R * sizeof(float));

    rcre_device_close(&d_ser);
    rcre_device_close(&d_par);
    rcre_threadpool_destroy(pool);
    rcre_arena_destroy(arena);
}

static void test_renderer_all_targets_and_cjit(void) {
    RCRE_Arena* arena = rcre_arena_create(4 * 1024 * 1024);
    const size_t N = 256;
    float* xd = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
    for (size_t i = 0; i < N; ++i) xd[i] = (float)i * 0.02f - 2.0f;

    RCRE_IRGraph* g = rcre_ir_graph_create(arena, 128);
    int32_t x = rcre_ir_buffer(g, xd, (size_t[1]){N}, 1, RCRE_DTYPE_F32, false, "x");
    int32_t y = rcre_ir_silu(g, rcre_ir_binary(g, RCRE_UOP_ADD, x, rcre_ir_const_scalar(g, 0.5f)));

    RCRE_Schedule sched;
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_schedule(g, &y, 1, arena, &sched));
    ASSERT_UINT_EQ(1, sched.num_kernels);

    char buf[4096];
    size_t len = 0;
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_render_kernel(g, &sched.kernels[0], RCRE_TARGET_C, buf, sizeof(buf), &len));
    ASSERT_TRUE(len > 0 && strstr(buf, "void rcre_k_") != nullptr);
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_render_kernel(g, &sched.kernels[0], RCRE_TARGET_MSL, buf, sizeof(buf), &len));
    ASSERT_TRUE(len > 0 && strstr(buf, "kernel void rcre_k_") != nullptr);
    ASSERT_TRUE(strstr(buf, "exp2f(") == nullptr); /* MSL requires exp2(), not exp2f() */
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_render_kernel(g, &sched.kernels[0], RCRE_TARGET_CUDA, buf, sizeof(buf), &len));
    ASSERT_TRUE(len > 0 && strstr(buf, "__global__ void rcre_k_") != nullptr);
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_render_kernel(g, &sched.kernels[0], RCRE_TARGET_WGSL, buf, sizeof(buf), &len));
    ASSERT_TRUE(len > 0 && strstr(buf, "@compute @workgroup_size(64)") != nullptr);

    /* Compare live CPU-SIMD vs cached CPU-C-JIT using schedule reuse */
    RCRE_Device d_simd, d_jit;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&d_simd, RCRE_DEV_CPU_SIMD, nullptr));
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_exec_schedule(&d_simd, g, &sched, arena, nullptr));
    float ref[256];
    memcpy(ref, rcre_ir_data_f32(g, y), sizeof(ref));

    g->nodes[y].realized = false;
    g->nodes[y].buf_data = nullptr;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&d_jit, RCRE_DEV_CPU_C_JIT, nullptr));
    RCRE_RealizeStats s_cold = {0}, s_warm = {0};
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_exec_schedule(&d_jit, g, &sched, arena, &s_cold));
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_exec_schedule(&d_jit, g, &sched, arena, &s_warm));
    ASSERT_TRUE(s_warm.jit_cache_hits >= 1);
    float* got = rcre_ir_data_f32(g, y);
    for (size_t i = 0; i < N; ++i) ASSERT_FLOAT_NEAR(ref[i], got[i], 1e-5f);

    rcre_device_close(&d_simd);
    rcre_device_close(&d_jit);
    rcre_arena_destroy(arena);
}

static void test_row_bcast_cached_jit_and_live_gpu(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    const size_t M = 32, K = 48, N = 64;
    float* A = RCRE_ARENA_PUSH_ARRAY(arena, float, M * K);
    float* B = RCRE_ARENA_PUSH_ARRAY(arena, float, K * N);
    float* bias = RCRE_ARENA_PUSH_ARRAY(arena, float, N);
    for (size_t i = 0; i < M * K; ++i) A[i] = 0.05f * sinf((float)i * 0.3f);
    for (size_t i = 0; i < K * N; ++i) B[i] = 0.05f * cosf((float)i * 0.2f);
    for (size_t i = 0; i < N; ++i) bias[i] = 0.02f * (float)(i % 7) - 0.06f;

    RCRE_IRGraph* g = rcre_ir_graph_create(arena, 128);
    int32_t gA = rcre_ir_buffer(g, A, (size_t[2]){M, K}, 2, RCRE_DTYPE_F32, false, "A");
    int32_t gB = rcre_ir_buffer(g, B, (size_t[2]){K, N}, 2, RCRE_DTYPE_F32, false, "B");
    int32_t gb = rcre_ir_buffer(g, bias, (size_t[2]){1, N}, 2, RCRE_DTYPE_F32, false, "bias");
    int32_t y  = rcre_ir_silu(g, rcre_ir_binary(g, RCRE_UOP_ADD, rcre_ir_matmul(g, gA, gB), gb));

    RCRE_Schedule sched;
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_schedule(g, &y, 1, arena, &sched));
    ASSERT_UINT_EQ(2, sched.num_kernels);

    /* CPU-SIMD reference */
    RCRE_Device d_simd, d_jit;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&d_simd, RCRE_DEV_CPU_SIMD, nullptr));
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_exec_schedule(&d_simd, g, &sched, arena, nullptr));
    float* ref = RCRE_ARENA_PUSH_ARRAY(arena, float, M * N);
    memcpy(ref, rcre_ir_data_f32(g, y), M * N * sizeof(float));

    /* Verify CPU-SIMD against naive math */
    for (size_t r = 0; r < M; ++r) {
        for (size_t c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; ++k) acc += A[r * K + k] * B[k * N + c];
            float v = acc + bias[c];
            float expect = v / (1.0f + expf(-v));
            ASSERT_FLOAT_NEAR(expect, ref[r * N + c], 1e-4f);
        }
    }

    /* Cached C-JIT parity on row-broadcast Bias+SiLU */
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&d_jit, RCRE_DEV_CPU_C_JIT, nullptr));
    RCRE_RealizeStats s1 = {0}, s2 = {0};
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_exec_schedule(&d_jit, g, &sched, arena, &s1));
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_exec_schedule(&d_jit, g, &sched, arena, &s2));
    ASSERT_TRUE(s2.jit_cache_hits >= 1);
    const float* jptr = rcre_ir_data_f32(g, y);
    for (size_t i = 0; i < M * N; ++i) ASSERT_FLOAT_NEAR(ref[i], jptr[i], 1e-4f);

    /* Live Metal GPU parity (runs whenever Metal driver TU is linked & available) */
    if (rcre_ir_gpu_driver_available(RCRE_DEV_METAL)) {
        RCRE_Device d_mtl;
        ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&d_mtl, RCRE_DEV_METAL, nullptr));
        RCRE_RealizeStats sm = {0};
        ASSERT_INT_EQ(RCRE_OK, rcre_ir_exec_schedule(&d_mtl, g, &sched, arena, &sm));
        ASSERT_TRUE(sm.gpu_kernels >= 2);
        const float* mptr = rcre_ir_data_f32(g, y);
        for (size_t i = 0; i < M * N; ++i) ASSERT_FLOAT_NEAR(ref[i], mptr[i], 1e-4f);

        /* Also test 6-op elementwise on live Metal MSL compiler */
        const size_t EN = 1024;
        float* ex = RCRE_ARENA_PUSH_ARRAY(arena, float, EN);
        float* eb = RCRE_ARENA_PUSH_ARRAY(arena, float, EN);
        for (size_t i = 0; i < EN; ++i) { ex[i] = (float)(i % 32) * 0.1f - 1.5f; eb[i] = 0.25f; }
        RCRE_IRGraph* ge = rcre_ir_graph_create(arena, 128);
        int32_t gX = rcre_ir_buffer(ge, ex, (size_t[1]){EN}, 1, RCRE_DTYPE_F32, false, "ex");
        int32_t gB = rcre_ir_buffer(ge, eb, (size_t[1]){EN}, 1, RCRE_DTYPE_F32, false, "eb");
        int32_t gy = rcre_ir_binary(ge, RCRE_UOP_MUL,
            rcre_ir_unary(ge, RCRE_UOP_SQRT,
                rcre_ir_binary(ge, RCRE_UOP_ADD,
                    rcre_ir_relu(ge, rcre_ir_binary(ge, RCRE_UOP_ADD,
                        rcre_ir_binary(ge, RCRE_UOP_MUL, gX, rcre_ir_const_scalar(ge, 1.5f)), gB)),
                    rcre_ir_const_scalar(ge, 1.0f))),
            rcre_ir_const_scalar(ge, 2.0f));
        RCRE_RealizeStats se = {0};
        ASSERT_INT_EQ(RCRE_OK, rcre_ir_realize(&d_mtl, ge, &gy, 1, arena, &se));
        ASSERT_UINT_EQ(1, se.gpu_kernels);
        const float* em = rcre_ir_data_f32(ge, gy);
        for (size_t i = 0; i < EN; ++i) {
            float v = ex[i] * 1.5f + eb[i];
            v = (v > 0.0f ? v : 0.0f) + 1.0f;
            ASSERT_FLOAT_NEAR(sqrtf(v) * 2.0f, em[i], 1e-4f);
        }
        rcre_device_close(&d_mtl);
    }

    rcre_device_close(&d_simd);
    rcre_device_close(&d_jit);
    rcre_arena_destroy(arena);
}

int main(void) {
    test_suite_begin("Lazy Scheduler, Fusion, Renderer & Unified Device (Phase 4-5)");
    TEST_RUN(test_fusion_and_arena_reuse);
    TEST_RUN(test_pool_bit_identity_and_reduce_fusion);
    TEST_RUN(test_renderer_all_targets_and_cjit);
    TEST_RUN(test_row_bcast_cached_jit_and_live_gpu);
    return test_suite_report();
}
