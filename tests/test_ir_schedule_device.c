/**
 * @file test_ir_schedule_device.c
 * @brief Tests lazy fusion, arena liveness reuse, 4-target renderer, C-JIT & pooling.
 */

#include "rcre_ir.h"
#include "test_framework.h"
#include <math.h>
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
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_render_kernel(g, &sched.kernels[0], RCRE_TARGET_CUDA, buf, sizeof(buf), &len));
    ASSERT_TRUE(len > 0 && strstr(buf, "__global__ void rcre_k_") != nullptr);
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_render_kernel(g, &sched.kernels[0], RCRE_TARGET_WGSL, buf, sizeof(buf), &len));
    ASSERT_TRUE(len > 0 && strstr(buf, "@compute @workgroup_size(64)") != nullptr);

    /* Compare live CPU-SIMD vs CPU-C-JIT */
    RCRE_Device d_simd, d_jit;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&d_simd, RCRE_DEV_CPU_SIMD, nullptr));
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_realize(&d_simd, g, &y, 1, arena, nullptr));
    float ref[256];
    memcpy(ref, rcre_ir_data_f32(g, y), sizeof(ref));

    g->nodes[y].realized = false;
    g->nodes[y].buf_data = nullptr;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&d_jit, RCRE_DEV_CPU_C_JIT, nullptr));
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_realize(&d_jit, g, &y, 1, arena, nullptr));
    float* got = rcre_ir_data_f32(g, y);
    for (size_t i = 0; i < N; ++i) ASSERT_FLOAT_NEAR(ref[i], got[i], 1e-5f);

    rcre_device_close(&d_simd);
    rcre_device_close(&d_jit);
    rcre_arena_destroy(arena);
}

int main(void) {
    test_suite_begin("Lazy Scheduler, Fusion, Renderer & Unified Device (Phase 4)");
    TEST_RUN(test_fusion_and_arena_reuse);
    TEST_RUN(test_pool_bit_identity_and_reduce_fusion);
    TEST_RUN(test_renderer_all_targets_and_cjit);
    return test_suite_report();
}
