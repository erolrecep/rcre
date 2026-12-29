/**
 * @file test_ir_uop_autograd.c
 * @brief Tests 26 UOp primitives, pattern rewriter, finite-diff grads & MLP training.
 */

#include "rcre_ir.h"
#include "test_framework.h"
#include <math.h>
#include <string.h>

static void test_uop_pattern_rewrites_and_cse(void) {
    RCRE_Arena* a = rcre_arena_create(2 * 1024 * 1024);
    RCRE_IRGraph* g = rcre_ir_graph_create(a, 256);
    float xd[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    size_t sh[1] = {4};
    int32_t x = rcre_ir_buffer(g, xd, sh, 1, RCRE_DTYPE_F32, false, "x");
    int32_t z = rcre_ir_const(g, 0.0, RCRE_DTYPE_F32, sh, 1);
    int32_t o = rcre_ir_const(g, 1.0, RCRE_DTYPE_F32, sh, 1);

    /* Algebraic identities + constant fold + CSE */
    int32_t a1 = rcre_ir_binary(g, RCRE_UOP_ADD, x, z);
    int32_t m1 = rcre_ir_binary(g, RCRE_UOP_MUL, a1, o);
    int32_t nn = rcre_ir_unary(g, RCRE_UOP_NEG, rcre_ir_unary(g, RCRE_UOP_NEG, m1));
    int32_t el = rcre_ir_unary(g, RCRE_UOP_EXP2, rcre_ir_unary(g, RCRE_UOP_LOG2, nn));
    int32_t m0 = rcre_ir_binary(g, RCRE_UOP_MUL, x, z);
    int32_t cse1 = rcre_ir_binary(g, RCRE_UOP_ADD, x, o);
    int32_t cse2 = rcre_ir_binary(g, RCRE_UOP_ADD, x, o);

    size_t changed = rcre_ir_optimize(g);
    ASSERT_TRUE(changed > 0);
    ASSERT_TRUE(g->stats.rewrites_applied >= 4);
    ASSERT_TRUE(g->stats.nodes_eliminated >= 5);
    ASSERT_TRUE(g->stats.cse_hits >= 1);
    ASSERT_INT_EQ(x, rcre_ir_resolve(g, el));
    ASSERT_INT_EQ(rcre_ir_resolve(g, cse1), rcre_ir_resolve(g, cse2));
    ASSERT_INT_EQ(RCRE_UOP_CONST, rcre_ir_node(g, m0)->op);
    ASSERT_FLOAT_NEAR(0.0f, (float)rcre_ir_node(g, m0)->const_val, 1e-6f);

    rcre_arena_destroy(a);
}

static float ir_eval_scalar_loss(int32_t (*build_fn)(RCRE_IRGraph*, float*, void*),
                                 float* params, size_t n_params, void* ctx,
                                 RCRE_Arena* arena) {
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(arena);
    RCRE_IRGraph* g = rcre_ir_graph_create(arena, 2048);
    int32_t loss = build_fn(g, params, ctx);
    RCRE_Device dev;
    (void)rcre_device_open(&dev, RCRE_DEV_CPU_SIMD, nullptr);
    int rc = rcre_ir_realize(&dev, g, &loss, 1, arena, nullptr);
    float val = (rc == RCRE_OK) ? rcre_ir_data_f32(g, loss)[0] : NAN;
    rcre_device_close(&dev);
    rcre_arena_temp_end(tmp);
    (void)n_params;
    return val;
}

static int32_t build_elem_and_move(RCRE_IRGraph* g, float* p, void* ctx) {
    (void)ctx;
    size_t sh[2] = {2, 2};
    int32_t x = rcre_ir_buffer(g, p, sh, 2, RCRE_DTYPE_F32, true, "x");
    int32_t w = rcre_ir_buffer(g, p + 4, sh, 2, RCRE_DTYPE_F32, true, "w");
    /* Exercise permute, flip, pad, shrink, exp2, log2, sin, sqrt, recip, max, silu, gelu */
    int32_t xp = rcre_ir_permute(g, x, (uint8_t[2]){1, 0});
    int32_t xf = rcre_ir_flip(g, xp, (bool[2]){false, true});
    int32_t h1 = rcre_ir_silu(g, rcre_ir_binary(g, RCRE_UOP_ADD, xf, w));
    int32_t h2 = rcre_ir_gelu(g, rcre_ir_unary(g, RCRE_UOP_SIN, h1));
    int32_t pos = rcre_ir_binary(g, RCRE_UOP_ADD, rcre_ir_binary(g, RCRE_UOP_MUL, h2, h2),
                                 rcre_ir_const_scalar(g, 0.5f));
    int32_t h3 = rcre_ir_binary(g, RCRE_UOP_ADD,
        rcre_ir_unary(g, RCRE_UOP_SQRT, pos),
        rcre_ir_log(g, pos));
    int32_t hp = rcre_ir_pad(g, h3, (size_t[2]){1, 0}, (size_t[2]){0, 1});
    int32_t hs = rcre_ir_shrink(g, hp, (size_t[2]){1, 0}, (size_t[2]){3, 2});
    int32_t flat = rcre_ir_reshape(g, hs, (size_t[1]){4}, 1);
    return rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, flat, 0, true);
}

static void check_fd_all(const char* label,
                         int32_t (*build_fn)(RCRE_IRGraph*, float*, void*),
                         float* params, size_t n_params, void* ctx, float tol) {
    RCRE_Arena* arena = rcre_arena_create(16 * 1024 * 1024);
    RCRE_IRGraph* g = rcre_ir_graph_create(arena, 2048);
    int32_t loss = build_fn(g, params, ctx);
    ASSERT_TRUE(loss >= 0);

    int32_t gnodes[2048];
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_backward(g, loss, gnodes, 2048));
    /* Collect buffer grad roots (assume first param buffers are 0..k) */
    int32_t roots[8];
    size_t n_roots = 0;
    size_t buf_ids[8];
    for (size_t i = 0; i < g->count && n_roots < 8; ++i) {
        if (g->nodes[i].op == RCRE_UOP_BUFFER && g->nodes[i].requires_grad && gnodes[i] >= 0) {
            buf_ids[n_roots] = i;
            roots[n_roots++] = gnodes[i];
        }
    }
    RCRE_Device dev;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&dev, RCRE_DEV_CPU_SIMD, nullptr));
    ASSERT_INT_EQ(RCRE_OK, rcre_ir_realize(&dev, g, roots, n_roots, arena, nullptr));
    rcre_device_close(&dev);

    float analytic[64] = {0};
    size_t off = 0;
    for (size_t b = 0; b < n_roots; ++b) {
        float* gp = rcre_ir_data_f32(g, roots[b]);
        size_t numel = rcre_st_numel(&g->nodes[buf_ids[b]].st);
        ASSERT_NOT_NULL(gp);
        for (size_t j = 0; j < numel && off < 64; ++j) analytic[off++] = gp[j];
    }
    ASSERT_UINT_EQ(n_params, off);

    const float eps = 1e-3f;
    for (size_t i = 0; i < n_params; ++i) {
        float orig = params[i];
        params[i] = orig + eps;
        float lp = ir_eval_scalar_loss(build_fn, params, n_params, ctx, arena);
        params[i] = orig - eps;
        float lm = ir_eval_scalar_loss(build_fn, params, n_params, ctx, arena);
        params[i] = orig;
        float fd = (lp - lm) / (2.0f * eps);
        float diff = fabsf(analytic[i] - fd);
        if (diff > tol) {
            printf("  FD FAIL [%s] param[%zu]: analytic=%.6f fd=%.6f diff=%.6f\n",
                   label, i, analytic[i], fd, diff);
        }
        ASSERT_TRUE(diff <= tol);
    }
    rcre_arena_destroy(arena);
}

static void test_fd_elem_and_movement(void) {
    float p[8] = {0.3f, -0.5f, 0.7f, 0.2f, -0.4f, 0.6f, 0.1f, -0.2f};
    check_fd_all("elem_move", build_elem_and_move, p, 8, nullptr, 5e-3f);
}

static int32_t build_norm_attn(RCRE_IRGraph* g, float* p, void* ctx) {
    (void)ctx;
    /* X [2,3], W [3,3], gamma [3], beta [3] -> 6+9+3+3 = 21 params */
    int32_t x = rcre_ir_buffer(g, p,      (size_t[2]){2, 3}, 2, RCRE_DTYPE_F32, true, "x");
    int32_t w = rcre_ir_buffer(g, p + 6,  (size_t[2]){3, 3}, 2, RCRE_DTYPE_F32, true, "w");
    int32_t gm = rcre_ir_buffer(g, p + 15, (size_t[1]){3}, 1, RCRE_DTYPE_F32, true, "gm");
    int32_t bt = rcre_ir_buffer(g, p + 18, (size_t[1]){3}, 1, RCRE_DTYPE_F32, true, "bt");
    int32_t h = rcre_ir_layernorm(g, rcre_ir_matmul(g, x, w), gm, bt, 1e-4f);
    int32_t attn = rcre_ir_attention(g, h, h, h);
    int32_t flat = rcre_ir_reshape(g, attn, (size_t[1]){6}, 1);
    return rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, rcre_ir_binary(g, RCRE_UOP_MUL, flat, flat), 0, true);
}

static void test_fd_matmul_layernorm_attention(void) {
    float p[21] = {
        0.2f, -0.3f, 0.5f,  -0.1f, 0.4f, -0.2f,
        0.3f, -0.2f, 0.1f,   0.4f, 0.2f, -0.3f,  -0.2f, 0.5f, 0.2f,
        1.1f, 0.9f, 1.0f,    0.1f, -0.1f, 0.05f
    };
    check_fd_all("matmul_ln_attn", build_norm_attn, p, 21, nullptr, 1.5e-2f);
}

static int32_t build_conv_gn_film(RCRE_IRGraph* g, float* p, void* ctx) {
    (void)ctx;
    /* X [1,2,3,3] (18), W [2,2,2,2] (16), sc [1,2] (2), sh [1,2] (2) -> 38 params */
    int32_t x  = rcre_ir_buffer(g, p,      (size_t[4]){1, 2, 3, 3}, 4, RCRE_DTYPE_F32, true, "x");
    int32_t w  = rcre_ir_buffer(g, p + 18, (size_t[4]){2, 2, 2, 2}, 4, RCRE_DTYPE_F32, true, "w");
    int32_t sc = rcre_ir_buffer(g, p + 34, (size_t[2]){1, 2},       2, RCRE_DTYPE_F32, true, "sc");
    int32_t sh = rcre_ir_buffer(g, p + 36, (size_t[2]){1, 2},       2, RCRE_DTYPE_F32, true, "sh");
    int32_t y  = rcre_ir_conv2d(g, x, w, 1, 0); /* [1,2,2,2] */
    int32_t gn = rcre_ir_groupnorm(g, y, -1, -1, 1, 1e-4f);
    int32_t fm = rcre_ir_film_4d(g, gn, sc, sh);
    int32_t flat = rcre_ir_reshape(g, fm, (size_t[1]){8}, 1);
    return rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM,
                          rcre_ir_binary(g, RCRE_UOP_MUL, flat, flat), 0, true);
}

static void test_fd_conv2d_groupnorm_film(void) {
    float p[38];
    for (size_t i = 0; i < 38; ++i) {
        p[i] = 0.25f * sinf((float)(i + 1) * 1.17f);
    }
    check_fd_all("conv_gn_film", build_conv_gn_film, p, 38, nullptr, 2e-2f);
}

static void test_lazy_mlp_training_loop(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    float x_d[8] = {0.5f, -0.5f,  1.0f, 0.2f,  -0.3f, 0.8f,  -1.0f, -0.2f};
    float t_d[4] = {1.0f, 0.5f, -0.2f, -0.8f};
    float w1[6]  = {0.3f, -0.2f, 0.1f,   -0.4f, 0.5f, 0.2f};
    float b1[3]  = {0.0f, 0.0f, 0.0f};
    float w2[3]  = {0.4f, -0.3f, 0.2f};

    RCRE_Device dev;
    ASSERT_INT_EQ(RCRE_OK, rcre_device_open(&dev, RCRE_DEV_CPU_SIMD, nullptr));
    float first_loss = 0.0f, last_loss = 0.0f;

    for (int step = 0; step < 30; ++step) {
        RCRE_ArenaTemp tmp = rcre_arena_temp_begin(arena);
        RCRE_IRGraph* g = rcre_ir_graph_create(arena, 512);
        int32_t X  = rcre_ir_buffer(g, x_d, (size_t[2]){4, 2}, 2, RCRE_DTYPE_F32, false, "X");
        int32_t T  = rcre_ir_buffer(g, t_d, (size_t[2]){4, 1}, 2, RCRE_DTYPE_F32, false, "T");
        int32_t W1 = rcre_ir_buffer(g, w1,  (size_t[2]){2, 3}, 2, RCRE_DTYPE_F32, true,  "W1");
        int32_t B1 = rcre_ir_buffer(g, b1,  (size_t[2]){1, 3}, 2, RCRE_DTYPE_F32, true,  "B1");
        int32_t W2 = rcre_ir_buffer(g, w2,  (size_t[2]){3, 1}, 2, RCRE_DTYPE_F32, true,  "W2");

        int32_t h = rcre_ir_tanh(g, rcre_ir_binary(g, RCRE_UOP_ADD, rcre_ir_matmul(g, X, W1), B1));
        int32_t pred = rcre_ir_matmul(g, h, W2);
        int32_t loss = rcre_ir_mse_loss(g, pred, T);

        int32_t gnodes[512];
        ASSERT_INT_EQ(RCRE_OK, rcre_ir_backward(g, loss, gnodes, 512));
        int32_t roots[4] = {loss, gnodes[W1], gnodes[B1], gnodes[W2]};
        ASSERT_INT_EQ(RCRE_OK, rcre_ir_realize(&dev, g, roots, 4, arena, nullptr));

        float lv = rcre_ir_data_f32(g, loss)[0];
        if (step == 0) first_loss = lv;
        last_loss = lv;

        const float lr = 0.2f;
        float* gw1 = rcre_ir_data_f32(g, gnodes[W1]);
        float* gb1 = rcre_ir_data_f32(g, gnodes[B1]);
        float* gw2 = rcre_ir_data_f32(g, gnodes[W2]);
        for (int i = 0; i < 6; ++i) w1[i] -= lr * gw1[i];
        for (int i = 0; i < 3; ++i) b1[i] -= lr * gb1[i];
        for (int i = 0; i < 3; ++i) w2[i] -= lr * gw2[i];
        rcre_arena_temp_end(tmp);
    }
    ASSERT_TRUE(last_loss < first_loss * 0.35f);
    rcre_device_close(&dev);
    rcre_arena_destroy(arena);
}

int main(void) {
    test_suite_begin("26-Op UOp IR, Rewriter & Primitive Autograd (Phase 3)");
    TEST_RUN(test_uop_pattern_rewrites_and_cse);
    TEST_RUN(test_fd_elem_and_movement);
    TEST_RUN(test_fd_matmul_layernorm_attention);
    TEST_RUN(test_fd_conv2d_groupnorm_film);
    TEST_RUN(test_lazy_mlp_training_loop);
    return test_suite_report();
}
