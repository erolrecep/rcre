/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file test_recon_ops.c
 * @brief Unit tests for Phase R0: Image Reconstruction Operators, Metrics & Phantoms
 */

#include "rcre.h"
#include "test_framework.h"
#include <math.h>
#include <string.h>

static void test_psf_builders_normalized(void) {
    float g[25], m[49], d[49];
    ASSERT_TRUE(rcre_recon_psf_gaussian(g, 5, 5, 1.2f));
    ASSERT_TRUE(rcre_recon_psf_motion(m, 7, 30.0f));
    ASSERT_TRUE(rcre_recon_psf_disk(d, 7, 2.5f));

    double sg = 0.0, sm = 0.0, sd = 0.0;
    for (int i = 0; i < 25; ++i) { ASSERT_TRUE(g[i] >= 0.0f); sg += g[i]; }
    for (int i = 0; i < 49; ++i) { ASSERT_TRUE(m[i] >= 0.0f); sm += m[i]; }
    for (int i = 0; i < 49; ++i) { ASSERT_TRUE(d[i] >= 0.0f); sd += d[i]; }
    ASSERT_TRUE(fabs(sg - 1.0) < 1e-5);
    ASSERT_TRUE(fabs(sm - 1.0) < 1e-5);
    ASSERT_TRUE(fabs(sd - 1.0) < 1e-5);
    /* Symmetry check for Gaussian center peak */
    ASSERT_TRUE(g[12] > g[0]);
    ASSERT_TRUE(fabsf(g[0] - g[24]) < 1e-6f);
}

static void test_operator_adjoints_exact(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t C = 3, H = 24, W = 28;

    /* 1. Identity operator */
    RCRE_ReconOp id_op;
    RCRE_ReconIdentityCtx id_ctx;
    ASSERT_TRUE(rcre_recon_op_identity_init(&id_op, &id_ctx, C, H, W));
    double err_id = rcre_recon_check_adjoint(&id_op, arena, 101);
    ASSERT_TRUE(err_id >= 0.0 && err_id < 1e-6);

    /* 2. Asymmetric 2D PSF blur operator across ALL 3 boundary modes */
    float psf[15]; /* 3x5 asymmetric kernel to catch any flip bugs */
    double psf_sum = 0.0;
    for (int i = 0; i < 15; ++i) { psf[i] = (float)(i + 1) * 0.1f; psf_sum += psf[i]; }
    for (int i = 0; i < 15; ++i) psf[i] /= (float)psf_sum;

    RCRE_ReconBoundary modes[3] = {
        RCRE_RECON_BOUNDARY_REFLECT,
        RCRE_RECON_BOUNDARY_ZERO,
        RCRE_RECON_BOUNDARY_CIRCULAR
    };
    for (int m = 0; m < 3; ++m) {
        RCRE_ReconOp blur_op;
        RCRE_ReconBlurCtx blur_ctx;
        ASSERT_TRUE(rcre_recon_op_blur_init(&blur_op, &blur_ctx, C, H, W, psf, 3, 5, modes[m]));
        double err = rcre_recon_check_adjoint(&blur_op, arena, 200u + (uint64_t)m);
        ASSERT_TRUE(err >= 0.0 && err < 1e-5);
    }

    /* 3. Mask operator + pinv identity A A^+ A == A */
    float* mask = (float*)rcre_arena_alloc(arena, H * W * sizeof(float), 64);
    for (size_t i = 0; i < H * W; ++i) mask[i] = (i % 3 == 0) ? 0.0f : 1.0f;
    RCRE_ReconOp mask_op;
    RCRE_ReconMaskCtx mask_ctx;
    ASSERT_TRUE(rcre_recon_op_mask_init(&mask_op, &mask_ctx, C, H, W, mask));
    double err_mask = rcre_recon_check_adjoint(&mask_op, arena, 303);
    ASSERT_TRUE(err_mask >= 0.0 && err_mask < 1e-6);

    /* 4. Downsample operator: box-average (+ pinv) and PSF+stride */
    RCRE_ReconOp ds_box_op;
    RCRE_ReconDownsampleCtx ds_box_ctx;
    ASSERT_TRUE(rcre_recon_op_downsample_init(&ds_box_op, &ds_box_ctx, C, H, W, 2, nullptr, 0, 0, RCRE_RECON_BOUNDARY_REFLECT));
    double err_ds_box = rcre_recon_check_adjoint(&ds_box_op, arena, 404);
    ASSERT_TRUE(err_ds_box >= 0.0 && err_ds_box < 1e-5);

    /* Verify A * A^+ * y == y for box downsample */
    float* y_lr = (float*)rcre_arena_alloc(arena, ds_box_op.out_size * sizeof(float), 64);
    float* x_pinv = (float*)rcre_arena_alloc(arena, ds_box_op.in_size * sizeof(float), 64);
    float* y_rt = (float*)rcre_arena_alloc(arena, ds_box_op.out_size * sizeof(float), 64);
    for (size_t i = 0; i < ds_box_op.out_size; ++i) y_lr[i] = (float)(i % 17) / 16.0f;
    ASSERT_TRUE(rcre_recon_op_pinv(&ds_box_op, arena, y_lr, x_pinv));
    ASSERT_TRUE(rcre_recon_op_apply(&ds_box_op, arena, x_pinv, y_rt));
    for (size_t i = 0; i < ds_box_op.out_size; ++i) {
        ASSERT_TRUE(fabsf(y_rt[i] - y_lr[i]) < 1e-6f);
    }

    RCRE_ReconOp ds_psf_op;
    RCRE_ReconDownsampleCtx ds_psf_ctx;
    ASSERT_TRUE(rcre_recon_op_downsample_init(&ds_psf_op, &ds_psf_ctx, C, H, W, 2, psf, 3, 5, RCRE_RECON_BOUNDARY_REFLECT));
    double err_ds_psf = rcre_recon_check_adjoint(&ds_psf_op, arena, 505);
    ASSERT_TRUE(err_ds_psf >= 0.0 && err_ds_psf < 1e-5);

    rcre_arena_destroy(arena);
}

static void test_metrics_phantoms_and_noise_determinism(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t H = 64, W = 64;
    float* sl = (float*)rcre_arena_alloc(arena, H * W * sizeof(float), 64);
    float* geo = (float*)rcre_arena_alloc(arena, 3 * H * W * sizeof(float), 64);
    float* noisy1 = (float*)rcre_arena_alloc(arena, 3 * H * W * sizeof(float), 64);
    float* noisy2 = (float*)rcre_arena_alloc(arena, 3 * H * W * sizeof(float), 64);
    float* pois1 = (float*)rcre_arena_alloc(arena, H * W * sizeof(float), 64);
    float* pois2 = (float*)rcre_arena_alloc(arena, H * W * sizeof(float), 64);

    ASSERT_TRUE(rcre_recon_phantom_shepp_logan(sl, H, W));
    ASSERT_TRUE(rcre_recon_phantom_geometric(geo, 3, H, W));

    /* Identical image metrics: MSE == 0, PSNR == 100, SSIM == 1 */
    RCRE_ReconMetrics m_id;
    ASSERT_TRUE(rcre_recon_evaluate(arena, geo, geo, 3, H, W, 1.0f, &m_id));
    ASSERT_TRUE(m_id.mse == 0.0);
    ASSERT_TRUE(m_id.psnr == 100.0);
    ASSERT_TRUE(fabs(m_id.ssim - 1.0) < 1e-12);

    /* Bit-identical Gaussian & Poisson noise under fixed seed */
    ASSERT_TRUE(rcre_recon_add_gaussian_noise(geo, noisy1, 3 * H * W, 0.05f, 42, true));
    ASSERT_TRUE(rcre_recon_add_gaussian_noise(geo, noisy2, 3 * H * W, 0.05f, 42, true));
    ASSERT_TRUE(memcmp(noisy1, noisy2, 3 * H * W * sizeof(float)) == 0);

    RCRE_ReconMetrics m_noisy;
    ASSERT_TRUE(rcre_recon_evaluate(arena, geo, noisy1, 3, H, W, 1.0f, &m_noisy));
    ASSERT_TRUE(m_noisy.psnr > 24.0 && m_noisy.psnr < 29.0);
    ASSERT_TRUE(m_noisy.ssim > 0.5 && m_noisy.ssim < 0.98);

    ASSERT_TRUE(rcre_recon_add_poisson_noise(sl, pois1, H * W, 100.0f, 77, true));
    ASSERT_TRUE(rcre_recon_add_poisson_noise(sl, pois2, H * W, 100.0f, 77, true));
    ASSERT_TRUE(memcmp(pois1, pois2, H * W * sizeof(float)) == 0);

    double psnr_pois = rcre_recon_psnr_f64(sl, pois1, H * W, 1.0f);
    ASSERT_TRUE(psnr_pois > 20.0 && psnr_pois < 40.0);

    /* Verify arena zero-leakage (scratch rewound cleanly) */
    size_t off_before = arena->offset;
    RCRE_ReconMetrics m_check;
    ASSERT_TRUE(rcre_recon_evaluate(arena, geo, noisy1, 3, H, W, 1.0f, &m_check));
    ASSERT_TRUE(arena->offset == off_before);

    rcre_arena_destroy(arena);
}

static void test_recon_ops_error_handling(void) {
    RCRE_ReconOp op;
    RCRE_ReconBlurCtx bctx;
    float dummy[4] = {0};
    /* Even kernel size must be rejected */
    ASSERT_FALSE(rcre_recon_op_blur_init(&op, &bctx, 1, 8, 8, dummy, 2, 2, RCRE_RECON_BOUNDARY_REFLECT));
    /* Non-divisible downsample must be rejected */
    RCRE_ReconDownsampleCtx dctx;
    ASSERT_FALSE(rcre_recon_op_downsample_init(&op, &dctx, 1, 7, 8, 2, nullptr, 0, 0, RCRE_RECON_BOUNDARY_REFLECT));
    ASSERT_FALSE(rcre_recon_psf_gaussian(nullptr, 3, 3, 1.0f));
}

int main(void) {
    test_suite_begin("RCRE Image Reconstruction Phase R0 (Operators, Metrics & Phantoms)");
    TEST_RUN(test_psf_builders_normalized);
    TEST_RUN(test_operator_adjoints_exact);
    TEST_RUN(test_metrics_phantoms_and_noise_determinism);
    TEST_RUN(test_recon_ops_error_handling);
    return test_suite_report();
}
