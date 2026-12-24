/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file test_recon_deconv_denoise.c
 * @brief Unit tests for Phase R1: Richardson-Lucy, Blind Deconv, NLM & BM3D
 */

#include "rcre.h"
#include "test_framework.h"
#include <math.h>
#include <string.h>

static void test_richardson_lucy_and_tv_deconv(void) {
    RCRE_Arena* arena = rcre_arena_create(16 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t H = 48, W = 48, N = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* blurred = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* noisy_blur = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_rl = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_rltv = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);

    ASSERT_TRUE(rcre_recon_phantom_shepp_logan(gt, H, W));

    float psf[25];
    ASSERT_TRUE(rcre_recon_psf_gaussian(psf, 5, 5, 1.3f));

    RCRE_ReconOp blur_op;
    RCRE_ReconBlurCtx blur_ctx;
    ASSERT_TRUE(rcre_recon_op_blur_init(&blur_op, &blur_ctx, 1, H, W, psf, 5, 5, RCRE_RECON_BOUNDARY_REFLECT));
    ASSERT_TRUE(rcre_recon_op_apply(&blur_op, arena, gt, blurred));

    double psnr_blur = rcre_recon_psnr_f64(gt, blurred, N, 1.0f);

    /* Pure RL on clean blurred image should significantly raise PSNR */
    RCRE_ReconRLConfig rl_cfg = { .max_iters = 40, .tv_lambda = 0.0f, .eps = 1e-6f, .clip_max = 1.0f, .tol_rel_change = 1e-5 };
    RCRE_ReconSolverStats stats;
    size_t off0 = arena->offset;
    ASSERT_TRUE(rcre_recon_richardson_lucy(&blur_op, arena, blurred, nullptr, rec_rl, &rl_cfg, &stats));
    ASSERT_TRUE(arena->offset == off0); /* zero arena leakage */

    double psnr_rl = rcre_recon_psnr_f64(gt, rec_rl, N, 1.0f);
    ASSERT_TRUE(psnr_rl > psnr_blur + 3.0);
    ASSERT_TRUE(stats.final_rel_residual < 0.03);

    /* RL-TV on Poisson-noisy blurred image should improve PSNR and stay non-negative */
    ASSERT_TRUE(rcre_recon_add_poisson_noise(blurred, noisy_blur, N, 250.0f, 99, true));
    double psnr_nb = rcre_recon_psnr_f64(gt, noisy_blur, N, 1.0f);
    RCRE_ReconRLConfig rltv_cfg = { .max_iters = 25, .tv_lambda = 0.008f, .eps = 1e-6f, .clip_max = 1.0f, .tol_rel_change = 0.0 };
    ASSERT_TRUE(rcre_recon_richardson_lucy(&blur_op, arena, noisy_blur, nullptr, rec_rltv, &rltv_cfg, &stats));
    double psnr_rltv = rcre_recon_psnr_f64(gt, rec_rltv, N, 1.0f);
    ASSERT_TRUE(psnr_rltv > psnr_nb + 1.0);
    for (size_t i = 0; i < N; ++i) ASSERT_TRUE(rec_rltv[i] >= 0.0f && rec_rltv[i] <= 1.0f);

    rcre_arena_destroy(arena);
}

static void test_blind_deconvolution(void) {
    RCRE_Arena* arena = rcre_arena_create(16 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t H = 40, W = 40, N = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* blurred = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_x = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);

    ASSERT_TRUE(rcre_recon_phantom_geometric(gt, 1, H, W));

    float true_psf[25], est_psf[25];
    ASSERT_TRUE(rcre_recon_psf_gaussian(true_psf, 5, 5, 1.1f));

    RCRE_ReconOp blur_op;
    RCRE_ReconBlurCtx blur_ctx;
    ASSERT_TRUE(rcre_recon_op_blur_init(&blur_op, &blur_ctx, 1, H, W, true_psf, 5, 5, RCRE_RECON_BOUNDARY_REFLECT));
    ASSERT_TRUE(rcre_recon_op_apply(&blur_op, arena, gt, blurred));

    double psnr_blur = rcre_recon_psnr_f64(gt, blurred, N, 1.0f);

    RCRE_ReconBlindDeconvConfig bcfg = {
        .outer_iters = 10,
        .img_iters = 4,
        .psf_iters = 4,
        .tv_lambda = 0.001f,
        .boundary = RCRE_RECON_BOUNDARY_REFLECT,
        .center_psf = true
    };
    RCRE_ReconSolverStats stats;
    ASSERT_TRUE(rcre_recon_deconv_blind(arena, blurred, 1, H, W, nullptr, 5, 5, rec_x, est_psf, &bcfg, &stats));

    double psnr_est = rcre_recon_psnr_f64(gt, rec_x, N, 1.0f);
    ASSERT_TRUE(psnr_est > psnr_blur + 1.5);

    /* Estimated PSF must be a valid probability simplex */
    double ksum = 0.0;
    for (int i = 0; i < 25; ++i) {
        ASSERT_TRUE(est_psf[i] >= 0.0f);
        ksum += est_psf[i];
    }
    ASSERT_TRUE(fabs(ksum - 1.0) < 1e-4);
    ASSERT_TRUE(stats.final_rel_residual < 0.05);

    rcre_arena_destroy(arena);
}

static void test_nlm_quality_and_mt_bit_identity(void) {
    RCRE_Arena* arena = rcre_arena_create(16 * 1024 * 1024);
    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    ASSERT_NOT_NULL(arena);
    ASSERT_NOT_NULL(pool);

    const size_t C = 3, H = 48, W = 48, N = C * H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* noisy = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* out_serial = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* out_mt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);

    ASSERT_TRUE(rcre_recon_phantom_geometric(gt, C, H, W));
    ASSERT_TRUE(rcre_recon_add_gaussian_noise(gt, noisy, N, 0.08f, 123, true));

    double psnr_noisy = rcre_recon_psnr_f64(gt, noisy, N, 1.0f);

    RCRE_ReconNLMConfig cfg = {
        .patch_rad = 2,
        .search_rad = 6,
        .h = 0.085f,
        .sigma = 0.08f,
        .pool = nullptr
    };
    ASSERT_TRUE(rcre_recon_denoise_nlm(arena, noisy, out_serial, C, H, W, &cfg));

    cfg.pool = pool;
    ASSERT_TRUE(rcre_recon_denoise_nlm(arena, noisy, out_mt, C, H, W, &cfg));

    /* Bit-identical serial vs multi-threaded output */
    ASSERT_TRUE(memcmp(out_serial, out_mt, N * sizeof(float)) == 0);

    double psnr_nlm = rcre_recon_psnr_f64(gt, out_serial, N, 1.0f);
    ASSERT_TRUE(psnr_nlm > psnr_noisy + 4.0);

    rcre_threadpool_destroy(pool);
    rcre_arena_destroy(arena);
}

static void test_bm3d_grayscale_and_rgb_beats_noisy_and_nlm(void) {
    RCRE_Arena* arena = rcre_arena_create(32 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t H = 64, W = 64, N = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* noisy = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* out_nlm = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* out_bm3d = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);

    ASSERT_TRUE(rcre_recon_phantom_geometric(gt, 1, H, W));
    ASSERT_TRUE(rcre_recon_add_gaussian_noise(gt, noisy, N, 0.08f, 321, false));

    double psnr_noisy = rcre_recon_psnr_f64(gt, noisy, N, 1.0f);

    RCRE_ReconNLMConfig nlm_cfg = { .patch_rad = 2, .search_rad = 6, .h = 0.08f, .sigma = 0.08f, .pool = nullptr };
    ASSERT_TRUE(rcre_recon_denoise_nlm(arena, noisy, out_nlm, 1, H, W, &nlm_cfg));
    double psnr_nlm = rcre_recon_psnr_f64(gt, out_nlm, N, 1.0f);

    RCRE_ReconBM3DConfig bm3d_cfg = { .sigma = 0.08f, .patch_size = 8, .search_rad = 10, .step = 2, .max_group = 16, .hard_thresh = 2.7f };
    size_t off0 = arena->offset;
    ASSERT_TRUE(rcre_recon_denoise_bm3d(arena, noisy, out_bm3d, 1, H, W, &bm3d_cfg));
    ASSERT_TRUE(arena->offset == off0); /* zero arena leakage */

    double psnr_bm3d = rcre_recon_psnr_f64(gt, out_bm3d, N, 1.0f);
    double ssim_bm3d = rcre_recon_ssim_f64(arena, gt, out_bm3d, 1, H, W, 1.0f);

    ASSERT_TRUE(psnr_bm3d > psnr_noisy + 6.0);
    ASSERT_TRUE(psnr_bm3d > psnr_nlm);
    ASSERT_TRUE(ssim_bm3d > 0.85);

    /* CBM3D (3-channel RGB) verification */
    const size_t N3 = 3 * H * W;
    float* gt3 = (float*)rcre_arena_alloc(arena, N3 * sizeof(float), 64);
    float* noisy3 = (float*)rcre_arena_alloc(arena, N3 * sizeof(float), 64);
    float* out3 = (float*)rcre_arena_alloc(arena, N3 * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_phantom_geometric(gt3, 3, H, W));
    ASSERT_TRUE(rcre_recon_add_gaussian_noise(gt3, noisy3, N3, 0.08f, 777, false));
    double psnr_n3 = rcre_recon_psnr_f64(gt3, noisy3, N3, 1.0f);
    ASSERT_TRUE(rcre_recon_denoise_bm3d(arena, noisy3, out3, 3, H, W, &bm3d_cfg));
    double psnr_cbm3d = rcre_recon_psnr_f64(gt3, out3, N3, 1.0f);
    ASSERT_TRUE(psnr_cbm3d > psnr_n3 + 6.0);

    rcre_arena_destroy(arena);
}

int main(void) {
    test_suite_begin("RCRE Image Reconstruction Phase R1 (RL, Blind Deconv, NLM & BM3D)");
    TEST_RUN(test_richardson_lucy_and_tv_deconv);
    TEST_RUN(test_blind_deconvolution);
    TEST_RUN(test_nlm_quality_and_mt_bit_identity);
    TEST_RUN(test_bm3d_grayscale_and_rgb_beats_noisy_and_nlm);
    return test_suite_report();
}
