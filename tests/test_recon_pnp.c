/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file test_recon_pnp.c
 * @brief Unit tests for Phase R3: TV-ADMM, Chambolle-Pock PDHG, PnP-ADMM/FISTA & RED
 */

#include "rcre.h"
#include "test_framework.h"
#include <math.h>
#include <string.h>

static void test_tv_admm_and_pdhg_deblur_inpaint_sr(void) {
    RCRE_Arena* arena = rcre_arena_create(32 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t H = 48, W = 48, N = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* blurred = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* y_noisy = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_admm = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_pdhg = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);

    ASSERT_TRUE(rcre_recon_phantom_shepp_logan(gt, H, W));

    /* 1. Noisy deblurring: both TV-ADMM and PDHG must significantly improve PSNR */
    float psf[25];
    ASSERT_TRUE(rcre_recon_psf_gaussian(psf, 5, 5, 1.2f));
    RCRE_ReconOp blur_op;
    RCRE_ReconBlurCtx blur_ctx;
    ASSERT_TRUE(rcre_recon_op_blur_init(&blur_op, &blur_ctx, 1, H, W, psf, 5, 5, RCRE_RECON_BOUNDARY_REFLECT));
    ASSERT_TRUE(rcre_recon_op_apply(&blur_op, arena, gt, blurred));
    ASSERT_TRUE(rcre_recon_add_gaussian_noise(blurred, y_noisy, N, 0.02f, 55, false));

    double psnr_in = rcre_recon_psnr_f64(gt, y_noisy, N, 1.0f);

    size_t off0 = arena->offset;
    RCRE_ReconSolverStats st_admm, st_pdhg;
    ASSERT_TRUE(rcre_recon_tv_admm(&blur_op, arena, y_noisy, nullptr, rec_admm, 0.0006f, 0.05f, 30, &st_admm));
    ASSERT_TRUE(arena->offset == off0);

    RCRE_ReconPDHGConfig pcfg = { .max_iters = 400, .tv_lambda = 0.0006f, .tau = 0.3f, .sigma = 0.3f, .theta = 1.0f, .clip_max = 1.0f };
    ASSERT_TRUE(rcre_recon_tv_pdhg(&blur_op, arena, y_noisy, nullptr, rec_pdhg, &pcfg, &st_pdhg));
    ASSERT_TRUE(arena->offset == off0);

    double psnr_admm = rcre_recon_psnr_f64(gt, rec_admm, N, 1.0f);
    double psnr_pdhg = rcre_recon_psnr_f64(gt, rec_pdhg, N, 1.0f);
    ASSERT_TRUE(psnr_admm > psnr_in + 3.0);
    ASSERT_TRUE(psnr_pdhg > psnr_in + 2.5);

    /* 2. Random 50% pixel missing inpainting via same TV-ADMM operator (geometric phantom) */
    float* gt_geo = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* mask = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* y_mask = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_mask = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_phantom_geometric(gt_geo, 1, H, W));
    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, 777);
    for (size_t i = 0; i < N; ++i) mask[i] = (rcre_rng_pcg_next_f64(&rng) > 0.5) ? 1.0f : 0.0f;

    RCRE_ReconOp mask_op;
    RCRE_ReconMaskCtx mask_ctx;
    ASSERT_TRUE(rcre_recon_op_mask_init(&mask_op, &mask_ctx, 1, H, W, mask));
    ASSERT_TRUE(rcre_recon_op_apply(&mask_op, arena, gt_geo, y_mask));
    double psnr_m_in = rcre_recon_psnr_f64(gt_geo, y_mask, N, 1.0f);

    ASSERT_TRUE(rcre_recon_tv_admm(&mask_op, arena, y_mask, nullptr, rec_mask, 0.01f, 0.05f, 50, &st_admm));
    double psnr_m_out = rcre_recon_psnr_f64(gt_geo, rec_mask, N, 1.0f);
    ASSERT_TRUE(psnr_m_out > psnr_m_in + 8.0);

    /* 3. 2x Super-resolution via box-average downsample operator */
    RCRE_ReconOp ds_op;
    RCRE_ReconDownsampleCtx ds_ctx;
    ASSERT_TRUE(rcre_recon_op_downsample_init(&ds_op, &ds_ctx, 1, H, W, 2, nullptr, 0, 0, RCRE_RECON_BOUNDARY_REFLECT));
    float* y_lr = (float*)rcre_arena_alloc(arena, ds_op.out_size * sizeof(float), 64);
    float* x_pinv = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_sr = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_op_apply(&ds_op, arena, gt_geo, y_lr));
    ASSERT_TRUE(rcre_recon_op_pinv(&ds_op, arena, y_lr, x_pinv));
    double psnr_pinv = rcre_recon_psnr_f64(gt_geo, x_pinv, N, 1.0f);

    ASSERT_TRUE(rcre_recon_tv_admm(&ds_op, arena, y_lr, x_pinv, rec_sr, 0.002f, 0.05f, 30, &st_admm));
    double psnr_sr = rcre_recon_psnr_f64(gt_geo, rec_sr, N, 1.0f);
    ASSERT_TRUE(psnr_sr > psnr_pinv + 0.5);

    rcre_arena_destroy(arena);
}

static void test_pnp_admm_fista_red_with_nlm_bm3d_and_convae(void) {
    RCRE_Arena* arena = rcre_arena_create(64 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t H = 32, W = 32, N = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* blurred = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* y = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_bm3d = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_fista = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_red = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_ae = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);

    ASSERT_TRUE(rcre_recon_phantom_shepp_logan(gt, H, W));
    float psf[25];
    ASSERT_TRUE(rcre_recon_psf_gaussian(psf, 5, 5, 1.1f));

    RCRE_ReconOp blur_op;
    RCRE_ReconBlurCtx blur_ctx;
    ASSERT_TRUE(rcre_recon_op_blur_init(&blur_op, &blur_ctx, 1, H, W, psf, 5, 5, RCRE_RECON_BOUNDARY_REFLECT));
    ASSERT_TRUE(rcre_recon_op_apply(&blur_op, arena, gt, blurred));
    ASSERT_TRUE(rcre_recon_add_gaussian_noise(blurred, y, N, 0.025f, 88, false));

    double psnr_y = rcre_recon_psnr_f64(gt, y, N, 1.0f);

    /* 1. PnP-ADMM with BM3D denoiser */
    RCRE_ReconBM3DDenoiserCtx bm_ctx = {
        .base = { .sigma = 0.02f, .patch_size = 4, .search_rad = 6, .step = 2, .max_group = 8, .hard_thresh = 2.7f }
    };
    RCRE_ReconPnPADMMConfig pnp_cfg = {
        .max_iters = 14, .cg_iters = 15, .rho = 0.04f, .sigma = 0.02f, .clip_max = 1.0f, .tol_rel_change = 1e-4
    };
    ASSERT_TRUE(rcre_recon_pnp_admm(&blur_op, rcre_recon_denoiser_bm3d(&bm_ctx), arena, y, nullptr, rec_bm3d, &pnp_cfg, nullptr));
    double psnr_bm3d = rcre_recon_psnr_f64(gt, rec_bm3d, N, 1.0f);
    ASSERT_TRUE(psnr_bm3d > psnr_y + 1.5);

    /* 2. PnP-FISTA with TV denoiser */
    RCRE_ReconTVDenoiserCtx tv_ctx = { .dual_iters = 15 };
    RCRE_ReconPnPFISTAConfig fcfg = { .max_iters = 30, .step_size = 0.8f, .sigma = 0.0008f, .clip_max = 1.0f };
    ASSERT_TRUE(rcre_recon_pnp_fista(&blur_op, rcre_recon_denoiser_tv(&tv_ctx), arena, y, nullptr, rec_fista, &fcfg, nullptr));
    double psnr_fista = rcre_recon_psnr_f64(gt, rec_fista, N, 1.0f);
    ASSERT_TRUE(psnr_fista > psnr_y + 1.5);

    /* 3. RED with NLM denoiser */
    RCRE_ReconNLMDenoiserCtx nlm_ctx = {
        .base = { .patch_rad = 1, .search_rad = 4, .h = 0.03f, .sigma = 0.02f, .pool = nullptr }
    };
    RCRE_ReconREDConfig rcfg = { .max_iters = 30, .lambda = 0.02f, .step_size = 0.7f, .sigma = 0.02f, .clip_max = 1.0f };
    ASSERT_TRUE(rcre_recon_red(&blur_op, rcre_recon_denoiser_nlm(&nlm_ctx), arena, y, nullptr, rec_red, &rcfg, nullptr));
    double psnr_red = rcre_recon_psnr_f64(gt, rec_red, N, 1.0f);
    ASSERT_TRUE(psnr_red > psnr_y + 1.0);

    /* 4. PnP-ADMM wired to a real trained RCRE_ConvAE denoising autoencoder! */
    uint64_t ae_rng = 2026;
    RCRE_ConvAEConfig ae_cfg = {
        .in_channels = 1, .height = H, .width = W,
        .base_channels = 8, .latent_dim = 32, .output_sigmoid = true
    };
    RCRE_ConvAE* ae = rcre_convae_create(arena, ae_cfg, &ae_rng);
    ASSERT_NOT_NULL(ae);
    RCRE_Arena* tape_arena = rcre_arena_create(16 * 1024 * 1024);
    ASSERT_NOT_NULL(tape_arena);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(tape_arena, 256);
    ASSERT_NOT_NULL(tape);
    RCRE_Tensor* params[RCRE_CONVAE_NUM_PARAMS];
    size_t np = rcre_convae_params(ae, params, RCRE_CONVAE_NUM_PARAMS);
    RCRE_TensorOptim* opt = rcre_tensor_optim_adamw_create(arena, params, np, 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f);
    ASSERT_NOT_NULL(opt);

    RCRE_Tensor* x_clean = rcre_tensor_alloc_4d(arena, 1, 1, H, W);
    ASSERT_NOT_NULL(x_clean);
    memcpy(x_clean->data, gt, N * sizeof(float));

    for (int step = 0; step < 30; ++step) {
        RCRE_ArenaTemp ttmp = rcre_arena_temp_begin(tape_arena);
        float loss = rcre_convae_train_step(ae, tape, opt, x_clean, 0.04f, &ae_rng, 2.0f);
        ASSERT_TRUE(isfinite(loss));
        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(ttmp);
    }

    RCRE_ReconConvAEDenoiserCtx ae_dctx = { .model = ae, .tape = tape };
    RCRE_ReconPnPADMMConfig ae_pnp = {
        .max_iters = 8, .cg_iters = 10, .rho = 0.2f, .sigma = 0.04f, .clip_max = 1.0f, .tol_rel_change = 0.0
    };
    ASSERT_TRUE(rcre_recon_pnp_admm(&blur_op, rcre_recon_denoiser_convae(&ae_dctx), arena, y, nullptr, rec_ae, &ae_pnp, nullptr));
    double psnr_ae = rcre_recon_psnr_f64(gt, rec_ae, N, 1.0f);
    ASSERT_TRUE(psnr_ae > psnr_y + 1.5);

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(tape_arena);
    rcre_arena_destroy(arena);
}

int main(void) {
    test_suite_begin("RCRE Image Reconstruction Phase R3 (TV-ADMM, PDHG, PnP & RED)");
    TEST_RUN(test_tv_admm_and_pdhg_deblur_inpaint_sr);
    TEST_RUN(test_pnp_admm_fista_red_with_nlm_bm3d_and_convae);
    return test_suite_report();
}
