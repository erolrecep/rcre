/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file test_recon_diff.c
 * @brief Unit tests for Phase R5: Diffusion Posterior Sampling (DDNM & DPS)
 */

#include "rcre.h"
#include "test_framework.h"
#include <math.h>
#include <string.h>

static void test_ddnm_and_dps_posterior_sampling(void) {
    RCRE_Arena* arena = rcre_arena_create(64 * 1024 * 1024);
    RCRE_Arena* tape_arena = rcre_arena_create(32 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);
    ASSERT_NOT_NULL(tape_arena);

    const size_t H = 16, W = 16, N = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_phantom_geometric(gt, 1, H, W));

    /* Train a lightweight unconditional TinyUNet diffusion prior on [-1, 1] */
    RCRE_DiffSchedule* sched = rcre_diff_schedule_create(arena, 20, RCRE_DIFF_SCHED_COSINE, 1e-4f, 0.02f);
    ASSERT_NOT_NULL(sched);

    uint64_t rng = 2026;
    RCRE_TinyUNetConfig ucfg = {
        .in_channels = 1, .height = H, .width = W,
        .base_channels = 8, .num_groups = 4, .time_dim = 16
    };
    RCRE_TinyUNet* model = rcre_tinyunet_create(arena, ucfg, &rng);
    ASSERT_NOT_NULL(model);

    RCRE_TensorTape* tape = rcre_tensor_tape_create(tape_arena, 512);
    ASSERT_NOT_NULL(tape);
    RCRE_Tensor* params[RCRE_TINYUNET_MAX_PARAMS];
    size_t np = rcre_tinyunet_params(model, params, RCRE_TINYUNET_MAX_PARAMS);
    RCRE_TensorOptim* opt = rcre_tensor_optim_adamw_create(arena, params, np, 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f);
    ASSERT_NOT_NULL(opt);

    RCRE_Tensor* x0_batch = rcre_tensor_alloc_4d(arena, 2, 1, H, W);
    ASSERT_NOT_NULL(x0_batch);
    float* xb = (float*)x0_batch->data;
    for (size_t b = 0; b < 2; ++b) {
        for (size_t i = 0; i < N; ++i) xb[b * N + i] = 2.0f * gt[i] - 1.0f;
    }

    for (int step = 0; step < 30; ++step) {
        RCRE_ArenaTemp ttmp = rcre_arena_temp_begin(tape_arena);
        float loss = rcre_tinyunet_train_step(model, sched, tape, opt, x0_batch, &rng, 2.0f);
        ASSERT_TRUE(isfinite(loss));
        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(ttmp);
    }

    /* 1. DDNM on 50% random inpainting mask: exact data consistency & determinism */
    float* mask = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* y_mask = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_ddnm1 = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_ddnm2 = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    RCRE_RNG mrng;
    rcre_rng_pcg_init(&mrng, 101);
    for (size_t i = 0; i < N; ++i) mask[i] = (rcre_rng_pcg_next_f64(&mrng) > 0.5) ? 1.0f : 0.0f;

    RCRE_ReconOp mask_op;
    RCRE_ReconMaskCtx mask_ctx;
    ASSERT_TRUE(rcre_recon_op_mask_init(&mask_op, &mask_ctx, 1, H, W, mask));
    ASSERT_TRUE(rcre_recon_op_apply(&mask_op, arena, gt, y_mask));
    double psnr_masked = rcre_recon_psnr_f64(gt, y_mask, N, 1.0f);

    RCRE_ReconDDNMConfig dcfg = {
        .ddim_steps = 12, .eta = 0.0f, .sigma_y = 0.0f, .model_in_neg1_1 = true, .seed = 77
    };
    RCRE_ReconSolverStats st_ddnm;
    size_t off0 = arena->offset;
    ASSERT_TRUE(rcre_recon_ddnm(&mask_op, model, sched, arena, y_mask, rec_ddnm1, &dcfg, &st_ddnm));
    ASSERT_TRUE(arena->offset == off0);
    ASSERT_TRUE(rcre_recon_ddnm(&mask_op, model, sched, arena, y_mask, rec_ddnm2, &dcfg, nullptr));

    /* Bit-identical deterministic DDIM (eta = 0) sampling */
    ASSERT_TRUE(memcmp(rec_ddnm1, rec_ddnm2, N * sizeof(float)) == 0);
    /* Exact range consistency: observed pixels must match y_mask closely */
    ASSERT_TRUE(st_ddnm.final_rel_residual < 1e-5);
    double psnr_ddnm = rcre_recon_psnr_f64(gt, rec_ddnm1, N, 1.0f);
    ASSERT_TRUE(psnr_ddnm > psnr_masked + 4.0);

    /* 2. DDNM on 2x box-average super-resolution (exact A A^+ = I) */
    RCRE_ReconOp ds_op;
    RCRE_ReconDownsampleCtx ds_ctx;
    ASSERT_TRUE(rcre_recon_op_downsample_init(&ds_op, &ds_ctx, 1, H, W, 2, nullptr, 0, 0, RCRE_RECON_BOUNDARY_REFLECT));
    float* y_lr = (float*)rcre_arena_alloc(arena, ds_op.out_size * sizeof(float), 64);
    float* rec_sr = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_op_apply(&ds_op, arena, gt, y_lr));
    ASSERT_TRUE(rcre_recon_ddnm(&ds_op, model, sched, arena, y_lr, rec_sr, &dcfg, &st_ddnm));
    ASSERT_TRUE(st_ddnm.final_rel_residual < 1e-3);

    /* 3. DPS on general 2D PSF blur (no closed-form pinv!) + determinism */
    float psf[9];
    ASSERT_TRUE(rcre_recon_psf_gaussian(psf, 3, 3, 1.0f));
    RCRE_ReconOp blur_op;
    RCRE_ReconBlurCtx blur_ctx;
    ASSERT_TRUE(rcre_recon_op_blur_init(&blur_op, &blur_ctx, 1, H, W, psf, 3, 3, RCRE_RECON_BOUNDARY_REFLECT));
    float* y_blur = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_dps1 = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_dps2 = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_op_apply(&blur_op, arena, gt, y_blur));

    RCRE_ReconDPSConfig dps_cfg = {
        .ddim_steps = 12, .eta = 0.0f, .zeta = 0.6f, .grad_clip = 2.0f, .model_in_neg1_1 = true, .seed = 88
    };
    RCRE_ReconSolverStats st_dps;
    off0 = arena->offset;
    ASSERT_TRUE(rcre_recon_dps(&blur_op, model, sched, arena, y_blur, rec_dps1, &dps_cfg, &st_dps));
    ASSERT_TRUE(arena->offset == off0);
    ASSERT_TRUE(rcre_recon_dps(&blur_op, model, sched, arena, y_blur, rec_dps2, &dps_cfg, nullptr));

    ASSERT_TRUE(memcmp(rec_dps1, rec_dps2, N * sizeof(float)) == 0);
    ASSERT_TRUE(isfinite(st_dps.final_rel_residual));
    ASSERT_TRUE(st_dps.final_rel_residual < 0.35);
    for (size_t i = 0; i < N; ++i) {
        ASSERT_TRUE(rec_dps1[i] >= 0.0f && rec_dps1[i] <= 1.0f);
    }

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(tape_arena);
    rcre_arena_destroy(arena);
}

int main(void) {
    test_suite_begin("RCRE Image Reconstruction Phase R5 (Diffusion DDNM & DPS)");
    TEST_RUN(test_ddnm_and_dps_posterior_sampling);
    return test_suite_report();
}
