/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file test_recon_learned.c
 * @brief Unit tests for Phase R4: Deep Image Prior (DIP) & Unrolled ISTA-Net
 */

#include "rcre.h"
#include "test_framework.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static void test_istanet_central_diff_gradient_check(void) {
    RCRE_Arena* arena = rcre_arena_create(16 * 1024 * 1024);
    RCRE_Arena* tape_arena = rcre_arena_create(16 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);
    ASSERT_NOT_NULL(tape_arena);

    const size_t H = 8, W = 8, N = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* y  = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_phantom_geometric(gt, 1, H, W));

    float psf[9];
    ASSERT_TRUE(rcre_recon_psf_gaussian(psf, 3, 3, 0.9f));
    RCRE_ReconOp blur_op;
    RCRE_ReconBlurCtx blur_ctx;
    ASSERT_TRUE(rcre_recon_op_blur_init(&blur_op, &blur_ctx, 1, H, W, psf, 3, 3, RCRE_RECON_BOUNDARY_REFLECT));
    ASSERT_TRUE(rcre_recon_op_apply(&blur_op, arena, gt, y));

    uint64_t rng = 12345;
    RCRE_ReconISTANetConfig cfg = {
        .channels = 1, .num_stages = 2, .hidden_channels = 4, .step_init = 0.4f, .clamp_output = false
    };
    RCRE_ReconISTANet* net = rcre_recon_istanet_create(arena, cfg, &rng);
    ASSERT_NOT_NULL(net);

    RCRE_TensorTape* tape = rcre_tensor_tape_create(tape_arena, 256);
    ASSERT_NOT_NULL(tape);

    /* Compute analytical gradients via tape */
    RCRE_Tensor* params[16];
    size_t np = rcre_recon_istanet_params(net, params, 16);
    ASSERT_TRUE(np == 10);
    for (size_t p = 0; p < np; ++p) rcre_tensor_zero_grad(params[p]);

    RCRE_ArenaTemp t0 = rcre_arena_temp_begin(tape_arena);
    RCRE_Tensor* pred = rcre_recon_istanet_forward(net, &blur_op, tape, arena, y, nullptr);
    ASSERT_NOT_NULL(pred);
    for (size_t i = 0; i < N; ++i) {
        pred->grad[i] = (2.0f / (float)N) * (((const float*)pred->data)[i] - gt[i]);
    }
    rcre_tensor_tape_backward(tape);
    rcre_tensor_tape_reset(tape);
    rcre_arena_temp_end(t0);

    /* Verify analytical gradient of rho_0, rho_1, and sample conv weights via central FD */
    const float eps = 1e-3f;
    RCRE_Tensor* check_tensors[4] = {
        net->stages[0].rho,
        net->stages[1].rho,
        net->stages[0].conv1_w,
        net->stages[1].conv2_w
    };
    for (int t = 0; t < 4; ++t) {
        RCRE_Tensor* param = check_tensors[t];
        size_t check_elems = param->numel < 3 ? param->numel : 3;
        for (size_t ei = 0; ei < check_elems; ++ei) {
            float orig = ((float*)param->data)[ei];
            float ana = param->grad[ei];

            ((float*)param->data)[ei] = orig + eps;
            RCRE_ArenaTemp tp = rcre_arena_temp_begin(tape_arena);
            RCRE_Tensor* p_plus = rcre_recon_istanet_forward(net, &blur_op, tape, arena, y, nullptr);
            double l_plus = rcre_recon_mse_f64(gt, (const float*)p_plus->data, N);
            rcre_tensor_tape_reset(tape);
            rcre_arena_temp_end(tp);

            ((float*)param->data)[ei] = orig - eps;
            RCRE_ArenaTemp tm = rcre_arena_temp_begin(tape_arena);
            RCRE_Tensor* p_minus = rcre_recon_istanet_forward(net, &blur_op, tape, arena, y, nullptr);
            double l_minus = rcre_recon_mse_f64(gt, (const float*)p_minus->data, N);
            rcre_tensor_tape_reset(tape);
            rcre_arena_temp_end(tm);

            ((float*)param->data)[ei] = orig;
            double num = (l_plus - l_minus) / (2.0 * (double)eps);
            double rel = fabs((double)ana - num) / (fabs(num) + 1e-3);
            ASSERT_TRUE(rel < 2e-2);
        }
    }

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(tape_arena);
    rcre_arena_destroy(arena);
}

static void test_istanet_training_and_safetensors_roundtrip(void) {
    RCRE_Arena* arena = rcre_arena_create(32 * 1024 * 1024);
    RCRE_Arena* tape_arena = rcre_arena_create(32 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);
    ASSERT_NOT_NULL(tape_arena);

    const size_t H = 32, W = 32, N = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* y = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_phantom_shepp_logan(gt, H, W));

    float psf[25];
    ASSERT_TRUE(rcre_recon_psf_gaussian(psf, 5, 5, 1.1f));
    RCRE_ReconOp blur_op;
    RCRE_ReconBlurCtx blur_ctx;
    ASSERT_TRUE(rcre_recon_op_blur_init(&blur_op, &blur_ctx, 1, H, W, psf, 5, 5, RCRE_RECON_BOUNDARY_REFLECT));
    ASSERT_TRUE(rcre_recon_op_apply(&blur_op, arena, gt, y));

    double psnr_blur = rcre_recon_psnr_f64(gt, y, N, 1.0f);

    uint64_t rng = 777;
    RCRE_ReconISTANetConfig cfg = {
        .channels = 1, .num_stages = 4, .hidden_channels = 8, .step_init = 0.6f, .clamp_output = true
    };
    RCRE_ReconISTANet* net = rcre_recon_istanet_create(arena, cfg, &rng);
    ASSERT_NOT_NULL(net);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(tape_arena, 512);
    ASSERT_NOT_NULL(tape);

    RCRE_Tensor* params[32];
    size_t np = rcre_recon_istanet_params(net, params, 32);
    RCRE_TensorOptim* opt = rcre_tensor_optim_adamw_create(arena, params, np, 0.015f, 0.9f, 0.999f, 1e-8f, 0.0f);
    ASSERT_NOT_NULL(opt);

    float first_loss = 0.0f, last_loss = 0.0f;
    for (int step = 0; step < 55; ++step) {
        float l = rcre_recon_istanet_train_step(net, &blur_op, tape, arena, opt, y, gt, nullptr, 2.0f);
        ASSERT_TRUE(isfinite(l));
        if (step == 0) first_loss = l;
        last_loss = l;
    }
    ASSERT_TRUE(last_loss < first_loss * 0.5f);

    RCRE_ArenaTemp t1 = rcre_arena_temp_begin(tape_arena);
    RCRE_Tensor* out1 = rcre_recon_istanet_forward(net, &blur_op, tape, arena, y, nullptr);
    ASSERT_NOT_NULL(out1);
    double psnr_net = rcre_recon_psnr_f64(gt, (const float*)out1->data, N, 1.0f);
    ASSERT_TRUE(psnr_net > psnr_blur + 5.0);

    /* SafeTensors checkpoint save & reload bit-exact verification */
    const char* ckpt_path = "/tmp/rcre_test_istanet.safetensors";
    ASSERT_TRUE(rcre_recon_istanet_save(net, ckpt_path, arena));

    uint64_t rng2 = 99999;
    RCRE_ReconISTANet* net2 = rcre_recon_istanet_create(arena, cfg, &rng2);
    ASSERT_TRUE(rcre_recon_istanet_load(net2, ckpt_path));
    RCRE_Tensor* out2 = rcre_recon_istanet_forward(net2, &blur_op, tape, arena, y, nullptr);
    ASSERT_NOT_NULL(out2);
    ASSERT_TRUE(memcmp(out1->data, out2->data, N * sizeof(float)) == 0);

    rcre_tensor_tape_reset(tape);
    rcre_arena_temp_end(t1);
    remove(ckpt_path);

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(tape_arena);
    rcre_arena_destroy(arena);
}

static void test_deep_image_prior_zero_dataset_inpaint_and_determinism(void) {
    RCRE_Arena* arena = rcre_arena_create(32 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t H = 24, W = 24, N = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* mask = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* y_mask = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec1 = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec2 = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);

    ASSERT_TRUE(rcre_recon_phantom_geometric(gt, 1, H, W));
    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, 555);
    for (size_t i = 0; i < N; ++i) mask[i] = (rcre_rng_pcg_next_f64(&rng) > 0.45) ? 1.0f : 0.0f;

    RCRE_ReconOp mask_op;
    RCRE_ReconMaskCtx mask_ctx;
    ASSERT_TRUE(rcre_recon_op_mask_init(&mask_op, &mask_ctx, 1, H, W, mask));
    ASSERT_TRUE(rcre_recon_op_apply(&mask_op, arena, gt, y_mask));
    double psnr_in = rcre_recon_psnr_f64(gt, y_mask, N, 1.0f);

    RCRE_ReconDIPConfig dcfg = {
        .iters = 55, .base_channels = 8, .lr = 0.015f,
        .reg_noise_std = 0.02f, .tv_weight = 0.002f, .ema_decay = 0.85f,
        .max_grad_norm = 2.0f, .seed = 2026
    };
    RCRE_ReconSolverStats st;
    size_t off0 = arena->offset;
    ASSERT_TRUE(rcre_recon_dip(&mask_op, arena, y_mask, rec1, &dcfg, &st));
    ASSERT_TRUE(arena->offset == off0);

    double psnr_dip = rcre_recon_psnr_f64(gt, rec1, N, 1.0f);
    ASSERT_TRUE(psnr_dip > psnr_in + 5.0);

    /* Same-seed determinism check (short 5-iter run) */
    dcfg.iters = 5;
    ASSERT_TRUE(rcre_recon_dip(&mask_op, arena, y_mask, rec1, &dcfg, nullptr));
    ASSERT_TRUE(rcre_recon_dip(&mask_op, arena, y_mask, rec2, &dcfg, nullptr));
    ASSERT_TRUE(memcmp(rec1, rec2, N * sizeof(float)) == 0);

    rcre_arena_destroy(arena);
}

int main(void) {
    test_suite_begin("RCRE Image Reconstruction Phase R4 (Deep Image Prior & Unrolled ISTA-Net)");
    TEST_RUN(test_istanet_central_diff_gradient_check);
    TEST_RUN(test_istanet_training_and_safetensors_roundtrip);
    TEST_RUN(test_deep_image_prior_zero_dataset_inpaint_and_determinism);
    return test_suite_report();
}
