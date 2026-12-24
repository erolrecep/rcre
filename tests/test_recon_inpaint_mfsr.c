/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file test_recon_inpaint_mfsr.c
 * @brief Unit tests for Phase R2: Telea FMM, Harmonic/Biharmonic, Criminisi, PatchMatch & MFSR
 */

#include "rcre.h"
#include "test_framework.h"
#include <math.h>
#include <string.h>

static void test_telea_and_harmonic_biharmonic_inpainting(void) {
    RCRE_Arena* arena = rcre_arena_create(16 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t C = 3, H = 48, W = 48, HW = H * W, N = C * HW;
    float* gt = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* mask = (float*)rcre_arena_alloc(arena, HW * sizeof(float), 64);
    float* damaged = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_telea = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_harm = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* rec_biharm = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);

    /* Smooth bilinear ramp (exact harmonic function: Delta u == 0!) */
    for (size_t c = 0; c < C; ++c) {
        for (size_t y = 0; y < H; ++y) {
            for (size_t x = 0; x < W; ++x) {
                gt[c * HW + y * W + x] = (float)(0.15 + 0.5 * ((double)x / (double)W) + 0.3 * ((double)y / (double)H) * (0.7 + 0.15 * (double)c));
            }
        }
    }

    /* Punch an 8x8 central hole + thin diagonal scratch */
    for (size_t y = 0; y < H; ++y) {
        for (size_t x = 0; x < W; ++x) {
            bool hole = (y >= 20 && y < 28 && x >= 20 && x < 28) || (y >= 6 && y < 18 && y == x);
            mask[y * W + x] = hole ? 0.0f : 1.0f;
        }
    }
    for (size_t c = 0; c < C; ++c) {
        for (size_t i = 0; i < HW; ++i) damaged[c * HW + i] = mask[i] > 0.5f ? gt[c * HW + i] : 0.0f;
    }

    double psnr_dmg = rcre_recon_psnr_f64(gt, damaged, N, 1.0f);

    size_t off0 = arena->offset;
    ASSERT_TRUE(rcre_recon_inpaint_telea(arena, damaged, mask, rec_telea, C, H, W, 3));
    ASSERT_TRUE(arena->offset == off0);
    ASSERT_TRUE(rcre_recon_inpaint_harmonic(arena, damaged, mask, rec_harm, C, H, W, 1, 500, 1e-6));
    ASSERT_TRUE(rcre_recon_inpaint_harmonic(arena, damaged, mask, rec_biharm, C, H, W, 2, 400, 1e-5));

    double psnr_telea = rcre_recon_psnr_f64(gt, rec_telea, N, 1.0f);
    double psnr_harm = rcre_recon_psnr_f64(gt, rec_harm, N, 1.0f);
    double psnr_biharm = rcre_recon_psnr_f64(gt, rec_biharm, N, 1.0f);

    ASSERT_TRUE(psnr_telea > psnr_dmg + 15.0);
    ASSERT_TRUE(psnr_harm > 55.0);   /* Harmonic PDE is exact on linear functions! */
    ASSERT_TRUE(psnr_biharm > 45.0);

    /* Known pixels must remain untouched */
    for (size_t c = 0; c < C; ++c) {
        for (size_t i = 0; i < HW; ++i) {
            if (mask[i] > 0.5f) {
                ASSERT_TRUE(rec_telea[c * HW + i] == damaged[c * HW + i]);
                ASSERT_TRUE(rec_harm[c * HW + i] == damaged[c * HW + i]);
            }
        }
    }

    rcre_arena_destroy(arena);
}

static void test_criminisi_and_patchmatch_textured_inpainting(void) {
    RCRE_Arena* arena = rcre_arena_create(32 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t H = 48, W = 48, HW = H * W;
    float* gt = (float*)rcre_arena_alloc(arena, HW * sizeof(float), 64);
    float* mask = (float*)rcre_arena_alloc(arena, HW * sizeof(float), 64);
    float* damaged = (float*)rcre_arena_alloc(arena, HW * sizeof(float), 64);
    float* rec_crim = (float*)rcre_arena_alloc(arena, HW * sizeof(float), 64);
    float* rec_pm = (float*)rcre_arena_alloc(arena, HW * sizeof(float), 64);

    /* Periodic stripe texture (hard for PDE, ideal for exemplar/PatchMatch!) */
    for (size_t y = 0; y < H; ++y) {
        for (size_t x = 0; x < W; ++x) {
            gt[y * W + x] = (float)(0.5 + 0.4 * sin(2.0 * 3.14159265 * (double)x / 8.0));
            bool hole = (y >= 18 && y < 30 && x >= 18 && x < 30);
            mask[y * W + x] = hole ? 0.0f : 1.0f;
            damaged[y * W + x] = hole ? 0.0f : gt[y * W + x];
        }
    }

    double psnr_dmg = rcre_recon_psnr_f64(gt, damaged, HW, 1.0f);

    RCRE_ReconCriminisiConfig ccfg = { .patch_rad = 3, .search_rad = 18 };
    ASSERT_TRUE(rcre_recon_inpaint_criminisi(arena, damaged, mask, rec_crim, 1, H, W, &ccfg));
    double psnr_crim = rcre_recon_psnr_f64(gt, rec_crim, HW, 1.0f);
    ASSERT_TRUE(psnr_crim > psnr_dmg + 12.0);
    ASSERT_TRUE(psnr_crim > 30.0);

    /* PatchMatch inpainting + determinism check */
    float* rec_pm2 = (float*)rcre_arena_alloc(arena, HW * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_inpaint_patchmatch(arena, damaged, mask, rec_pm, 1, H, W, 2, 5, 4, 42));
    ASSERT_TRUE(rcre_recon_inpaint_patchmatch(arena, damaged, mask, rec_pm2, 1, H, W, 2, 5, 4, 42));
    ASSERT_TRUE(memcmp(rec_pm, rec_pm2, HW * sizeof(float)) == 0);

    double psnr_pm = rcre_recon_psnr_f64(gt, rec_pm, HW, 1.0f);
    ASSERT_TRUE(psnr_pm > psnr_dmg + 10.0);

    rcre_arena_destroy(arena);
}

static void test_subpixel_shift_and_mfsr(void) {
    RCRE_Arena* arena = rcre_arena_create(32 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    const size_t HR_H = 64, HR_W = 64, SCALE = 2;
    const size_t LR_H = HR_H / SCALE, LR_W = HR_W / SCALE;
    const size_t HR_N = HR_H * HR_W, LR_N = LR_H * LR_W;

    float* gt_hr = (float*)rcre_arena_alloc(arena, HR_N * sizeof(float), 64);
    ASSERT_TRUE(rcre_recon_phantom_geometric(gt_hr, 1, HR_H, HR_W));

    /* Generate 4 subpixel-shifted LR burst frames covering all 4 half-pixel phases */
    const size_t NF = 4;
    const float true_dy[4] = { 0.0f, 0.0f, 0.5f, 0.5f };
    const float true_dx[4] = { 0.0f, 0.5f, 0.0f, 0.5f };

    float* frames_mem[4];
    const float* frames[4];
    float* warped = (float*)rcre_arena_alloc(arena, HR_N * sizeof(float), 64);

    RCRE_ReconOp ds_op;
    RCRE_ReconDownsampleCtx ds_ctx;
    ASSERT_TRUE(rcre_recon_op_downsample_init(&ds_op, &ds_ctx, 1, HR_H, HR_W, SCALE,
                                              nullptr, 0, 0, RCRE_RECON_BOUNDARY_REFLECT));

    for (size_t f = 0; f < NF; ++f) {
        frames_mem[f] = (float*)rcre_arena_alloc(arena, LR_N * sizeof(float), 64);
        frames[f] = frames_mem[f];
        /* Shift HR image by (true_dy[f]*SCALE, true_dx[f]*SCALE) integer pixels */
        ptrdiff_t hdy = (ptrdiff_t)(true_dy[f] * (float)SCALE);
        ptrdiff_t hdx = (ptrdiff_t)(true_dx[f] * (float)SCALE);
        for (size_t y = 0; y < HR_H; ++y) {
            ptrdiff_t sy = (ptrdiff_t)y + hdy;
            if (sy >= (ptrdiff_t)HR_H) sy = (ptrdiff_t)HR_H - 1;
            for (size_t x = 0; x < HR_W; ++x) {
                ptrdiff_t sx = (ptrdiff_t)x + hdx;
                if (sx >= (ptrdiff_t)HR_W) sx = (ptrdiff_t)HR_W - 1;
                warped[y * HR_W + x] = gt_hr[(size_t)sy * HR_W + (size_t)sx];
            }
        }
        ASSERT_TRUE(rcre_recon_op_apply(&ds_op, arena, warped, frames_mem[f]));
    }

    /* Check subpixel shift estimator accuracy on frame 3 (shift 0.5, 0.5) */
    float est_dy = 0.0f, est_dx = 0.0f;
    ASSERT_TRUE(rcre_recon_estimate_shift_subpixel(arena, frames[0], frames[3], 1, LR_H, LR_W, &est_dy, &est_dx));
    ASSERT_TRUE(fabsf(est_dy - 0.5f) < 0.15f);
    ASSERT_TRUE(fabsf(est_dx - 0.5f) < 0.15f);

    /* Single-frame bilinear baseline (1 frame, 0 iters approximation via 1-frame IBP vs 4-frame MFSR) */
    float* rec_1f = (float*)rcre_arena_alloc(arena, HR_N * sizeof(float), 64);
    float* rec_4f = (float*)rcre_arena_alloc(arena, HR_N * sizeof(float), 64);

    RCRE_ReconMFSRConfig cfg1 = {
        .scale = SCALE, .max_iters = 1, .step_size = 0.001f,
        .huber_lambda = 0.0f, .huber_delta = 0.02f, .psf = nullptr, .kh = 0, .kw = 0, .estimate_shifts = false
    };
    ASSERT_TRUE(rcre_recon_mfsr(arena, frames, 1, true_dy, true_dx, 1, LR_H, LR_W, rec_1f, &cfg1, nullptr));
    double psnr_1f = rcre_recon_psnr_f64(gt_hr, rec_1f, HR_N, 1.0f);

    RCRE_ReconMFSRConfig cfg4 = {
        .scale = SCALE, .max_iters = 40, .step_size = 0.7f,
        .huber_lambda = 0.0005f, .huber_delta = 0.02f, .psf = nullptr, .kh = 0, .kw = 0, .estimate_shifts = false
    };
    RCRE_ReconSolverStats stats;
    size_t off0 = arena->offset;
    ASSERT_TRUE(rcre_recon_mfsr(arena, frames, NF, true_dy, true_dx, 1, LR_H, LR_W, rec_4f, &cfg4, &stats));
    ASSERT_TRUE(arena->offset == off0);

    double psnr_4f = rcre_recon_psnr_f64(gt_hr, rec_4f, HR_N, 1.0f);
    ASSERT_TRUE(psnr_4f > psnr_1f + 3.0);
    ASSERT_TRUE(stats.final_rel_residual < 0.02);

    rcre_arena_destroy(arena);
}

int main(void) {
    test_suite_begin("RCRE Image Reconstruction Phase R2 (Inpainting & Multi-Frame SR)");
    TEST_RUN(test_telea_and_harmonic_biharmonic_inpainting);
    TEST_RUN(test_criminisi_and_patchmatch_textured_inpainting);
    TEST_RUN(test_subpixel_shift_and_mfsr);
    return test_suite_report();
}
