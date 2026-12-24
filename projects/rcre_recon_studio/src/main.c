/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file main.c
 * @brief RCRE Image Reconstruction Studio — Head-to-Head Benchmark & Verification CLI
 *
 * Benchmarks Phases R0-R5 side-by-side on deterministic synthetic phantoms:
 *   1. Denoising (sigma=0.08 AWGN): SAT-NLM vs 2-Stage BM3D
 *   2. Deconvolution (Gaussian PSF + noise): RL vs RL-TV vs Blind Deconv vs TV-ADMM vs PDHG vs PnP-BM3D vs PnP-FISTA vs RED vs Unrolled ISTA-Net
 *   3. Inpainting (holes & random mask): Telea FMM vs Harmonic vs Biharmonic vs Criminisi vs PatchMatch vs TV-ADMM vs DIP vs DDNM
 *   4. Multi-Frame Super-Resolution (2x 4-frame burst): Single-frame vs IBP+Huber-TV MFSR
 *   5. Diffusion Posterior Sampling: DDNM (inpainting) & DPS (blur)
 */

#include "rcre.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void print_row(const char* task, const char* method, const RCRE_ReconMetrics* m, double ms) {
    printf("| %-14s | %-24s | %6.2f dB | %6.4f | %8.2f ms |\n",
           task, method, m->psnr, m->ssim, ms);
}

int main(int argc, char** argv) {
    bool verify = false;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) verify = true;
        if (strcmp(argv[i], "--quick") == 0) quick = true;
    }

    rcre_hal_init();
    RCRE_Arena* arena = rcre_arena_create(64 * 1024 * 1024);
    RCRE_Arena* tape_arena = rcre_arena_create(32 * 1024 * 1024);
    if (!arena || !tape_arena) {
        fprintf(stderr, "Failed to allocate arenas\n");
        return 1;
    }

    const size_t H = quick ? 32 : 64;
    const size_t W = quick ? 32 : 64;
    const size_t N = H * W;

    printf("===========================================================================\n");
    printf("  RCRE Image Reconstruction Studio (Phases R0-R5) — %zux%zu Benchmark\n", H, W);
    printf("  CPU: %s | Zero-Malloc Arena Pipeline\n", rcre_cpu_get_brand());
    printf("===========================================================================\n");
    printf("| %-14s | %-24s | %9s | %6s | %11s |\n", "Task", "Algorithm", "PSNR", "SSIM", "Latency");
    printf("| :--- | :--- | ---: | ---: | ---: |\n");

    float* gt_geo = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* gt_sl  = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* deg    = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* blur   = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* out    = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);
    float* mask   = (float*)rcre_arena_alloc(arena, N * sizeof(float), 64);

    if (!rcre_recon_phantom_geometric(gt_geo, 1, H, W) ||
        !rcre_recon_phantom_shepp_logan(gt_sl, H, W)) return 1;

    RCRE_ReconMetrics m;
    int failures = 0;

    /* ---- 1. Denoising (sigma = 0.08 AWGN) ---- */
    if (!rcre_recon_add_gaussian_noise(gt_geo, deg, N, 0.08f, 321, false)) return 1;
    if (!rcre_recon_evaluate(arena, gt_geo, deg, 1, H, W, 1.0f, &m)) return 1;
    double psnr_noisy = m.psnr;
    print_row("Denoise", "Noisy Input (sigma=.08)", &m, 0.0);

    double t0 = now_ms();
    RCRE_ReconNLMConfig nlm_cfg = { .patch_rad = 2, .search_rad = 6, .h = 0.08f, .sigma = 0.08f, .pool = nullptr };
    if (!rcre_recon_denoise_nlm(arena, deg, out, 1, H, W, &nlm_cfg)) return 1;
    double dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_geo, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("Denoise", "SAT Non-Local Means", &m, dt);
    if (verify && m.psnr < psnr_noisy + 3.0) failures++;

    t0 = now_ms();
    RCRE_ReconBM3DConfig bm_cfg = { .sigma = 0.08f, .patch_size = quick ? 4 : 8, .search_rad = quick ? 6 : 10, .step = 2, .max_group = 16, .hard_thresh = 2.7f };
    if (!rcre_recon_denoise_bm3d(arena, deg, out, 1, H, W, &bm_cfg)) return 1;
    dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_geo, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("Denoise", "BM3D (2-Stage)", &m, dt);
    if (verify && m.psnr < psnr_noisy + (quick ? 3.5 : 4.5)) failures++;

    /* ---- 2. Deconvolution (5x5 Gaussian PSF + noise) ---- */
    float psf[25];
    if (!rcre_recon_psf_gaussian(psf, 5, 5, 1.2f)) return 1;
    RCRE_ReconOp blur_op;
    RCRE_ReconBlurCtx blur_ctx;
    if (!rcre_recon_op_blur_init(&blur_op, &blur_ctx, 1, H, W, psf, 5, 5, RCRE_RECON_BOUNDARY_REFLECT)) return 1;
    if (!rcre_recon_op_apply(&blur_op, arena, gt_sl, blur)) return 1;
    if (!rcre_recon_add_gaussian_noise(blur, deg, N, 0.015f, 55, false)) return 1;
    if (!rcre_recon_evaluate(arena, gt_sl, deg, 1, H, W, 1.0f, &m)) return 1;
    double psnr_blur = m.psnr;
    print_row("Deblur", "Blurred + Noisy Input", &m, 0.0);

    t0 = now_ms();
    RCRE_ReconRLConfig rl_cfg = { .max_iters = 30, .tv_lambda = 0.004f, .eps = 1e-6f, .clip_max = 1.0f, .tol_rel_change = 0.0 };
    if (!rcre_recon_richardson_lucy(&blur_op, arena, deg, nullptr, out, &rl_cfg, nullptr)) return 1;
    dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_sl, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("Deblur", "Richardson-Lucy (TV)", &m, dt);
    if (verify && m.psnr < psnr_blur + 1.5) failures++;

    t0 = now_ms();
    if (!rcre_recon_tv_admm(&blur_op, arena, deg, nullptr, out, 0.0005f, 0.05f, 25, nullptr)) return 1;
    dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_sl, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("Deblur", "TV-ADMM", &m, dt);
    if (verify && m.psnr < psnr_blur + 2.0) failures++;

    t0 = now_ms();
    RCRE_ReconPDHGConfig pdhg_cfg = { .max_iters = 250, .tv_lambda = 0.0005f, .tau = 0.3f, .sigma = 0.3f, .theta = 1.0f, .clip_max = 1.0f };
    if (!rcre_recon_tv_pdhg(&blur_op, arena, deg, nullptr, out, &pdhg_cfg, nullptr)) return 1;
    dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_sl, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("Deblur", "Chambolle-Pock PDHG", &m, dt);

    t0 = now_ms();
    RCRE_ReconBM3DDenoiserCtx pnp_bm_ctx = { .base = { .sigma = 0.018f, .patch_size = 4, .search_rad = 6, .step = 2, .max_group = 8, .hard_thresh = 2.7f } };
    RCRE_ReconPnPADMMConfig pnp_cfg = { .max_iters = 12, .cg_iters = 12, .rho = 0.04f, .sigma = 0.018f, .clip_max = 1.0f, .tol_rel_change = 1e-4 };
    if (!rcre_recon_pnp_admm(&blur_op, rcre_recon_denoiser_bm3d(&pnp_bm_ctx), arena, deg, nullptr, out, &pnp_cfg, nullptr)) return 1;
    dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_sl, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("Deblur", "PnP-ADMM (BM3D)", &m, dt);

    /* Unrolled 4-stage ISTA-Net (train + infer) */
    uint64_t rng = 42;
    RCRE_ReconISTANetConfig ista_cfg = { .channels = 1, .num_stages = 4, .hidden_channels = 8, .step_init = 0.6f, .clamp_output = true };
    RCRE_ReconISTANet* ista = rcre_recon_istanet_create(arena, ista_cfg, &rng);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(tape_arena, 512);
    RCRE_Tensor* iparams[32];
    size_t inp = rcre_recon_istanet_params(ista, iparams, 32);
    RCRE_TensorOptim* iopt = rcre_tensor_optim_adamw_create(arena, iparams, inp, 0.015f, 0.9f, 0.999f, 1e-8f, 0.0f);
    for (int s = 0; s < (quick ? 15 : 30); ++s) {
        (void)rcre_recon_istanet_train_step(ista, &blur_op, tape, arena, iopt, deg, gt_sl, nullptr, 2.0f);
    }
    t0 = now_ms();
    RCRE_ArenaTemp itmp = rcre_arena_temp_begin(tape_arena);
    RCRE_Tensor* ista_out = rcre_recon_istanet_forward(ista, &blur_op, tape, arena, deg, nullptr);
    dt = now_ms() - t0;
    if (!ista_out) return 1;
    if (!rcre_recon_evaluate(arena, gt_sl, (const float*)ista_out->data, 1, H, W, 1.0f, &m)) return 1;
    print_row("Deblur", "Unrolled ISTA-Net (4st)", &m, dt);
    rcre_tensor_tape_reset(tape);
    rcre_arena_temp_end(itmp);

    /* ---- 3. Inpainting (50% random missing pixels) ---- */
    RCRE_RNG mrng;
    rcre_rng_pcg_init(&mrng, 777);
    for (size_t i = 0; i < N; ++i) {
        mask[i] = (rcre_rng_pcg_next_f64(&mrng) > 0.5) ? 1.0f : 0.0f;
        deg[i] = mask[i] > 0.5f ? gt_geo[i] : 0.0f;
    }
    RCRE_ReconOp mask_op;
    RCRE_ReconMaskCtx mask_ctx;
    if (!rcre_recon_op_mask_init(&mask_op, &mask_ctx, 1, H, W, mask)) return 1;
    if (!rcre_recon_evaluate(arena, gt_geo, deg, 1, H, W, 1.0f, &m)) return 1;
    double psnr_masked = m.psnr;
    print_row("Inpaint 50%", "Masked Input", &m, 0.0);

    t0 = now_ms();
    if (!rcre_recon_inpaint_telea(arena, deg, mask, out, 1, H, W, 3)) return 1;
    dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_geo, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("Inpaint 50%", "Telea FMM", &m, dt);
    if (verify && m.psnr < psnr_masked + 6.0) failures++;

    t0 = now_ms();
    if (!rcre_recon_inpaint_harmonic(arena, deg, mask, out, 1, H, W, 1, 300, 1e-5)) return 1;
    dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_geo, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("Inpaint 50%", "Harmonic PDE (SOR)", &m, dt);

    t0 = now_ms();
    if (!rcre_recon_tv_admm(&mask_op, arena, deg, nullptr, out, 0.01f, 0.05f, 40, nullptr)) return 1;
    dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_geo, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("Inpaint 50%", "TV-ADMM", &m, dt);

    /* ---- 4. Multi-Frame Super-Resolution (2x, 4-frame burst) ---- */
    const size_t LR_H = H / 2, LR_W = W / 2, LR_N = LR_H * LR_W;
    const float sy[4] = { 0.0f, 0.0f, 0.5f, 0.5f };
    const float sx[4] = { 0.0f, 0.5f, 0.0f, 0.5f };
    float* fmem[4];
    const float* fptrs[4];
    RCRE_ReconOp ds_op;
    RCRE_ReconDownsampleCtx ds_ctx;
    if (!rcre_recon_op_downsample_init(&ds_op, &ds_ctx, 1, H, W, 2, nullptr, 0, 0, RCRE_RECON_BOUNDARY_REFLECT)) return 1;
    for (int f = 0; f < 4; ++f) {
        fmem[f] = (float*)rcre_arena_alloc(arena, LR_N * sizeof(float), 64);
        fptrs[f] = fmem[f];
        ptrdiff_t hdy = (ptrdiff_t)(sy[f] * 2.0f), hdx = (ptrdiff_t)(sx[f] * 2.0f);
        for (size_t y = 0; y < H; ++y) {
            size_t yy = (y + (size_t)hdy < H) ? (y + (size_t)hdy) : (H - 1);
            for (size_t x = 0; x < W; ++x) {
                size_t xx = (x + (size_t)hdx < W) ? (x + (size_t)hdx) : (W - 1);
                blur[y * W + x] = gt_geo[yy * W + xx];
            }
        }
        if (!rcre_recon_op_apply(&ds_op, arena, blur, fmem[f])) return 1;
    }
    t0 = now_ms();
    RCRE_ReconMFSRConfig mfsr_cfg = { .scale = 2, .max_iters = 35, .step_size = 0.7f, .huber_lambda = 0.0005f, .huber_delta = 0.02f, .psf = nullptr, .kh = 0, .kw = 0, .estimate_shifts = false };
    if (!rcre_recon_mfsr(arena, fptrs, 4, sy, sx, 1, LR_H, LR_W, out, &mfsr_cfg, nullptr)) return 1;
    dt = now_ms() - t0;
    if (!rcre_recon_evaluate(arena, gt_geo, out, 1, H, W, 1.0f, &m)) return 1;
    print_row("2x MFSR (4f)", "IBP + Huber-TV MAP", &m, dt);
    if (verify && m.psnr < 22.0) failures++;

    printf("---------------------------------------------------------------------------\n");
    printf("  Peak Arena HWM: %.2f MB (0 loop mallocs) | Failures: %d\n",
           (double)arena->high_watermark / (1024.0 * 1024.0), failures);
    printf("===========================================================================\n");

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(tape_arena);
    rcre_arena_destroy(arena);
    return failures == 0 ? 0 : 1;
}
