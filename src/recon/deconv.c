/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file deconv.c
 * @brief Phase R1: Richardson-Lucy (with optional TV damping) & Alternating Blind Deconvolution
 */

#include "rcre_recon.h"
#include <math.h>
#include <string.h>

/* ========================================================================= */
/* Internal Helpers (unique prefix: recon_deconv_)                           */
/* ========================================================================= */

static inline ptrdiff_t recon_deconv_reflect(ptrdiff_t idx, ptrdiff_t n) {
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx - 1;
        if (idx >= n) idx = 2 * n - idx - 1;
    }
    return idx;
}

static inline ptrdiff_t recon_deconv_circular(ptrdiff_t idx, ptrdiff_t n) {
    if (n <= 1) return 0;
    ptrdiff_t m = idx % n;
    return m < 0 ? m + n : m;
}

static inline bool recon_deconv_map(ptrdiff_t idx, ptrdiff_t n, RCRE_ReconBoundary b, size_t* out) {
    if (b == RCRE_RECON_BOUNDARY_ZERO) {
        if (idx < 0 || idx >= n) return false;
        *out = (size_t)idx;
        return true;
    }
    if (b == RCRE_RECON_BOUNDARY_CIRCULAR) {
        *out = (size_t)recon_deconv_circular(idx, n);
        return true;
    }
    *out = (size_t)recon_deconv_reflect(idx, n);
    return true;
}

/**
 * Computes isotropic Total Variation divergence div(grad(u) / |grad(u)|_eps)
 * per channel into `div_out` for Dey et al. (2006) RL-TV damping.
 */
static void recon_deconv_tv_div(
    const float* u,
    float* gx,
    float* gy,
    float* div_out,
    size_t channels,
    size_t h,
    size_t w
) {
    size_t hw = h * w;
    const double eps = 1e-6;
    for (size_t c = 0; c < channels; ++c) {
        const float* uc = u + c * hw;
        float* dc = div_out + c * hw;
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < w; ++x) {
                size_t i = y * w + x;
                double dx = (x + 1 < w) ? ((double)uc[i + 1] - (double)uc[i]) : 0.0;
                double dy = (y + 1 < h) ? ((double)uc[i + w] - (double)uc[i]) : 0.0;
                double norm = sqrt(dx * dx + dy * dy + eps * eps);
                gx[i] = (float)(dx / norm);
                gy[i] = (float)(dy / norm);
            }
        }
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < w; ++x) {
                size_t i = y * w + x;
                double px = (x + 1 < w) ? (double)gx[i] : 0.0;
                double px_prev = (x > 0) ? (double)gx[i - 1] : 0.0;
                double py = (y + 1 < h) ? (double)gy[i] : 0.0;
                double py_prev = (y > 0) ? (double)gy[i - w] : 0.0;
                dc[i] = (float)((px - px_prev) + (py - py_prev));
            }
        }
    }
}

/* ========================================================================= */
/* Richardson-Lucy Deconvolution (with optional Dey-2006 TV Damping)         */
/* ========================================================================= */

bool rcre_recon_richardson_lucy(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconRLConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!op || !scratch || !y || !out_x || !op->apply || !op->adjoint) return false;

    RCRE_ReconRLConfig cfg = {
        .max_iters = 30,
        .tv_lambda = 0.0f,
        .eps = 1e-6f,
        .clip_max = 0.0f,
        .tol_rel_change = 0.0
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.max_iters == 0) cfg.max_iters = 30;
    if (cfg.eps <= 0.0f) cfg.eps = 1e-6f;

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* ones = (float*)rcre_arena_alloc(scratch, op->out_size * sizeof(float), 64);
    float* sens = (float*)rcre_arena_alloc(scratch, op->in_size * sizeof(float), 64);
    float* ax = (float*)rcre_arena_alloc(scratch, op->out_size * sizeof(float), 64);
    float* ratio = (float*)rcre_arena_alloc(scratch, op->out_size * sizeof(float), 64);
    float* corr = (float*)rcre_arena_alloc(scratch, op->in_size * sizeof(float), 64);
    float* x_cur = (float*)rcre_arena_alloc(scratch, op->in_size * sizeof(float), 64);
    float* gx = nullptr;
    float* gy = nullptr;
    float* tv_div = nullptr;
    if (cfg.tv_lambda > 0.0f) {
        size_t hw = op->in_h * op->in_w;
        gx = (float*)rcre_arena_alloc(scratch, hw * sizeof(float), 64);
        gy = (float*)rcre_arena_alloc(scratch, hw * sizeof(float), 64);
        tv_div = (float*)rcre_arena_alloc(scratch, op->in_size * sizeof(float), 64);
    }

    if (!ones || !sens || !ax || !ratio || !corr || !x_cur ||
        (cfg.tv_lambda > 0.0f && (!gx || !gy || !tv_div))) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    /* Sensitivity map: A^T(1) */
    for (size_t i = 0; i < op->out_size; ++i) ones[i] = 1.0f;
    if (!rcre_recon_op_adjoint(op, scratch, ones, sens)) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    /* Initialize x_cur strictly positive */
    if (x_init) {
        for (size_t i = 0; i < op->in_size; ++i) {
            x_cur[i] = x_init[i] > cfg.eps ? x_init[i] : cfg.eps;
        }
    } else if (op->in_size == op->out_size) {
        for (size_t i = 0; i < op->in_size; ++i) {
            x_cur[i] = y[i] > cfg.eps ? y[i] : cfg.eps;
        }
    } else {
        double mean_y = 0.0;
        for (size_t i = 0; i < op->out_size; ++i) mean_y += (double)(y[i] > 0.0f ? y[i] : 0.0f);
        float init_v = (float)(mean_y / (double)op->out_size);
        if (init_v < 0.1f) init_v = 0.1f;
        for (size_t i = 0; i < op->in_size; ++i) x_cur[i] = init_v;
    }

    size_t iters_done = 0;
    double rel_change = 0.0;

    for (size_t it = 0; it < cfg.max_iters; ++it) {
        if (!rcre_recon_op_apply(op, scratch, x_cur, ax)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        for (size_t i = 0; i < op->out_size; ++i) {
            double yi = y[i] > 0.0f ? (double)y[i] : 0.0;
            double denom = ax[i] > cfg.eps ? (double)ax[i] : (double)cfg.eps;
            ratio[i] = (float)(yi / denom);
        }
        if (!rcre_recon_op_adjoint(op, scratch, ratio, corr)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        if (cfg.tv_lambda > 0.0f) {
            recon_deconv_tv_div(x_cur, gx, gy, tv_div, op->channels, op->in_h, op->in_w);
        }

        double diff_sq = 0.0;
        double norm_sq = 0.0;
        for (size_t i = 0; i < op->in_size; ++i) {
            double denom = sens[i] > cfg.eps ? (double)sens[i] : (double)cfg.eps;
            if (cfg.tv_lambda > 0.0f) {
                double reg = 1.0 - (double)cfg.tv_lambda * (double)tv_div[i];
                if (reg < 0.1) reg = 0.1;
                denom *= reg;
            }
            double x_next = ((double)x_cur[i] * (double)corr[i]) / denom;
            if (x_next < 0.0) x_next = 0.0;
            if (cfg.clip_max > 0.0f && x_next > (double)cfg.clip_max) x_next = (double)cfg.clip_max;
            double d = x_next - (double)x_cur[i];
            diff_sq += d * d;
            norm_sq += x_next * x_next;
            x_cur[i] = (float)x_next;
        }
        iters_done = it + 1;
        rel_change = sqrt(diff_sq) / (sqrt(norm_sq) > 1e-12 ? sqrt(norm_sq) : 1e-12);
        if (cfg.tol_rel_change > 0.0 && rel_change < cfg.tol_rel_change) break;
    }

    memcpy(out_x, x_cur, op->in_size * sizeof(float));

    if (out_stats) {
        out_stats->iters_run = iters_done;
        out_stats->final_rel_change = rel_change;
        out_stats->final_rel_residual = rcre_recon_relative_residual_f64(op, scratch, out_x, y);
    }

    rcre_arena_temp_end(tmp);
    return true;
}

/* ========================================================================= */
/* Alternating Blind Deconvolution (Image + PSF Simplex Estimation)          */
/* ========================================================================= */

static void recon_deconv_project_psf_simplex(float* psf, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (psf[i] < 0.0f) psf[i] = 0.0f;
        sum += (double)psf[i];
    }
    if (sum <= 1e-12) {
        for (size_t i = 0; i < n; ++i) psf[i] = 0.0f;
        psf[n / 2] = 1.0f;
        return;
    }
    double inv = 1.0 / sum;
    for (size_t i = 0; i < n; ++i) psf[i] = (float)((double)psf[i] * inv);
}

static void recon_deconv_center_psf(float* psf, float* tmp_psf, size_t kh, size_t kw) {
    double cy = 0.0, cx = 0.0, sum = 0.0;
    for (size_t y = 0; y < kh; ++y) {
        for (size_t x = 0; x < kw; ++x) {
            double v = (double)psf[y * kw + x];
            cy += (double)y * v;
            cx += (double)x * v;
            sum += v;
        }
    }
    if (sum <= 1e-12) return;
    cy /= sum;
    cx /= sum;
    double target_y = 0.5 * (double)(kh - 1);
    double target_x = 0.5 * (double)(kw - 1);
    double dy = cy - target_y;
    double dx = cx - target_x;
    if (fabs(dy) < 0.25 && fabs(dx) < 0.25) return;

    /* Bilinear shift to recenter center of mass */
    memset(tmp_psf, 0, kh * kw * sizeof(float));
    for (size_t y = 0; y < kh; ++y) {
        double sy = (double)y + dy;
        ptrdiff_t y0 = (ptrdiff_t)floor(sy);
        double wy = sy - (double)y0;
        for (size_t x = 0; x < kw; ++x) {
            double sx = (double)x + dx;
            ptrdiff_t x0 = (ptrdiff_t)floor(sx);
            double wx = sx - (double)x0;
            double acc = 0.0;
            for (ptrdiff_t oy = 0; oy <= 1; ++oy) {
                ptrdiff_t py = y0 + oy;
                if (py < 0 || py >= (ptrdiff_t)kh) continue;
                double wyv = oy == 0 ? (1.0 - wy) : wy;
                for (ptrdiff_t ox = 0; ox <= 1; ++ox) {
                    ptrdiff_t px = x0 + ox;
                    if (px < 0 || px >= (ptrdiff_t)kw) continue;
                    double wxv = ox == 0 ? (1.0 - wx) : wx;
                    acc += wyv * wxv * (double)psf[(size_t)py * kw + (size_t)px];
                }
            }
            tmp_psf[y * kw + x] = (float)acc;
        }
    }
    memcpy(psf, tmp_psf, kh * kw * sizeof(float));
    recon_deconv_project_psf_simplex(psf, kh * kw);
}

bool rcre_recon_deconv_blind(
    RCRE_Arena* scratch,
    const float* y,
    size_t channels,
    size_t height,
    size_t width,
    const float* psf_init,
    size_t kh,
    size_t kw,
    float* out_x,
    float* out_psf,
    const RCRE_ReconBlindDeconvConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!scratch || !y || !out_x || !out_psf || channels == 0 || height == 0 || width == 0) return false;
    if (kh == 0 || kw == 0 || (kh % 2) == 0 || (kw % 2) == 0) return false;

    RCRE_ReconBlindDeconvConfig cfg = {
        .outer_iters = 12,
        .img_iters = 5,
        .psf_iters = 5,
        .tv_lambda = 0.002f,
        .boundary = RCRE_RECON_BOUNDARY_REFLECT,
        .center_psf = true
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.outer_iters == 0) cfg.outer_iters = 12;
    if (cfg.img_iters == 0) cfg.img_iters = 5;
    if (cfg.psf_iters == 0) cfg.psf_iters = 5;

    size_t hw = height * width;
    size_t n = channels * hw;
    size_t kn = kh * kw;

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* x_cur = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* k_cur = (float*)rcre_arena_alloc(scratch, kn * sizeof(float), 64);
    float* k_tmp = (float*)rcre_arena_alloc(scratch, kn * sizeof(float), 64);
    float* kx = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* ratio = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    double* k_num = (double*)rcre_arena_alloc(scratch, kn * sizeof(double), 64);
    double* k_den = (double*)rcre_arena_alloc(scratch, kn * sizeof(double), 64);
    if (!x_cur || !k_cur || !k_tmp || !kx || !ratio || !k_num || !k_den) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    for (size_t i = 0; i < n; ++i) x_cur[i] = y[i] > 1e-4f ? y[i] : 1e-4f;
    if (psf_init) {
        memcpy(k_cur, psf_init, kn * sizeof(float));
        recon_deconv_project_psf_simplex(k_cur, kn);
    } else {
        float sigma0 = 0.25f * (float)(kh < kw ? kh : kw);
        if (sigma0 < 0.7f) sigma0 = 0.7f;
        if (!rcre_recon_psf_gaussian(k_cur, kh, kw, sigma0)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
    }

    ptrdiff_t ry = (ptrdiff_t)(kh / 2);
    ptrdiff_t rx = (ptrdiff_t)(kw / 2);
    ptrdiff_t H = (ptrdiff_t)height;
    ptrdiff_t W = (ptrdiff_t)width;
    const double eps = 1e-6;

    RCRE_ReconOp blur_op;
    RCRE_ReconBlurCtx blur_ctx;

    for (size_t outer = 0; outer < cfg.outer_iters; ++outer) {
        /* 1. Update image x given current PSF k_cur via RL-TV */
        if (!rcre_recon_op_blur_init(&blur_op, &blur_ctx, channels, height, width, k_cur, kh, kw, cfg.boundary)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        RCRE_ReconRLConfig rl_cfg = {
            .max_iters = cfg.img_iters,
            .tv_lambda = cfg.tv_lambda,
            .eps = 1e-6f,
            .clip_max = 1.0f,
            .tol_rel_change = 0.0
        };
        if (!rcre_recon_richardson_lucy(&blur_op, scratch, y, x_cur, x_cur, &rl_cfg, nullptr)) {
            rcre_arena_temp_end(tmp);
            return false;
        }

        /* 2. Update PSF k_cur given current image x_cur via multiplicative RL */
        for (size_t kit = 0; kit < cfg.psf_iters; ++kit) {
            if (!rcre_recon_op_apply(&blur_op, scratch, x_cur, kx)) {
                rcre_arena_temp_end(tmp);
                return false;
            }
            for (size_t i = 0; i < n; ++i) {
                double yi = y[i] > 0.0f ? (double)y[i] : 0.0;
                double d = kx[i] > eps ? (double)kx[i] : eps;
                ratio[i] = (float)(yi / d);
            }
            memset(k_num, 0, kn * sizeof(double));
            memset(k_den, 0, kn * sizeof(double));

            for (size_t c = 0; c < channels; ++c) {
                const float* xc = x_cur + c * hw;
                const float* rc = ratio + c * hw;
                for (ptrdiff_t ky = 0; ky < (ptrdiff_t)kh; ++ky) {
                    for (ptrdiff_t kxp = 0; kxp < (ptrdiff_t)kw; ++kxp) {
                        double num = 0.0, den = 0.0;
                        for (ptrdiff_t iy = 0; iy < H; ++iy) {
                            size_t sy = 0;
                            if (!recon_deconv_map(iy + ky - ry, H, cfg.boundary, &sy)) continue;
                            const float* xrow = xc + sy * width;
                            const float* rrow = rc + (size_t)iy * width;
                            for (ptrdiff_t ix = 0; ix < W; ++ix) {
                                size_t sx = 0;
                                if (!recon_deconv_map(ix + kxp - rx, W, cfg.boundary, &sx)) continue;
                                double xv = (double)xrow[sx];
                                num += (double)rrow[ix] * xv;
                                den += xv;
                            }
                        }
                        size_t ki = (size_t)ky * kw + (size_t)kxp;
                        k_num[ki] += num;
                        k_den[ki] += den;
                    }
                }
            }
            for (size_t ki = 0; ki < kn; ++ki) {
                double den = k_den[ki] > eps ? k_den[ki] : eps;
                k_cur[ki] = (float)(((double)k_cur[ki] * k_num[ki]) / den);
            }
            recon_deconv_project_psf_simplex(k_cur, kn);
        }
        if (cfg.center_psf) {
            recon_deconv_center_psf(k_cur, k_tmp, kh, kw);
        }
    }

    memcpy(out_x, x_cur, n * sizeof(float));
    memcpy(out_psf, k_cur, kn * sizeof(float));

    if (out_stats) {
        out_stats->iters_run = cfg.outer_iters;
        out_stats->final_rel_change = 0.0;
        if (rcre_recon_op_blur_init(&blur_op, &blur_ctx, channels, height, width, out_psf, kh, kw, cfg.boundary)) {
            out_stats->final_rel_residual = rcre_recon_relative_residual_f64(&blur_op, scratch, out_x, y);
        } else {
            out_stats->final_rel_residual = -1.0;
        }
    }

    rcre_arena_temp_end(tmp);
    return true;
}
