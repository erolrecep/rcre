/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file mfsr.c
 * @brief Phase R2: Subpixel Shift Registration & Multi-Frame Super-Resolution (IBP + Huber-TV MAP)
 */

#include "rcre_recon.h"
#include <math.h>
#include <string.h>

/* ========================================================================= */
/* Internal Helpers (unique prefix: recon_mfsr_)                             */
/* ========================================================================= */

static inline ptrdiff_t recon_mfsr_clamp(ptrdiff_t v, ptrdiff_t n) {
    if (v < 0) return 0;
    if (v >= n) return n - 1;
    return v;
}

static inline float recon_mfsr_sample_bilinear(
    const float* img,
    size_t h,
    size_t w,
    double y,
    double x
) {
    ptrdiff_t y0 = (ptrdiff_t)floor(y);
    ptrdiff_t x0 = (ptrdiff_t)floor(x);
    double wy = y - (double)y0;
    double wx = x - (double)x0;
    size_t cy0 = (size_t)recon_mfsr_clamp(y0, (ptrdiff_t)h);
    size_t cy1 = (size_t)recon_mfsr_clamp(y0 + 1, (ptrdiff_t)h);
    size_t cx0 = (size_t)recon_mfsr_clamp(x0, (ptrdiff_t)w);
    size_t cx1 = (size_t)recon_mfsr_clamp(x0 + 1, (ptrdiff_t)w);

    double v00 = (double)img[cy0 * w + cx0];
    double v01 = (double)img[cy0 * w + cx1];
    double v10 = (double)img[cy1 * w + cx0];
    double v11 = (double)img[cy1 * w + cx1];
    double top = v00 * (1.0 - wx) + v01 * wx;
    double bot = v10 * (1.0 - wx) + v11 * wx;
    return (float)(top * (1.0 - wy) + bot * wy);
}

/** Forward bilinear warp: out[y, x] = in(y + dy, x + dx) */
static void recon_mfsr_warp_forward(
    const float* in,
    float* out,
    size_t channels,
    size_t h,
    size_t w,
    double dy,
    double dx
) {
    size_t hw = h * w;
    for (size_t c = 0; c < channels; ++c) {
        const float* ic = in + c * hw;
        float* oc = out + c * hw;
        for (size_t y = 0; y < h; ++y) {
            double sy = (double)y + dy;
            for (size_t x = 0; x < w; ++x) {
                oc[y * w + x] = recon_mfsr_sample_bilinear(ic, h, w, sy, (double)x + dx);
            }
        }
    }
}

/** Exact mathematical adjoint (scatter transpose) of recon_mfsr_warp_forward */
static void recon_mfsr_warp_adjoint(
    const float* r,
    float* x_adj,
    double* acc_buf,
    size_t channels,
    size_t h,
    size_t w,
    double dy,
    double dx
) {
    size_t hw = h * w;
    for (size_t c = 0; c < channels; ++c) {
        const float* rc = r + c * hw;
        float* xc = x_adj + c * hw;
        memset(acc_buf, 0, hw * sizeof(double));
        for (size_t y = 0; y < h; ++y) {
            double sy = (double)y + dy;
            ptrdiff_t y0 = (ptrdiff_t)floor(sy);
            double wy = sy - (double)y0;
            size_t cy0 = (size_t)recon_mfsr_clamp(y0, (ptrdiff_t)h);
            size_t cy1 = (size_t)recon_mfsr_clamp(y0 + 1, (ptrdiff_t)h);
            for (size_t x = 0; x < w; ++x) {
                double rv = (double)rc[y * w + x];
                if (rv == 0.0) continue;
                double sx = (double)x + dx;
                ptrdiff_t x0 = (ptrdiff_t)floor(sx);
                double wx = sx - (double)x0;
                size_t cx0 = (size_t)recon_mfsr_clamp(x0, (ptrdiff_t)w);
                size_t cx1 = (size_t)recon_mfsr_clamp(x0 + 1, (ptrdiff_t)w);
                acc_buf[cy0 * w + cx0] += rv * (1.0 - wy) * (1.0 - wx);
                acc_buf[cy0 * w + cx1] += rv * (1.0 - wy) * wx;
                acc_buf[cy1 * w + cx0] += rv * wy * (1.0 - wx);
                acc_buf[cy1 * w + cx1] += rv * wy * wx;
            }
        }
        for (size_t i = 0; i < hw; ++i) xc[i] = (float)acc_buf[i];
    }
}

/* ========================================================================= */
/* 1. Subpixel Translation Estimation (Gauss-Newton Lucas-Kanade)            */
/* ========================================================================= */

bool rcre_recon_estimate_shift_subpixel(
    RCRE_Arena* scratch,
    const float* ref,
    const float* mov,
    size_t channels,
    size_t height,
    size_t width,
    float* out_dy,
    float* out_dx
) {
    if (!scratch || !ref || !mov || !out_dy || !out_dx || channels == 0 || height < 4 || width < 4) {
        return false;
    }

    size_t hw = height * width;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* ref_g = (float*)rcre_arena_alloc(scratch, hw * sizeof(float), 64);
    float* mov_g = (float*)rcre_arena_alloc(scratch, hw * sizeof(float), 64);
    if (!ref_g || !mov_g) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    /* Average channels into luma proxy and apply light separable [1,2,1]/4 smoothing
     * so Gauss-Newton gradients are well-conditioned across sharp subpixel edges. */
    float* ref_s = (float*)rcre_arena_alloc(scratch, hw * sizeof(float), 64);
    float* mov_s = (float*)rcre_arena_alloc(scratch, hw * sizeof(float), 64);
    if (!ref_s || !mov_s) {
        rcre_arena_temp_end(tmp);
        return false;
    }
    double inv_c = 1.0 / (double)channels;
    for (size_t i = 0; i < hw; ++i) {
        double sr = 0.0, sm = 0.0;
        for (size_t c = 0; c < channels; ++c) {
            sr += (double)ref[c * hw + i];
            sm += (double)mov[c * hw + i];
        }
        ref_g[i] = (float)(sr * inv_c);
        mov_g[i] = (float)(sm * inv_c);
    }
    for (size_t y = 0; y < height; ++y) {
        size_t ym = y > 0 ? y - 1 : 0;
        size_t yp = y + 1 < height ? y + 1 : height - 1;
        for (size_t x = 0; x < width; ++x) {
            size_t xm = x > 0 ? x - 1 : 0;
            size_t xp = x + 1 < width ? x + 1 : width - 1;
            ref_s[y * width + x] = 0.25f * ref_g[y * width + x] +
                0.125f * (ref_g[ym * width + x] + ref_g[yp * width + x] + ref_g[y * width + xm] + ref_g[y * width + xp]) +
                0.0625f * (ref_g[ym * width + xm] + ref_g[ym * width + xp] + ref_g[yp * width + xm] + ref_g[yp * width + xp]);
            mov_s[y * width + x] = 0.25f * mov_g[y * width + x] +
                0.125f * (mov_g[ym * width + x] + mov_g[yp * width + x] + mov_g[y * width + xm] + mov_g[y * width + xp]) +
                0.0625f * (mov_g[ym * width + xm] + mov_g[ym * width + xp] + mov_g[yp * width + xm] + mov_g[yp * width + xp]);
        }
    }

    /* Coarse integer search in [-2, 2]^2 solving ref(y + dy, x + dx) ~= mov(y, x) */
    double dy = 0.0, dx = 0.0;
    double best_ssd = 1e30;
    ptrdiff_t margin = 4;
    if ((ptrdiff_t)height <= 2 * margin || (ptrdiff_t)width <= 2 * margin) margin = 1;

    for (ptrdiff_t cy = -2; cy <= 2; ++cy) {
        for (ptrdiff_t cx = -2; cx <= 2; ++cx) {
            double ssd = 0.0;
            for (ptrdiff_t y = margin; y < (ptrdiff_t)height - margin; ++y) {
                for (ptrdiff_t x = margin; x < (ptrdiff_t)width - margin; ++x) {
                    size_t ry = (size_t)recon_mfsr_clamp(y + cy, (ptrdiff_t)height);
                    size_t rx = (size_t)recon_mfsr_clamp(x + cx, (ptrdiff_t)width);
                    double d = (double)ref_s[ry * width + rx] - (double)mov_s[(size_t)y * width + (size_t)x];
                    ssd += d * d;
                }
            }
            if (ssd < best_ssd) {
                best_ssd = ssd;
                dy = (double)cy;
                dx = (double)cx;
            }
        }
    }

    /* Subpixel Gauss-Newton refinement with exact analytical bilinear derivatives */
    for (int iter = 0; iter < 30; ++iter) {
        double hxx = 0.0, hxy = 0.0, hyy = 0.0;
        double bx = 0.0, by = 0.0;
        for (ptrdiff_t y = margin; y < (ptrdiff_t)height - margin; ++y) {
            for (ptrdiff_t x = margin; x < (ptrdiff_t)width - margin; ++x) {
                double sy = (double)y + dy;
                double sx = (double)x + dx;
                ptrdiff_t y0 = (ptrdiff_t)floor(sy);
                ptrdiff_t x0 = (ptrdiff_t)floor(sx);
                double wy = sy - (double)y0;
                double wx = sx - (double)x0;
                size_t cy0 = (size_t)recon_mfsr_clamp(y0, (ptrdiff_t)height);
                size_t cy1 = (size_t)recon_mfsr_clamp(y0 + 1, (ptrdiff_t)height);
                size_t cx0 = (size_t)recon_mfsr_clamp(x0, (ptrdiff_t)width);
                size_t cx1 = (size_t)recon_mfsr_clamp(x0 + 1, (ptrdiff_t)width);
                double v00 = (double)ref_s[cy0 * width + cx0];
                double v01 = (double)ref_s[cy0 * width + cx1];
                double v10 = (double)ref_s[cy1 * width + cx0];
                double v11 = (double)ref_s[cy1 * width + cx1];
                double rv = (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) +
                            (v10 * (1.0 - wx) + v11 * wx) * wy;
                double gx = (1.0 - wy) * (v01 - v00) + wy * (v11 - v10);
                double gy = (1.0 - wx) * (v10 - v00) + wx * (v11 - v01);
                double r = rv - (double)mov_s[(size_t)y * width + (size_t)x];
                hxx += gx * gx;
                hxy += gx * gy;
                hyy += gy * gy;
                bx += gx * r;
                by += gy * r;
            }
        }
        double det = hxx * hyy - hxy * hxy;
        if (fabs(det) < 1e-12) break;
        double d_dx = -(hyy * bx - hxy * by) / det;
        double d_dy = -(-hxy * bx + hxx * by) / det;
        if (d_dx > 0.5) d_dx = 0.5;
        if (d_dx < -0.5) d_dx = -0.5;
        if (d_dy > 0.5) d_dy = 0.5;
        if (d_dy < -0.5) d_dy = -0.5;
        dx += d_dx;
        dy += d_dy;
        if (hypot(d_dx, d_dy) < 1e-5) break;
    }

    *out_dy = (float)dy;
    *out_dx = (float)dx;
    rcre_arena_temp_end(tmp);
    return true;
}

/* ========================================================================= */
/* 2. Multi-Frame Super-Resolution (IBP + Huber-TV MAP Fusion)               */
/* ========================================================================= */

static void recon_mfsr_add_huber_tv_grad(
    const float* x,
    float* grad,
    size_t channels,
    size_t h,
    size_t w,
    double lambda,
    double delta
) {
    if (lambda <= 0.0) return;
    if (delta <= 1e-6) delta = 0.02;
    size_t hw = h * w;
    for (size_t c = 0; c < channels; ++c) {
        const float* xc = x + c * hw;
        float* gc = grad + c * hw;
        for (size_t y = 0; y < h; ++y) {
            for (size_t x0 = 0; x0 < w; ++x0) {
                size_t i = y * w + x0;
                double v = (double)xc[i];
                double gsum = 0.0;
                if (x0 + 1 < w) {
                    double d = v - (double)xc[i + 1];
                    double a = fabs(d);
                    gsum += (a <= delta) ? (d / delta) : (d / a);
                }
                if (x0 > 0) {
                    double d = v - (double)xc[i - 1];
                    double a = fabs(d);
                    gsum += (a <= delta) ? (d / delta) : (d / a);
                }
                if (y + 1 < h) {
                    double d = v - (double)xc[i + w];
                    double a = fabs(d);
                    gsum += (a <= delta) ? (d / delta) : (d / a);
                }
                if (y > 0) {
                    double d = v - (double)xc[i - w];
                    double a = fabs(d);
                    gsum += (a <= delta) ? (d / delta) : (d / a);
                }
                gc[i] += (float)(lambda * gsum);
            }
        }
    }
}

bool rcre_recon_mfsr(
    RCRE_Arena* scratch,
    const float* const* frames,
    size_t num_frames,
    const float* shifts_y,
    const float* shifts_x,
    size_t channels,
    size_t lr_h,
    size_t lr_w,
    float* out_hr,
    const RCRE_ReconMFSRConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!scratch || !frames || num_frames == 0 || !out_hr || channels == 0 || lr_h == 0 || lr_w == 0) {
        return false;
    }

    RCRE_ReconMFSRConfig cfg = {
        .scale = 2,
        .max_iters = 35,
        .step_size = 0.6f,
        .huber_lambda = 0.002f,
        .huber_delta = 0.02f,
        .psf = nullptr,
        .kh = 0,
        .kw = 0,
        .estimate_shifts = true
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.scale == 0) cfg.scale = 2;
    if (cfg.max_iters == 0) cfg.max_iters = 35;
    if (cfg.step_size <= 0.0f) cfg.step_size = 0.6f;

    size_t s = cfg.scale;
    size_t hr_h = lr_h * s;
    size_t hr_w = lr_w * s;
    size_t hr_n = channels * hr_h * hr_w;
    size_t lr_n = channels * lr_h * lr_w;

    RCRE_ReconOp ds_op;
    RCRE_ReconDownsampleCtx ds_ctx;
    if (!rcre_recon_op_downsample_init(&ds_op, &ds_ctx, channels, hr_h, hr_w, s,
                                       cfg.psf, cfg.kh, cfg.kw, RCRE_RECON_BOUNDARY_REFLECT)) {
        return false;
    }

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* sy = (float*)rcre_arena_alloc(scratch, num_frames * sizeof(float), 64);
    float* sx = (float*)rcre_arena_alloc(scratch, num_frames * sizeof(float), 64);
    float* warped = (float*)rcre_arena_alloc(scratch, hr_n * sizeof(float), 64);
    float* pred_lr = (float*)rcre_arena_alloc(scratch, lr_n * sizeof(float), 64);
    float* res_lr = (float*)rcre_arena_alloc(scratch, lr_n * sizeof(float), 64);
    float* bp_hr = (float*)rcre_arena_alloc(scratch, hr_n * sizeof(float), 64);
    float* bp_unwarp = (float*)rcre_arena_alloc(scratch, hr_n * sizeof(float), 64);
    float* grad = (float*)rcre_arena_alloc(scratch, hr_n * sizeof(float), 64);
    double* acc_buf = (double*)rcre_arena_alloc(scratch, hr_h * hr_w * sizeof(double), 64);
    if (!sy || !sx || !warped || !pred_lr || !res_lr || !bp_hr || !bp_unwarp || !grad || !acc_buf) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    /* Obtain LR shifts (convert to HR pixel shifts via * scale) */
    for (size_t f = 0; f < num_frames; ++f) {
        if (!frames[f]) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        if (shifts_y && shifts_x) {
            sy[f] = shifts_y[f] * (float)s;
            sx[f] = shifts_x[f] * (float)s;
        } else if (f == 0 || !cfg.estimate_shifts) {
            sy[f] = 0.0f;
            sx[f] = 0.0f;
        } else {
            float ldy = 0.0f, ldx = 0.0f;
            if (!rcre_recon_estimate_shift_subpixel(scratch, frames[0], frames[f], channels, lr_h, lr_w, &ldy, &ldx)) {
                rcre_arena_temp_end(tmp);
                return false;
            }
            sy[f] = ldy * (float)s;
            sx[f] = ldx * (float)s;
        }
    }

    /* Initialize out_hr with bilinear upsampling of frame 0 */
    size_t lr_hw = lr_h * lr_w;
    size_t hr_hw = hr_h * hr_w;
    for (size_t c = 0; c < channels; ++c) {
        const float* f0 = frames[0] + c * lr_hw;
        float* oc = out_hr + c * hr_hw;
        for (size_t y = 0; y < hr_h; ++y) {
            double ly = ((double)y + 0.5) / (double)s - 0.5;
            for (size_t x = 0; x < hr_w; ++x) {
                double lx = ((double)x + 0.5) / (double)s - 0.5;
                oc[y * hr_w + x] = recon_mfsr_sample_bilinear(f0, lr_h, lr_w, ly, lx);
            }
        }
    }

    /* Back-projection step scale: compensates for downsample adjoint scaling (1/s^2 for box) */
    double frame_scale = (cfg.psf ? 1.0 : (double)(s * s)) / (double)num_frames;
    double rel_change = 0.0;
    double last_res = 0.0;

    for (size_t it = 0; it < cfg.max_iters; ++it) {
        memset(grad, 0, hr_n * sizeof(float));
        double total_res_sq = 0.0;
        double total_y_sq = 0.0;

        for (size_t f = 0; f < num_frames; ++f) {
            recon_mfsr_warp_forward(out_hr, warped, channels, hr_h, hr_w, (double)sy[f], (double)sx[f]);
            if (!rcre_recon_op_apply(&ds_op, scratch, warped, pred_lr)) {
                rcre_arena_temp_end(tmp);
                return false;
            }
            for (size_t i = 0; i < lr_n; ++i) {
                float d = pred_lr[i] - frames[f][i];
                res_lr[i] = d;
                total_res_sq += (double)d * (double)d;
                total_y_sq += (double)frames[f][i] * (double)frames[f][i];
            }
            if (!rcre_recon_op_adjoint(&ds_op, scratch, res_lr, bp_hr)) {
                rcre_arena_temp_end(tmp);
                return false;
            }
            recon_mfsr_warp_adjoint(bp_hr, bp_unwarp, acc_buf, channels, hr_h, hr_w, (double)sy[f], (double)sx[f]);
            for (size_t i = 0; i < hr_n; ++i) {
                grad[i] += (float)((double)bp_unwarp[i] * frame_scale);
            }
        }

        if (cfg.huber_lambda > 0.0f) {
            recon_mfsr_add_huber_tv_grad(out_hr, grad, channels, hr_h, hr_w,
                                         (double)cfg.huber_lambda, (double)cfg.huber_delta);
        }

        double diff_sq = 0.0, norm_sq = 0.0;
        for (size_t i = 0; i < hr_n; ++i) {
            double next = (double)out_hr[i] - (double)cfg.step_size * (double)grad[i];
            if (next < 0.0) next = 0.0;
            if (next > 1.0) next = 1.0;
            double d = next - (double)out_hr[i];
            diff_sq += d * d;
            norm_sq += next * next;
            out_hr[i] = (float)next;
        }
        rel_change = sqrt(diff_sq) / (sqrt(norm_sq) > 1e-12 ? sqrt(norm_sq) : 1e-12);
        last_res = sqrt(total_res_sq) / (sqrt(total_y_sq) > 1e-12 ? sqrt(total_y_sq) : 1e-12);
    }

    if (out_stats) {
        out_stats->iters_run = cfg.max_iters;
        out_stats->final_rel_change = rel_change;
        out_stats->final_rel_residual = last_res;
    }

    rcre_arena_temp_end(tmp);
    return true;
}
