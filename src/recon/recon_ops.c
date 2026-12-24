/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file recon_ops.c
 * @brief Phase R0: Linear Forward/Adjoint Operators, Quality Metrics & Phantoms
 */

#include "rcre_recon.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ========================================================================= */
/* Internal Boundary Mapping Helpers (unique prefix: recon_ops_)             */
/* ========================================================================= */

static inline ptrdiff_t recon_ops_reflect_index(ptrdiff_t idx, ptrdiff_t n) {
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx - 1;
        if (idx >= n) idx = 2 * n - idx - 1;
    }
    return idx;
}

static inline ptrdiff_t recon_ops_circular_index(ptrdiff_t idx, ptrdiff_t n) {
    if (n <= 1) return 0;
    ptrdiff_t m = idx % n;
    return m < 0 ? m + n : m;
}

static inline bool recon_ops_map_coord(
    ptrdiff_t idx,
    ptrdiff_t n,
    RCRE_ReconBoundary boundary,
    size_t* out_idx
) {
    if (boundary == RCRE_RECON_BOUNDARY_ZERO) {
        if (idx < 0 || idx >= n) return false;
        *out_idx = (size_t)idx;
        return true;
    }
    if (boundary == RCRE_RECON_BOUNDARY_CIRCULAR) {
        *out_idx = (size_t)recon_ops_circular_index(idx, n);
        return true;
    }
    *out_idx = (size_t)recon_ops_reflect_index(idx, n);
    return true;
}

/* ========================================================================= */
/* Identity Operator                                                         */
/* ========================================================================= */

static bool recon_ops_identity_apply(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* x,
    float* y
) {
    (void)scratch;
    if (!ctx_ptr || !x || !y) return false;
    const RCRE_ReconIdentityCtx* ctx = (const RCRE_ReconIdentityCtx*)ctx_ptr;
    size_t n = ctx->channels * ctx->height * ctx->width;
    if (x != y) memcpy(y, x, n * sizeof(float));
    return true;
}

bool rcre_recon_op_identity_init(
    RCRE_ReconOp* op,
    RCRE_ReconIdentityCtx* ctx,
    size_t channels,
    size_t height,
    size_t width
) {
    if (!op || !ctx || channels == 0 || height == 0 || width == 0) return false;
    ctx->channels = channels;
    ctx->height = height;
    ctx->width = width;
    size_t n = channels * height * width;
    op->channels = channels;
    op->in_h = height;
    op->in_w = width;
    op->out_h = height;
    op->out_w = width;
    op->in_size = n;
    op->out_size = n;
    op->ctx = ctx;
    op->apply = recon_ops_identity_apply;
    op->adjoint = recon_ops_identity_apply;
    op->pinv = recon_ops_identity_apply;
    return true;
}

/* ========================================================================= */
/* 2D Blur / PSF Convolution Operator (Exact Adjoint for all Boundary Modes) */
/* ========================================================================= */

static void recon_ops_conv2d_forward_plane(
    const float* x,
    float* y,
    size_t h,
    size_t w,
    const float* psf,
    size_t kh,
    size_t kw,
    RCRE_ReconBoundary boundary
) {
    ptrdiff_t ry = (ptrdiff_t)(kh / 2);
    ptrdiff_t rx = (ptrdiff_t)(kw / 2);
    ptrdiff_t H = (ptrdiff_t)h;
    ptrdiff_t W = (ptrdiff_t)w;

    for (ptrdiff_t iy = 0; iy < H; ++iy) {
        for (ptrdiff_t ix = 0; ix < W; ++ix) {
            double acc = 0.0;
            for (ptrdiff_t ky = 0; ky < (ptrdiff_t)kh; ++ky) {
                size_t sy = 0;
                if (!recon_ops_map_coord(iy + ky - ry, H, boundary, &sy)) continue;
                const float* xrow = x + sy * w;
                const float* krow = psf + (size_t)ky * kw;
                for (ptrdiff_t kx = 0; kx < (ptrdiff_t)kw; ++kx) {
                    size_t sx = 0;
                    if (!recon_ops_map_coord(ix + kx - rx, W, boundary, &sx)) continue;
                    acc += (double)xrow[sx] * (double)krow[kx];
                }
            }
            y[(size_t)iy * w + (size_t)ix] = (float)acc;
        }
    }
}

/**
 * Exact adjoint of recon_ops_conv2d_forward_plane:
 * Since y[iy, ix] = sum_{ky,kx} psf[ky, kx] * x[map(iy+ky-ry), map(ix+kx-rx)],
 * scattering r[iy, ix] * psf[ky, kx] into x_adj[map(iy+ky-ry), map(ix+kx-rx)]
 * guarantees <Ax, r> == <x, A^T r> identically for ZERO, CIRCULAR, AND REFLECT.
 */
static void recon_ops_conv2d_adjoint_plane(
    const float* r,
    float* x_adj,
    double* acc_buf,
    size_t h,
    size_t w,
    const float* psf,
    size_t kh,
    size_t kw,
    RCRE_ReconBoundary boundary
) {
    size_t hw = h * w;
    memset(acc_buf, 0, hw * sizeof(double));
    ptrdiff_t ry = (ptrdiff_t)(kh / 2);
    ptrdiff_t rx = (ptrdiff_t)(kw / 2);
    ptrdiff_t H = (ptrdiff_t)h;
    ptrdiff_t W = (ptrdiff_t)w;

    for (ptrdiff_t iy = 0; iy < H; ++iy) {
        const float* rrow = r + (size_t)iy * w;
        for (ptrdiff_t ix = 0; ix < W; ++ix) {
            double rv = (double)rrow[ix];
            if (rv == 0.0) continue;
            for (ptrdiff_t ky = 0; ky < (ptrdiff_t)kh; ++ky) {
                size_t sy = 0;
                if (!recon_ops_map_coord(iy + ky - ry, H, boundary, &sy)) continue;
                double* arow = acc_buf + sy * w;
                const float* krow = psf + (size_t)ky * kw;
                for (ptrdiff_t kx = 0; kx < (ptrdiff_t)kw; ++kx) {
                    size_t sx = 0;
                    if (!recon_ops_map_coord(ix + kx - rx, W, boundary, &sx)) continue;
                    arow[sx] += rv * (double)krow[kx];
                }
            }
        }
    }
    for (size_t i = 0; i < hw; ++i) x_adj[i] = (float)acc_buf[i];
}

static bool recon_ops_blur_apply(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* x,
    float* y
) {
    if (!ctx_ptr || !x || !y) return false;
    const RCRE_ReconBlurCtx* ctx = (const RCRE_ReconBlurCtx*)ctx_ptr;
    size_t hw = ctx->height * ctx->width;
    const float* src = x;
    RCRE_ArenaTemp tmp = {0};
    if (x == y) {
        if (!scratch) return false;
        tmp = rcre_arena_temp_begin(scratch);
        float* copy = (float*)rcre_arena_alloc(scratch, ctx->channels * hw * sizeof(float), 64);
        if (!copy) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        memcpy(copy, x, ctx->channels * hw * sizeof(float));
        src = copy;
    }
    for (size_t c = 0; c < ctx->channels; ++c) {
        recon_ops_conv2d_forward_plane(
            src + c * hw, y + c * hw, ctx->height, ctx->width,
            ctx->psf, ctx->kh, ctx->kw, ctx->boundary
        );
    }
    if (x == y) rcre_arena_temp_end(tmp);
    return true;
}

static bool recon_ops_blur_adjoint(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* r,
    float* x_adj
) {
    if (!ctx_ptr || !scratch || !r || !x_adj) return false;
    const RCRE_ReconBlurCtx* ctx = (const RCRE_ReconBlurCtx*)ctx_ptr;
    size_t hw = ctx->height * ctx->width;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    double* acc_buf = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    if (!acc_buf) {
        rcre_arena_temp_end(tmp);
        return false;
    }
    const float* src = r;
    if (r == x_adj) {
        float* copy = (float*)rcre_arena_alloc(scratch, ctx->channels * hw * sizeof(float), 64);
        if (!copy) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        memcpy(copy, r, ctx->channels * hw * sizeof(float));
        src = copy;
    }
    for (size_t c = 0; c < ctx->channels; ++c) {
        recon_ops_conv2d_adjoint_plane(
            src + c * hw, x_adj + c * hw, acc_buf, ctx->height, ctx->width,
            ctx->psf, ctx->kh, ctx->kw, ctx->boundary
        );
    }
    rcre_arena_temp_end(tmp);
    return true;
}

bool rcre_recon_op_blur_init(
    RCRE_ReconOp* op,
    RCRE_ReconBlurCtx* ctx,
    size_t channels,
    size_t height,
    size_t width,
    const float* psf,
    size_t kh,
    size_t kw,
    RCRE_ReconBoundary boundary
) {
    if (!op || !ctx || !psf || channels == 0 || height == 0 || width == 0) return false;
    if (kh == 0 || kw == 0 || (kh % 2) == 0 || (kw % 2) == 0) return false;
    ctx->channels = channels;
    ctx->height = height;
    ctx->width = width;
    ctx->psf = psf;
    ctx->kh = kh;
    ctx->kw = kw;
    ctx->boundary = boundary;

    size_t n = channels * height * width;
    op->channels = channels;
    op->in_h = height;
    op->in_w = width;
    op->out_h = height;
    op->out_w = width;
    op->in_size = n;
    op->out_size = n;
    op->ctx = ctx;
    op->apply = recon_ops_blur_apply;
    op->adjoint = recon_ops_blur_adjoint;
    op->pinv = nullptr;
    return true;
}

/* ========================================================================= */
/* 2D Inpainting Mask Operator                                               */
/* ========================================================================= */

static bool recon_ops_mask_apply(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* x,
    float* y
) {
    (void)scratch;
    if (!ctx_ptr || !x || !y) return false;
    const RCRE_ReconMaskCtx* ctx = (const RCRE_ReconMaskCtx*)ctx_ptr;
    size_t hw = ctx->height * ctx->width;
    for (size_t c = 0; c < ctx->channels; ++c) {
        const float* xc = x + c * hw;
        float* yc = y + c * hw;
        for (size_t i = 0; i < hw; ++i) {
            yc[i] = xc[i] * ctx->mask[i];
        }
    }
    return true;
}

static bool recon_ops_mask_pinv(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* y,
    float* x_pinv
) {
    (void)scratch;
    if (!ctx_ptr || !y || !x_pinv) return false;
    const RCRE_ReconMaskCtx* ctx = (const RCRE_ReconMaskCtx*)ctx_ptr;
    size_t hw = ctx->height * ctx->width;
    for (size_t c = 0; c < ctx->channels; ++c) {
        const float* yc = y + c * hw;
        float* xc = x_pinv + c * hw;
        for (size_t i = 0; i < hw; ++i) {
            float m = ctx->mask[i];
            xc[i] = (fabsf(m) > 1e-12f) ? (yc[i] / m) : 0.0f;
        }
    }
    return true;
}

bool rcre_recon_op_mask_init(
    RCRE_ReconOp* op,
    RCRE_ReconMaskCtx* ctx,
    size_t channels,
    size_t height,
    size_t width,
    const float* mask
) {
    if (!op || !ctx || !mask || channels == 0 || height == 0 || width == 0) return false;
    ctx->channels = channels;
    ctx->height = height;
    ctx->width = width;
    ctx->mask = mask;

    size_t n = channels * height * width;
    op->channels = channels;
    op->in_h = height;
    op->in_w = width;
    op->out_h = height;
    op->out_w = width;
    op->in_size = n;
    op->out_size = n;
    op->ctx = ctx;
    op->apply = recon_ops_mask_apply;
    op->adjoint = recon_ops_mask_apply;
    op->pinv = recon_ops_mask_pinv;
    return true;
}

/* ========================================================================= */
/* 2D Downsampling / Decimation Operator                                     */
/* ========================================================================= */

static bool recon_ops_downsample_apply(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* x,
    float* y
) {
    if (!ctx_ptr || !x || !y) return false;
    const RCRE_ReconDownsampleCtx* ctx = (const RCRE_ReconDownsampleCtx*)ctx_ptr;
    size_t s = ctx->scale;
    size_t oh = ctx->in_h / s;
    size_t ow = ctx->in_w / s;
    size_t in_hw = ctx->in_h * ctx->in_w;
    size_t out_hw = oh * ow;

    if (!ctx->psf) {
        double inv_area = 1.0 / (double)(s * s);
        for (size_t c = 0; c < ctx->channels; ++c) {
            const float* xc = x + c * in_hw;
            float* yc = y + c * out_hw;
            for (size_t oy = 0; oy < oh; ++oy) {
                for (size_t ox = 0; ox < ow; ++ox) {
                    double sum = 0.0;
                    for (size_t dy = 0; dy < s; ++dy) {
                        const float* row = xc + (oy * s + dy) * ctx->in_w + ox * s;
                        for (size_t dx = 0; dx < s; ++dx) sum += (double)row[dx];
                    }
                    yc[oy * ow + ox] = (float)(sum * inv_area);
                }
            }
        }
        return true;
    }

    if (!scratch) return false;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* blurred = (float*)rcre_arena_alloc(scratch, in_hw * sizeof(float), 64);
    if (!blurred) {
        rcre_arena_temp_end(tmp);
        return false;
    }
    for (size_t c = 0; c < ctx->channels; ++c) {
        recon_ops_conv2d_forward_plane(
            x + c * in_hw, blurred, ctx->in_h, ctx->in_w,
            ctx->psf, ctx->kh, ctx->kw, ctx->boundary
        );
        float* yc = y + c * out_hw;
        for (size_t oy = 0; oy < oh; ++oy) {
            for (size_t ox = 0; ox < ow; ++ox) {
                yc[oy * ow + ox] = blurred[(oy * s) * ctx->in_w + (ox * s)];
            }
        }
    }
    rcre_arena_temp_end(tmp);
    return true;
}

static bool recon_ops_downsample_adjoint(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* r,
    float* x_adj
) {
    if (!ctx_ptr || !r || !x_adj) return false;
    const RCRE_ReconDownsampleCtx* ctx = (const RCRE_ReconDownsampleCtx*)ctx_ptr;
    size_t s = ctx->scale;
    size_t oh = ctx->in_h / s;
    size_t ow = ctx->in_w / s;
    size_t in_hw = ctx->in_h * ctx->in_w;
    size_t out_hw = oh * ow;

    if (!ctx->psf) {
        float inv_area = (float)(1.0 / (double)(s * s));
        memset(x_adj, 0, ctx->channels * in_hw * sizeof(float));
        for (size_t c = 0; c < ctx->channels; ++c) {
            const float* rc = r + c * out_hw;
            float* xc = x_adj + c * in_hw;
            for (size_t oy = 0; oy < oh; ++oy) {
                for (size_t ox = 0; ox < ow; ++ox) {
                    float val = rc[oy * ow + ox] * inv_area;
                    for (size_t dy = 0; dy < s; ++dy) {
                        float* row = xc + (oy * s + dy) * ctx->in_w + ox * s;
                        for (size_t dx = 0; dx < s; ++dx) row[dx] = val;
                    }
                }
            }
        }
        return true;
    }

    if (!scratch) return false;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* upsampled = (float*)rcre_arena_alloc(scratch, in_hw * sizeof(float), 64);
    double* acc_buf = (double*)rcre_arena_alloc(scratch, in_hw * sizeof(double), 64);
    if (!upsampled || !acc_buf) {
        rcre_arena_temp_end(tmp);
        return false;
    }
    for (size_t c = 0; c < ctx->channels; ++c) {
        memset(upsampled, 0, in_hw * sizeof(float));
        const float* rc = r + c * out_hw;
        for (size_t oy = 0; oy < oh; ++oy) {
            for (size_t ox = 0; ox < ow; ++ox) {
                upsampled[(oy * s) * ctx->in_w + (ox * s)] = rc[oy * ow + ox];
            }
        }
        recon_ops_conv2d_adjoint_plane(
            upsampled, x_adj + c * in_hw, acc_buf, ctx->in_h, ctx->in_w,
            ctx->psf, ctx->kh, ctx->kw, ctx->boundary
        );
    }
    rcre_arena_temp_end(tmp);
    return true;
}

static bool recon_ops_downsample_box_pinv(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* y,
    float* x_pinv
) {
    (void)scratch;
    if (!ctx_ptr || !y || !x_pinv) return false;
    const RCRE_ReconDownsampleCtx* ctx = (const RCRE_ReconDownsampleCtx*)ctx_ptr;
    size_t s = ctx->scale;
    size_t oh = ctx->in_h / s;
    size_t ow = ctx->in_w / s;
    size_t in_hw = ctx->in_h * ctx->in_w;
    size_t out_hw = oh * ow;

    memset(x_pinv, 0, ctx->channels * in_hw * sizeof(float));
    for (size_t c = 0; c < ctx->channels; ++c) {
        const float* yc = y + c * out_hw;
        float* xc = x_pinv + c * in_hw;
        for (size_t oy = 0; oy < oh; ++oy) {
            for (size_t ox = 0; ox < ow; ++ox) {
                float val = yc[oy * ow + ox];
                for (size_t dy = 0; dy < s; ++dy) {
                    float* row = xc + (oy * s + dy) * ctx->in_w + ox * s;
                    for (size_t dx = 0; dx < s; ++dx) row[dx] = val;
                }
            }
        }
    }
    return true;
}

bool rcre_recon_op_downsample_init(
    RCRE_ReconOp* op,
    RCRE_ReconDownsampleCtx* ctx,
    size_t channels,
    size_t in_h,
    size_t in_w,
    size_t scale,
    const float* psf,
    size_t kh,
    size_t kw,
    RCRE_ReconBoundary boundary
) {
    if (!op || !ctx || channels == 0 || scale == 0) return false;
    if (in_h < scale || in_w < scale || (in_h % scale) != 0 || (in_w % scale) != 0) return false;
    if (psf && (kh == 0 || kw == 0 || (kh % 2) == 0 || (kw % 2) == 0)) return false;

    ctx->channels = channels;
    ctx->in_h = in_h;
    ctx->in_w = in_w;
    ctx->scale = scale;
    ctx->psf = psf;
    ctx->kh = kh;
    ctx->kw = kw;
    ctx->boundary = boundary;

    size_t oh = in_h / scale;
    size_t ow = in_w / scale;
    op->channels = channels;
    op->in_h = in_h;
    op->in_w = in_w;
    op->out_h = oh;
    op->out_w = ow;
    op->in_size = channels * in_h * in_w;
    op->out_size = channels * oh * ow;
    op->ctx = ctx;
    op->apply = recon_ops_downsample_apply;
    op->adjoint = recon_ops_downsample_adjoint;
    op->pinv = psf ? nullptr : recon_ops_downsample_box_pinv;
    return true;
}

/* ========================================================================= */
/* Operator Dispatch & Adjointness Check                                     */
/* ========================================================================= */

bool rcre_recon_op_apply(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* x,
    float* y
) {
    if (!op || !op->apply || !x || !y) return false;
    return op->apply(op->ctx, scratch, x, y);
}

bool rcre_recon_op_adjoint(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* r,
    float* x_adj
) {
    if (!op || !op->adjoint || !r || !x_adj) return false;
    return op->adjoint(op->ctx, scratch, r, x_adj);
}

bool rcre_recon_op_pinv(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    float* x_pinv
) {
    if (!op || !op->pinv || !y || !x_pinv) return false;
    return op->pinv(op->ctx, scratch, y, x_pinv);
}

double rcre_recon_check_adjoint(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    uint64_t seed
) {
    if (!op || !scratch || !op->apply || !op->adjoint) return -1.0;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* x = (float*)rcre_arena_alloc(scratch, op->in_size * sizeof(float), 64);
    float* y = (float*)rcre_arena_alloc(scratch, op->out_size * sizeof(float), 64);
    float* Ax = (float*)rcre_arena_alloc(scratch, op->out_size * sizeof(float), 64);
    float* ATy = (float*)rcre_arena_alloc(scratch, op->in_size * sizeof(float), 64);
    if (!x || !y || !Ax || !ATy) {
        rcre_arena_temp_end(tmp);
        return -1.0;
    }

    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, seed);
    for (size_t i = 0; i < op->in_size; ++i) x[i] = (float)(2.0 * rcre_rng_pcg_next_f64(&rng) - 1.0);
    for (size_t i = 0; i < op->out_size; ++i) y[i] = (float)(2.0 * rcre_rng_pcg_next_f64(&rng) - 1.0);

    if (!rcre_recon_op_apply(op, scratch, x, Ax) ||
        !rcre_recon_op_adjoint(op, scratch, y, ATy)) {
        rcre_arena_temp_end(tmp);
        return -1.0;
    }

    double lhs = 0.0;
    double rhs = 0.0;
    for (size_t i = 0; i < op->out_size; ++i) lhs += (double)Ax[i] * (double)y[i];
    for (size_t i = 0; i < op->in_size; ++i) rhs += (double)x[i] * (double)ATy[i];

    rcre_arena_temp_end(tmp);
    double denom = fabs(lhs) > 1.0 ? fabs(lhs) : 1.0;
    return fabs(lhs - rhs) / denom;
}

/* ========================================================================= */
/* PSF Builders                                                              */
/* ========================================================================= */

bool rcre_recon_psf_gaussian(float* out_psf, size_t kh, size_t kw, float sigma) {
    if (!out_psf || kh == 0 || kw == 0 || (kh % 2) == 0 || (kw % 2) == 0) return false;
    if (sigma <= 0.0f) {
        memset(out_psf, 0, kh * kw * sizeof(float));
        out_psf[(kh / 2) * kw + (kw / 2)] = 1.0f;
        return true;
    }
    double cy = 0.5 * (double)(kh - 1);
    double cx = 0.5 * (double)(kw - 1);
    double inv_2s2 = 1.0 / (2.0 * (double)sigma * (double)sigma);
    double sum = 0.0;
    for (size_t y = 0; y < kh; ++y) {
        double dy = (double)y - cy;
        for (size_t x = 0; x < kw; ++x) {
            double dx = (double)x - cx;
            double v = exp(-(dx * dx + dy * dy) * inv_2s2);
            out_psf[y * kw + x] = (float)v;
            sum += v;
        }
    }
    if (sum <= 0.0) return false;
    double inv = 1.0 / sum;
    for (size_t i = 0; i < kh * kw; ++i) out_psf[i] = (float)((double)out_psf[i] * inv);
    return true;
}

bool rcre_recon_psf_motion(float* out_psf, size_t ksize, float angle_deg) {
    if (!out_psf || ksize == 0 || (ksize % 2) == 0) return false;
    memset(out_psf, 0, ksize * ksize * sizeof(float));
    if (ksize == 1) {
        out_psf[0] = 1.0f;
        return true;
    }
    double rad = (double)angle_deg * M_PI / 180.0;
    double ca = cos(rad);
    double sa = sin(rad);
    double c = 0.5 * (double)(ksize - 1);
    size_t samples = ksize * 8;
    double half_len = c;
    double sum = 0.0;
    for (size_t s = 0; s <= samples; ++s) {
        double t = -half_len + (2.0 * half_len * (double)s) / (double)samples;
        double fx = c + t * ca;
        double fy = c + t * sa;
        ptrdiff_t x0 = (ptrdiff_t)floor(fx);
        ptrdiff_t y0 = (ptrdiff_t)floor(fy);
        double wx = fx - (double)x0;
        double wy = fy - (double)y0;
        for (ptrdiff_t dy = 0; dy <= 1; ++dy) {
            ptrdiff_t py = y0 + dy;
            if (py < 0 || py >= (ptrdiff_t)ksize) continue;
            double wyv = dy == 0 ? (1.0 - wy) : wy;
            for (ptrdiff_t dx = 0; dx <= 1; ++dx) {
                ptrdiff_t px = x0 + dx;
                if (px < 0 || px >= (ptrdiff_t)ksize) continue;
                double wxv = dx == 0 ? (1.0 - wx) : wx;
                double wv = wxv * wyv;
                out_psf[(size_t)py * ksize + (size_t)px] += (float)wv;
                sum += wv;
            }
        }
    }
    if (sum <= 0.0) {
        out_psf[(ksize / 2) * ksize + (ksize / 2)] = 1.0f;
        return true;
    }
    double inv = 1.0 / sum;
    for (size_t i = 0; i < ksize * ksize; ++i) out_psf[i] = (float)((double)out_psf[i] * inv);
    return true;
}

bool rcre_recon_psf_disk(float* out_psf, size_t ksize, float radius) {
    if (!out_psf || ksize == 0 || (ksize % 2) == 0 || radius < 0.0f) return false;
    memset(out_psf, 0, ksize * ksize * sizeof(float));
    if (radius <= 0.0f || ksize == 1) {
        out_psf[(ksize / 2) * ksize + (ksize / 2)] = 1.0f;
        return true;
    }
    double c = 0.5 * (double)(ksize - 1);
    double r2 = (double)radius * (double)radius;
    double sum = 0.0;
    /* 4x4 subpixel antialiasing per tap for smooth pillbox PSF */
    for (size_t y = 0; y < ksize; ++y) {
        for (size_t x = 0; x < ksize; ++x) {
            int inside = 0;
            for (int sy = 0; sy < 4; ++sy) {
                double dy = ((double)y - c) + ((double)sy - 1.5) * 0.25;
                for (int sx = 0; sx < 4; ++sx) {
                    double dx = ((double)x - c) + ((double)sx - 1.5) * 0.25;
                    if (dx * dx + dy * dy <= r2) inside++;
                }
            }
            double v = (double)inside / 16.0;
            out_psf[y * ksize + x] = (float)v;
            sum += v;
        }
    }
    if (sum <= 0.0) {
        out_psf[(ksize / 2) * ksize + (ksize / 2)] = 1.0f;
        return true;
    }
    double inv = 1.0 / sum;
    for (size_t i = 0; i < ksize * ksize; ++i) out_psf[i] = (float)((double)out_psf[i] * inv);
    return true;
}

/* ========================================================================= */
/* Reconstruction Quality Metrics (PSNR, SSIM, NRMSE, Residual)              */
/* ========================================================================= */

double rcre_recon_mse_f64(const float* ref, const float* est, size_t n) {
    if (!ref || !est || n == 0) return -1.0;
    double sum = 0.0;
    double c = 0.0; /* Neumaier compensation */
    for (size_t i = 0; i < n; ++i) {
        double d = (double)ref[i] - (double)est[i];
        double v = d * d;
        double t = sum + v;
        if (fabs(sum) >= fabs(v)) c += (sum - t) + v;
        else c += (v - t) + sum;
        sum = t;
    }
    return (sum + c) / (double)n;
}

double rcre_recon_psnr_f64(const float* ref, const float* est, size_t n, float max_val) {
    if (!ref || !est || n == 0 || max_val <= 0.0f) return -1.0;
    double mse = rcre_recon_mse_f64(ref, est, n);
    if (mse <= 1e-18) return 100.0;
    double mv = (double)max_val;
    return 10.0 * log10((mv * mv) / mse);
}

static void recon_ops_sep_gauss_f64(
    const double* in,
    double* tmp_buf,
    double* out,
    size_t h,
    size_t w,
    const double* w1d,
    size_t ksize
) {
    ptrdiff_t rad = (ptrdiff_t)(ksize / 2);
    ptrdiff_t H = (ptrdiff_t)h;
    ptrdiff_t W = (ptrdiff_t)w;
    for (ptrdiff_t y = 0; y < H; ++y) {
        const double* irow = in + (size_t)y * w;
        double* trow = tmp_buf + (size_t)y * w;
        for (ptrdiff_t x = 0; x < W; ++x) {
            double acc = 0.0;
            for (ptrdiff_t k = -rad; k <= rad; ++k) {
                size_t sx = (size_t)recon_ops_reflect_index(x + k, W);
                acc += irow[sx] * w1d[(size_t)(k + rad)];
            }
            trow[x] = acc;
        }
    }
    for (ptrdiff_t y = 0; y < H; ++y) {
        double* orow = out + (size_t)y * w;
        for (ptrdiff_t x = 0; x < W; ++x) {
            double acc = 0.0;
            for (ptrdiff_t k = -rad; k <= rad; ++k) {
                size_t sy = (size_t)recon_ops_reflect_index(y + k, H);
                acc += tmp_buf[sy * w + (size_t)x] * w1d[(size_t)(k + rad)];
            }
            orow[x] = acc;
        }
    }
}

double rcre_recon_ssim_f64(
    RCRE_Arena* scratch,
    const float* ref,
    const float* est,
    size_t channels,
    size_t height,
    size_t width,
    float max_val
) {
    if (!scratch || !ref || !est || channels == 0 || height == 0 || width == 0 || max_val <= 0.0f) {
        return -2.0;
    }
    size_t min_dim = height < width ? height : width;
    size_t win = min_dim >= 11 ? 11 : (min_dim % 2 == 1 ? min_dim : (min_dim > 1 ? min_dim - 1 : 1));
    double w1d[11];
    double sigma = 1.5;
    double wsum = 0.0;
    double half = 0.5 * (double)(win - 1);
    for (size_t i = 0; i < win; ++i) {
        double d = (double)i - half;
        w1d[i] = (win == 1) ? 1.0 : exp(-(d * d) / (2.0 * sigma * sigma));
        wsum += w1d[i];
    }
    for (size_t i = 0; i < win; ++i) w1d[i] /= wsum;

    size_t hw = height * width;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    double* a = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* b = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* tmp_buf = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* mu_x = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* mu_y = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* sig_x2 = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* sig_y2 = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* sig_xy = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    if (!a || !b || !tmp_buf || !mu_x || !mu_y || !sig_x2 || !sig_y2 || !sig_xy) {
        rcre_arena_temp_end(tmp);
        return -2.0;
    }

    double L = (double)max_val;
    double C1 = (0.01 * L) * (0.01 * L);
    double C2 = (0.03 * L) * (0.03 * L);
    double total_ssim = 0.0;

    for (size_t c = 0; c < channels; ++c) {
        const float* rc = ref + c * hw;
        const float* ec = est + c * hw;
        for (size_t i = 0; i < hw; ++i) {
            a[i] = (double)rc[i];
            b[i] = (double)ec[i];
        }
        recon_ops_sep_gauss_f64(a, tmp_buf, mu_x, height, width, w1d, win);
        recon_ops_sep_gauss_f64(b, tmp_buf, mu_y, height, width, w1d, win);

        for (size_t i = 0; i < hw; ++i) a[i] = (double)rc[i] * (double)rc[i];
        recon_ops_sep_gauss_f64(a, tmp_buf, sig_x2, height, width, w1d, win);

        for (size_t i = 0; i < hw; ++i) b[i] = (double)ec[i] * (double)ec[i];
        recon_ops_sep_gauss_f64(b, tmp_buf, sig_y2, height, width, w1d, win);

        for (size_t i = 0; i < hw; ++i) a[i] = (double)rc[i] * (double)ec[i];
        recon_ops_sep_gauss_f64(a, tmp_buf, sig_xy, height, width, w1d, win);

        double ch_ssim = 0.0;
        for (size_t i = 0; i < hw; ++i) {
            double mx = mu_x[i];
            double my = mu_y[i];
            double vx = sig_x2[i] - mx * mx;
            double vy = sig_y2[i] - my * my;
            double vxy = sig_xy[i] - mx * my;
            if (vx < 0.0) vx = 0.0;
            if (vy < 0.0) vy = 0.0;
            double num = (2.0 * mx * my + C1) * (2.0 * vxy + C2);
            double den = (mx * mx + my * my + C1) * (vx + vy + C2);
            ch_ssim += num / den;
        }
        total_ssim += ch_ssim / (double)hw;
    }

    rcre_arena_temp_end(tmp);
    return total_ssim / (double)channels;
}

bool rcre_recon_evaluate(
    RCRE_Arena* scratch,
    const float* ref,
    const float* est,
    size_t channels,
    size_t height,
    size_t width,
    float max_val,
    RCRE_ReconMetrics* out_metrics
) {
    if (!scratch || !ref || !est || !out_metrics || channels == 0 || height == 0 || width == 0 || max_val <= 0.0f) {
        return false;
    }
    size_t n = channels * height * width;
    double mse = rcre_recon_mse_f64(ref, est, n);
    double ref_sq = 0.0;
    for (size_t i = 0; i < n; ++i) ref_sq += (double)ref[i] * (double)ref[i];
    double rmse = sqrt(mse > 0.0 ? mse : 0.0);
    double ref_rms = sqrt(ref_sq / (double)n);

    out_metrics->mse = mse;
    out_metrics->rmse = rmse;
    out_metrics->nrmse = (ref_rms > 1e-12) ? (rmse / ref_rms) : rmse;
    out_metrics->psnr = rcre_recon_psnr_f64(ref, est, n, max_val);
    out_metrics->ssim = rcre_recon_ssim_f64(scratch, ref, est, channels, height, width, max_val);
    return out_metrics->ssim >= -1.0;
}

double rcre_recon_relative_residual_f64(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* x,
    const float* y
) {
    if (!op || !scratch || !x || !y) return -1.0;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* Ax = (float*)rcre_arena_alloc(scratch, op->out_size * sizeof(float), 64);
    if (!Ax || !rcre_recon_op_apply(op, scratch, x, Ax)) {
        rcre_arena_temp_end(tmp);
        return -1.0;
    }
    double diff_sq = 0.0;
    double y_sq = 0.0;
    for (size_t i = 0; i < op->out_size; ++i) {
        double d = (double)Ax[i] - (double)y[i];
        diff_sq += d * d;
        y_sq += (double)y[i] * (double)y[i];
    }
    rcre_arena_temp_end(tmp);
    double denom = sqrt(y_sq);
    if (denom < 1e-12) denom = 1e-12;
    return sqrt(diff_sq) / denom;
}

/* ========================================================================= */
/* Deterministic Synthetic Phantoms & Noise Models                           */
/* ========================================================================= */

bool rcre_recon_phantom_shepp_logan(float* out, size_t height, size_t width) {
    if (!out || height == 0 || width == 0) return false;
    /* Modified Shepp-Logan parameters: {A, a, b, x0, y0, phi_deg} */
    static const double ellipses[10][6] = {
        { 1.00, 0.6900, 0.9200,  0.0000,  0.0000,   0.0 },
        {-0.80, 0.6624, 0.8740,  0.0000, -0.0184,   0.0 },
        {-0.20, 0.1100, 0.3100,  0.2200,  0.0000, -18.0 },
        {-0.20, 0.1600, 0.4100, -0.2200,  0.0000,  18.0 },
        { 0.10, 0.2100, 0.2500,  0.0000,  0.3500,   0.0 },
        { 0.10, 0.0460, 0.0460,  0.0000,  0.1000,   0.0 },
        { 0.10, 0.0460, 0.0460,  0.0000, -0.1000,   0.0 },
        { 0.10, 0.0460, 0.0230, -0.0800, -0.6050,   0.0 },
        { 0.10, 0.0230, 0.0230,  0.0000, -0.6060,   0.0 },
        { 0.10, 0.0230, 0.0460,  0.0600, -0.6050,   0.0 }
    };

    double cos_t[10], sin_t[10];
    for (int e = 0; e < 10; ++e) {
        double rad = ellipses[e][5] * M_PI / 180.0;
        cos_t[e] = cos(rad);
        sin_t[e] = sin(rad);
    }

    for (size_t iy = 0; iy < height; ++iy) {
        double y = 1.0 - 2.0 * ((double)iy + 0.5) / (double)height;
        for (size_t ix = 0; ix < width; ++ix) {
            double x = -1.0 + 2.0 * ((double)ix + 0.5) / (double)width;
            double v = 0.0;
            for (int e = 0; e < 10; ++e) {
                double dx = x - ellipses[e][3];
                double dy = y - ellipses[e][4];
                double rx = dx * cos_t[e] + dy * sin_t[e];
                double ry = -dx * sin_t[e] + dy * cos_t[e];
                double u = rx / ellipses[e][1];
                double w = ry / ellipses[e][2];
                if (u * u + w * w <= 1.0) v += ellipses[e][0];
            }
            if (v < 0.0) v = 0.0;
            if (v > 1.0) v = 1.0;
            out[iy * width + ix] = (float)v;
        }
    }
    return true;
}

bool rcre_recon_phantom_geometric(
    float* out,
    size_t channels,
    size_t height,
    size_t width
) {
    if (!out || (channels != 1 && channels != 3) || height == 0 || width == 0) return false;
    size_t hw = height * width;
    for (size_t iy = 0; iy < height; ++iy) {
        double v = ((double)iy + 0.5) / (double)height;
        for (size_t ix = 0; ix < width; ++ix) {
            double u = ((double)ix + 0.5) / (double)width;
            double base = 0.12 + 0.25 * u + 0.18 * v;
            double r = base, g = base, b = base;

            /* Sharp bright circle (top-left) */
            double dc = hypot(u - 0.28, v - 0.30);
            if (dc < 0.16) {
                r = 0.92; g = 0.32; b = 0.24;
            }
            /* Sharp high-contrast square (top-right) */
            if (u > 0.58 && u < 0.86 && v > 0.14 && v < 0.42) {
                r = 0.20; g = 0.78; b = 0.88;
            }
            /* Sinusoidal stripe patch (bottom-left) for texture/SR tests */
            if (u > 0.10 && u < 0.46 && v > 0.56 && v < 0.88) {
                double s = 0.5 + 0.42 * sin(2.0 * M_PI * (u * 10.0 + v * 4.0));
                r = s; g = 0.85 * s + 0.10; b = 0.55 * s + 0.20;
            }
            /* Concentric ring target (bottom-right) */
            double dr = hypot(u - 0.72, v - 0.72);
            if (dr < 0.18) {
                double ring = (fmod(dr * 28.0, 2.0) < 1.0) ? 0.95 : 0.12;
                r = ring; g = ring * 0.92; b = ring * 0.70;
            }

            if (channels == 1) {
                out[iy * width + ix] = (float)(0.299 * r + 0.587 * g + 0.114 * b);
            } else {
                out[0 * hw + iy * width + ix] = (float)r;
                out[1 * hw + iy * width + ix] = (float)g;
                out[2 * hw + iy * width + ix] = (float)b;
            }
        }
    }
    return true;
}

static inline double recon_ops_pcg_normal(RCRE_RNG* rng) {
    double u1 = rcre_rng_pcg_next_f64(rng);
    double u2 = rcre_rng_pcg_next_f64(rng);
    if (u1 < 1e-15) u1 = 1e-15;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

bool rcre_recon_add_gaussian_noise(
    const float* in,
    float* out,
    size_t n,
    float sigma,
    uint64_t seed,
    bool clamp_unit
) {
    if (!in || !out || n == 0 || sigma < 0.0f) return false;
    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, seed);
    for (size_t i = 0; i < n; ++i) {
        double v = (double)in[i] + (double)sigma * recon_ops_pcg_normal(&rng);
        if (clamp_unit) {
            if (v < 0.0) v = 0.0;
            if (v > 1.0) v = 1.0;
        }
        out[i] = (float)v;
    }
    return true;
}

bool rcre_recon_add_poisson_noise(
    const float* in,
    float* out,
    size_t n,
    float peak_photons,
    uint64_t seed,
    bool clamp_unit
) {
    if (!in || !out || n == 0 || peak_photons <= 0.0f) return false;
    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, seed);
    double peak = (double)peak_photons;
    double inv_peak = 1.0 / peak;

    for (size_t i = 0; i < n; ++i) {
        double lam = (double)in[i] * peak;
        double sample = 0.0;
        if (lam <= 0.0) {
            sample = 0.0;
        } else if (lam < 30.0) {
            /* Exact Knuth algorithm for small lambda */
            double L = exp(-lam);
            double p = 1.0;
            int k = 0;
            do {
                k++;
                p *= rcre_rng_pcg_next_f64(&rng);
            } while (p > L);
            sample = (double)(k - 1);
        } else {
            /* Normal approximation with continuity correction for large lambda */
            double z = lam + sqrt(lam) * recon_ops_pcg_normal(&rng);
            sample = z > 0.0 ? floor(z + 0.5) : 0.0;
        }
        double v = sample * inv_peak;
        if (clamp_unit) {
            if (v < 0.0) v = 0.0;
            if (v > 1.0) v = 1.0;
        }
        out[i] = (float)v;
    }
    return true;
}
