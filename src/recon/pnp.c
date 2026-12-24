/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file pnp.c
 * @brief Phase R3: Chambolle TV Prox, TV-ADMM, Chambolle-Pock PDHG, PnP-ADMM, PnP-FISTA & RED
 */

#include "rcre_recon.h"
#include <math.h>
#include <string.h>

/* ========================================================================= */
/* 1. Chambolle (2004) Isotropic Total Variation Proximal Operator           */
/* ========================================================================= */

bool rcre_recon_prox_tv(
    RCRE_Arena* scratch,
    const float* v,
    float* out_u,
    size_t channels,
    size_t height,
    size_t width,
    float lambda,
    size_t dual_iters
) {
    if (!scratch || !v || !out_u || channels == 0 || height == 0 || width == 0) return false;
    size_t hw = height * width;
    size_t n = channels * hw;
    if (lambda <= 0.0f) {
        if (out_u != v) memcpy(out_u, v, n * sizeof(float));
        return true;
    }
    if (dual_iters == 0) dual_iters = 20;

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    double* px = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* py = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* div_p = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    if (!px || !py || !div_p) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    const double tau = 0.124; /* Chambolle (2004) Thm 3.1: 2D stability requires tau <= 1/8 */
    const double lam = (double)lambda;

    for (size_t c = 0; c < channels; ++c) {
        const float* vc = v + c * hw;
        float* uc = out_u + c * hw;
        memset(px, 0, hw * sizeof(double));
        memset(py, 0, hw * sizeof(double));

        for (size_t it = 0; it < dual_iters; ++it) {
            /* With forward-diff D, D^* p = -div(p), so primal is u = v + lam * div(p)
             * and dual ascent direction is D(v/lam + div(p)). */
            for (size_t y = 0; y < height; ++y) {
                for (size_t x = 0; x < width; ++x) {
                    size_t i = y * width + x;
                    double dx = (x + 1 < width ? px[i] : 0.0) - (x > 0 ? px[i - 1] : 0.0);
                    double dy = (y + 1 < height ? py[i] : 0.0) - (y > 0 ? py[i - width] : 0.0);
                    div_p[i] = (dx + dy) + (double)vc[i] / lam;
                }
            }
            /* Dual ascent + pointwise projection onto unit ball */
            for (size_t y = 0; y < height; ++y) {
                for (size_t x = 0; x < width; ++x) {
                    size_t i = y * width + x;
                    double gx = (x + 1 < width) ? (div_p[i + 1] - div_p[i]) : 0.0;
                    double gy = (y + 1 < height) ? (div_p[i + width] - div_p[i]) : 0.0;
                    double gnorm = hypot(gx, gy);
                    double denom = 1.0 + tau * gnorm;
                    px[i] = (px[i] + tau * gx) / denom;
                    py[i] = (py[i] + tau * gy) / denom;
                }
            }
        }

        /* u = v + lambda * div(p) = v - lambda * D^* p */
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                size_t i = y * width + x;
                double dx = (x + 1 < width ? px[i] : 0.0) - (x > 0 ? px[i - 1] : 0.0);
                double dy = (y + 1 < height ? py[i] : 0.0) - (y > 0 ? py[i - width] : 0.0);
                uc[i] = (float)((double)vc[i] + lam * (dx + dy));
            }
        }
    }

    rcre_arena_temp_end(tmp);
    return true;
}

/* ========================================================================= */
/* 2. Pluggable Denoiser Adapters (TV, NLM, BM3D, ConvAE)                    */
/* ========================================================================= */

static bool recon_pnp_tv_denoise_cb(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* in,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    float sigma
) {
    size_t iters = 20;
    if (ctx_ptr) {
        const RCRE_ReconTVDenoiserCtx* ctx = (const RCRE_ReconTVDenoiserCtx*)ctx_ptr;
        if (ctx->dual_iters > 0) iters = ctx->dual_iters;
    }
    return rcre_recon_prox_tv(scratch, in, out, channels, height, width, sigma, iters);
}

static bool recon_pnp_nlm_denoise_cb(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* in,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    float sigma
) {
    RCRE_ReconNLMConfig cfg = {
        .patch_rad = 2,
        .search_rad = 5,
        .h = sigma > 1e-4f ? sigma : 0.04f,
        .sigma = sigma,
        .pool = nullptr
    };
    if (ctx_ptr) {
        const RCRE_ReconNLMDenoiserCtx* ctx = (const RCRE_ReconNLMDenoiserCtx*)ctx_ptr;
        cfg = ctx->base;
        if (sigma > 0.0f) {
            cfg.sigma = sigma;
            if (cfg.h <= 0.0f) cfg.h = sigma;
        }
    }
    return rcre_recon_denoise_nlm(scratch, in, out, channels, height, width, &cfg);
}

static bool recon_pnp_bm3d_denoise_cb(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* in,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    float sigma
) {
    RCRE_ReconBM3DConfig cfg = {
        .sigma = sigma,
        .patch_size = 8,
        .search_rad = 8,
        .step = 3,
        .max_group = 8,
        .hard_thresh = 2.7f
    };
    if (ctx_ptr) {
        const RCRE_ReconBM3DDenoiserCtx* ctx = (const RCRE_ReconBM3DDenoiserCtx*)ctx_ptr;
        cfg = ctx->base;
        if (sigma > 0.0f) cfg.sigma = sigma;
    }
    return rcre_recon_denoise_bm3d(scratch, in, out, channels, height, width, &cfg);
}

static bool recon_pnp_convae_denoise_cb(
    const void* ctx_ptr,
    RCRE_Arena* scratch,
    const float* in,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    float sigma
) {
    (void)scratch;
    (void)sigma;
    if (!ctx_ptr || !in || !out) return false;
    const RCRE_ReconConvAEDenoiserCtx* ctx = (const RCRE_ReconConvAEDenoiserCtx*)ctx_ptr;
    if (!ctx->model || !ctx->tape) return false;
    if (ctx->model->cfg.in_channels != channels ||
        ctx->model->cfg.height != height ||
        ctx->model->cfg.width != width) {
        return false;
    }

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(ctx->tape->arena);
    rcre_tensor_tape_reset(ctx->tape);
    RCRE_Tensor* x = rcre_tensor_alloc_4d(ctx->tape->arena, 1, channels, height, width);
    if (!x) {
        rcre_arena_temp_end(tmp);
        return false;
    }
    size_t n = channels * height * width;
    memcpy(x->data, in, n * sizeof(float));

    RCRE_Tensor* y_hat = rcre_convae_forward(ctx->model, ctx->tape, x);
    if (!y_hat || !y_hat->data) {
        rcre_tensor_tape_reset(ctx->tape);
        rcre_arena_temp_end(tmp);
        return false;
    }
    memcpy(out, y_hat->data, n * sizeof(float));
    rcre_tensor_tape_reset(ctx->tape);
    rcre_arena_temp_end(tmp);
    return true;
}

RCRE_ReconDenoiser rcre_recon_denoiser_tv(const RCRE_ReconTVDenoiserCtx* ctx) {
    return (RCRE_ReconDenoiser){ .apply = recon_pnp_tv_denoise_cb, .ctx = ctx };
}

RCRE_ReconDenoiser rcre_recon_denoiser_nlm(const RCRE_ReconNLMDenoiserCtx* ctx) {
    return (RCRE_ReconDenoiser){ .apply = recon_pnp_nlm_denoise_cb, .ctx = ctx };
}

RCRE_ReconDenoiser rcre_recon_denoiser_bm3d(const RCRE_ReconBM3DDenoiserCtx* ctx) {
    return (RCRE_ReconDenoiser){ .apply = recon_pnp_bm3d_denoise_cb, .ctx = ctx };
}

RCRE_ReconDenoiser rcre_recon_denoiser_convae(const RCRE_ReconConvAEDenoiserCtx* ctx) {
    return (RCRE_ReconDenoiser){ .apply = recon_pnp_convae_denoise_cb, .ctx = ctx };
}

/* ========================================================================= */
/* Internal Matrix-Free CG for (A^T A + rho I) x = rhs                       */
/* ========================================================================= */

static bool recon_pnp_cg_normal_eq(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* rhs,
    float* x,
    double rho,
    size_t max_iters
) {
    size_t n = op->in_size;
    size_t m = op->out_size;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* r = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* p = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* ap = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* tmp_m = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    if (!r || !p || !ap || !tmp_m) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    /* ap = (A^T A + rho I) x */
    if (!rcre_recon_op_apply(op, scratch, x, tmp_m) ||
        !rcre_recon_op_adjoint(op, scratch, tmp_m, ap)) {
        rcre_arena_temp_end(tmp);
        return false;
    }
    double r_dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double ri = (double)rhs[i] - ((double)ap[i] + rho * (double)x[i]);
        r[i] = (float)ri;
        p[i] = (float)ri;
        r_dot += ri * ri;
    }

    for (size_t it = 0; it < max_iters && r_dot > 1e-14; ++it) {
        if (!rcre_recon_op_apply(op, scratch, p, tmp_m) ||
            !rcre_recon_op_adjoint(op, scratch, tmp_m, ap)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        double pAp = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double api = (double)ap[i] + rho * (double)p[i];
            ap[i] = (float)api;
            pAp += (double)p[i] * api;
        }
        if (pAp <= 1e-18) break;
        double alpha = r_dot / pAp;
        double r_dot_next = 0.0;
        for (size_t i = 0; i < n; ++i) {
            x[i] = (float)((double)x[i] + alpha * (double)p[i]);
            double ri = (double)r[i] - alpha * (double)ap[i];
            r[i] = (float)ri;
            r_dot_next += ri * ri;
        }
        if (r_dot_next <= 1e-14) break;
        double beta = r_dot_next / r_dot;
        for (size_t i = 0; i < n; ++i) {
            p[i] = (float)((double)r[i] + beta * (double)p[i]);
        }
        r_dot = r_dot_next;
    }

    rcre_arena_temp_end(tmp);
    return true;
}

/* ========================================================================= */
/* 3. Plug-and-Play ADMM & TV-ADMM                                           */
/* ========================================================================= */

bool rcre_recon_pnp_admm(
    const RCRE_ReconOp* op,
    RCRE_ReconDenoiser denoiser,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconPnPADMMConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!op || !denoiser.apply || !scratch || !y || !out_x || !op->apply || !op->adjoint) return false;

    RCRE_ReconPnPADMMConfig cfg = {
        .max_iters = 25,
        .cg_iters = 15,
        .rho = 0.1f,
        .sigma = 0.03f,
        .clip_max = 1.0f,
        .tol_rel_change = 1e-4
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.max_iters == 0) cfg.max_iters = 25;
    if (cfg.cg_iters == 0) cfg.cg_iters = 15;
    if (cfg.rho <= 0.0f) cfg.rho = 0.1f;

    size_t n = op->in_size;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* aty = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* x = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* z = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* u = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* rhs = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* v = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    if (!aty || !x || !z || !u || !rhs || !v) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    if (!rcre_recon_op_adjoint(op, scratch, y, aty)) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    if (x_init) {
        memcpy(x, x_init, n * sizeof(float));
    } else if (op->pinv) {
        if (!rcre_recon_op_pinv(op, scratch, y, x)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
    } else if (op->in_size == op->out_size) {
        memcpy(x, y, n * sizeof(float));
    } else {
        memcpy(x, aty, n * sizeof(float));
    }
    memcpy(z, x, n * sizeof(float));
    memset(u, 0, n * sizeof(float));

    double rho = (double)cfg.rho;
    size_t iters_done = 0;
    double rel_change = 0.0;

    for (size_t it = 0; it < cfg.max_iters; ++it) {
        /* 1. x-step: (A^T A + rho I) x = A^T y + rho (z - u) */
        for (size_t i = 0; i < n; ++i) {
            rhs[i] = (float)((double)aty[i] + rho * ((double)z[i] - (double)u[i]));
        }
        if (!recon_pnp_cg_normal_eq(op, scratch, rhs, x, rho, cfg.cg_iters)) {
            rcre_arena_temp_end(tmp);
            return false;
        }

        /* 2. z-step: z = D_sigma(x + u) */
        for (size_t i = 0; i < n; ++i) v[i] = x[i] + u[i];

        float* z_prev = rhs; /* Reuse rhs buffer to track z change */
        memcpy(z_prev, z, n * sizeof(float));
        if (!denoiser.apply(denoiser.ctx, scratch, v, z, op->channels, op->in_h, op->in_w, cfg.sigma)) {
            rcre_arena_temp_end(tmp);
            return false;
        }

        double diff_sq = 0.0, norm_sq = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (cfg.clip_max > 0.0f) {
                if (z[i] < 0.0f) z[i] = 0.0f;
                if (z[i] > cfg.clip_max) z[i] = cfg.clip_max;
            }
            /* 3. Dual update: u += x - z */
            u[i] += (x[i] - z[i]);
            double d = (double)z[i] - (double)z_prev[i];
            diff_sq += d * d;
            norm_sq += (double)z[i] * (double)z[i];
        }

        iters_done = it + 1;
        rel_change = sqrt(diff_sq) / (sqrt(norm_sq) > 1e-12 ? sqrt(norm_sq) : 1e-12);
        if (cfg.tol_rel_change > 0.0 && it >= 2 && rel_change < cfg.tol_rel_change) break;
    }

    memcpy(out_x, z, n * sizeof(float));

    if (out_stats) {
        out_stats->iters_run = iters_done;
        out_stats->final_rel_change = rel_change;
        out_stats->final_rel_residual = rcre_recon_relative_residual_f64(op, scratch, out_x, y);
    }

    rcre_arena_temp_end(tmp);
    return true;
}

bool rcre_recon_tv_admm(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    float tv_lambda,
    float rho,
    size_t max_iters,
    RCRE_ReconSolverStats* out_stats
) {
    if (rho <= 0.0f) rho = 0.1f;
    RCRE_ReconTVDenoiserCtx tv_ctx = { .dual_iters = 20 };
    RCRE_ReconPnPADMMConfig cfg = {
        .max_iters = max_iters > 0 ? max_iters : 30,
        .cg_iters = 15,
        .rho = rho,
        .sigma = tv_lambda / rho,
        .clip_max = 1.0f,
        .tol_rel_change = 1e-4
    };
    return rcre_recon_pnp_admm(op, rcre_recon_denoiser_tv(&tv_ctx), scratch, y, x_init, out_x, &cfg, out_stats);
}

/* ========================================================================= */
/* 4. Chambolle-Pock Primal-Dual Hybrid Gradient (PDHG) TV Solver            */
/* ========================================================================= */

bool rcre_recon_tv_pdhg(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconPDHGConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!op || !scratch || !y || !out_x || !op->apply || !op->adjoint) return false;

    RCRE_ReconPDHGConfig cfg = {
        .max_iters = 80,
        .tv_lambda = 0.01f,
        .tau = 0.25f,
        .sigma = 0.25f,
        .theta = 1.0f,
        .clip_max = 1.0f
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.max_iters == 0) cfg.max_iters = 80;
    if (cfg.tau <= 0.0f) cfg.tau = 0.25f;
    if (cfg.sigma <= 0.0f) cfg.sigma = 0.25f;

    size_t n = op->in_size;
    size_t m = op->out_size;
    size_t C = op->channels;
    size_t H = op->in_h;
    size_t W = op->in_w;
    size_t hw = H * W;

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* x = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* x_bar = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* x_prev = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* q_data = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* ax_bar = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* atq = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* px = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* py = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    if (!x || !x_bar || !x_prev || !q_data || !ax_bar || !atq || !px || !py) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    if (x_init) {
        memcpy(x, x_init, n * sizeof(float));
    } else if (op->pinv) {
        if (!rcre_recon_op_pinv(op, scratch, y, x)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
    } else if (n == m) {
        memcpy(x, y, n * sizeof(float));
    } else {
        memset(x, 0, n * sizeof(float));
    }
    memcpy(x_bar, x, n * sizeof(float));
    memset(q_data, 0, m * sizeof(float));
    memset(px, 0, n * sizeof(float));
    memset(py, 0, n * sizeof(float));

    double tau = (double)cfg.tau;
    double sig = (double)cfg.sigma;
    double lam = (double)cfg.tv_lambda;
    double theta = (double)cfg.theta;
    double inv_1_plus_sig = 1.0 / (1.0 + sig);
    double rel_change = 0.0;

    for (size_t it = 0; it < cfg.max_iters; ++it) {
        /* 1. Dual data update: q = (q + sig * (A x_bar - y)) / (1 + sig) */
        if (!rcre_recon_op_apply(op, scratch, x_bar, ax_bar)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        for (size_t i = 0; i < m; ++i) {
            q_data[i] = (float)(((double)q_data[i] + sig * ((double)ax_bar[i] - (double)y[i])) * inv_1_plus_sig);
        }

        /* 2. Dual TV gradient update + projection onto L2 ball of radius tv_lambda */
        for (size_t c = 0; c < C; ++c) {
            const float* xbc = x_bar + c * hw;
            float* pxc = px + c * hw;
            float* pyc = py + c * hw;
            for (size_t yy = 0; yy < H; ++yy) {
                for (size_t xx = 0; xx < W; ++xx) {
                    size_t i = yy * W + xx;
                    double gx = (xx + 1 < W) ? ((double)xbc[i + 1] - (double)xbc[i]) : 0.0;
                    double gy = (yy + 1 < H) ? ((double)xbc[i + W] - (double)xbc[i]) : 0.0;
                    double nx = (double)pxc[i] + sig * gx;
                    double ny = (double)pyc[i] + sig * gy;
                    double norm = hypot(nx, ny);
                    if (lam > 0.0 && norm > lam) {
                        double s = lam / norm;
                        nx *= s;
                        ny *= s;
                    } else if (lam <= 0.0) {
                        nx = 0.0;
                        ny = 0.0;
                    }
                    pxc[i] = (float)nx;
                    pyc[i] = (float)ny;
                }
            }
        }

        /* 3. Primal update: x = proj(x - tau * (A^T q - div(p))) */
        if (!rcre_recon_op_adjoint(op, scratch, q_data, atq)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        memcpy(x_prev, x, n * sizeof(float));
        double diff_sq = 0.0, norm_sq = 0.0;

        for (size_t c = 0; c < C; ++c) {
            const float* pxc = px + c * hw;
            const float* pyc = py + c * hw;
            for (size_t yy = 0; yy < H; ++yy) {
                for (size_t xx = 0; xx < W; ++xx) {
                    size_t idx_hw = yy * W + xx;
                    size_t idx = c * hw + idx_hw;
                    double divx = (xx + 1 < W ? (double)pxc[idx_hw] : 0.0) -
                                  (xx > 0 ? (double)pxc[idx_hw - 1] : 0.0);
                    double divy = (yy + 1 < H ? (double)pyc[idx_hw] : 0.0) -
                                  (yy > 0 ? (double)pyc[idx_hw - W] : 0.0);
                    /* Adjoint of forward difference grad is -div */
                    double adj_grad = -(divx + divy);
                    double xn = (double)x[idx] - tau * ((double)atq[idx] + adj_grad);
                    if (cfg.clip_max > 0.0f) {
                        if (xn < 0.0) xn = 0.0;
                        if (xn > (double)cfg.clip_max) xn = (double)cfg.clip_max;
                    }
                    x[idx] = (float)xn;
                    x_bar[idx] = (float)(xn + theta * (xn - (double)x_prev[idx]));
                    double d = xn - (double)x_prev[idx];
                    diff_sq += d * d;
                    norm_sq += xn * xn;
                }
            }
        }
        rel_change = sqrt(diff_sq) / (sqrt(norm_sq) > 1e-12 ? sqrt(norm_sq) : 1e-12);
    }

    memcpy(out_x, x, n * sizeof(float));

    if (out_stats) {
        out_stats->iters_run = cfg.max_iters;
        out_stats->final_rel_change = rel_change;
        out_stats->final_rel_residual = rcre_recon_relative_residual_f64(op, scratch, out_x, y);
    }

    rcre_arena_temp_end(tmp);
    return true;
}

/* ========================================================================= */
/* 5. Plug-and-Play FISTA & Regularization by Denoising (RED)                */
/* ========================================================================= */

bool rcre_recon_pnp_fista(
    const RCRE_ReconOp* op,
    RCRE_ReconDenoiser denoiser,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconPnPFISTAConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!op || !denoiser.apply || !scratch || !y || !out_x || !op->apply || !op->adjoint) return false;

    RCRE_ReconPnPFISTAConfig cfg = {
        .max_iters = 30,
        .step_size = 0.5f,
        .sigma = 0.02f,
        .clip_max = 1.0f
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.max_iters == 0) cfg.max_iters = 30;
    if (cfg.step_size <= 0.0f) cfg.step_size = 0.5f;

    size_t n = op->in_size;
    size_t m = op->out_size;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* x = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* x_next = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* z = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* v = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* az = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* grad = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    if (!x || !x_next || !z || !v || !az || !grad) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    if (x_init) {
        memcpy(x, x_init, n * sizeof(float));
    } else if (op->pinv) {
        if (!rcre_recon_op_pinv(op, scratch, y, x)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
    } else if (n == m) {
        memcpy(x, y, n * sizeof(float));
    } else {
        if (!rcre_recon_op_adjoint(op, scratch, y, x)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
    }
    memcpy(z, x, n * sizeof(float));

    double t = 1.0;
    double step = (double)cfg.step_size;
    double rel_change = 0.0;

    for (size_t it = 0; it < cfg.max_iters; ++it) {
        if (!rcre_recon_op_apply(op, scratch, z, az)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        for (size_t i = 0; i < m; ++i) az[i] -= y[i];
        if (!rcre_recon_op_adjoint(op, scratch, az, grad)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            v[i] = (float)((double)z[i] - step * (double)grad[i]);
        }
        if (!denoiser.apply(denoiser.ctx, scratch, v, x_next, op->channels, op->in_h, op->in_w, cfg.sigma)) {
            rcre_arena_temp_end(tmp);
            return false;
        }

        double t_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t * t));
        double beta = (t - 1.0) / t_next;
        double diff_sq = 0.0, norm_sq = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (cfg.clip_max > 0.0f) {
                if (x_next[i] < 0.0f) x_next[i] = 0.0f;
                if (x_next[i] > cfg.clip_max) x_next[i] = cfg.clip_max;
            }
            double d = (double)x_next[i] - (double)x[i];
            z[i] = (float)((double)x_next[i] + beta * d);
            x[i] = x_next[i];
            diff_sq += d * d;
            norm_sq += (double)x[i] * (double)x[i];
        }
        t = t_next;
        rel_change = sqrt(diff_sq) / (sqrt(norm_sq) > 1e-12 ? sqrt(norm_sq) : 1e-12);
    }

    memcpy(out_x, x, n * sizeof(float));

    if (out_stats) {
        out_stats->iters_run = cfg.max_iters;
        out_stats->final_rel_change = rel_change;
        out_stats->final_rel_residual = rcre_recon_relative_residual_f64(op, scratch, out_x, y);
    }

    rcre_arena_temp_end(tmp);
    return true;
}

bool rcre_recon_red(
    const RCRE_ReconOp* op,
    RCRE_ReconDenoiser denoiser,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconREDConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!op || !denoiser.apply || !scratch || !y || !out_x || !op->apply || !op->adjoint) return false;

    RCRE_ReconREDConfig cfg = {
        .max_iters = 30,
        .lambda = 0.05f,
        .step_size = 0.4f,
        .sigma = 0.03f,
        .clip_max = 1.0f
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.max_iters == 0) cfg.max_iters = 30;
    if (cfg.step_size <= 0.0f) cfg.step_size = 0.4f;

    size_t n = op->in_size;
    size_t m = op->out_size;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* x = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* ax = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* grad = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* dx = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    if (!x || !ax || !grad || !dx) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    if (x_init) {
        memcpy(x, x_init, n * sizeof(float));
    } else if (op->pinv) {
        if (!rcre_recon_op_pinv(op, scratch, y, x)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
    } else if (n == m) {
        memcpy(x, y, n * sizeof(float));
    } else {
        if (!rcre_recon_op_adjoint(op, scratch, y, x)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
    }

    double step = (double)cfg.step_size;
    double lam = (double)cfg.lambda;
    double rel_change = 0.0;

    for (size_t it = 0; it < cfg.max_iters; ++it) {
        if (!rcre_recon_op_apply(op, scratch, x, ax)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        for (size_t i = 0; i < m; ++i) ax[i] -= y[i];
        if (!rcre_recon_op_adjoint(op, scratch, ax, grad)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        if (!denoiser.apply(denoiser.ctx, scratch, x, dx, op->channels, op->in_h, op->in_w, cfg.sigma)) {
            rcre_arena_temp_end(tmp);
            return false;
        }

        double diff_sq = 0.0, norm_sq = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double g = (double)grad[i] + lam * ((double)x[i] - (double)dx[i]);
            double xn = (double)x[i] - step * g;
            if (cfg.clip_max > 0.0f) {
                if (xn < 0.0) xn = 0.0;
                if (xn > (double)cfg.clip_max) xn = (double)cfg.clip_max;
            }
            double d = xn - (double)x[i];
            x[i] = (float)xn;
            diff_sq += d * d;
            norm_sq += xn * xn;
        }
        rel_change = sqrt(diff_sq) / (sqrt(norm_sq) > 1e-12 ? sqrt(norm_sq) : 1e-12);
    }

    memcpy(out_x, x, n * sizeof(float));

    if (out_stats) {
        out_stats->iters_run = cfg.max_iters;
        out_stats->final_rel_change = rel_change;
        out_stats->final_rel_residual = rcre_recon_relative_residual_f64(op, scratch, out_x, y);
    }

    rcre_arena_temp_end(tmp);
    return true;
}
