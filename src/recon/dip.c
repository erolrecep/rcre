/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file dip.c
 * @brief Phase R4: Deep Image Prior (Ulyanov et al., 2018) on RCRE_TinyUNet + RCRE_ReconOp
 */

#include "rcre_recon.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double recon_dip_normal(RCRE_RNG* rng) {
    double u1 = rcre_rng_pcg_next_f64(rng);
    double u2 = rcre_rng_pcg_next_f64(rng);
    if (u1 < 1e-15) u1 = 1e-15;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void recon_dip_add_tv_grad(
    const float* x,
    float* grad,
    size_t channels,
    size_t h,
    size_t w,
    float weight
) {
    if (weight <= 0.0f) return;
    size_t hw = h * w;
    double scale = (double)weight / (double)(channels * hw);
    const double eps = 1e-4;
    for (size_t c = 0; c < channels; ++c) {
        const float* xc = x + c * hw;
        float* gc = grad + c * hw;
        for (size_t y = 0; y < h; ++y) {
            for (size_t x0 = 0; x0 < w; ++x0) {
                size_t i = y * w + x0;
                double dx = (x0 + 1 < w) ? ((double)xc[i + 1] - (double)xc[i]) : 0.0;
                double dy = (y + 1 < h) ? ((double)xc[i + w] - (double)xc[i]) : 0.0;
                double inv_n = 1.0 / sqrt(dx * dx + dy * dy + eps * eps);
                double gx = dx * inv_n * scale;
                double gy = dy * inv_n * scale;
                gc[i] -= (float)(gx + gy);
                if (x0 + 1 < w) gc[i + 1] += (float)gx;
                if (y + 1 < h) gc[i + w] += (float)gy;
            }
        }
    }
}

bool rcre_recon_dip(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    float* out_x,
    const RCRE_ReconDIPConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!op || !scratch || !y || !out_x || !op->apply || !op->adjoint) return false;
    if ((op->in_h % 4) != 0 || (op->in_w % 4) != 0) return false;

    RCRE_ReconDIPConfig cfg = {
        .iters = 150,
        .base_channels = 8,
        .lr = 0.01f,
        .reg_noise_std = 0.03f,
        .tv_weight = 0.0f,
        .ema_decay = 0.90f,
        .max_grad_norm = 2.0f,
        .seed = 42
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.iters == 0) cfg.iters = 150;
    if (cfg.base_channels < 4) cfg.base_channels = 4;
    if ((cfg.base_channels % 4) != 0) cfg.base_channels = ((cfg.base_channels + 3) / 4) * 4;
    if (cfg.lr <= 0.0f) cfg.lr = 0.01f;
    if (cfg.ema_decay < 0.0f) cfg.ema_decay = 0.0f;
    if (cfg.ema_decay >= 1.0f) cfg.ema_decay = 0.99f;

    /* Separate model/optimizer state from per-iteration tape activations */
    RCRE_ArenaTemp outer_tmp = rcre_arena_temp_begin(scratch);
    RCRE_Arena* tape_arena = rcre_arena_create(32 * 1024 * 1024);
    if (!tape_arena) {
        rcre_arena_temp_end(outer_tmp);
        return false;
    }
    RCRE_TensorTape* tape = rcre_tensor_tape_create(tape_arena, 512);
    if (!tape) {
        rcre_arena_destroy(tape_arena);
        rcre_arena_temp_end(outer_tmp);
        return false;
    }

    uint64_t model_rng = cfg.seed ? cfg.seed : 1337u;
    RCRE_TinyUNetConfig ucfg = {
        .in_channels = op->channels,
        .height = op->in_h,
        .width = op->in_w,
        .base_channels = cfg.base_channels,
        .num_groups = 4,
        .time_dim = 16
    };
    RCRE_TinyUNet* net = rcre_tinyunet_create(scratch, ucfg, &model_rng);
    if (!net) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_destroy(tape_arena);
        rcre_arena_temp_end(outer_tmp);
        return false;
    }

    RCRE_Tensor* params[RCRE_TINYUNET_MAX_PARAMS];
    size_t np = rcre_tinyunet_params(net, params, RCRE_TINYUNET_MAX_PARAMS);
    RCRE_TensorOptim* opt = rcre_tensor_optim_adamw_create(
        scratch, params, np, cfg.lr, 0.9f, 0.999f, 1e-8f, 0.0f
    );
    if (!opt) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_destroy(tape_arena);
        rcre_arena_temp_end(outer_tmp);
        return false;
    }

    size_t n = op->in_size;
    size_t m = op->out_size;
    float* z0 = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* ema = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* ax = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* res = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* adj = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    if (!z0 || !ema || !ax || !res || !adj) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_destroy(tape_arena);
        rcre_arena_temp_end(outer_tmp);
        return false;
    }

    RCRE_RNG pcg;
    rcre_rng_pcg_init(&pcg, cfg.seed + 0xD1Bu);
    for (size_t i = 0; i < n; ++i) {
        z0[i] = (float)(0.1 * rcre_rng_pcg_next_f64(&pcg));
    }

    const float fixed_t[1] = { 0.0f };
    const double inv_m = 2.0 / (double)m;
    double rel_change = 0.0;
    bool ema_init = false;

    for (size_t it = 0; it < cfg.iters; ++it) {
        RCRE_ArenaTemp step_tmp = rcre_arena_temp_begin(tape_arena);
        rcre_tensor_tape_reset(tape);
        rcre_tensor_optim_zero_grad(opt);

        RCRE_Tensor* z_in = rcre_tensor_alloc_4d(tape_arena, 1, op->channels, op->in_h, op->in_w);
        if (!z_in) {
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }
        float* zd = (float*)z_in->data;
        for (size_t i = 0; i < n; ++i) {
            zd[i] = z0[i] + (cfg.reg_noise_std > 0.0f ? (float)(cfg.reg_noise_std * recon_dip_normal(&pcg)) : 0.0f);
        }

        RCRE_Tensor* raw = rcre_tinyunet_forward(net, tape, z_in, fixed_t);
        RCRE_Tensor* x_hat = raw ? rcre_autograd_sigmoid(tape, raw) : nullptr;
        if (!x_hat || !x_hat->data || !x_hat->grad) {
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }

        const float* xh = (const float*)x_hat->data;
        if (!rcre_recon_op_apply(op, scratch, xh, ax)) {
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }

        /* Exact VJP of L = (1/m) * ||A(x_hat) - y||_2^2: dL/dx_hat = (2/m) * A^T(A x_hat - y) */
        for (size_t i = 0; i < m; ++i) {
            res[i] = (float)(inv_m * ((double)ax[i] - (double)y[i]));
        }
        if (!rcre_recon_op_adjoint(op, scratch, res, adj)) {
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }
        memcpy(x_hat->grad, adj, n * sizeof(float));

        if (cfg.tv_weight > 0.0f) {
            recon_dip_add_tv_grad(xh, x_hat->grad, op->channels, op->in_h, op->in_w, cfg.tv_weight);
        }

        rcre_tensor_tape_backward(tape);
        if (cfg.max_grad_norm > 0.0f) {
            rcre_tensor_clip_grad_norm(params, np, cfg.max_grad_norm);
        }
        rcre_tensor_optim_step(opt);

        /* Update EMA estimate */
        if (!ema_init || cfg.ema_decay <= 0.0f) {
            memcpy(ema, xh, n * sizeof(float));
            ema_init = true;
        } else {
            double d_sq = 0.0, n_sq = 0.0;
            double a = (double)cfg.ema_decay;
            double b = 1.0 - a;
            for (size_t i = 0; i < n; ++i) {
                double prev = (double)ema[i];
                double next = a * prev + b * (double)xh[i];
                ema[i] = (float)next;
                d_sq += (next - prev) * (next - prev);
                n_sq += next * next;
            }
            rel_change = sqrt(d_sq) / (sqrt(n_sq) > 1e-12 ? sqrt(n_sq) : 1e-12);
        }

        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(step_tmp);
    }

    memcpy(out_x, ema, n * sizeof(float));

    if (out_stats) {
        out_stats->iters_run = cfg.iters;
        out_stats->final_rel_change = rel_change;
        out_stats->final_rel_residual = rcre_recon_relative_residual_f64(op, scratch, out_x, y);
    }

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(tape_arena);
    rcre_arena_temp_end(outer_tmp);
    return true;
}
