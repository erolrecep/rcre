/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file diff_recon.c
 * @brief Phase R5: Diffusion Posterior Sampling — DDNM / DDNM+ & DPS
 */

#include "rcre_recon.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ========================================================================= */
/* Internal Helpers (unique prefix: recon_diff_)                             */
/* ========================================================================= */

static inline double recon_diff_normal(RCRE_RNG* rng) {
    double u1 = rcre_rng_pcg_next_f64(rng);
    double u2 = rcre_rng_pcg_next_f64(rng);
    if (u1 < 1e-15) u1 = 1e-15;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static size_t recon_diff_build_timesteps(size_t T, size_t ddim_steps, size_t* out_ts) {
    if (ddim_steps == 0) ddim_steps = 1;
    if (ddim_steps > T) ddim_steps = T;
    for (size_t s = 0; s < ddim_steps; ++s) {
        /* Descending schedule from T-1 down to 0 */
        size_t idx = (ddim_steps == 1)
            ? 0
            : (size_t)llround((double)(T - 1) * (double)(ddim_steps - 1 - s) / (double)(ddim_steps - 1));
        if (idx >= T) idx = T - 1;
        out_ts[s] = idx;
    }
    return ddim_steps;
}

/* ========================================================================= */
/* 1. DDNM / DDNM+ (Range-Nullspace Diffusion Reconstruction)                */
/* ========================================================================= */

bool rcre_recon_ddnm(
    const RCRE_ReconOp* op,
    const RCRE_TinyUNet* model,
    const RCRE_DiffSchedule* sched,
    RCRE_Arena* scratch,
    const float* y,
    float* out_x,
    const RCRE_ReconDDNMConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!op || !model || !sched || !scratch || !y || !out_x) return false;
    if (!op->apply || !op->pinv) return false;
    if (model->cfg.in_channels != op->channels ||
        model->cfg.height != op->in_h ||
        model->cfg.width != op->in_w) {
        return false;
    }

    RCRE_ReconDDNMConfig cfg = {
        .ddim_steps = 20,
        .eta = 0.0f,
        .sigma_y = 0.0f,
        .model_in_neg1_1 = true,
        .seed = 42
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.ddim_steps == 0) cfg.ddim_steps = 20;
    if (cfg.eta < 0.0f) cfg.eta = 0.0f;

    size_t n = op->in_size;
    size_t m = op->out_size;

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

    size_t steps = cfg.ddim_steps > sched->num_steps ? sched->num_steps : cfg.ddim_steps;
    size_t* ts = (size_t*)rcre_arena_alloc(scratch, steps * sizeof(size_t), 64);
    float* x_t = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* eps_hat = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* x0_hat = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* x0_unit = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* ax0 = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* diff_y = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* pinv_corr = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    if (!ts || !x_t || !eps_hat || !x0_hat || !x0_unit || !ax0 || !diff_y || !pinv_corr) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_destroy(tape_arena);
        rcre_arena_temp_end(outer_tmp);
        return false;
    }

    steps = recon_diff_build_timesteps(sched->num_steps, steps, ts);

    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, cfg.seed);
    for (size_t i = 0; i < n; ++i) {
        x_t[i] = (float)recon_diff_normal(&rng);
    }

    for (size_t s = 0; s < steps; ++s) {
        size_t t = ts[s];
        double ab_t = (double)sched->alpha_bar[t];
        double sqrt_ab_t = sqrt(ab_t);
        double sqrt_1m_ab_t = sqrt(1.0 - ab_t > 0.0 ? 1.0 - ab_t : 0.0);

        /* 1. Predict noise eps_hat = eps_theta(x_t, t) */
        RCRE_ArenaTemp step_tmp = rcre_arena_temp_begin(tape_arena);
        rcre_tensor_tape_reset(tape);
        RCRE_Tensor* xt_tensor = rcre_tensor_alloc_4d(tape_arena, 1, op->channels, op->in_h, op->in_w);
        if (!xt_tensor) {
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }
        memcpy(xt_tensor->data, x_t, n * sizeof(float));
        float tf[1] = { (float)t };
        RCRE_Tensor* pred = rcre_tinyunet_forward(model, tape, xt_tensor, tf);
        if (!pred || !pred->data) {
            rcre_tensor_tape_reset(tape);
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }
        memcpy(eps_hat, pred->data, n * sizeof(float));
        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(step_tmp);

        /* 2. Tweedie clean estimate x_{0|t} in diffusion space -> unit [0, 1] space */
        for (size_t i = 0; i < n; ++i) {
            double x0 = ((double)x_t[i] - sqrt_1m_ab_t * (double)eps_hat[i]) / (sqrt_ab_t > 1e-6 ? sqrt_ab_t : 1e-6);
            if (cfg.model_in_neg1_1) {
                if (x0 < -1.0) x0 = -1.0;
                if (x0 > 1.0) x0 = 1.0;
                x0_unit[i] = (float)(0.5 * (x0 + 1.0));
            } else {
                if (x0 < 0.0) x0 = 0.0;
                if (x0 > 1.0) x0 = 1.0;
                x0_unit[i] = (float)x0;
            }
        }

        /* 3. Exact DDNM / DDNM+ range-nullspace projection in physical [0, 1] domain:
         *    x0_tilde = x0_unit + gamma_t * A^+(y - A x0_unit) */
        if (!rcre_recon_op_apply(op, scratch, x0_unit, ax0)) {
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }
        for (size_t i = 0; i < m; ++i) diff_y[i] = y[i] - ax0[i];
        if (!rcre_recon_op_pinv(op, scratch, diff_y, pinv_corr)) {
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }

        double gamma_t = 1.0;
        if (cfg.sigma_y > 0.0f) {
            double sig_t2 = (1.0 - ab_t) / (ab_t > 1e-6 ? ab_t : 1e-6);
            double sy2 = (double)cfg.sigma_y * (double)cfg.sigma_y;
            gamma_t = sig_t2 / (sig_t2 + sy2);
        }

        for (size_t i = 0; i < n; ++i) {
            double xu = (double)x0_unit[i] + gamma_t * (double)pinv_corr[i];
            if (xu < 0.0) xu = 0.0;
            if (xu > 1.0) xu = 1.0;
            x0_unit[i] = (float)xu;
            x0_hat[i] = cfg.model_in_neg1_1 ? (float)(2.0 * xu - 1.0) : (float)xu;
        }

        /* 4. DDIM step t -> t_prev (or finish on last step) */
        if (s + 1 == steps) {
            memcpy(out_x, x0_unit, n * sizeof(float));
            break;
        }

        size_t t_prev = ts[s + 1];
        double ab_prev = (double)sched->alpha_bar[t_prev];
        double sigma_t = (double)cfg.eta *
            sqrt(((1.0 - ab_prev) / (1.0 - ab_t + 1e-12)) * (1.0 - ab_t / (ab_prev + 1e-12)));
        double dir_coeff = sqrt(fmax(1.0 - ab_prev - sigma_t * sigma_t, 0.0));
        double sqrt_ab_prev = sqrt(ab_prev);

        for (size_t i = 0; i < n; ++i) {
            double z = (sigma_t > 0.0) ? recon_diff_normal(&rng) : 0.0;
            x_t[i] = (float)(sqrt_ab_prev * (double)x0_hat[i] + dir_coeff * (double)eps_hat[i] + sigma_t * z);
        }
    }

    if (out_stats) {
        out_stats->iters_run = steps;
        out_stats->final_rel_change = 0.0;
        out_stats->final_rel_residual = rcre_recon_relative_residual_f64(op, scratch, out_x, y);
    }

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(tape_arena);
    rcre_arena_temp_end(outer_tmp);
    return true;
}

/* ========================================================================= */
/* 2. DPS (Diffusion Posterior Sampling via Full-Tape Score Guidance)        */
/* ========================================================================= */

bool rcre_recon_dps(
    const RCRE_ReconOp* op,
    const RCRE_TinyUNet* model,
    const RCRE_DiffSchedule* sched,
    RCRE_Arena* scratch,
    const float* y,
    float* out_x,
    const RCRE_ReconDPSConfig* cfg_in,
    RCRE_ReconSolverStats* out_stats
) {
    if (!op || !model || !sched || !scratch || !y || !out_x) return false;
    if (!op->apply || !op->adjoint) return false;
    if (model->cfg.in_channels != op->channels ||
        model->cfg.height != op->in_h ||
        model->cfg.width != op->in_w) {
        return false;
    }

    RCRE_ReconDPSConfig cfg = {
        .ddim_steps = 20,
        .eta = 0.0f,
        .zeta = 0.5f,
        .grad_clip = 2.0f,
        .model_in_neg1_1 = true,
        .seed = 42
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.ddim_steps == 0) cfg.ddim_steps = 20;
    if (cfg.eta < 0.0f) cfg.eta = 0.0f;

    size_t n = op->in_size;
    size_t m = op->out_size;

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

    size_t steps = cfg.ddim_steps > sched->num_steps ? sched->num_steps : cfg.ddim_steps;
    size_t* ts = (size_t*)rcre_arena_alloc(scratch, steps * sizeof(size_t), 64);
    float* x_t = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* x0_unit = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* ax0 = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* res = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    float* adj_x0 = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    if (!ts || !x_t || !x0_unit || !ax0 || !res || !adj_x0) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_destroy(tape_arena);
        rcre_arena_temp_end(outer_tmp);
        return false;
    }

    steps = recon_diff_build_timesteps(sched->num_steps, steps, ts);

    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, cfg.seed);
    for (size_t i = 0; i < n; ++i) {
        x_t[i] = (float)recon_diff_normal(&rng);
    }

    for (size_t s = 0; s < steps; ++s) {
        size_t t = ts[s];
        double ab_t = (double)sched->alpha_bar[t];
        double sqrt_ab_t = sqrt(ab_t > 1e-8 ? ab_t : 1e-8);
        double sqrt_1m_ab_t = sqrt(fmax(1.0 - ab_t, 0.0));

        RCRE_ArenaTemp step_tmp = rcre_arena_temp_begin(tape_arena);
        rcre_tensor_tape_reset(tape);

        RCRE_Tensor* xt_tensor = rcre_tensor_alloc_4d(tape_arena, 1, op->channels, op->in_h, op->in_w);
        if (!xt_tensor) {
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }
        memcpy(xt_tensor->data, x_t, n * sizeof(float));

        /* 1. Forward pass ON tape: eps_hat = eps_theta(x_t, t) */
        float tf[1] = { (float)t };
        RCRE_Tensor* eps_t = rcre_tinyunet_forward(model, tape, xt_tensor, tf);
        /* 2. Differentiable Tweedie x_{0|t}(x_t) = (x_t - sqrt(1-ab_t)*eps_t) / sqrt(ab_t) */
        RCRE_Tensor* scaled_eps = eps_t ? rcre_autograd_scale(tape, eps_t, (float)sqrt_1m_ab_t) : nullptr;
        RCRE_Tensor* numer = scaled_eps ? rcre_autograd_sub(tape, xt_tensor, scaled_eps) : nullptr;
        RCRE_Tensor* x0_t = numer ? rcre_autograd_scale(tape, numer, (float)(1.0 / sqrt_ab_t)) : nullptr;
        if (!x0_t || !x0_t->data || !x0_t->grad) {
            rcre_tensor_tape_reset(tape);
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }

        const float* x0d = (const float*)x0_t->data;
        const float* epsd = (const float*)eps_t->data;
        for (size_t i = 0; i < n; ++i) {
            double v = (double)x0d[i];
            if (cfg.model_in_neg1_1) v = 0.5 * (v + 1.0);
            x0_unit[i] = (float)v;
        }

        /* 3. Compute likelihood residual r = A(x_{0|t}) - y and exact gradient wrt x_{0|t} */
        if (!rcre_recon_op_apply(op, scratch, x0_unit, ax0)) {
            rcre_tensor_tape_reset(tape);
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }
        double norm_sq = 0.0;
        for (size_t i = 0; i < m; ++i) {
            double d = (double)ax0[i] - (double)y[i];
            res[i] = (float)d;
            norm_sq += d * d;
        }
        double r_norm = sqrt(norm_sq) + 1e-8;
        /* Chain rule factor: d(x0_unit)/d(x0_t) = 0.5 if [-1,1] else 1.0 */
        double scale_chain = (cfg.model_in_neg1_1 ? 0.5 : 1.0) / r_norm;
        for (size_t i = 0; i < m; ++i) res[i] = (float)((double)res[i] * scale_chain);

        if (!rcre_recon_op_adjoint(op, scratch, res, adj_x0)) {
            rcre_tensor_tape_reset(tape);
            rcre_arena_temp_end(step_tmp);
            rcre_tensor_tape_destroy(tape);
            rcre_arena_destroy(tape_arena);
            rcre_arena_temp_end(outer_tmp);
            return false;
        }

        /* 4. Backpropagate likelihood score gradient into xt_tensor->grad */
        memcpy(x0_t->grad, adj_x0, n * sizeof(float));
        rcre_tensor_tape_backward(tape);

        /* Clip DPS guidance gradient norm for numerical stability */
        double gnorm_sq = 0.0;
        for (size_t i = 0; i < n; ++i) gnorm_sq += (double)xt_tensor->grad[i] * (double)xt_tensor->grad[i];
        double gnorm = sqrt(gnorm_sq);
        double gscale = (cfg.grad_clip > 0.0f && gnorm > (double)cfg.grad_clip)
            ? ((double)cfg.grad_clip / gnorm)
            : 1.0;

        /* 5. Reverse DDIM step - zeta * grad_{x_t} ||y - A x_{0|t}(x_t)||_2 */
        if (s + 1 == steps) {
            for (size_t i = 0; i < n; ++i) {
                double v = (double)x0d[i] - (double)cfg.zeta * gscale * (double)xt_tensor->grad[i];
                if (cfg.model_in_neg1_1) v = 0.5 * (v + 1.0);
                if (v < 0.0) v = 0.0;
                if (v > 1.0) v = 1.0;
                out_x[i] = (float)v;
            }
            rcre_tensor_tape_reset(tape);
            rcre_arena_temp_end(step_tmp);
            break;
        }

        size_t t_prev = ts[s + 1];
        double ab_prev = (double)sched->alpha_bar[t_prev];
        double sigma_t = (double)cfg.eta *
            sqrt(((1.0 - ab_prev) / (1.0 - ab_t + 1e-12)) * (1.0 - ab_t / (ab_prev + 1e-12)));
        double dir_coeff = sqrt(fmax(1.0 - ab_prev - sigma_t * sigma_t, 0.0));
        double sqrt_ab_prev = sqrt(ab_prev);

        for (size_t i = 0; i < n; ++i) {
            double x0_clamped = (double)x0d[i];
            if (cfg.model_in_neg1_1) {
                if (x0_clamped < -1.0) x0_clamped = -1.0;
                if (x0_clamped > 1.0) x0_clamped = 1.0;
            } else {
                if (x0_clamped < 0.0) x0_clamped = 0.0;
                if (x0_clamped > 1.0) x0_clamped = 1.0;
            }
            double z = (sigma_t > 0.0) ? recon_diff_normal(&rng) : 0.0;
            double x_ddim = sqrt_ab_prev * x0_clamped + dir_coeff * (double)epsd[i] + sigma_t * z;
            x_t[i] = (float)(x_ddim - (double)cfg.zeta * gscale * (double)xt_tensor->grad[i]);
        }

        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(step_tmp);
    }

    if (out_stats) {
        out_stats->iters_run = steps;
        out_stats->final_rel_change = 0.0;
        out_stats->final_rel_residual = rcre_recon_relative_residual_f64(op, scratch, out_x, y);
    }

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(tape_arena);
    rcre_arena_temp_end(outer_tmp);
    return true;
}
