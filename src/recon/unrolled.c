/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file unrolled.c
 * @brief Phase R4: Unrolled K-Stage ISTA-Net on RCRE_TensorTape + SafeTensors I/O
 */

#include "rcre_recon.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* Custom Differentiable Linear-Operator Gradient Step Tape Node             */
/* r = x - rho * A^T (A x - y)                                               */
/* ========================================================================= */

typedef struct {
    const RCRE_ReconOp* op;
    RCRE_Arena*         scratch;
    float*              g_cache; /* A^T(A x - y), [op->in_size], arena-owned */
} ReconISTAStepCtx;

static RCRE_TensorNode* recon_unrolled_push_node(RCRE_TensorTape* tape) {
    if (!tape) return nullptr;
    if (tape->count >= tape->capacity) {
        size_t new_cap = tape->capacity > 0 ? tape->capacity * 2 : 64;
        RCRE_TensorNode* grown = (RCRE_TensorNode*)realloc(tape->nodes, new_cap * sizeof(RCRE_TensorNode));
        if (!grown) return nullptr;
        tape->nodes = grown;
        tape->capacity = new_cap;
    }
    RCRE_TensorNode* n = &tape->nodes[tape->count++];
    memset(n, 0, sizeof(*n));
    return n;
}

static void recon_unrolled_backward_step(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    RCRE_Tensor* rho = node->inputs[1];
    ReconISTAStepCtx* sctx = (ReconISTAStepCtx*)(uintptr_t)node->aux[0];
    if (!out || !out->grad || !x || !rho || !sctx || !sctx->op || !sctx->scratch) return;

    const RCRE_ReconOp* op = sctx->op;
    size_t n = op->in_size;
    size_t m = op->out_size;
    float rho_val = ((const float*)rho->data)[0];
    const float* dout = out->grad;

    /* 1. dL/d(rho) += -<dout, g_cache> */
    if (rho->grad) {
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            acc += (double)dout[i] * (double)sctx->g_cache[i];
        }
        rho->grad[0] += (float)(-acc);
    }

    /* 2. dL/dx += dout - rho * A^T(A(dout)) */
    if (x->grad) {
        RCRE_ArenaTemp tmp = rcre_arena_temp_begin(sctx->scratch);
        float* a_dout = (float*)rcre_arena_alloc(sctx->scratch, m * sizeof(float), 64);
        float* ata_dout = (float*)rcre_arena_alloc(sctx->scratch, n * sizeof(float), 64);
        if (a_dout && ata_dout &&
            rcre_recon_op_apply(op, sctx->scratch, dout, a_dout) &&
            rcre_recon_op_adjoint(op, sctx->scratch, a_dout, ata_dout)) {
            for (size_t i = 0; i < n; ++i) {
                x->grad[i] += (float)((double)dout[i] - (double)rho_val * (double)ata_dout[i]);
            }
        }
        rcre_arena_temp_end(tmp);
    }
}

static RCRE_Tensor* recon_unrolled_grad_step_op(
    RCRE_TensorTape* tape,
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    RCRE_Tensor* x,
    RCRE_Tensor* rho,
    const float* y
) {
    if (!tape || !op || !scratch || !x || !rho || !y) return nullptr;
    size_t n = op->in_size;
    size_t m = op->out_size;

    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, 1, op->channels, op->in_h, op->in_w);
    ReconISTAStepCtx* sctx = (ReconISTAStepCtx*)rcre_arena_alloc(
        tape->arena, sizeof(ReconISTAStepCtx), alignof(ReconISTAStepCtx)
    );
    float* g_cache = (float*)rcre_arena_alloc(tape->arena, n * sizeof(float), 64);
    if (!out || !sctx || !g_cache) return nullptr;

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* ax = (float*)rcre_arena_alloc(scratch, m * sizeof(float), 64);
    if (!ax || !rcre_recon_op_apply(op, scratch, (const float*)x->data, ax)) {
        rcre_arena_temp_end(tmp);
        return nullptr;
    }
    for (size_t i = 0; i < m; ++i) ax[i] -= y[i];
    if (!rcre_recon_op_adjoint(op, scratch, ax, g_cache)) {
        rcre_arena_temp_end(tmp);
        return nullptr;
    }
    rcre_arena_temp_end(tmp);

    float rho_val = ((const float*)rho->data)[0];
    const float* xd = (const float*)x->data;
    float* od = (float*)out->data;
    for (size_t i = 0; i < n; ++i) {
        od[i] = (float)((double)xd[i] - (double)rho_val * (double)g_cache[i]);
    }

    sctx->op = op;
    sctx->scratch = scratch;
    sctx->g_cache = g_cache;

    RCRE_TensorNode* node = recon_unrolled_push_node(tape);
    if (!node) return nullptr;
    node->out = out;
    node->inputs[0] = x;
    node->inputs[1] = rho;
    node->num_inputs = 2;
    node->aux[0] = (size_t)(uintptr_t)sctx;
    node->backward = recon_unrolled_backward_step;
    return out;
}

/* ========================================================================= */
/* Unrolled K-Stage ISTA-Net Lifecycle, Forward, Train & SafeTensors I/O     */
/* ========================================================================= */

RCRE_ReconISTANet* rcre_recon_istanet_create(
    RCRE_Arena* arena,
    RCRE_ReconISTANetConfig cfg,
    uint64_t* rng
) {
    if (!arena || !rng || cfg.channels == 0) return nullptr;
    if (cfg.num_stages == 0) cfg.num_stages = 4;
    if (cfg.num_stages > RCRE_RECON_ISTANET_MAX_STAGES) return nullptr;
    if (cfg.hidden_channels == 0) cfg.hidden_channels = 8;
    if (cfg.step_init <= 0.0f) cfg.step_init = 0.5f;

    RCRE_ReconISTANet* net = (RCRE_ReconISTANet*)rcre_arena_alloc(
        arena, sizeof(RCRE_ReconISTANet), alignof(RCRE_ReconISTANet)
    );
    if (!net) return nullptr;
    net->cfg = cfg;
    net->stages = (RCRE_ReconISTAStage*)rcre_arena_alloc(
        arena, cfg.num_stages * sizeof(RCRE_ReconISTAStage), alignof(RCRE_ReconISTAStage)
    );
    if (!net->stages) return nullptr;

    size_t C = cfg.channels;
    size_t H = cfg.hidden_channels;

    for (size_t k = 0; k < cfg.num_stages; ++k) {
        RCRE_ReconISTAStage* st = &net->stages[k];
        st->rho = rcre_tensor_alloc_1d(arena, 1);
        st->conv1_w = rcre_tensor_alloc_4d(arena, H, C, 3, 3);
        st->conv1_b = rcre_tensor_alloc_1d(arena, H);
        st->conv2_w = rcre_tensor_alloc_4d(arena, C, H, 3, 3);
        st->conv2_b = rcre_tensor_alloc_1d(arena, C);
        if (!st->rho || !st->conv1_w || !st->conv1_b || !st->conv2_w || !st->conv2_b) {
            return nullptr;
        }
        ((float*)st->rho->data)[0] = cfg.step_init;
        rcre_tensor_init_he(st->conv1_w, C * 9, rng);
        rcre_tensor_zeros(st->conv1_b);
        /* Near-zero init on output residual conv2 so stage starts close to pure gradient step */
        rcre_tensor_fill_normal(st->conv2_w, 0.0f, 0.02f, rng);
        rcre_tensor_zeros(st->conv2_b);
    }
    return net;
}

size_t rcre_recon_istanet_params(
    const RCRE_ReconISTANet* net,
    RCRE_Tensor** out_params,
    size_t max_params
) {
    if (!net || !out_params) return 0;
    size_t idx = 0;
    for (size_t k = 0; k < net->cfg.num_stages; ++k) {
        if (idx + RCRE_RECON_ISTANET_PARAMS_PER_STAGE > max_params) break;
        out_params[idx++] = net->stages[k].rho;
        out_params[idx++] = net->stages[k].conv1_w;
        out_params[idx++] = net->stages[k].conv1_b;
        out_params[idx++] = net->stages[k].conv2_w;
        out_params[idx++] = net->stages[k].conv2_b;
    }
    return idx;
}

RCRE_Tensor* rcre_recon_istanet_forward(
    const RCRE_ReconISTANet* net,
    const RCRE_ReconOp* op,
    RCRE_TensorTape* tape,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init
) {
    if (!net || !op || !tape || !scratch || !y) return nullptr;
    if (net->cfg.channels != op->channels) return nullptr;

    RCRE_Tensor* x = rcre_tensor_alloc_4d(tape->arena, 1, op->channels, op->in_h, op->in_w);
    if (!x) return nullptr;

    if (x_init) {
        memcpy(x->data, x_init, op->in_size * sizeof(float));
    } else if (op->pinv) {
        if (!rcre_recon_op_pinv(op, scratch, y, (float*)x->data)) return nullptr;
    } else if (op->in_size == op->out_size) {
        memcpy(x->data, y, op->in_size * sizeof(float));
    } else {
        if (!rcre_recon_op_adjoint(op, scratch, y, (float*)x->data)) return nullptr;
    }

    for (size_t k = 0; k < net->cfg.num_stages; ++k) {
        const RCRE_ReconISTAStage* st = &net->stages[k];
        /* 1. Learnable physics-consistent gradient step: r = x - rho_k * A^T(A x - y) */
        RCRE_Tensor* r = recon_unrolled_grad_step_op(tape, op, scratch, x, st->rho, y);
        if (!r) return nullptr;

        /* 2. Residual learned proximal block: x_next = r + Conv2(SiLU(Conv1(r))) */
        RCRE_Tensor* h1 = rcre_autograd_conv2d(tape, r, st->conv1_w, 1, 1);
        if (!h1) return nullptr;
        h1 = rcre_autograd_add_bias_4d(tape, h1, st->conv1_b);
        if (!h1) return nullptr;
        h1 = rcre_autograd_silu(tape, h1);
        if (!h1) return nullptr;

        RCRE_Tensor* delta = rcre_autograd_conv2d(tape, h1, st->conv2_w, 1, 1);
        if (!delta) return nullptr;
        delta = rcre_autograd_add_bias_4d(tape, delta, st->conv2_b);
        if (!delta) return nullptr;

        x = rcre_autograd_add(tape, r, delta);
        if (!x) return nullptr;
    }

    if (net->cfg.clamp_output) {
        float* xd = (float*)x->data;
        for (size_t i = 0; i < op->in_size; ++i) {
            if (xd[i] < 0.0f) xd[i] = 0.0f;
            if (xd[i] > 1.0f) xd[i] = 1.0f;
        }
    }
    return x;
}

float rcre_recon_istanet_train_step(
    RCRE_ReconISTANet* net,
    const RCRE_ReconOp* op,
    RCRE_TensorTape* tape,
    RCRE_Arena* scratch,
    RCRE_TensorOptim* opt,
    const float* y,
    const float* x_gt,
    const float* x_init,
    float max_grad_norm
) {
    if (!net || !op || !tape || !scratch || !opt || !y || !x_gt) return NAN;

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(tape->arena);
    rcre_tensor_tape_reset(tape);
    rcre_tensor_optim_zero_grad(opt);

    bool saved_clamp = net->cfg.clamp_output;
    net->cfg.clamp_output = false; /* Keep exact gradients during training */
    RCRE_Tensor* pred = rcre_recon_istanet_forward(net, op, tape, scratch, y, x_init);
    net->cfg.clamp_output = saved_clamp;

    if (!pred || !pred->data || !pred->grad) {
        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(tmp);
        return NAN;
    }

    size_t n = op->in_size;
    const float* pd = (const float*)pred->data;
    double loss_sum = 0.0;
    double inv_n = 1.0 / (double)n;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)pd[i] - (double)x_gt[i];
        loss_sum += d * d;
        pred->grad[i] = (float)(2.0 * d * inv_n);
    }
    float loss = (float)(loss_sum * inv_n);

    rcre_tensor_tape_backward(tape);

    if (max_grad_norm > 0.0f) {
        RCRE_Tensor* params[RCRE_RECON_ISTANET_MAX_STAGES * RCRE_RECON_ISTANET_PARAMS_PER_STAGE];
        size_t np = rcre_recon_istanet_params(net, params, sizeof(params) / sizeof(params[0]));
        rcre_tensor_clip_grad_norm(params, np, max_grad_norm);
    }

    rcre_tensor_optim_step(opt);
    rcre_tensor_tape_reset(tape);
    rcre_arena_temp_end(tmp);
    return loss;
}

bool rcre_recon_istanet_save(
    const RCRE_ReconISTANet* net,
    const char* filepath,
    RCRE_Arena* scratch
) {
    if (!net || !filepath || !scratch) return false;
    RCRE_Tensor* params[RCRE_RECON_ISTANET_MAX_STAGES * RCRE_RECON_ISTANET_PARAMS_PER_STAGE];
    size_t np = rcre_recon_istanet_params(net, params, sizeof(params) / sizeof(params[0]));
    return rcre_gen_save_safetensors(params, np, filepath, scratch) == 0;
}

bool rcre_recon_istanet_load(
    RCRE_ReconISTANet* net,
    const char* filepath
) {
    if (!net || !filepath) return false;
    RCRE_Tensor* params[RCRE_RECON_ISTANET_MAX_STAGES * RCRE_RECON_ISTANET_PARAMS_PER_STAGE];
    size_t np = rcre_recon_istanet_params(net, params, sizeof(params) / sizeof(params[0]));
    return rcre_gen_load_safetensors(params, np, filepath) == 0;
}
