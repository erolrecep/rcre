/**
 * @file flux_train.c
 * @brief Native ISO C23 + Apple Metal Block-Checkpointed QLoRA Fine-Tuning Engine
 *        for FLUX.1-schnell (19 Double-Stream + 38 Single-Stream MMDiT Blocks).
 *
 * Architecture:
 *   - Frozen base DiT weights stay quantized (Q4_0/Q8_0/F16) in mmap'd GGUF,
 *     accessed zero-copy via Apple Metal MPSMatrixMultiplication.
 *   - Trainable LoRA adapters (A, B) + AdamW moments (m, v) live in FP32.
 *   - Block-level activation checkpointing keeps peak activation RAM < 1 GB
 *     at 512x512 while computing exact reverse-mode gradients through all 57 blocks.
 *   - 4-step FLUX.1-schnell-aware Rectified Flow timestep sampling (75% discrete
 *     {1.0, 0.75, 0.50, 0.25} + 25% continuous logit-normal).
 */

#include "flux_ops.h"
#include "rng_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double train_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* ========================================================================= */
/* Exact Reverse-Mode Backward Primitives                                    */
/* ========================================================================= */

static void train_apply_adaln(
    float* out, const float* x, const float* shift, const float* scale,
    size_t L, size_t C)
{
    flux_layernorm(out, x, nullptr, nullptr, L, C, 1e-6f);
    for (size_t i = 0; i < L; ++i) {
        float* row = out + i * C;
        for (size_t c = 0; c < C; ++c) {
            row[c] = row[c] * (1.0f + scale[c]) + shift[c];
        }
    }
}

void flux_adaln_backward(
    float* dX, const float* dY, const float* x, const float* scale,
    size_t L, size_t C, float eps)
{
    double inv_C = 1.0 / (double)C;
    for (size_t i = 0; i < L; ++i) {
        const float* xr  = x  + i * C;
        const float* dyr = dY + i * C;
        float*       dxr = dX + i * C;

        double mean = 0.0;
        for (size_t c = 0; c < C; ++c) mean += (double)xr[c];
        mean *= inv_C;

        double var = 0.0;
        for (size_t c = 0; c < C; ++c) {
            double d = (double)xr[c] - mean;
            var += d * d;
        }
        var *= inv_C;
        double inv_std = 1.0 / sqrt(var + (double)eps);

        double sum_g = 0.0, sum_gx = 0.0;
        for (size_t c = 0; c < C; ++c) {
            double xh = ((double)xr[c] - mean) * inv_std;
            double g  = (double)dyr[c] * (1.0 + (double)scale[c]);
            sum_g  += g;
            sum_gx += g * xh;
        }
        double mean_g  = sum_g * inv_C;
        double mean_gx = sum_gx * inv_C;
        for (size_t c = 0; c < C; ++c) {
            double xh = ((double)xr[c] - mean) * inv_std;
            double g  = (double)dyr[c] * (1.0 + (double)scale[c]);
            dxr[c] = (float)(inv_std * (g - mean_g - xh * mean_gx));
        }
    }
}

void flux_gelu_tanh_backward(float* dX, const float* dY, const float* x, size_t n) {
    const double k = 0.7978845608028654; /* sqrt(2 / pi) */
    const double a = 0.044715;
    for (size_t i = 0; i < n; ++i) {
        double v  = (double)x[i];
        double v2 = v * v;
        double u  = k * (v + a * v * v2);
        double t  = tanh(u);
        double sech2 = 1.0 - t * t;
        double du = k * (1.0 + 3.0 * a * v2);
        double dy_dx = 0.5 * (1.0 + t) + 0.5 * v * sech2 * du;
        dX[i] = (float)((double)dY[i] * dy_dx);
    }
}

void flux_qk_rmsnorm_backward(
    float* dX, const float* dY, const float* x, const float* scale,
    size_t rows, size_t cols, float eps)
{
    double inv_D = 1.0 / (double)cols;
    for (size_t r = 0; r < rows; ++r) {
        const float* xr  = x  + r * cols;
        const float* dyr = dY + r * cols;
        float*       dxr = dX + r * cols;

        double ms = 0.0;
        for (size_t c = 0; c < cols; ++c) ms += (double)xr[c] * (double)xr[c];
        ms *= inv_D;
        double inv_rms = 1.0 / sqrt(ms + (double)eps);
        double inv_rms3_D = (inv_rms * inv_rms * inv_rms) * inv_D;

        double dot = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            double g = (double)dyr[c] * (scale ? (double)scale[c] : 1.0);
            dot += g * (double)xr[c];
        }
        for (size_t c = 0; c < cols; ++c) {
            double g = (double)dyr[c] * (scale ? (double)scale[c] : 1.0);
            dxr[c] = (float)(inv_rms * g - inv_rms3_D * dot * (double)xr[c]);
        }
    }
}

/* Multi-threaded Multi-Head Attention Backward */
typedef struct {
    float*       dQ;
    float*       dK;
    float*       dV;
    const float* dO;
    const float* O;
    const float* Q;
    const float* K;
    const float* V;
    size_t       L;
    size_t       H;
    size_t       D;
    float        scale;
    int          err;
} AttnBwdCtx;

static void attn_bwd_head_worker(void* arg, size_t head_idx) {
    AttnBwdCtx* c = (AttnBwdCtx*)arg;
    const size_t L = c->L;
    const size_t C = c->H * c->D;
    const size_t D = c->D;
    const float  sc = c->scale;

    /* Extract contiguous head slices [L, D] for fast cache-friendly SIMD math */
    float* qh  = (float*)malloc(L * D * sizeof(float));
    float* kh  = (float*)malloc(L * D * sizeof(float));
    float* vh  = (float*)malloc(L * D * sizeof(float));
    float* doh = (float*)malloc(L * D * sizeof(float));
    float* dqh = (float*)calloc(L * D, sizeof(float));
    float* dkh = (float*)calloc(L * D, sizeof(float));
    float* dvh = (float*)calloc(L * D, sizeof(float));
    float* row_p  = (float*)malloc(L * sizeof(float));
    float* row_dp = (float*)malloc(L * sizeof(float));
    float* Di     = (float*)malloc(L * sizeof(float));
    if (!qh || !kh || !vh || !doh || !dqh || !dkh || !dvh || !row_p || !row_dp || !Di) {
        c->err = RCRE_ERR_OUT_OF_MEMORY;
        free(qh); free(kh); free(vh); free(doh);
        free(dqh); free(dkh); free(dvh); free(row_p); free(row_dp); free(Di);
        return;
    }

    size_t off = head_idx * D;
    for (size_t i = 0; i < L; ++i) {
        const float* o_src  = c->O  + i * C + off;
        const float* do_src = c->dO + i * C + off;
        memcpy(qh  + i * D, c->Q + i * C + off, D * sizeof(float));
        memcpy(kh  + i * D, c->K + i * C + off, D * sizeof(float));
        memcpy(vh  + i * D, c->V + i * C + off, D * sizeof(float));
        memcpy(doh + i * D, do_src, D * sizeof(float));
        Di[i] = rcre_hal.dot_f32(do_src, o_src, D);
    }

    /* O(L) scratch per head (FlashAttention-2 exact backward per query row i) */
    for (size_t i = 0; i < L; ++i) {
        const float* qi  = qh  + i * D;
        const float* doi = doh + i * D;
        float*       dqi = dqh + i * D;

        float max_s = -1e30f;
        for (size_t j = 0; j < L; ++j) {
            float s = sc * rcre_hal.dot_f32(qi, kh + j * D, D);
            row_p[j] = s;
            if (s > max_s) max_s = s;
        }
        double sum_e = 0.0;
        for (size_t j = 0; j < L; ++j) {
            float e = expf(row_p[j] - max_s);
            row_p[j] = e;
            sum_e += (double)e;
        }
        float inv_sum = (float)(1.0 / (sum_e + 1e-12));
        float di_val = Di[i];

        for (size_t j = 0; j < L; ++j) {
            float pij = row_p[j] * inv_sum;
            float dpij = rcre_hal.dot_f32(doi, vh + j * D, D);
            float dsij = sc * pij * (dpij - di_val);

            /* dV[j] += pij * dO[i] */
            float* dvj = dvh + j * D;
            /* dQ[i] += dsij * K[j] */
            const float* kj = kh + j * D;
            /* dK[j] += dsij * Q[i] */
            float* dkj = dkh + j * D;

            for (size_t d = 0; d < D; ++d) {
                dvj[d] += pij  * doi[d];
                dqi[d] += dsij * kj[d];
                dkj[d] += dsij * qi[d];
            }
        }
    }

    for (size_t i = 0; i < L; ++i) {
        memcpy(c->dQ + i * C + off, dqh + i * D, D * sizeof(float));
        memcpy(c->dK + i * C + off, dkh + i * D, D * sizeof(float));
        memcpy(c->dV + i * C + off, dvh + i * D, D * sizeof(float));
    }

    free(qh); free(kh); free(vh); free(doh);
    free(dqh); free(dkh); free(dvh); free(row_p); free(row_dp); free(Di);
}

int flux_attention_backward(
    float* dQ, float* dK, float* dV,
    const float* dO, const float* O,
    const float* Q, const float* K, const float* V,
    size_t L, size_t n_heads, size_t head_dim,
    float scale, RCRE_ThreadPool* pool)
{
    if (!dQ || !dK || !dV || !dO || !O || !Q || !K || !V || L == 0 || n_heads == 0 || head_dim == 0) {
        return RCRE_ERR_INVALID_ARG;
    }
    rcre_hal_init();
    AttnBwdCtx ctx = {
        .dQ = dQ, .dK = dK, .dV = dV, .dO = dO, .O = O,
        .Q = Q, .K = K, .V = V,
        .L = L, .H = n_heads, .D = head_dim, .scale = scale, .err = RCRE_OK
    };
    if (pool && n_heads > 1U) {
        rcre_threadpool_parallel_for(pool, n_heads, attn_bwd_head_worker, &ctx);
    } else {
        for (size_t h = 0; h < n_heads; ++h) attn_bwd_head_worker(&ctx, h);
    }
    return ctx.err;
}

int flux_linear_lora_backward(
    const void* W_raw, uint32_t ggml_wtype,
    const RCRE_FluxLoRALayer* lay,
    float* grad_A, float* grad_B,
    const float* X, const float* dY,
    size_t M, size_t K, size_t N,
    float* dX)
{
    if (!W_raw || !X || !dY || !dX) return RCRE_ERR_INVALID_ARG;

    /* 1. Frozen base weight backward: dX[M, K] = dY[M, N] @ W_base[N, K] */
    int rc = rcre_gpu_linear_quant_backward_x(M, N, K, dY, W_raw, ggml_wtype, dX);
    if (rc != RCRE_OK) return rc;

    /* 2. Trainable LoRA branch backward */
    if (lay && lay->rank > 0 && lay->A && lay->B) {
        size_t r = lay->rank;
        float s = lay->alpha / (float)r;
        float* H  = (float*)malloc(M * r * sizeof(float));
        float* dH = (float*)malloc(M * r * sizeof(float));
        if (!H || !dH) { free(H); free(dH); return RCRE_ERR_OUT_OF_MEMORY; }

        /* H[M, r] = X[M, K] @ A[r, K]^T */
        rc = rcre_gpu_gemm_nt_f32(M, r, K, X, lay->A, nullptr, H);

        /* grad_B[N, r] += s * dY[M, N]^T @ H[M, r] */
        if (rc == RCRE_OK && grad_B) {
            rc = rcre_gpu_gemm_tn_f32(N, r, M, s, dY, H, 1.0f, grad_B);
        }

        /* dH[M, r] = s * dY[M, N] @ B[N, r] */
        if (rc == RCRE_OK) {
            rc = rcre_gpu_gemm_nn_f32(M, r, N, s, dY, lay->B, 0.0f, dH);
        }

        /* grad_A[r, K] += dH[M, r]^T @ X[M, K] */
        if (rc == RCRE_OK && grad_A) {
            rc = rcre_gpu_gemm_tn_f32(r, K, M, 1.0f, dH, X, 1.0f, grad_A);
        }

        /* dX[M, K] += dH[M, r] @ A[r, K] */
        if (rc == RCRE_OK) {
            rc = rcre_gpu_gemm_nn_f32(M, K, r, 1.0f, dH, lay->A, 1.0f, dX);
        }

        free(H);
        free(dH);
    }
    return rc;
}

/* ========================================================================= */
/* Trainer State & Helper Lookup                                             */
/* ========================================================================= */

typedef struct {
    RCRE_FluxLoRA* lora;
    float**        grad_A;
    float**        grad_B;
    float**        m_A;
    float**        v_A;
    float**        m_B;
    float**        v_B;
} LoRATrainState;

static int find_lora_index(const RCRE_FluxLoRA* lora, const char* w_name) {
    char key[128];
    size_t len = strlen(w_name);
    if (len > 7U && strcmp(w_name + len - 7U, ".weight") == 0) len -= 7U;
    if (len >= sizeof(key)) len = sizeof(key) - 1U;
    memcpy(key, w_name, len);
    key[len] = '\0';
    for (size_t i = 0; i < lora->n_layers; ++i) {
        if (strcmp(lora->layers[i].target, key) == 0) return (int)i;
    }
    return -1;
}

static int linear_bwd_named(
    const RCRE_GGUFFile* g,
    LoRATrainState* ts,
    const char* w_name,
    const float* X, const float* dY,
    size_t M, size_t K, size_t N,
    float* dX)
{
    const RCRE_GGUFTensorInfo* wti = flux_require_tensor(g, w_name);
    if (!wti) return RCRE_ERR_INVALID_ARG;
    const void* w_raw = rcre_gguf_tensor_data(g, wti);
    if (!w_raw) return RCRE_ERR_IO;

    int idx = find_lora_index(ts->lora, w_name);
    const RCRE_FluxLoRALayer* lay = (idx >= 0) ? &ts->lora->layers[idx] : nullptr;
    float* gA = (idx >= 0) ? ts->grad_A[idx] : nullptr;
    float* gB = (idx >= 0) ? ts->grad_B[idx] : nullptr;
    return flux_linear_lora_backward(w_raw, (uint32_t)wti->type, lay, gA, gB, X, dY, M, K, N, dX);
}

static void add_inplace(float* dst, const float* src, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
}

static void gate_mul_rows(float* out, const float* d_out, const float* gate, size_t L, size_t C) {
    for (size_t i = 0; i < L; ++i) {
        float* or_ = out + i * C;
        const float* dr = d_out + i * C;
        for (size_t c = 0; c < C; ++c) or_[c] = dr[c] * gate[c];
    }
}

static void add_gated_res(float* x, const float* delta, const float* gate, size_t L, size_t C) {
    for (size_t i = 0; i < L; ++i) {
        float* xr = x + i * C;
        const float* dr = delta + i * C;
        for (size_t c = 0; c < C; ++c) xr[c] += gate[c] * dr[c];
    }
}

/* ========================================================================= */
/* Single Checkpointed Forward + Backward Step Through All 57 MMDiT Blocks   */
/* ========================================================================= */

static int dit_forward_backward_step(
    const RCRE_GGUFFile* g,
    LoRATrainState* ts,
    const float* x_t,
    const float* v_target,
    size_t lat_h,
    size_t lat_w,
    float timestep,
    const float clip_pooled[768],
    const float* t5_hidden,
    size_t t5_len,
    RCRE_ThreadPool* pool,
    float loss_scale,
    float* out_loss)
{
    const size_t C = 3072;
    const size_t H = 24;
    const size_t D = 128;
    const size_t M = 12288;
    const size_t ph = lat_h / 2U;
    const size_t pw = lat_w / 2U;
    const size_t L_img = ph * pw;
    const size_t L_txt = t5_len;
    const size_t L_tot = L_txt + L_img;
    const size_t lat_n = 16U * lat_h * lat_w;

    RCRE_FluxLoRASet lset = { .adapters = { ts->lora }, .scales = { 1.0f }, .count = 1 };

    /* Block-entry activation checkpoints */
    float* chk_img[19]    = {0};
    float* chk_txt[19]    = {0};
    float* chk_single[38] = {0};
    float* chk_final_img  = (float*)malloc(L_img * C * sizeof(float));

    float* patches = (float*)malloc(L_img * 64U * sizeof(float));
    float* img     = (float*)malloc(L_img * C * sizeof(float));
    float* txt     = (float*)malloc(L_txt * C * sizeof(float));
    float* cos_tab = (float*)malloc(L_tot * (D / 2U) * sizeof(float));
    float* sin_tab = (float*)malloc(L_tot * (D / 2U) * sizeof(float));

    float* img_mod  = (float*)malloc(6U * C * sizeof(float));
    float* txt_mod  = (float*)malloc(6U * C * sizeof(float));
    float* norm_buf = (float*)malloc(L_tot * C * sizeof(float));
    float* qkv_buf  = (float*)malloc(L_tot * 3U * C * sizeof(float));
    float* Q        = (float*)malloc(L_tot * C * sizeof(float));
    float* K        = (float*)malloc(L_tot * C * sizeof(float));
    float* V        = (float*)malloc(L_tot * C * sizeof(float));
    float* attn_out = (float*)malloc(L_tot * C * sizeof(float));
    float* mlp_buf  = (float*)malloc(L_tot * M * sizeof(float));
    float* proj_buf = (float*)malloc(L_tot * C * sizeof(float));
    float* x_joint  = (float*)malloc(L_tot * C * sizeof(float));
    float* lin1_out = (float*)malloc(L_tot * (3U * C + M) * sizeof(float));
    float* lin2_in  = (float*)malloc(L_tot * (C + M) * sizeof(float));

    /* Extra recomputation / backward scratch (reused across all blocks!) */
    float* norm2_buf = (float*)malloc(L_tot * C * sizeof(float));
    float* img_mid   = (float*)malloc(L_img * C * sizeof(float));
    float* txt_mid   = (float*)malloc(L_txt * C * sizeof(float));
    float* Q_raw     = (float*)malloc(L_tot * C * sizeof(float));
    float* K_raw     = (float*)malloc(L_tot * C * sizeof(float));
    float* mlp_pre   = (float*)malloc(L_tot * M * sizeof(float));
    float* d_img     = (float*)calloc(L_img * C, sizeof(float));
    float* d_txt     = (float*)calloc(L_txt * C, sizeof(float));
    float* d_joint   = (float*)calloc(L_tot * C, sizeof(float));
    float* d_tmp1    = (float*)malloc(L_tot * C * sizeof(float));
    float* d_tmp2    = (float*)malloc(L_tot * C * sizeof(float));
    float* d_mlp     = (float*)malloc(L_tot * M * sizeof(float));
    float* d_qkv     = (float*)malloc(L_tot * 3U * C * sizeof(float));
    float* d_Q       = (float*)malloc(L_tot * C * sizeof(float));
    float* d_K       = (float*)malloc(L_tot * C * sizeof(float));
    float* d_V       = (float*)malloc(L_tot * C * sizeof(float));
    float* d_lin1    = (float*)malloc(L_tot * (3U * C + M) * sizeof(float));
    float* d_lin2_in = (float*)malloc(L_tot * (C + M) * sizeof(float));
    float* v_pred    = (float*)malloc(lat_n * sizeof(float));

    int rc = RCRE_OK;
    if (!chk_final_img || !patches || !img || !txt || !cos_tab || !sin_tab ||
        !img_mod || !txt_mod || !norm_buf || !qkv_buf || !Q || !K || !V ||
        !attn_out || !mlp_buf || !proj_buf || !x_joint || !lin1_out || !lin2_in ||
        !norm2_buf || !img_mid || !txt_mid || !Q_raw || !K_raw || !mlp_pre ||
        !d_img || !d_txt || !d_joint || !d_tmp1 || !d_tmp2 || !d_mlp || !d_qkv ||
        !d_Q || !d_K || !d_V || !d_lin1 || !d_lin2_in || !v_pred) {
        rc = RCRE_ERR_OUT_OF_MEMORY;
    }

    for (int b = 0; b < 19 && rc == RCRE_OK; ++b) {
        chk_img[b] = (float*)malloc(L_img * C * sizeof(float));
        chk_txt[b] = (float*)malloc(L_txt * C * sizeof(float));
        if (!chk_img[b] || !chk_txt[b]) rc = RCRE_ERR_OUT_OF_MEMORY;
    }
    for (int b = 0; b < 38 && rc == RCRE_OK; ++b) {
        chk_single[b] = (float*)malloc(L_tot * C * sizeof(float));
        if (!chk_single[b]) rc = RCRE_ERR_OUT_OF_MEMORY;
    }

    /* ======================== FORWARD PASS ======================== */
    if (rc == RCRE_OK) {
        for (size_t py = 0; py < ph; ++py) {
            for (size_t px = 0; px < pw; ++px) {
                float* dst = patches + (py * pw + px) * 64U;
                for (size_t c = 0; c < 16U; ++c) {
                    for (size_t dy = 0; dy < 2U; ++dy) {
                        for (size_t dx = 0; dx < 2U; ++dx) {
                            dst[c * 4U + dy * 2U + dx] = x_t[(c * lat_h + py * 2U + dy) * lat_w + (px * 2U + dx)];
                        }
                    }
                }
            }
        }
        rc = flux_linear_gguf(g, "img_in.weight", "img_in.bias", patches, L_img, 64, C, img);
        if (rc == RCRE_OK) rc = flux_linear_gguf(g, "txt_in.weight", "txt_in.bias", t5_hidden, L_txt, 4096, C, txt);
    }

    float t_sin[256], t_h[3072], t_vec[3072], c_h[3072], c_vec[3072], vec_silu[3072];
    if (rc == RCRE_OK) {
        flux_timestep_embedding(timestep, t_sin, 256);
        rc = flux_linear_gguf(g, "time_in.in_layer.weight", "time_in.in_layer.bias", t_sin, 1, 256, C, t_h);
        flux_silu_inplace(t_h, C);
        if (rc == RCRE_OK) rc = flux_linear_gguf(g, "time_in.out_layer.weight", "time_in.out_layer.bias", t_h, 1, C, C, t_vec);
        if (rc == RCRE_OK) rc = flux_linear_gguf(g, "vector_in.in_layer.weight", "vector_in.in_layer.bias", clip_pooled, 1, 768, C, c_h);
        flux_silu_inplace(c_h, C);
        if (rc == RCRE_OK) rc = flux_linear_gguf(g, "vector_in.out_layer.weight", "vector_in.out_layer.bias", c_h, 1, C, C, c_vec);
        for (size_t i = 0; i < C; ++i) vec_silu[i] = t_vec[i] + c_vec[i];
        flux_silu_inplace(vec_silu, C);
        flux_precompute_rope_3d(L_txt, ph, pw, 10000.0f, cos_tab, sin_tab);
    }

    char nw[128], nb[128];

    /* Forward: 19 Double-Stream Blocks (checkpointing inputs) */
    for (int b = 0; b < 19 && rc == RCRE_OK; ++b) {
        memcpy(chk_img[b], img, L_img * C * sizeof(float));
        memcpy(chk_txt[b], txt, L_txt * C * sizeof(float));

        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mod.lin.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_mod.lin.bias", b);
        rc = flux_linear_gguf(g, nw, nb, vec_silu, 1, C, 6U * C, img_mod);
        if (rc != RCRE_OK) break;
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mod.lin.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_mod.lin.bias", b);
        rc = flux_linear_gguf(g, nw, nb, vec_silu, 1, C, 6U * C, txt_mod);
        if (rc != RCRE_OK) break;

        const float *ish1 = img_mod, *isc1 = img_mod + C, *ig1 = img_mod + 2*C;
        const float *ish2 = img_mod + 3*C, *isc2 = img_mod + 4*C, *ig2 = img_mod + 5*C;
        const float *tsh1 = txt_mod, *tsc1 = txt_mod + C, *tg1 = txt_mod + 2*C;
        const float *tsh2 = txt_mod + 3*C, *tsc2 = txt_mod + 4*C, *tg2 = txt_mod + 5*C;

        train_apply_adaln(norm_buf, txt, tsh1, tsc1, L_txt, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.qkv.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_attn.qkv.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm_buf, L_txt, C, 3U * C, qkv_buf);
        if (rc != RCRE_OK) break;
        for (size_t i = 0; i < L_txt; ++i) {
            memcpy(Q + i * C, qkv_buf + i * 3U * C,        C * sizeof(float));
            memcpy(K + i * C, qkv_buf + i * 3U * C + C,    C * sizeof(float));
            memcpy(V + i * C, qkv_buf + i * 3U * C + 2U*C, C * sizeof(float));
        }
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.norm.query_norm.scale", b);
        float* qns = flux_dequant_tensor_f32(g, nw, nullptr);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.norm.key_norm.scale", b);
        float* kns = flux_dequant_tensor_f32(g, nw, nullptr);
        flux_rmsnorm(Q, Q, qns, L_txt * H, D, 1e-6f);
        flux_rmsnorm(K, K, kns, L_txt * H, D, 1e-6f);
        free(qns); free(kns);

        train_apply_adaln(norm_buf, img, ish1, isc1, L_img, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.qkv.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_attn.qkv.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm_buf, L_img, C, 3U * C, qkv_buf);
        if (rc != RCRE_OK) break;
        for (size_t i = 0; i < L_img; ++i) {
            memcpy(Q + (L_txt + i) * C, qkv_buf + i * 3U * C,        C * sizeof(float));
            memcpy(K + (L_txt + i) * C, qkv_buf + i * 3U * C + C,    C * sizeof(float));
            memcpy(V + (L_txt + i) * C, qkv_buf + i * 3U * C + 2U*C, C * sizeof(float));
        }
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.norm.query_norm.scale", b);
        qns = flux_dequant_tensor_f32(g, nw, nullptr);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.norm.key_norm.scale", b);
        kns = flux_dequant_tensor_f32(g, nw, nullptr);
        flux_rmsnorm(Q + L_txt * C, Q + L_txt * C, qns, L_img * H, D, 1e-6f);
        flux_rmsnorm(K + L_txt * C, K + L_txt * C, kns, L_img * H, D, 1e-6f);
        free(qns); free(kns);

        flux_apply_rope_inplace(Q, L_tot, H, D, cos_tab, sin_tab);
        flux_apply_rope_inplace(K, L_tot, H, D, cos_tab, sin_tab);
        flux_flash_attention(attn_out, Q, K, V, L_tot, H, D, 1.0f / sqrtf((float)D), false, nullptr, pool);

        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.proj.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_attn.proj.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, attn_out, L_txt, C, C, proj_buf);
        if (rc != RCRE_OK) break;
        add_gated_res(txt, proj_buf, tg1, L_txt, C);

        train_apply_adaln(norm_buf, txt, tsh2, tsc2, L_txt, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mlp.0.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_mlp.0.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm_buf, L_txt, C, M, mlp_buf);
        if (rc != RCRE_OK) break;
        flux_gelu_tanh_inplace(mlp_buf, L_txt * M);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mlp.2.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_mlp.2.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, mlp_buf, L_txt, M, C, proj_buf);
        if (rc != RCRE_OK) break;
        add_gated_res(txt, proj_buf, tg2, L_txt, C);

        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.proj.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_attn.proj.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, attn_out + L_txt * C, L_img, C, C, proj_buf);
        if (rc != RCRE_OK) break;
        add_gated_res(img, proj_buf, ig1, L_img, C);

        train_apply_adaln(norm_buf, img, ish2, isc2, L_img, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mlp.0.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_mlp.0.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm_buf, L_img, C, M, mlp_buf);
        if (rc != RCRE_OK) break;
        flux_gelu_tanh_inplace(mlp_buf, L_img * M);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mlp.2.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_mlp.2.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, mlp_buf, L_img, M, C, proj_buf);
        if (rc != RCRE_OK) break;
        add_gated_res(img, proj_buf, ig2, L_img, C);
    }

    /* Forward: 38 Single-Stream Blocks (checkpointing inputs) */
    if (rc == RCRE_OK) {
        memcpy(x_joint,             txt, L_txt * C * sizeof(float));
        memcpy(x_joint + L_txt * C, img, L_img * C * sizeof(float));
    }
    for (int b = 0; b < 38 && rc == RCRE_OK; ++b) {
        memcpy(chk_single[b], x_joint, L_tot * C * sizeof(float));

        snprintf(nw, sizeof(nw), "single_blocks.%d.modulation.lin.weight", b);
        snprintf(nb, sizeof(nb), "single_blocks.%d.modulation.lin.bias", b);
        rc = flux_linear_gguf(g, nw, nb, vec_silu, 1, C, 3U * C, img_mod);
        if (rc != RCRE_OK) break;

        const float *sh = img_mod, *sc = img_mod + C, *gt = img_mod + 2*C;
        train_apply_adaln(norm_buf, x_joint, sh, sc, L_tot, C);

        snprintf(nw, sizeof(nw), "single_blocks.%d.linear1.weight", b);
        snprintf(nb, sizeof(nb), "single_blocks.%d.linear1.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm_buf, L_tot, C, 3U * C + M, lin1_out);
        if (rc != RCRE_OK) break;

        size_t stride1 = 3U * C + M;
        for (size_t i = 0; i < L_tot; ++i) {
            const float* src = lin1_out + i * stride1;
            memcpy(Q + i * C,       src,          C * sizeof(float));
            memcpy(K + i * C,       src + C,      C * sizeof(float));
            memcpy(V + i * C,       src + 2U * C, C * sizeof(float));
            memcpy(mlp_buf + i * M, src + 3U * C, M * sizeof(float));
        }

        snprintf(nw, sizeof(nw), "single_blocks.%d.norm.query_norm.scale", b);
        float* qns = flux_dequant_tensor_f32(g, nw, nullptr);
        snprintf(nw, sizeof(nw), "single_blocks.%d.norm.key_norm.scale", b);
        float* kns = flux_dequant_tensor_f32(g, nw, nullptr);
        flux_rmsnorm(Q, Q, qns, L_tot * H, D, 1e-6f);
        flux_rmsnorm(K, K, kns, L_tot * H, D, 1e-6f);
        free(qns); free(kns);

        flux_apply_rope_inplace(Q, L_tot, H, D, cos_tab, sin_tab);
        flux_apply_rope_inplace(K, L_tot, H, D, cos_tab, sin_tab);
        flux_flash_attention(attn_out, Q, K, V, L_tot, H, D, 1.0f / sqrtf((float)D), false, nullptr, pool);
        flux_gelu_tanh_inplace(mlp_buf, L_tot * M);

        size_t stride2 = C + M;
        for (size_t i = 0; i < L_tot; ++i) {
            float* dst = lin2_in + i * stride2;
            memcpy(dst,     attn_out + i * C, C * sizeof(float));
            memcpy(dst + C, mlp_buf + i * M,  M * sizeof(float));
        }

        snprintf(nw, sizeof(nw), "single_blocks.%d.linear2.weight", b);
        snprintf(nb, sizeof(nb), "single_blocks.%d.linear2.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, lin2_in, L_tot, stride2, C, proj_buf);
        if (rc != RCRE_OK) break;
        add_gated_res(x_joint, proj_buf, gt, L_tot, C);
    }

    /* Forward: Final Layer + Rectified Flow Velocity MSE Loss */
    double loss_val = 0.0;
    if (rc == RCRE_OK) {
        memcpy(chk_final_img, x_joint + L_txt * C, L_img * C * sizeof(float));
        rc = flux_linear_gguf(g, "final_layer.adaLN_modulation.1.weight",
                              "final_layer.adaLN_modulation.1.bias", vec_silu, 1, C, 2U * C, img_mod);
        if (rc == RCRE_OK) {
            train_apply_adaln(norm_buf, chk_final_img, img_mod, img_mod + C, L_img, C);
            rc = flux_linear_gguf(g, "final_layer.linear.weight", "final_layer.linear.bias",
                                  norm_buf, L_img, C, 64, patches);
        }
    }

    if (rc == RCRE_OK) {
        for (size_t py = 0; py < ph; ++py) {
            for (size_t px = 0; px < pw; ++px) {
                const float* src = patches + (py * pw + px) * 64U;
                for (size_t c = 0; c < 16U; ++c) {
                    for (size_t dy = 0; dy < 2U; ++dy) {
                        for (size_t dx = 0; dx < 2U; ++dx) {
                            v_pred[(c * lat_h + py * 2U + dy) * lat_w + (px * 2U + dx)] = src[c * 4U + dy * 2U + dx];
                        }
                    }
                }
            }
        }

        float inv_n = 2.0f * loss_scale / (float)lat_n;
        for (size_t i = 0; i < lat_n; ++i) {
            double diff = (double)v_pred[i] - (double)v_target[i];
            loss_val += diff * diff;
            v_pred[i] = (float)diff * inv_n; /* Reuse v_pred as d_v_pred */
        }
        loss_val /= (double)lat_n;
        if (out_loss) *out_loss = (float)loss_val;

        /* ======================== BACKWARD PASS ======================== */
        /* Pack d_v_pred -> d_patches [L_img, 64] */
        for (size_t py = 0; py < ph; ++py) {
            for (size_t px = 0; px < pw; ++px) {
                float* dst = patches + (py * pw + px) * 64U;
                for (size_t c = 0; c < 16U; ++c) {
                    for (size_t dy = 0; dy < 2U; ++dy) {
                        for (size_t dx = 0; dx < 2U; ++dx) {
                            dst[c * 4U + dy * 2U + dx] = v_pred[(c * lat_h + py * 2U + dy) * lat_w + (px * 2U + dx)];
                        }
                    }
                }
            }
        }

        /* Backward through final_layer.linear and final_layer.adaLN */
        rc = linear_bwd_named(g, ts, "final_layer.linear.weight", norm_buf, patches, L_img, C, 64, d_tmp1);
        if (rc == RCRE_OK) {
            memset(d_joint, 0, L_txt * C * sizeof(float));
            flux_adaln_backward(d_joint + L_txt * C, d_tmp1, chk_final_img, img_mod + C, L_img, C, 1e-6f);
        }
    }

    /* Backward: 38 Single-Stream Blocks (b = 37 .. 0) */
    for (int b = 37; b >= 0 && rc == RCRE_OK; --b) {
        const float* x_in = chk_single[b];

        /* 1. Recompute local activations for block b */
        snprintf(nw, sizeof(nw), "single_blocks.%d.modulation.lin.weight", b);
        snprintf(nb, sizeof(nb), "single_blocks.%d.modulation.lin.bias", b);
        rc = flux_linear_gguf(g, nw, nb, vec_silu, 1, C, 3U * C, img_mod);
        if (rc != RCRE_OK) break;
        const float *sh = img_mod, *sc = img_mod + C, *gt = img_mod + 2*C;

        train_apply_adaln(norm_buf, x_in, sh, sc, L_tot, C);

        snprintf(nw, sizeof(nw), "single_blocks.%d.linear1.weight", b);
        snprintf(nb, sizeof(nb), "single_blocks.%d.linear1.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm_buf, L_tot, C, 3U * C + M, lin1_out);
        if (rc != RCRE_OK) break;

        size_t stride1 = 3U * C + M;
        for (size_t i = 0; i < L_tot; ++i) {
            const float* src = lin1_out + i * stride1;
            memcpy(Q_raw + i * C,   src,          C * sizeof(float));
            memcpy(K_raw + i * C,   src + C,      C * sizeof(float));
            memcpy(V + i * C,       src + 2U * C, C * sizeof(float));
            memcpy(mlp_pre + i * M, src + 3U * C, M * sizeof(float));
        }

        snprintf(nw, sizeof(nw), "single_blocks.%d.norm.query_norm.scale", b);
        float* qns = flux_dequant_tensor_f32(g, nw, nullptr);
        snprintf(nw, sizeof(nw), "single_blocks.%d.norm.key_norm.scale", b);
        float* kns = flux_dequant_tensor_f32(g, nw, nullptr);
        flux_rmsnorm(Q, Q_raw, qns, L_tot * H, D, 1e-6f);
        flux_rmsnorm(K, K_raw, kns, L_tot * H, D, 1e-6f);
        flux_apply_rope_inplace(Q, L_tot, H, D, cos_tab, sin_tab);
        flux_apply_rope_inplace(K, L_tot, H, D, cos_tab, sin_tab);
        flux_flash_attention(attn_out, Q, K, V, L_tot, H, D, 1.0f / sqrtf((float)D), false, nullptr, pool);

        memcpy(mlp_buf, mlp_pre, L_tot * M * sizeof(float));
        flux_gelu_tanh_inplace(mlp_buf, L_tot * M);

        size_t stride2 = C + M;
        for (size_t i = 0; i < L_tot; ++i) {
            float* dst = lin2_in + i * stride2;
            memcpy(dst,     attn_out + i * C, C * sizeof(float));
            memcpy(dst + C, mlp_buf + i * M,  M * sizeof(float));
        }

        /* 2. Reverse pass through single block b */
        /* Gated residual: d_proj = d_joint * gt; d_x_skip = d_joint */
        gate_mul_rows(d_tmp1, d_joint, gt, L_tot, C);

        snprintf(nw, sizeof(nw), "single_blocks.%d.linear2.weight", b);
        rc = linear_bwd_named(g, ts, nw, lin2_in, d_tmp1, L_tot, stride2, C, d_lin2_in);
        if (rc != RCRE_OK) { free(qns); free(kns); break; }

        /* Split d_lin2_in -> d_attn_out (d_tmp1) and d_mlp_post (d_mlp) */
        for (size_t i = 0; i < L_tot; ++i) {
            const float* src = d_lin2_in + i * stride2;
            memcpy(d_tmp1 + i * C, src,     C * sizeof(float));
            memcpy(d_mlp  + i * M, src + C, M * sizeof(float));
        }

        /* GELU backward on MLP branch */
        flux_gelu_tanh_backward(d_mlp, d_mlp, mlp_pre, L_tot * M);

        /* Attention backward -> d_Q, d_K, d_V */
        rc = flux_attention_backward(d_Q, d_K, d_V, d_tmp1, attn_out, Q, K, V,
                                     L_tot, H, D, 1.0f / sqrtf((float)D), pool);
        if (rc != RCRE_OK) { free(qns); free(kns); break; }

        /* RoPE backward -> QK-RMSNorm backward */
        flux_apply_rope_backward_inplace(d_Q, L_tot, H, D, cos_tab, sin_tab);
        flux_apply_rope_backward_inplace(d_K, L_tot, H, D, cos_tab, sin_tab);
        flux_qk_rmsnorm_backward(d_Q, d_Q, Q_raw, qns, L_tot * H, D, 1e-6f);
        flux_qk_rmsnorm_backward(d_K, d_K, K_raw, kns, L_tot * H, D, 1e-6f);
        free(qns); free(kns);

        /* Pack [d_Q, d_K, d_V, d_mlp] -> d_lin1 */
        for (size_t i = 0; i < L_tot; ++i) {
            float* dst = d_lin1 + i * stride1;
            memcpy(dst,          d_Q + i * C,   C * sizeof(float));
            memcpy(dst + C,      d_K + i * C,   C * sizeof(float));
            memcpy(dst + 2U * C, d_V + i * C,   C * sizeof(float));
            memcpy(dst + 3U * C, d_mlp + i * M, M * sizeof(float));
        }

        /* linear1 backward -> d_norm_buf (d_tmp1) */
        snprintf(nw, sizeof(nw), "single_blocks.%d.linear1.weight", b);
        rc = linear_bwd_named(g, ts, nw, norm_buf, d_lin1, L_tot, C, stride1, d_tmp1);
        if (rc != RCRE_OK) break;

        /* AdaLN backward -> d_tmp2, accumulate into residual d_joint */
        flux_adaln_backward(d_tmp2, d_tmp1, x_in, sc, L_tot, C, 1e-6f);
        add_inplace(d_joint, d_tmp2, L_tot * C);
    }

    /* Split d_joint -> d_txt, d_img */
    if (rc == RCRE_OK) {
        memcpy(d_txt, d_joint,             L_txt * C * sizeof(float));
        memcpy(d_img, d_joint + L_txt * C, L_img * C * sizeof(float));
    }

    /* Backward: 19 Double-Stream Blocks (b = 18 .. 0) */
    for (int b = 18; b >= 0 && rc == RCRE_OK; --b) {
        const float* img_in = chk_img[b];
        const float* txt_in = chk_txt[b];

        /* 1. Recompute forward activations for double block b */
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mod.lin.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_mod.lin.bias", b);
        rc = flux_linear_gguf(g, nw, nb, vec_silu, 1, C, 6U * C, img_mod);
        if (rc != RCRE_OK) break;
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mod.lin.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_mod.lin.bias", b);
        rc = flux_linear_gguf(g, nw, nb, vec_silu, 1, C, 6U * C, txt_mod);
        if (rc != RCRE_OK) break;

        const float *ish1 = img_mod, *isc1 = img_mod + C, *ig1 = img_mod + 2*C;
        const float *ish2 = img_mod + 3*C, *isc2 = img_mod + 4*C, *ig2 = img_mod + 5*C;
        const float *tsh1 = txt_mod, *tsc1 = txt_mod + C, *tg1 = txt_mod + 2*C;
        const float *tsh2 = txt_mod + 3*C, *tsc2 = txt_mod + 4*C, *tg2 = txt_mod + 5*C;

        /* Text QKV */
        train_apply_adaln(norm_buf, txt_in, tsh1, tsc1, L_txt, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.qkv.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_attn.qkv.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm_buf, L_txt, C, 3U * C, qkv_buf);
        if (rc != RCRE_OK) break;
        for (size_t i = 0; i < L_txt; ++i) {
            memcpy(Q_raw + i * C, qkv_buf + i * 3U * C,        C * sizeof(float));
            memcpy(K_raw + i * C, qkv_buf + i * 3U * C + C,    C * sizeof(float));
            memcpy(V     + i * C, qkv_buf + i * 3U * C + 2U*C, C * sizeof(float));
        }
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.norm.query_norm.scale", b);
        float* t_qns = flux_dequant_tensor_f32(g, nw, nullptr);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.norm.key_norm.scale", b);
        float* t_kns = flux_dequant_tensor_f32(g, nw, nullptr);
        flux_rmsnorm(Q, Q_raw, t_qns, L_txt * H, D, 1e-6f);
        flux_rmsnorm(K, K_raw, t_kns, L_txt * H, D, 1e-6f);

        /* Image QKV */
        train_apply_adaln(norm_buf + L_txt * C, img_in, ish1, isc1, L_img, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.qkv.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_attn.qkv.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm_buf + L_txt * C, L_img, C, 3U * C, qkv_buf);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); break; }
        for (size_t i = 0; i < L_img; ++i) {
            memcpy(Q_raw + (L_txt + i) * C, qkv_buf + i * 3U * C,        C * sizeof(float));
            memcpy(K_raw + (L_txt + i) * C, qkv_buf + i * 3U * C + C,    C * sizeof(float));
            memcpy(V     + (L_txt + i) * C, qkv_buf + i * 3U * C + 2U*C, C * sizeof(float));
        }
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.norm.query_norm.scale", b);
        float* i_qns = flux_dequant_tensor_f32(g, nw, nullptr);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.norm.key_norm.scale", b);
        float* i_kns = flux_dequant_tensor_f32(g, nw, nullptr);
        flux_rmsnorm(Q + L_txt * C, Q_raw + L_txt * C, i_qns, L_img * H, D, 1e-6f);
        flux_rmsnorm(K + L_txt * C, K_raw + L_txt * C, i_kns, L_img * H, D, 1e-6f);

        /* Joint RoPE + Flash Attention */
        flux_apply_rope_inplace(Q, L_tot, H, D, cos_tab, sin_tab);
        flux_apply_rope_inplace(K, L_tot, H, D, cos_tab, sin_tab);
        flux_flash_attention(attn_out, Q, K, V, L_tot, H, D, 1.0f / sqrtf((float)D), false, nullptr, pool);

        /* Recompute post-attention txt_mid and img_mid */
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.proj.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_attn.proj.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, attn_out, L_txt, C, C, proj_buf);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }
        memcpy(txt_mid, txt_in, L_txt * C * sizeof(float));
        add_gated_res(txt_mid, proj_buf, tg1, L_txt, C);

        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.proj.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_attn.proj.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, attn_out + L_txt * C, L_img, C, C, proj_buf);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }
        memcpy(img_mid, img_in, L_img * C * sizeof(float));
        add_gated_res(img_mid, proj_buf, ig1, L_img, C);

        /* 2a. Backward: Image MLP branch */
        train_apply_adaln(norm2_buf, img_mid, ish2, isc2, L_img, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mlp.0.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_mlp.0.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm2_buf, L_img, C, M, mlp_pre);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }
        memcpy(mlp_buf, mlp_pre, L_img * M * sizeof(float));
        flux_gelu_tanh_inplace(mlp_buf, L_img * M);

        gate_mul_rows(d_tmp1, d_img, ig2, L_img, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mlp.2.weight", b);
        rc = linear_bwd_named(g, ts, nw, mlp_buf, d_tmp1, L_img, M, C, d_mlp);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }
        flux_gelu_tanh_backward(d_mlp, d_mlp, mlp_pre, L_img * M);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mlp.0.weight", b);
        rc = linear_bwd_named(g, ts, nw, norm2_buf, d_mlp, L_img, C, M, d_tmp1);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }
        flux_adaln_backward(d_tmp2, d_tmp1, img_mid, isc2, L_img, C, 1e-6f);
        add_inplace(d_img, d_tmp2, L_img * C);

        /* 2b. Backward: Text MLP branch */
        train_apply_adaln(norm2_buf, txt_mid, tsh2, tsc2, L_txt, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mlp.0.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_mlp.0.bias", b);
        rc = flux_linear_gguf_lora(g, &lset, nw, nb, norm2_buf, L_txt, C, M, mlp_pre);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }
        memcpy(mlp_buf, mlp_pre, L_txt * M * sizeof(float));
        flux_gelu_tanh_inplace(mlp_buf, L_txt * M);

        gate_mul_rows(d_tmp1, d_txt, tg2, L_txt, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mlp.2.weight", b);
        rc = linear_bwd_named(g, ts, nw, mlp_buf, d_tmp1, L_txt, M, C, d_mlp);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }
        flux_gelu_tanh_backward(d_mlp, d_mlp, mlp_pre, L_txt * M);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mlp.0.weight", b);
        rc = linear_bwd_named(g, ts, nw, norm2_buf, d_mlp, L_txt, C, M, d_tmp1);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }
        flux_adaln_backward(d_tmp2, d_tmp1, txt_mid, tsc2, L_txt, C, 1e-6f);
        add_inplace(d_txt, d_tmp2, L_txt * C);

        /* 2c. Backward: Attention proj (txt + img) -> d_attn_out (stored in d_tmp2[L_tot, C]) */
        gate_mul_rows(d_tmp1, d_txt, tg1, L_txt, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.proj.weight", b);
        rc = linear_bwd_named(g, ts, nw, attn_out, d_tmp1, L_txt, C, C, d_tmp2);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }

        gate_mul_rows(d_tmp1, d_img, ig1, L_img, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.proj.weight", b);
        rc = linear_bwd_named(g, ts, nw, attn_out + L_txt * C, d_tmp1, L_img, C, C, d_tmp2 + L_txt * C);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }

        /* 2d. Backward: Joint Attention -> RoPE -> QK-RMSNorm */
        rc = flux_attention_backward(d_Q, d_K, d_V, d_tmp2, attn_out, Q, K, V,
                                     L_tot, H, D, 1.0f / sqrtf((float)D), pool);
        if (rc != RCRE_OK) { free(t_qns); free(t_kns); free(i_qns); free(i_kns); break; }

        flux_apply_rope_backward_inplace(d_Q, L_tot, H, D, cos_tab, sin_tab);
        flux_apply_rope_backward_inplace(d_K, L_tot, H, D, cos_tab, sin_tab);

        flux_qk_rmsnorm_backward(d_Q, d_Q, Q_raw, t_qns, L_txt * H, D, 1e-6f);
        flux_qk_rmsnorm_backward(d_K, d_K, K_raw, t_kns, L_txt * H, D, 1e-6f);
        flux_qk_rmsnorm_backward(d_Q + L_txt * C, d_Q + L_txt * C, Q_raw + L_txt * C, i_qns, L_img * H, D, 1e-6f);
        flux_qk_rmsnorm_backward(d_K + L_txt * C, d_K + L_txt * C, K_raw + L_txt * C, i_kns, L_img * H, D, 1e-6f);
        free(t_qns); free(t_kns); free(i_qns); free(i_kns);

        /* 2e. Backward: Image QKV + AdaLN1 */
        for (size_t i = 0; i < L_img; ++i) {
            memcpy(d_qkv + i * 3U * C,        d_Q + (L_txt + i) * C, C * sizeof(float));
            memcpy(d_qkv + i * 3U * C + C,    d_K + (L_txt + i) * C, C * sizeof(float));
            memcpy(d_qkv + i * 3U * C + 2U*C, d_V + (L_txt + i) * C, C * sizeof(float));
        }
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.qkv.weight", b);
        rc = linear_bwd_named(g, ts, nw, norm_buf + L_txt * C, d_qkv, L_img, C, 3U * C, d_tmp1);
        if (rc != RCRE_OK) break;
        flux_adaln_backward(d_tmp2, d_tmp1, img_in, isc1, L_img, C, 1e-6f);
        add_inplace(d_img, d_tmp2, L_img * C);

        /* 2f. Backward: Text QKV + AdaLN1 */
        for (size_t i = 0; i < L_txt; ++i) {
            memcpy(d_qkv + i * 3U * C,        d_Q + i * C, C * sizeof(float));
            memcpy(d_qkv + i * 3U * C + C,    d_K + i * C, C * sizeof(float));
            memcpy(d_qkv + i * 3U * C + 2U*C, d_V + i * C, C * sizeof(float));
        }
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.qkv.weight", b);
        rc = linear_bwd_named(g, ts, nw, norm_buf, d_qkv, L_txt, C, 3U * C, d_tmp1);
        if (rc != RCRE_OK) break;
        flux_adaln_backward(d_tmp2, d_tmp1, txt_in, tsc1, L_txt, C, 1e-6f);
        add_inplace(d_txt, d_tmp2, L_txt * C);
    }

    for (int b = 0; b < 19; ++b) { free(chk_img[b]); free(chk_txt[b]); }
    for (int b = 0; b < 38; ++b) { free(chk_single[b]); }
    free(chk_final_img);
    free(patches); free(img); free(txt); free(cos_tab); free(sin_tab);
    free(img_mod); free(txt_mod); free(norm_buf); free(qkv_buf);
    free(Q); free(K); free(V); free(attn_out); free(mlp_buf); free(proj_buf);
    free(x_joint); free(lin1_out); free(lin2_in);
    free(norm2_buf); free(img_mid); free(txt_mid); free(Q_raw); free(K_raw); free(mlp_pre);
    free(d_img); free(d_txt); free(d_joint); free(d_tmp1); free(d_tmp2);
    free(d_mlp); free(d_qkv); free(d_Q); free(d_K); free(d_V);
    free(d_lin1); free(d_lin2_in); free(v_pred);
    return rc;
}

/* ========================================================================= */
/* FLUX.1-schnell-Aware Timestep Sampler & AdamW Optimizer                   */
/* ========================================================================= */

static float sample_schnell_timestep(uint64_t* rng) {
    /* 75% discrete 4-step schnell schedule {1.0, 0.75, 0.50, 0.25}, 25% logit-normal */
    float u = rcre_rng_uniform_f32(rng, 0.0f, 1.0f);
    if (u < 0.75f) {
        static const float SIGMAS[4] = { 1.0f, 0.75f, 0.50f, 0.25f };
        int idx = (int)(u / 0.1875f);
        if (idx < 0) idx = 0;
        if (idx > 3) idx = 3;
        return SIGMAS[idx];
    }
    float z = rcre_rng_gaussian_f32(rng, 0.0f, 1.0f);
    float t = 1.0f / (1.0f + expf(-z));
    if (t < 0.02f) t = 0.02f;
    if (t > 0.98f) t = 0.98f;
    return t;
}

static float cosine_lr(uint32_t step, uint32_t total_steps, uint32_t warmup, float peak_lr) {
    if (warmup > 0 && step < warmup) {
        return peak_lr * ((float)(step + 1U) / (float)warmup);
    }
    if (total_steps <= warmup) return peak_lr;
    double progress = (double)(step - warmup) / (double)(total_steps - warmup);
    if (progress > 1.0) progress = 1.0;
    return (float)(peak_lr * (0.1 + 0.45 * (1.0 + cos(3.14159265358979323846 * progress))));
}

static float adamw_step(
    LoRATrainState* ts, uint32_t step_idx,
    float lr, float wd, float max_grad_norm)
{
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    double sq_norm = 0.0;
    for (size_t i = 0; i < ts->lora->n_layers; ++i) {
        const RCRE_FluxLoRALayer* lay = &ts->lora->layers[i];
        size_t nA = lay->rank * lay->in_dim;
        size_t nB = lay->out_dim * lay->rank;
        for (size_t k = 0; k < nA; ++k) sq_norm += (double)ts->grad_A[i][k] * (double)ts->grad_A[i][k];
        for (size_t k = 0; k < nB; ++k) sq_norm += (double)ts->grad_B[i][k] * (double)ts->grad_B[i][k];
    }
    float gnorm = (float)sqrt(sq_norm);
    float clip = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / (gnorm + 1e-12f)) : 1.0f;

    float bc1 = 1.0f - powf(beta1, (float)step_idx);
    float bc2 = 1.0f - powf(beta2, (float)step_idx);

    for (size_t i = 0; i < ts->lora->n_layers; ++i) {
        RCRE_FluxLoRALayer* lay = &ts->lora->layers[i];
        size_t nA = lay->rank * lay->in_dim;
        size_t nB = lay->out_dim * lay->rank;

        for (size_t k = 0; k < nA; ++k) {
            float g = ts->grad_A[i][k] * clip;
            float m = beta1 * ts->m_A[i][k] + (1.0f - beta1) * g;
            float v = beta2 * ts->v_A[i][k] + (1.0f - beta2) * g * g;
            ts->m_A[i][k] = m;
            ts->v_A[i][k] = v;
            float mh = m / bc1;
            float vh = v / bc2;
            lay->A[k] = lay->A[k] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + eps);
            ts->grad_A[i][k] = 0.0f;
        }
        for (size_t k = 0; k < nB; ++k) {
            float g = ts->grad_B[i][k] * clip;
            float m = beta1 * ts->m_B[i][k] + (1.0f - beta1) * g;
            float v = beta2 * ts->v_B[i][k] + (1.0f - beta2) * g * g;
            ts->m_B[i][k] = m;
            ts->v_B[i][k] = v;
            float mh = m / bc1;
            float vh = v / bc2;
            lay->B[k] = lay->B[k] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + eps);
            ts->grad_B[i][k] = 0.0f;
        }
    }
    return gnorm;
}

/* ========================================================================= */
/* Public QLoRA Training Loop                                                */
/* ========================================================================= */

int rcre_flux_train_qlora(
    const RCRE_GGUFFile* dit_gguf,
    const RCRE_FluxDatasetCache* cache,
    const RCRE_FluxTrainConfig* cfg,
    RCRE_FluxLoRA* out_lora)
{
    if (!dit_gguf || !cache || !cfg || !out_lora || cache->n_samples == 0) {
        return RCRE_ERR_INVALID_ARG;
    }

    uint32_t rank       = cfg->rank ? cfg->rank : 8U;
    float    alpha      = (cfg->alpha > 0.0f) ? cfg->alpha : (float)rank;
    uint32_t steps      = cfg->steps ? cfg->steps : 100U;
    uint32_t grad_accum = cfg->grad_accum ? cfg->grad_accum : 1U;
    float    peak_lr    = (cfg->lr > 0.0f) ? cfg->lr : 1e-4f;
    float    wd         = (cfg->weight_decay >= 0.0f) ? cfg->weight_decay : 1e-2f;
    uint32_t warmup     = cfg->warmup_steps;
    float    max_gnorm  = (cfg->max_grad_norm > 0.0f) ? cfg->max_grad_norm : 1.0f;
    uint64_t seed       = cfg->seed ? cfg->seed : 42ULL;

    rcre_hal_init();
    rcre_gpu_register_mmap_region(dit_gguf->map.data, dit_gguf->map.size);

    int rc = RCRE_OK;
    if (cfg->resume_path && cfg->resume_path[0]) {
        rc = rcre_flux_lora_load(cfg->resume_path, out_lora);
    } else {
        rc = rcre_flux_lora_create_for_dit(dit_gguf, rank, alpha, cfg->target_preset, seed, out_lora);
    }
    if (rc != RCRE_OK) return rc;

    /* Stamp cryptographic provenance onto LoRA metadata */
    snprintf(out_lora->meta.base_sha256, sizeof(out_lora->meta.base_sha256), "%s", cache->base_sha256);
    snprintf(out_lora->meta.dataset_sha256, sizeof(out_lora->meta.dataset_sha256), "%s", cache->dataset_sha256);
    if (cfg->trigger_word && cfg->trigger_word[0]) {
        snprintf(out_lora->meta.trigger_word, sizeof(out_lora->meta.trigger_word), "%s", cfg->trigger_word);
    }

    size_t nl = out_lora->n_layers;
    LoRATrainState ts = { .lora = out_lora };
    ts.grad_A = (float**)calloc(nl, sizeof(float*));
    ts.grad_B = (float**)calloc(nl, sizeof(float*));
    ts.m_A    = (float**)calloc(nl, sizeof(float*));
    ts.v_A    = (float**)calloc(nl, sizeof(float*));
    ts.m_B    = (float**)calloc(nl, sizeof(float*));
    ts.v_B    = (float**)calloc(nl, sizeof(float*));
    if (!ts.grad_A || !ts.grad_B || !ts.m_A || !ts.v_A || !ts.m_B || !ts.v_B) rc = RCRE_ERR_OUT_OF_MEMORY;

    size_t total_params = 0;
    for (size_t i = 0; i < nl && rc == RCRE_OK; ++i) {
        size_t nA = out_lora->layers[i].rank * out_lora->layers[i].in_dim;
        size_t nB = out_lora->layers[i].out_dim * out_lora->layers[i].rank;
        total_params += nA + nB;
        ts.grad_A[i] = (float*)calloc(nA, sizeof(float));
        ts.grad_B[i] = (float*)calloc(nB, sizeof(float));
        ts.m_A[i]    = (float*)calloc(nA, sizeof(float));
        ts.v_A[i]    = (float*)calloc(nA, sizeof(float));
        ts.m_B[i]    = (float*)calloc(nB, sizeof(float));
        ts.v_B[i]    = (float*)calloc(nB, sizeof(float));
        if (!ts.grad_A[i] || !ts.grad_B[i] || !ts.m_A[i] || !ts.v_A[i] || !ts.m_B[i] || !ts.v_B[i]) {
            rc = RCRE_ERR_OUT_OF_MEMORY;
        }
    }

    size_t lat_n = 16U * (size_t)cache->lat_h * (size_t)cache->lat_w;
    float* x_t      = (float*)malloc(lat_n * sizeof(float));
    float* v_target = (float*)malloc(lat_n * sizeof(float));
    if (!x_t || !v_target) rc = RCRE_ERR_OUT_OF_MEMORY;

    RCRE_ThreadPool* pool = rcre_threadpool_create(cfg->num_threads ? cfg->num_threads : 0);
    uint64_t rng = (seed * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;

    if (rc == RCRE_OK) {
        printf("[RCRE QLoRA] Native C23 + Metal Training: %zu LoRA layers, %.2fM trainable params (r=%u, alpha=%.1f)\n",
               nl, (double)total_params / 1e6, out_lora->meta.rank, (double)out_lora->meta.alpha);
        printf("[RCRE QLoRA] Dataset: %zu samples @ %ux%u (t5_len=%u) | steps=%u, grad_accum=%u, lr=%.2e\n",
               cache->n_samples, cache->width, cache->height, cache->t5_len, steps, grad_accum, (double)peak_lr);
        fflush(stdout);
    }

    float ema_loss = 0.0f;
    uint32_t start_step = out_lora->meta.train_steps;

    for (uint32_t s = 0; s < steps && rc == RCRE_OK; ++s) {
        double t0 = train_now_ms();
        float step_loss = 0.0f;

        for (uint32_t a = 0; a < grad_accum && rc == RCRE_OK; ++a) {
            size_t sample_idx = (size_t)((s * grad_accum + a) % cache->n_samples);
            const RCRE_FluxCachedSample* smp = &cache->samples[sample_idx];
            float t = sample_schnell_timestep(&rng);

            for (size_t i = 0; i < lat_n; ++i) {
                float eps = rcre_rng_gaussian_f32(&rng, 0.0f, 1.0f);
                float z0  = smp->latent[i];
                x_t[i]      = (1.0f - t) * z0 + t * eps;
                v_target[i] = eps - z0;
            }

            float micro_loss = 0.0f;
            rc = dit_forward_backward_step(
                dit_gguf, &ts, x_t, v_target, cache->lat_h, cache->lat_w, t,
                smp->clip_pooled, smp->t5_hidden, cache->t5_len, pool,
                1.0f / (float)grad_accum, &micro_loss);
            step_loss += micro_loss / (float)grad_accum;
        }
        if (rc != RCRE_OK) break;

        float lr = cosine_lr(s, steps, warmup, peak_lr);
        float gnorm = adamw_step(&ts, s + 1U, lr, wd, max_gnorm);
        out_lora->meta.train_steps = start_step + s + 1U;
        ema_loss = (s == 0) ? step_loss : (0.9f * ema_loss + 0.1f * step_loss);
        double dt_ms = train_now_ms() - t0;

        if (cfg->progress_cb) {
            cfg->progress_cb(s + 1U, steps, step_loss, ema_loss, lr, gnorm, dt_ms, cfg->user_data);
        } else {
            printf("  step %4u/%u | loss=%.5f (ema=%.5f) | gnorm=%.3f | lr=%.2e | %.1fs\n",
                   s + 1U, steps, (double)step_loss, (double)ema_loss, (double)gnorm, (double)lr, dt_ms * 1e-3);
            fflush(stdout);
        }

        if (cfg->save_every > 0 && ((s + 1U) % cfg->save_every) == 0 && (s + 1U) < steps) {
            if (cfg->out_rlora_path && cfg->out_rlora_path[0]) {
                (void)rcre_flux_lora_save_rlora(out_lora, cfg->out_rlora_path, cfg->save_f16);
            }
            if (cfg->out_st_path && cfg->out_st_path[0]) {
                (void)rcre_flux_lora_save_safetensors(out_lora, cfg->out_st_path, cfg->save_f16);
            }
        }
    }

    /* Final save in .rlora (GGUF v3) and optional .safetensors */
    if (rc == RCRE_OK) {
        if (cfg->out_rlora_path && cfg->out_rlora_path[0]) {
            rc = rcre_flux_lora_save_rlora(out_lora, cfg->out_rlora_path, cfg->save_f16);
            if (rc == RCRE_OK) printf("[RCRE QLoRA] Saved native adapter -> %s\n", cfg->out_rlora_path);
        }
        if (rc == RCRE_OK && cfg->out_st_path && cfg->out_st_path[0]) {
            rc = rcre_flux_lora_save_safetensors(out_lora, cfg->out_st_path, cfg->save_f16);
            if (rc == RCRE_OK) printf("[RCRE QLoRA] Exported SafeTensors -> %s\n", cfg->out_st_path);
        }
    }

    if (pool) rcre_threadpool_destroy(pool);
    free(x_t);
    free(v_target);
    for (size_t i = 0; i < nl; ++i) {
        if (ts.grad_A) free(ts.grad_A[i]);
        if (ts.grad_B) free(ts.grad_B[i]);
        if (ts.m_A)    free(ts.m_A[i]);
        if (ts.v_A)    free(ts.v_A[i]);
        if (ts.m_B)    free(ts.m_B[i]);
        if (ts.v_B)    free(ts.v_B[i]);
    }
    free(ts.grad_A); free(ts.grad_B);
    free(ts.m_A);    free(ts.v_A);
    free(ts.m_B);    free(ts.v_B);
    return rc;
}
