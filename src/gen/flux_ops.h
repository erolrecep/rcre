/**
 * @file flux_ops.h
 * @brief Internal High-Performance Inference Kernels for RCRE FLUX.1-schnell Engine.
 */

#ifndef RCRE_FLUX_OPS_H
#define RCRE_FLUX_OPS_H

#include "rcre_flux.h"
#include "extras/rcre_gpu.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/* GGUF tensor lookup + F32 vector/weight helpers */
const RCRE_GGUFTensorInfo* flux_require_tensor(const RCRE_GGUFFile* g, const char* name);
float* flux_dequant_tensor_f32(const RCRE_GGUFFile* g, const char* name, size_t* out_numel);
void   flux_dequant_row_f32(const RCRE_GGUFFile* g, const RCRE_GGUFTensorInfo* ti, size_t row, float* dst);

/**
 * Quantized linear projection Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]
 * Looks up weight `w_name` (GGML dims [K, N]) and optional bias `b_name` ([N]).
 * Dispatches to Apple Metal MPS (16+ TFLOPS) when available, else CPU HAL.
 */
int flux_linear_gguf(
    const RCRE_GGUFFile* g,
    const char* w_name,
    const char* b_name, /* may be NULL */
    const float* X,
    size_t M, size_t K, size_t N,
    float* Y
);

/**
 * Quantized linear projection + optional Multi-LoRA additive delta:
 *   Y = X @ W_base^T + bias + sum_k scale_k * (alpha_k/r_k) * ((X @ A_k^T) @ B_k^T).
 */
int flux_linear_gguf_lora(
    const RCRE_GGUFFile* g,
    const RCRE_FluxLoRASet* loras,
    const char* w_name,
    const char* b_name,
    const float* X,
    size_t M, size_t K, size_t N,
    float* Y
);

/**
 * 2D Convolution (CHW) via im2col + Metal/HAL GEMM:
 *   in[C_in, H, W] * W[C_out, C_in, kH, kW] + bias[C_out] -> out[C_out, H, W] (stride=1, pad=k/2).
 */
int flux_conv2d_chw_f32(
    const float* in, size_t C_in, size_t H, size_t W,
    const float* weight, const float* bias,
    size_t C_out, size_t ksize,
    float* out
);

/**
 * 2D Stride-2 3x3 Convolution with FLUX VAE asymmetric padding (0, 1, 0, 1):
 *   in[C_in, H, W] (H, W even) * W[C_out, C_in, 3, 3] + bias -> out[C_out, H/2, W/2].
 */
int flux_conv2d_chw_s2_f32(
    const float* in, size_t C_in, size_t H, size_t W,
    const float* weight, const float* bias,
    size_t C_out,
    float* out
);

/* Normalization & Activations */
void flux_layernorm(float* out, const float* x, const float* weight, const float* bias,
                    size_t rows, size_t cols, float eps);
void flux_rmsnorm(float* out, const float* x, const float* weight,
                  size_t rows, size_t cols, float eps);
void flux_groupnorm_silu(float* out, const float* x, const float* weight, const float* bias,
                         size_t C, size_t H, size_t W, size_t num_groups, float eps, bool apply_silu);
void flux_silu_inplace(float* x, size_t n);
void flux_gelu_tanh_inplace(float* x, size_t n);
void flux_quick_gelu_inplace(float* x, size_t n);

/**
 * Multi-threaded Flash-Style Multi-Head Attention (O(1) score memory per query):
 *   Q, K, V: [L, n_heads * head_dim] -> out: [L, n_heads * head_dim]
 *   scale: 1/sqrt(head_dim) for CLIP/FLUX/VAE, or 1.0f for T5!
 *   causal: true for CLIP, false for T5/FLUX/VAE.
 *   rel_bias: optional [n_heads, L, L] additive bias (for T5), else NULL.
 */
void flux_flash_attention(
    float* out,
    const float* Q, const float* K, const float* V,
    size_t L, size_t n_heads, size_t head_dim,
    float scale, bool causal,
    const float* rel_bias,
    RCRE_ThreadPool* pool
);

/**
 * BFL FLUX Timestep Sinusoidal Embedding:
 *   t_scaled = t * 1000.0f; freqs = exp(-log(10000) * k / (dim/2));
 *   out = [cos(t_scaled * freqs), sin(t_scaled * freqs)]  (COSINE FIRST!)
 */
void flux_timestep_embedding(float t, float* out, size_t dim);

/**
 * Precomputes 3D RoPE cos/sin tables for FLUX joint sequence [L_txt + L_img]:
 *   axes_dim = [16, 56, 56], theta = 10000.0f.
 *   cos_tab, sin_tab: [L_total, head_dim / 2] (head_dim = 128 -> 64 pairs).
 */
void flux_precompute_rope_3d(
    size_t L_txt, size_t ph, size_t pw, float theta,
    float* cos_tab, float* sin_tab
);

/** Applies interleaved-pair RoPE in-place to X[L, n_heads * head_dim]. */
void flux_apply_rope_inplace(
    float* X, size_t L, size_t n_heads, size_t head_dim,
    const float* cos_tab, const float* sin_tab
);

/** Applies inverse interleaved-pair RoPE (rotate by -sin) in-place for backward pass. */
void flux_apply_rope_backward_inplace(
    float* dX, size_t L, size_t n_heads, size_t head_dim,
    const float* cos_tab, const float* sin_tab
);

/* Internal tokenizer accessors on RCRE_FluxPipeline for dataset caching */
const RCRE_ClipTokenizer* flux_pipe_clip_tok(const RCRE_FluxPipeline* pipe);
const RCRE_T5Tokenizer*   flux_pipe_t5_tok(const RCRE_FluxPipeline* pipe);
const char*               flux_pipe_dit_path(const RCRE_FluxPipeline* pipe);

/* Backward primitives (implemented in flux_train.c, exposed for finite-diff gradient tests) */
void flux_adaln_backward(
    float* dX, const float* dY, const float* x, const float* scale,
    size_t L, size_t C, float eps
);
void flux_gelu_tanh_backward(float* dX, const float* dY, const float* x, size_t n);
void flux_qk_rmsnorm_backward(
    float* dX, const float* dY, const float* x, const float* scale,
    size_t rows, size_t cols, float eps
);
int flux_attention_backward(
    float* dQ, float* dK, float* dV,
    const float* dO, const float* O,
    const float* Q, const float* K, const float* V,
    size_t L, size_t n_heads, size_t head_dim,
    float scale, RCRE_ThreadPool* pool
);
int flux_linear_lora_backward(
    const void* W_raw, uint32_t ggml_wtype,
    const RCRE_FluxLoRALayer* lora_layer, /* may be NULL if frozen */
    float* grad_A, float* grad_B,         /* may be NULL if frozen; accumulated (+=) */
    const float* X, const float* dY,
    size_t M, size_t K, size_t N,
    float* dX                             /* overwritten (=) */
);

#endif /* RCRE_FLUX_OPS_H */
