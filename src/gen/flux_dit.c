/**
 * @file flux_dit.c
 * @brief Native ISO C23 FLUX.1-schnell 12B MMDiT (19 Double + 38 Single Blocks),
 *        3D RoPE, 4-Step Rectified Flow ODE & End-to-End Pipeline.
 */

#include "flux_ops.h"
#include "rng_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double flux_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void apply_adaln(float* out, const float* x, const float* shift, const float* scale,
                        size_t L, size_t C) {
    flux_layernorm(out, x, nullptr, nullptr, L, C, 1e-6f);
    for (size_t i = 0; i < L; ++i) {
        float* row = out + i * C;
        for (size_t c = 0; c < C; ++c) {
            row[c] = row[c] * (1.0f + scale[c]) + shift[c];
        }
    }
}

static void add_gated_residual(float* x, const float* delta, const float* gate, size_t L, size_t C) {
    for (size_t i = 0; i < L; ++i) {
        float* xr = x + i * C;
        const float* dr = delta + i * C;
        for (size_t c = 0; c < C; ++c) {
            xr[c] += gate[c] * dr[c];
        }
    }
}

static void apply_qk_rmsnorm(float* qk, size_t L, size_t n_heads, size_t head_dim, const float* scale) {
    flux_rmsnorm(qk, qk, scale, L * n_heads, head_dim, 1e-6f);
}

int rcre_flux_dit_forward_lora(
    const RCRE_GGUFFile* g,
    const RCRE_FluxLoRASet* loras,
    const float* x_latent,
    size_t lat_h,
    size_t lat_w,
    float timestep,
    const float clip_pooled[768],
    const float* t5_hidden,
    size_t t5_len,
    RCRE_ThreadPool* pool,
    float* out_velocity)
{
    if (!g || !x_latent || !clip_pooled || !t5_hidden || !out_velocity ||
        lat_h < 2 || lat_w < 2 || (lat_h & 1U) != 0 || (lat_w & 1U) != 0 || t5_len == 0) {
        return RCRE_ERR_INVALID_ARG;
    }

    const size_t C = 3072;
    const size_t H = 24;
    const size_t D = 128;
    const size_t M = 12288;
    const size_t ph = lat_h / 2U;
    const size_t pw = lat_w / 2U;
    const size_t L_img = ph * pw;
    const size_t L_txt = t5_len;
    const size_t L_tot = L_txt + L_img;

    /* 1. Patchify 2x2: [16, lat_h, lat_w] -> [L_img, 64] */
    float* patches = (float*)malloc(L_img * 64U * sizeof(float));
    float* img     = (float*)malloc(L_img * C * sizeof(float));
    float* txt     = (float*)malloc(L_txt * C * sizeof(float));
    float* cos_tab = (float*)malloc(L_tot * (D / 2U) * sizeof(float));
    float* sin_tab = (float*)malloc(L_tot * (D / 2U) * sizeof(float));
    if (!patches || !img || !txt || !cos_tab || !sin_tab) {
        free(patches); free(img); free(txt); free(cos_tab); free(sin_tab);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    for (size_t py = 0; py < ph; ++py) {
        for (size_t px = 0; px < pw; ++px) {
            float* dst = patches + (py * pw + px) * 64U;
            for (size_t c = 0; c < 16U; ++c) {
                for (size_t dy = 0; dy < 2U; ++dy) {
                    for (size_t dx = 0; dx < 2U; ++dx) {
                        size_t src_idx = (c * lat_h + py * 2U + dy) * lat_w + (px * 2U + dx);
                        dst[c * 4U + dy * 2U + dx] = x_latent[src_idx];
                    }
                }
            }
        }
    }

    int rc = flux_linear_gguf_lora(g, loras, "img_in.weight", "img_in.bias", patches, L_img, 64, C, img);
    if (rc == RCRE_OK) rc = flux_linear_gguf_lora(g, loras, "txt_in.weight", "txt_in.bias", t5_hidden, L_txt, 4096, C, txt);

    /* 2. Conditioning vector vec = time_in(t) + vector_in(clip_pooled) */
    float t_sin[256];
    float t_h[3072], t_vec[3072], c_h[3072], c_vec[3072], vec_silu[3072];
    flux_timestep_embedding(timestep, t_sin, 256);
    if (rc == RCRE_OK) rc = flux_linear_gguf_lora(g, loras, "time_in.in_layer.weight", "time_in.in_layer.bias", t_sin, 1, 256, C, t_h);
    flux_silu_inplace(t_h, C);
    if (rc == RCRE_OK) rc = flux_linear_gguf_lora(g, loras, "time_in.out_layer.weight", "time_in.out_layer.bias", t_h, 1, C, C, t_vec);

    if (rc == RCRE_OK) rc = flux_linear_gguf_lora(g, loras, "vector_in.in_layer.weight", "vector_in.in_layer.bias", clip_pooled, 1, 768, C, c_h);
    flux_silu_inplace(c_h, C);
    if (rc == RCRE_OK) rc = flux_linear_gguf_lora(g, loras, "vector_in.out_layer.weight", "vector_in.out_layer.bias", c_h, 1, C, C, c_vec);

    for (size_t i = 0; i < C; ++i) vec_silu[i] = t_vec[i] + c_vec[i];
    flux_silu_inplace(vec_silu, C);

    /* 3. Precompute 3D RoPE tables for [L_txt + L_img] */
    flux_precompute_rope_3d(L_txt, ph, pw, 10000.0f, cos_tab, sin_tab);

    /* Reusable scratch buffers for double & single stream blocks */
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
    if (!img_mod || !txt_mod || !norm_buf || !qkv_buf || !Q || !K || !V || !attn_out || !mlp_buf || !proj_buf) {
        rc = RCRE_ERR_OUT_OF_MEMORY;
    }

    char nw[128], nb[128];

    /* 4. 19 Double-Stream MMDiT Blocks */
    for (int b = 0; b < 19 && rc == RCRE_OK; ++b) {
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mod.lin.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_mod.lin.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, vec_silu, 1, C, 6U * C, img_mod);
        if (rc != RCRE_OK) break;

        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mod.lin.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_mod.lin.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, vec_silu, 1, C, 6U * C, txt_mod);
        if (rc != RCRE_OK) break;

        const float *ish1 = img_mod, *isc1 = img_mod + C, *ig1 = img_mod + 2*C;
        const float *ish2 = img_mod + 3*C, *isc2 = img_mod + 4*C, *ig2 = img_mod + 5*C;
        const float *tsh1 = txt_mod, *tsc1 = txt_mod + C, *tg1 = txt_mod + 2*C;
        const float *tsh2 = txt_mod + 3*C, *tsc2 = txt_mod + 4*C, *tg2 = txt_mod + 5*C;

        /* Text stream QKV -> Q[0..L_txt], K[0..L_txt], V[0..L_txt] */
        apply_adaln(norm_buf, txt, tsh1, tsc1, L_txt, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.qkv.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_attn.qkv.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, norm_buf, L_txt, C, 3U * C, qkv_buf);
        if (rc != RCRE_OK) break;
        for (size_t i = 0; i < L_txt; ++i) {
            memcpy(Q + i * C, qkv_buf + i * 3U * C,         C * sizeof(float));
            memcpy(K + i * C, qkv_buf + i * 3U * C + C,     C * sizeof(float));
            memcpy(V + i * C, qkv_buf + i * 3U * C + 2U*C,  C * sizeof(float));
        }
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.norm.query_norm.scale", b);
        float* qns = flux_dequant_tensor_f32(g, nw, nullptr);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.norm.key_norm.scale", b);
        float* kns = flux_dequant_tensor_f32(g, nw, nullptr);
        apply_qk_rmsnorm(Q, L_txt, H, D, qns);
        apply_qk_rmsnorm(K, L_txt, H, D, kns);
        free(qns); free(kns);

        /* Image stream QKV -> Q[L_txt..L_tot], K[L_txt..L_tot], V[L_txt..L_tot] */
        apply_adaln(norm_buf, img, ish1, isc1, L_img, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.qkv.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_attn.qkv.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, norm_buf, L_img, C, 3U * C, qkv_buf);
        if (rc != RCRE_OK) break;
        for (size_t i = 0; i < L_img; ++i) {
            memcpy(Q + (L_txt + i) * C, qkv_buf + i * 3U * C,         C * sizeof(float));
            memcpy(K + (L_txt + i) * C, qkv_buf + i * 3U * C + C,     C * sizeof(float));
            memcpy(V + (L_txt + i) * C, qkv_buf + i * 3U * C + 2U*C,  C * sizeof(float));
        }
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.norm.query_norm.scale", b);
        qns = flux_dequant_tensor_f32(g, nw, nullptr);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.norm.key_norm.scale", b);
        kns = flux_dequant_tensor_f32(g, nw, nullptr);
        apply_qk_rmsnorm(Q + L_txt * C, L_img, H, D, qns);
        apply_qk_rmsnorm(K + L_txt * C, L_img, H, D, kns);
        free(qns); free(kns);

        /* Joint 3D RoPE + Flash Attention */
        flux_apply_rope_inplace(Q, L_tot, H, D, cos_tab, sin_tab);
        flux_apply_rope_inplace(K, L_tot, H, D, cos_tab, sin_tab);
        flux_flash_attention(attn_out, Q, K, V, L_tot, H, D, 1.0f / sqrtf((float)D), false, nullptr, pool);

        /* Text stream attn proj + MLP */
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_attn.proj.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_attn.proj.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, attn_out, L_txt, C, C, proj_buf);
        if (rc != RCRE_OK) break;
        add_gated_residual(txt, proj_buf, tg1, L_txt, C);

        apply_adaln(norm_buf, txt, tsh2, tsc2, L_txt, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mlp.0.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_mlp.0.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, norm_buf, L_txt, C, M, mlp_buf);
        if (rc != RCRE_OK) break;
        flux_gelu_tanh_inplace(mlp_buf, L_txt * M);
        snprintf(nw, sizeof(nw), "double_blocks.%d.txt_mlp.2.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.txt_mlp.2.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, mlp_buf, L_txt, M, C, proj_buf);
        if (rc != RCRE_OK) break;
        add_gated_residual(txt, proj_buf, tg2, L_txt, C);

        /* Image stream attn proj + MLP */
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_attn.proj.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_attn.proj.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, attn_out + L_txt * C, L_img, C, C, proj_buf);
        if (rc != RCRE_OK) break;
        add_gated_residual(img, proj_buf, ig1, L_img, C);

        apply_adaln(norm_buf, img, ish2, isc2, L_img, C);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mlp.0.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_mlp.0.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, norm_buf, L_img, C, M, mlp_buf);
        if (rc != RCRE_OK) break;
        flux_gelu_tanh_inplace(mlp_buf, L_img * M);
        snprintf(nw, sizeof(nw), "double_blocks.%d.img_mlp.2.weight", b);
        snprintf(nb, sizeof(nb), "double_blocks.%d.img_mlp.2.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, mlp_buf, L_img, M, C, proj_buf);
        if (rc != RCRE_OK) break;
        add_gated_residual(img, proj_buf, ig2, L_img, C);
    }

    /* 5. 38 Single-Stream MMDiT Blocks on joint x = [txt; img] */
    float* x_joint = (float*)malloc(L_tot * C * sizeof(float));
    float* lin1_out = (float*)malloc(L_tot * (3U * C + M) * sizeof(float)); /* 21504 */
    float* lin2_in  = (float*)malloc(L_tot * (C + M) * sizeof(float));      /* 15360 */
    if (!x_joint || !lin1_out || !lin2_in) rc = RCRE_ERR_OUT_OF_MEMORY;

    if (rc == RCRE_OK) {
        memcpy(x_joint,             txt, L_txt * C * sizeof(float));
        memcpy(x_joint + L_txt * C, img, L_img * C * sizeof(float));
    }

    for (int b = 0; b < 38 && rc == RCRE_OK; ++b) {
        snprintf(nw, sizeof(nw), "single_blocks.%d.modulation.lin.weight", b);
        snprintf(nb, sizeof(nb), "single_blocks.%d.modulation.lin.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, vec_silu, 1, C, 3U * C, img_mod);
        if (rc != RCRE_OK) break;

        const float *sh = img_mod, *sc = img_mod + C, *gt = img_mod + 2*C;
        apply_adaln(norm_buf, x_joint, sh, sc, L_tot, C);

        snprintf(nw, sizeof(nw), "single_blocks.%d.linear1.weight", b);
        snprintf(nb, sizeof(nb), "single_blocks.%d.linear1.bias", b);
        rc = flux_linear_gguf_lora(g, loras, nw, nb, norm_buf, L_tot, C, 3U * C + M, lin1_out);
        if (rc != RCRE_OK) break;

        size_t stride1 = 3U * C + M;
        for (size_t i = 0; i < L_tot; ++i) {
            const float* src = lin1_out + i * stride1;
            memcpy(Q + i * C,       src,            C * sizeof(float));
            memcpy(K + i * C,       src + C,        C * sizeof(float));
            memcpy(V + i * C,       src + 2U * C,   C * sizeof(float));
            memcpy(mlp_buf + i * M, src + 3U * C,   M * sizeof(float));
        }

        snprintf(nw, sizeof(nw), "single_blocks.%d.norm.query_norm.scale", b);
        float* qns = flux_dequant_tensor_f32(g, nw, nullptr);
        snprintf(nw, sizeof(nw), "single_blocks.%d.norm.key_norm.scale", b);
        float* kns = flux_dequant_tensor_f32(g, nw, nullptr);
        apply_qk_rmsnorm(Q, L_tot, H, D, qns);
        apply_qk_rmsnorm(K, L_tot, H, D, kns);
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
        rc = flux_linear_gguf_lora(g, loras, nw, nb, lin2_in, L_tot, stride2, C, proj_buf);
        if (rc != RCRE_OK) break;

        add_gated_residual(x_joint, proj_buf, gt, L_tot, C);
    }

    /* 6. Final Layer on image tokens x_joint[L_txt..L_tot] + 2x2 unpatchify */
    if (rc == RCRE_OK) {
        rc = flux_linear_gguf_lora(g, loras, "final_layer.adaLN_modulation.1.weight",
                                   "final_layer.adaLN_modulation.1.bias", vec_silu, 1, C, 2U * C, img_mod);
    }
    if (rc == RCRE_OK) {
        /* Official BFL FLUX LastLayer: chunk 0 = shift, chunk 1 = scale */
        apply_adaln(norm_buf, x_joint + L_txt * C, img_mod, img_mod + C, L_img, C);
        rc = flux_linear_gguf_lora(g, loras, "final_layer.linear.weight", "final_layer.linear.bias",
                                   norm_buf, L_img, C, 64, patches);
    }
    if (rc == RCRE_OK) {
        for (size_t py = 0; py < ph; ++py) {
            for (size_t px = 0; px < pw; ++px) {
                const float* src = patches + (py * pw + px) * 64U;
                for (size_t c = 0; c < 16U; ++c) {
                    for (size_t dy = 0; dy < 2U; ++dy) {
                        for (size_t dx = 0; dx < 2U; ++dx) {
                            size_t dst_idx = (c * lat_h + py * 2U + dy) * lat_w + (px * 2U + dx);
                            out_velocity[dst_idx] = src[c * 4U + dy * 2U + dx];
                        }
                    }
                }
            }
        }
    }

    free(x_joint); free(lin1_out); free(lin2_in);
    free(img_mod); free(txt_mod); free(norm_buf); free(qkv_buf);
    free(Q); free(K); free(V); free(attn_out); free(mlp_buf); free(proj_buf);
    free(patches); free(img); free(txt); free(cos_tab); free(sin_tab);
    return rc;
}

int rcre_flux_dit_forward(
    const RCRE_GGUFFile* g,
    const float* x_latent,
    size_t lat_h,
    size_t lat_w,
    float timestep,
    const float clip_pooled[768],
    const float* t5_hidden,
    size_t t5_len,
    RCRE_ThreadPool* pool,
    float* out_velocity)
{
    return rcre_flux_dit_forward_lora(
        g, nullptr, x_latent, lat_h, lat_w, timestep, clip_pooled, t5_hidden, t5_len, pool, out_velocity);
}

/* ========================================================================= */
/* High-Level End-to-End FLUX.1-schnell Pipeline                             */
/* ========================================================================= */

struct RCRE_FluxPipeline {
    RCRE_GGUFFile       dit;
    RCRE_GGUFFile       t5;
    RCRE_GGUFFile       clip;
    RCRE_GGUFFile       vae;
    bool                has_dit, has_t5, has_clip, has_vae;
    RCRE_ClipTokenizer* clip_tok;
    RCRE_T5Tokenizer*   t5_tok;
    char                dit_path[512];
};

const RCRE_GGUFFile* rcre_flux_pipe_dit(const RCRE_FluxPipeline* p)  { return (p && p->has_dit)  ? &p->dit  : nullptr; }
const RCRE_GGUFFile* rcre_flux_pipe_vae(const RCRE_FluxPipeline* p)  { return (p && p->has_vae)  ? &p->vae  : nullptr; }
const RCRE_GGUFFile* rcre_flux_pipe_clip(const RCRE_FluxPipeline* p) { return (p && p->has_clip) ? &p->clip : nullptr; }
const RCRE_GGUFFile* rcre_flux_pipe_t5(const RCRE_FluxPipeline* p)   { return (p && p->has_t5)   ? &p->t5   : nullptr; }
const RCRE_ClipTokenizer* flux_pipe_clip_tok(const RCRE_FluxPipeline* p) { return p ? p->clip_tok : nullptr; }
const RCRE_T5Tokenizer*   flux_pipe_t5_tok(const RCRE_FluxPipeline* p)   { return p ? p->t5_tok   : nullptr; }
const char*               flux_pipe_dit_path(const RCRE_FluxPipeline* p) { return p ? p->dit_path : ""; }

RCRE_FluxPipeline* rcre_flux_open(const RCRE_FluxPaths* paths) {
    if (!paths || !paths->dit_gguf || !paths->t5_gguf || !paths->clip_gguf ||
        !paths->vae_gguf || !paths->clip_vocab || !paths->clip_merges || !paths->t5_tokenizer) {
        return nullptr;
    }

    RCRE_FluxPipeline* p = (RCRE_FluxPipeline*)calloc(1, sizeof(RCRE_FluxPipeline));
    if (!p) return nullptr;

    p->has_dit  = (rcre_gguf_open(paths->dit_gguf,  &p->dit)  == RCRE_OK);
    snprintf(p->dit_path, sizeof(p->dit_path), "%s", paths->dit_gguf);
    p->has_t5   = (rcre_gguf_open(paths->t5_gguf,   &p->t5)   == RCRE_OK);
    p->has_clip = (rcre_gguf_open(paths->clip_gguf, &p->clip) == RCRE_OK);
    p->has_vae  = (rcre_gguf_open(paths->vae_gguf,  &p->vae)  == RCRE_OK);
    p->clip_tok = rcre_clip_tok_load(paths->clip_vocab, paths->clip_merges);
    p->t5_tok   = rcre_t5_tok_load(paths->t5_tokenizer);

    if (!p->has_dit || !p->has_t5 || !p->has_clip || !p->has_vae || !p->clip_tok || !p->t5_tok) {
        rcre_flux_close(p);
        return nullptr;
    }
    /* Register mmap'd GGUF archives for zero-copy Apple Metal unified-memory access */
    rcre_gpu_register_mmap_region(p->dit.map.data,  p->dit.map.size);
    rcre_gpu_register_mmap_region(p->t5.map.data,   p->t5.map.size);
    rcre_gpu_register_mmap_region(p->clip.map.data, p->clip.map.size);
    rcre_gpu_register_mmap_region(p->vae.map.data,  p->vae.map.size);
    return p;
}

void rcre_flux_close(RCRE_FluxPipeline* p) {
    if (!p) return;
    if (p->has_dit)  { rcre_gpu_unregister_mmap_region(p->dit.map.data);  rcre_gguf_close(&p->dit);  }
    if (p->has_t5)   { rcre_gpu_unregister_mmap_region(p->t5.map.data);   rcre_gguf_close(&p->t5);   }
    if (p->has_clip) { rcre_gpu_unregister_mmap_region(p->clip.map.data); rcre_gguf_close(&p->clip); }
    if (p->has_vae)  { rcre_gpu_unregister_mmap_region(p->vae.map.data);  rcre_gguf_close(&p->vae);  }
    rcre_clip_tok_free(p->clip_tok);
    rcre_t5_tok_free(p->t5_tok);
    free(p);
}

int rcre_flux_generate(
    RCRE_FluxPipeline* pipe,
    const char* prompt,
    const RCRE_FluxGenConfig* cfg,
    uint8_t* out_rgb_u8)
{
    if (!pipe || !prompt || !cfg || !out_rgb_u8) return RCRE_ERR_INVALID_ARG;
    uint32_t W = cfg->width ? cfg->width : 512U;
    uint32_t H = cfg->height ? cfg->height : 512U;
    uint32_t steps = cfg->steps ? cfg->steps : 4U;
    uint32_t t5_len = cfg->t5_max_len ? cfg->t5_max_len : 256U;
    if ((W % 16U) != 0 || (H % 16U) != 0) return RCRE_ERR_INVALID_ARG;

    rcre_hal_init();
    RCRE_ThreadPool* pool = rcre_threadpool_create(cfg->num_threads ? cfg->num_threads : 0);

    double t0 = flux_now_ms();

    /* 1. CLIP-L Text Encoding */
    if (cfg->progress_cb) cfg->progress_cb("clip", 0, 1, 0.0, cfg->user_data);
    uint32_t clip_ids[77];
    size_t eos_pos = rcre_clip_tok_encode(pipe->clip_tok, prompt, clip_ids);
    float clip_pooled[768];
    int rc = rcre_flux_clip_encode(&pipe->clip, clip_ids, eos_pos, pool, clip_pooled);
    if (rc != RCRE_OK) { if (pool) rcre_threadpool_destroy(pool); return rc; }
    if (cfg->progress_cb) cfg->progress_cb("clip", 1, 1, flux_now_ms() - t0, cfg->user_data);

    /* 2. T5-XXL Text Encoding */
    double t_t5 = flux_now_ms();
    if (cfg->progress_cb) cfg->progress_cb("t5", 0, 1, 0.0, cfg->user_data);
    uint32_t* t5_ids = (uint32_t*)calloc(t5_len, sizeof(uint32_t));
    float* t5_hidden = (float*)malloc((size_t)t5_len * 4096U * sizeof(float));
    if (!t5_ids || !t5_hidden) {
        free(t5_ids); free(t5_hidden);
        if (pool) rcre_threadpool_destroy(pool);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    (void)rcre_t5_tok_encode(pipe->t5_tok, prompt, t5_ids, t5_len);
    rc = rcre_flux_t5_encode(&pipe->t5, t5_ids, t5_len, pool, t5_hidden);
    free(t5_ids);
    if (rc != RCRE_OK) {
        free(t5_hidden);
        if (pool) rcre_threadpool_destroy(pool);
        return rc;
    }
    if (cfg->progress_cb) cfg->progress_cb("t5", 1, 1, flux_now_ms() - t_t5, cfg->user_data);

    /* 3. FLUX.1-schnell Rectified Flow Denoising (sigmas = 1.0 -> 0.0 linear schedule) */
    size_t lat_h = H / 8U;
    size_t lat_w = W / 8U;
    size_t lat_n = 16U * lat_h * lat_w;
    float* x = (float*)malloc(lat_n * sizeof(float));
    float* v = (float*)malloc(lat_n * sizeof(float));
    if (!x || !v) {
        free(x); free(v); free(t5_hidden);
        if (pool) rcre_threadpool_destroy(pool);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    uint64_t rng = cfg->seed ? ((cfg->seed * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL)
                             : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < lat_n; ++i) {
        x[i] = rcre_rng_gaussian_f32(&rng, 0.0f, 1.0f);
    }

    for (uint32_t s = 0; s < steps && rc == RCRE_OK; ++s) {
        double ts = flux_now_ms();
        float sigma      = 1.0f - (float)s / (float)steps;
        float sigma_next = 1.0f - (float)(s + 1U) / (float)steps;
        float dt         = sigma_next - sigma; /* negative */

        if (cfg->progress_cb) cfg->progress_cb("dit", (int)s, (int)steps, 0.0, cfg->user_data);
        rc = rcre_flux_dit_forward_lora(&pipe->dit, cfg->loras, x, lat_h, lat_w, sigma, clip_pooled, t5_hidden, t5_len, pool, v);
        if (rc != RCRE_OK) break;

        for (size_t i = 0; i < lat_n; ++i) {
            x[i] += dt * v[i];
        }
        if (cfg->progress_cb) cfg->progress_cb("dit", (int)(s + 1U), (int)steps, flux_now_ms() - ts, cfg->user_data);
    }
    free(v);
    free(t5_hidden);

    /* 4. AutoencoderKL 16-ch VAE Decode -> [H, W, 3] RGB */
    if (rc == RCRE_OK) {
        double tv = flux_now_ms();
        if (cfg->progress_cb) cfg->progress_cb("vae", 0, 1, 0.0, cfg->user_data);
        rc = rcre_flux_vae_decode(&pipe->vae, x, lat_h, lat_w, pool, out_rgb_u8);
        if (cfg->progress_cb) cfg->progress_cb("vae", 1, 1, flux_now_ms() - tv, cfg->user_data);
    }

    free(x);
    if (pool) rcre_threadpool_destroy(pool);
    return rc;
}
