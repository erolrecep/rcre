/**
 * @file flux_encoders.c
 * @brief Native ISO C23 CLIP-L (12L, 768d) and T5-XXL (24L, 4096d) Text Encoders from GGUF.
 */

#include "flux_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* 1. CLIP-L Text Encoder (12 layers, 768 dim, 12 heads, QuickGELU, Causal)  */
/* ========================================================================= */

int rcre_flux_clip_encode(
    const RCRE_GGUFFile* g,
    const uint32_t token_ids[77],
    size_t eos_pos,
    RCRE_ThreadPool* pool,
    float out_pooled[768])
{
    if (!g || !token_ids || !out_pooled) return RCRE_ERR_INVALID_ARG;
    const size_t L = 77;
    const size_t C = 768;
    const size_t H = 12;
    const size_t D = 64;
    const size_t M = 3072;
    if (eos_pos >= L) eos_pos = L - 1;

    const RCRE_GGUFTensorInfo* tok_ti = flux_require_tensor(g, "text_model.embeddings.token_embedding.weight");
    const RCRE_GGUFTensorInfo* pos_ti = flux_require_tensor(g, "text_model.embeddings.position_embedding.weight");
    if (!tok_ti || !pos_ti) return RCRE_ERR_INVALID_ARG;

    float* x    = (float*)malloc(L * C * sizeof(float));
    float* h    = (float*)malloc(L * C * sizeof(float));
    float* q    = (float*)malloc(L * C * sizeof(float));
    float* k    = (float*)malloc(L * C * sizeof(float));
    float* v    = (float*)malloc(L * C * sizeof(float));
    float* ao   = (float*)malloc(L * C * sizeof(float));
    float* mlp  = (float*)malloc(L * M * sizeof(float));
    float* posw = (float*)malloc(L * C * sizeof(float));
    if (!x || !h || !q || !k || !v || !ao || !mlp || !posw) {
        free(x); free(h); free(q); free(k); free(v); free(ao); free(mlp); free(posw);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    for (size_t i = 0; i < L; ++i) {
        flux_dequant_row_f32(g, tok_ti, token_ids[i], x + i * C);
        flux_dequant_row_f32(g, pos_ti, i, posw + i * C);
        for (size_t c = 0; c < C; ++c) x[i * C + c] += posw[i * C + c];
    }
    free(posw);

    char nw[128], nb[128];
    int rc = RCRE_OK;
    for (int layer = 0; layer < 12 && rc == RCRE_OK; ++layer) {
        snprintf(nw, sizeof(nw), "text_model.encoder.layers.%d.layer_norm1.weight", layer);
        snprintf(nb, sizeof(nb), "text_model.encoder.layers.%d.layer_norm1.bias", layer);
        float* ln1w = flux_dequant_tensor_f32(g, nw, nullptr);
        float* ln1b = flux_dequant_tensor_f32(g, nb, nullptr);
        flux_layernorm(h, x, ln1w, ln1b, L, C, 1e-5f);
        free(ln1w); free(ln1b);

        snprintf(nw, sizeof(nw), "text_model.encoder.layers.%d.self_attn.q_proj.weight", layer);
        snprintf(nb, sizeof(nb), "text_model.encoder.layers.%d.self_attn.q_proj.bias", layer);
        rc = flux_linear_gguf(g, nw, nb, h, L, C, C, q);
        if (rc != RCRE_OK) break;

        snprintf(nw, sizeof(nw), "text_model.encoder.layers.%d.self_attn.k_proj.weight", layer);
        snprintf(nb, sizeof(nb), "text_model.encoder.layers.%d.self_attn.k_proj.bias", layer);
        rc = flux_linear_gguf(g, nw, nb, h, L, C, C, k);
        if (rc != RCRE_OK) break;

        snprintf(nw, sizeof(nw), "text_model.encoder.layers.%d.self_attn.v_proj.weight", layer);
        snprintf(nb, sizeof(nb), "text_model.encoder.layers.%d.self_attn.v_proj.bias", layer);
        rc = flux_linear_gguf(g, nw, nb, h, L, C, C, v);
        if (rc != RCRE_OK) break;

        flux_flash_attention(ao, q, k, v, L, H, D, 1.0f / sqrtf((float)D), true, nullptr, pool);

        snprintf(nw, sizeof(nw), "text_model.encoder.layers.%d.self_attn.out_proj.weight", layer);
        snprintf(nb, sizeof(nb), "text_model.encoder.layers.%d.self_attn.out_proj.bias", layer);
        rc = flux_linear_gguf(g, nw, nb, ao, L, C, C, h);
        if (rc != RCRE_OK) break;
        for (size_t i = 0; i < L * C; ++i) x[i] += h[i];

        snprintf(nw, sizeof(nw), "text_model.encoder.layers.%d.layer_norm2.weight", layer);
        snprintf(nb, sizeof(nb), "text_model.encoder.layers.%d.layer_norm2.bias", layer);
        float* ln2w = flux_dequant_tensor_f32(g, nw, nullptr);
        float* ln2b = flux_dequant_tensor_f32(g, nb, nullptr);
        flux_layernorm(h, x, ln2w, ln2b, L, C, 1e-5f);
        free(ln2w); free(ln2b);

        snprintf(nw, sizeof(nw), "text_model.encoder.layers.%d.mlp.fc1.weight", layer);
        snprintf(nb, sizeof(nb), "text_model.encoder.layers.%d.mlp.fc1.bias", layer);
        rc = flux_linear_gguf(g, nw, nb, h, L, C, M, mlp);
        if (rc != RCRE_OK) break;
        flux_quick_gelu_inplace(mlp, L * M);

        snprintf(nw, sizeof(nw), "text_model.encoder.layers.%d.mlp.fc2.weight", layer);
        snprintf(nb, sizeof(nb), "text_model.encoder.layers.%d.mlp.fc2.bias", layer);
        rc = flux_linear_gguf(g, nw, nb, mlp, L, M, C, h);
        if (rc != RCRE_OK) break;
        for (size_t i = 0; i < L * C; ++i) x[i] += h[i];
    }

    if (rc == RCRE_OK) {
        float* flnw = flux_dequant_tensor_f32(g, "text_model.final_layer_norm.weight", nullptr);
        float* flnb = flux_dequant_tensor_f32(g, "text_model.final_layer_norm.bias", nullptr);
        flux_layernorm(h, x, flnw, flnb, L, C, 1e-5f);
        free(flnw); free(flnb);
        /* CLIP pooled output is final_layer_norm(hidden_states[eos_pos]) */
        memcpy(out_pooled, h + eos_pos * C, C * sizeof(float));
    }

    free(x); free(h); free(q); free(k); free(v); free(ao); free(mlp);
    return rc;
}

/* ========================================================================= */
/* 2. T5-XXL Encoder (24 layers, 4096d, 64 heads, RelBias, GeGLU, RMSNorm)   */
/* ========================================================================= */

static int t5_relative_position_bucket(int rel_pos, int num_buckets, int max_distance) {
    /* Exact bidirectional T5 relative position bucket formula */
    int half = num_buckets / 2;
    int bucket = 0;
    int n = rel_pos;
    if (n > 0) {
        bucket += half;
    } else {
        n = -n;
    }
    int max_exact = half / 2;
    if (n < max_exact) {
        bucket += n;
    } else {
        float val = (float)max_exact +
            (logf((float)n / (float)max_exact) / logf((float)max_distance / (float)max_exact)) *
            (float)(half - max_exact);
        int iv = (int)val;
        if (iv >= half) iv = half - 1;
        bucket += iv;
    }
    return bucket;
}

int rcre_flux_t5_encode(
    const RCRE_GGUFFile* g,
    const uint32_t* token_ids,
    size_t L,
    RCRE_ThreadPool* pool,
    float* out_hidden)
{
    if (!g || !token_ids || L == 0 || !out_hidden) return RCRE_ERR_INVALID_ARG;
    const size_t C = 4096;
    const size_t H = 64;
    const size_t D = 64;
    const size_t M = 10240;

    const RCRE_GGUFTensorInfo* emb_ti = rcre_gguf_find_tensor(g, "encoder.embed_tokens.weight");
    if (!emb_ti) emb_ti = flux_require_tensor(g, "shared.weight");
    if (!emb_ti) return RCRE_ERR_INVALID_ARG;

    /* Precompute bidirectional relative attention bias [H, L, L] from block 0 */
    float* rab_w = flux_dequant_tensor_f32(g, "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", nullptr);
    if (!rab_w) return RCRE_ERR_INVALID_ARG;

    float* rel_bias = (float*)malloc(H * L * L * sizeof(float));
    float* x    = (float*)malloc(L * C * sizeof(float));
    float* h    = (float*)malloc(L * C * sizeof(float));
    float* q    = (float*)malloc(L * C * sizeof(float));
    float* k    = (float*)malloc(L * C * sizeof(float));
    float* v    = (float*)malloc(L * C * sizeof(float));
    float* ao   = (float*)malloc(L * C * sizeof(float));
    float* wi0  = (float*)malloc(L * M * sizeof(float));
    float* wi1  = (float*)malloc(L * M * sizeof(float));
    if (!rel_bias || !x || !h || !q || !k || !v || !ao || !wi0 || !wi1) {
        free(rab_w); free(rel_bias); free(x); free(h); free(q); free(k); free(v); free(ao); free(wi0); free(wi1);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    /* rab_w layout from GGML (64, 32): [32 buckets, 64 heads] */
    for (size_t qi = 0; qi < L; ++qi) {
        for (size_t ki = 0; ki < L; ++ki) {
            int b = t5_relative_position_bucket((int)ki - (int)qi, 32, 128);
            const float* bw = rab_w + (size_t)b * H;
            for (size_t hd = 0; hd < H; ++hd) {
                rel_bias[(hd * L + qi) * L + ki] = bw[hd];
            }
        }
    }
    free(rab_w);

    for (size_t i = 0; i < L; ++i) {
        flux_dequant_row_f32(g, emb_ti, token_ids[i], x + i * C);
    }

    char nw[128];
    int rc = RCRE_OK;
    for (int layer = 0; layer < 24 && rc == RCRE_OK; ++layer) {
        snprintf(nw, sizeof(nw), "encoder.block.%d.layer.0.layer_norm.weight", layer);
        float* ln0 = flux_dequant_tensor_f32(g, nw, nullptr);
        flux_rmsnorm(h, x, ln0, L, C, 1e-6f);
        free(ln0);

        snprintf(nw, sizeof(nw), "encoder.block.%d.layer.0.SelfAttention.q.weight", layer);
        rc = flux_linear_gguf(g, nw, nullptr, h, L, C, C, q);
        if (rc != RCRE_OK) break;

        snprintf(nw, sizeof(nw), "encoder.block.%d.layer.0.SelfAttention.k.weight", layer);
        rc = flux_linear_gguf(g, nw, nullptr, h, L, C, C, k);
        if (rc != RCRE_OK) break;

        snprintf(nw, sizeof(nw), "encoder.block.%d.layer.0.SelfAttention.v.weight", layer);
        rc = flux_linear_gguf(g, nw, nullptr, h, L, C, C, v);
        if (rc != RCRE_OK) break;

        /* T5 attention does NOT divide by sqrt(head_dim) (scale = 1.0f)! */
        flux_flash_attention(ao, q, k, v, L, H, D, 1.0f, false, rel_bias, pool);

        snprintf(nw, sizeof(nw), "encoder.block.%d.layer.0.SelfAttention.o.weight", layer);
        rc = flux_linear_gguf(g, nw, nullptr, ao, L, C, C, h);
        if (rc != RCRE_OK) break;
        for (size_t i = 0; i < L * C; ++i) x[i] += h[i];

        snprintf(nw, sizeof(nw), "encoder.block.%d.layer.1.layer_norm.weight", layer);
        float* ln1 = flux_dequant_tensor_f32(g, nw, nullptr);
        flux_rmsnorm(h, x, ln1, L, C, 1e-6f);
        free(ln1);

        snprintf(nw, sizeof(nw), "encoder.block.%d.layer.1.DenseReluDense.wi_0.weight", layer);
        rc = flux_linear_gguf(g, nw, nullptr, h, L, C, M, wi0);
        if (rc != RCRE_OK) break;

        snprintf(nw, sizeof(nw), "encoder.block.%d.layer.1.DenseReluDense.wi_1.weight", layer);
        rc = flux_linear_gguf(g, nw, nullptr, h, L, C, M, wi1);
        if (rc != RCRE_OK) break;

        flux_gelu_tanh_inplace(wi0, L * M);
        for (size_t i = 0; i < L * M; ++i) wi0[i] *= wi1[i];

        snprintf(nw, sizeof(nw), "encoder.block.%d.layer.1.DenseReluDense.wo.weight", layer);
        rc = flux_linear_gguf(g, nw, nullptr, wi0, L, M, C, h);
        if (rc != RCRE_OK) break;
        for (size_t i = 0; i < L * C; ++i) x[i] += h[i];
    }

    if (rc == RCRE_OK) {
        float* fln = flux_dequant_tensor_f32(g, "encoder.final_layer_norm.weight", nullptr);
        flux_rmsnorm(out_hidden, x, fln, L, C, 1e-6f);
        free(fln);
    }

    free(rel_bias); free(x); free(h); free(q); free(k); free(v); free(ao); free(wi0); free(wi1);
    return rc;
}
