/**
 * @file kv_cache.c
 * @brief RCRE Key-Value (KV) Cache Engine with F32/F16/Q8 Storage, SIMD Decode
 *        and Batched Prefill (ISO C23)
 */

#include "transformer_internal.h"
#include "rcre_io.h"
#ifdef RCRE_ENABLE_PROFILING
#include "rcre_prof.h"
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline size_t kv_slot_index(const RCRE_KVCache *cache, int l, int h, int pos) {
    return ((size_t)l * (size_t)cache->num_heads + (size_t)h) * (size_t)cache->max_seq_len + (size_t)pos;
}

static inline void kv_store_vec(RCRE_KVCache *cache, bool is_val, int l, int h, int pos, const float *src) {
    size_t slot = kv_slot_index(cache, l, h, pos);
    size_t d_k = (size_t)cache->head_dim;
    size_t elem_off = slot * d_k;

    if (cache->dtype == RCRE_KV_F32) {
        float *dst = (float*)(is_val ? cache->v_data : cache->k_data) + elem_off;
        memcpy(dst, src, d_k * sizeof(float));
    } else if (cache->dtype == RCRE_KV_F16) {
        uint16_t *dst = (uint16_t*)(is_val ? cache->v_data : cache->k_data) + elem_off;
        rcre_f32_to_f16(src, dst, d_k);
    } else {
        int8_t *dst = (int8_t*)(is_val ? cache->v_data : cache->k_data) + elem_off;
        float *scales = is_val ? cache->v_scales : cache->k_scales;
        float amax = 0.0f;
        for (size_t d = 0; d < d_k; d++) {
            float a = fabsf(src[d]);
            if (a > amax) amax = a;
        }
        float scale = amax / 127.0f;
        float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        scales[slot] = scale;
        for (size_t d = 0; d < d_k; d++) {
            long q = lrintf(src[d] * inv_scale);
            if (q > 127L) q = 127L;
            if (q < -127L) q = -127L;
            dst[d] = (int8_t)q;
        }
    }
}

static inline float kv_dot_slot(const RCRE_KVCache *cache, int l, int h, int s, const float *q_head) {
    size_t slot = kv_slot_index(cache, l, h, s);
    size_t d_k = (size_t)cache->head_dim;
    size_t elem_off = slot * d_k;

    if (cache->dtype == RCRE_KV_F32) {
        const float *k_slot = (const float*)cache->k_data + elem_off;
        return rcre_hal.dot_f32(q_head, k_slot, d_k);
    }
    if (cache->dtype == RCRE_KV_F16) {
        const uint16_t *k_slot = (const uint16_t*)cache->k_data + elem_off;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t acc = vdupq_n_f32(0.0f);
        size_t d = 0;
        for (; d + 4 <= d_k; d += 4) {
            float16x4_t hk = vld1_f16((const float16_t*)(k_slot + d));
            float32x4_t fk = vcvt_f32_f16(hk);
            float32x4_t fq = vld1q_f32(q_head + d);
            acc = vaddq_f32(acc, vmulq_f32(fq, fk));
        }
        float sum = vaddvq_f32(acc);
        for (; d < d_k; d++) {
            float fk = 0.0f;
            rcre_f16_to_f32(k_slot + d, &fk, 1);
            sum += q_head[d] * fk;
        }
        return sum;
#else
        float tmp[512];
        if (d_k <= 512) {
            rcre_f16_to_f32(k_slot, tmp, d_k);
            return rcre_hal.dot_f32(q_head, tmp, d_k);
        }
        float sum = 0.0f;
        for (size_t off = 0; off < d_k; off += 512) {
            size_t chunk = (d_k - off < 512) ? (d_k - off) : 512;
            rcre_f16_to_f32(k_slot + off, tmp, chunk);
            sum += rcre_hal.dot_f32(q_head + off, tmp, chunk);
        }
        return sum;
#endif
    }

    const int8_t *k_slot = (const int8_t*)cache->k_data + elem_off;
    float k_scale = cache->k_scales[slot];
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t d = 0;
    for (; d + 8 <= d_k; d += 8) {
        int8x8_t q8 = vld1_s8(k_slot + d);
        int16x8_t q16 = vmovl_s8(q8);
        int32x4_t lo = vmovl_s16(vget_low_s16(q16));
        int32x4_t hi = vmovl_s16(vget_high_s16(q16));
        acc0 = vaddq_f32(acc0, vmulq_f32(vld1q_f32(q_head + d),     vcvtq_f32_s32(lo)));
        acc1 = vaddq_f32(acc1, vmulq_f32(vld1q_f32(q_head + d + 4), vcvtq_f32_s32(hi)));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; d < d_k; d++) {
        sum += q_head[d] * (float)k_slot[d];
    }
    return sum * k_scale;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t d = 0;
    for (; d + 4 <= d_k; d += 4) {
        s0 += q_head[d]     * (float)k_slot[d];
        s1 += q_head[d + 1] * (float)k_slot[d + 1];
        s2 += q_head[d + 2] * (float)k_slot[d + 2];
        s3 += q_head[d + 3] * (float)k_slot[d + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; d < d_k; d++) {
        sum += q_head[d] * (float)k_slot[d];
    }
    return sum * k_scale;
#endif
}

static inline void kv_axpy_slot(const RCRE_KVCache *cache, int l, int h, int s, float w, float *out_head) {
    size_t slot = kv_slot_index(cache, l, h, s);
    size_t d_k = (size_t)cache->head_dim;
    size_t elem_off = slot * d_k;

    if (cache->dtype == RCRE_KV_F32) {
        const float *v_slot = (const float*)cache->v_data + elem_off;
        rcre_hal.axpy_f32(d_k, w, v_slot, out_head);
        return;
    }
    if (cache->dtype == RCRE_KV_F16) {
        const uint16_t *v_slot = (const uint16_t*)cache->v_data + elem_off;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vw = vdupq_n_f32(w);
        size_t d = 0;
        for (; d + 4 <= d_k; d += 4) {
            float16x4_t hv = vld1_f16((const float16_t*)(v_slot + d));
            float32x4_t fv = vcvt_f32_f16(hv);
            float32x4_t fo = vld1q_f32(out_head + d);
            vst1q_f32(out_head + d, vaddq_f32(fo, vmulq_f32(vw, fv)));
        }
        for (; d < d_k; d++) {
            float fv = 0.0f;
            rcre_f16_to_f32(v_slot + d, &fv, 1);
            out_head[d] += w * fv;
        }
#else
        float tmp[512];
        if (d_k <= 512) {
            rcre_f16_to_f32(v_slot, tmp, d_k);
            rcre_hal.axpy_f32(d_k, w, tmp, out_head);
        } else {
            for (size_t off = 0; off < d_k; off += 512) {
                size_t chunk = (d_k - off < 512) ? (d_k - off) : 512;
                rcre_f16_to_f32(v_slot + off, tmp, chunk);
                rcre_hal.axpy_f32(chunk, w, tmp, out_head + off);
            }
        }
#endif
        return;
    }

    const int8_t *v_slot = (const int8_t*)cache->v_data + elem_off;
    float ws = w * cache->v_scales[slot];
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vws = vdupq_n_f32(ws);
    size_t d = 0;
    for (; d + 8 <= d_k; d += 8) {
        int8x8_t q8 = vld1_s8(v_slot + d);
        int16x8_t q16 = vmovl_s8(q8);
        int32x4_t lo = vmovl_s16(vget_low_s16(q16));
        int32x4_t hi = vmovl_s16(vget_high_s16(q16));
        float32x4_t o0 = vld1q_f32(out_head + d);
        float32x4_t o1 = vld1q_f32(out_head + d + 4);
        vst1q_f32(out_head + d,     vaddq_f32(o0, vmulq_f32(vws, vcvtq_f32_s32(lo))));
        vst1q_f32(out_head + d + 4, vaddq_f32(o1, vmulq_f32(vws, vcvtq_f32_s32(hi))));
    }
    for (; d < d_k; d++) {
        out_head[d] += ws * (float)v_slot[d];
    }
#else
    size_t d = 0;
    for (; d + 4 <= d_k; d += 4) {
        out_head[d]     += ws * (float)v_slot[d];
        out_head[d + 1] += ws * (float)v_slot[d + 1];
        out_head[d + 2] += ws * (float)v_slot[d + 2];
        out_head[d + 3] += ws * (float)v_slot[d + 3];
    }
    for (; d < d_k; d++) {
        out_head[d] += ws * (float)v_slot[d];
    }
#endif
}

static void kv_dequant_head(const RCRE_KVCache *cache, bool is_val, int l, int h, int total_T, float *dst) {
    size_t base_slot = kv_slot_index(cache, l, h, 0);
    size_t d_k = (size_t)cache->head_dim;
    size_t total_elems = (size_t)total_T * d_k;

    if (cache->dtype == RCRE_KV_F16) {
        const uint16_t *src = (const uint16_t*)(is_val ? cache->v_data : cache->k_data) + base_slot * d_k;
        rcre_f16_to_f32(src, dst, total_elems);
    } else if (cache->dtype == RCRE_KV_Q8) {
        const int8_t *src = (const int8_t*)(is_val ? cache->v_data : cache->k_data) + base_slot * d_k;
        const float *scales = (is_val ? cache->v_scales : cache->k_scales) + base_slot;
        for (int s = 0; s < total_T; s++) {
            float sc = scales[s];
            const int8_t *row = src + (size_t)s * d_k;
            float *out = dst + (size_t)s * d_k;
            for (size_t d = 0; d < d_k; d++) {
                out[d] = sc * (float)row[d];
            }
        }
    }
}

RCRE_KVCache* rcre_kv_cache_create_ex(RCRE_GPTConfig config, RCRE_KVDType dtype, RCRE_Arena *arena) {
    /* The cache layout must match what the attention kernels index with
     * (d_k = embed_dim / num_heads); a mismatched head_dim here would cause
     * out-of-bounds cache writes during forward_token. */
    if (config.num_layers <= 0 || config.num_heads <= 0 || config.seq_len <= 0 ||
        config.embed_dim <= 0 || (config.embed_dim % config.num_heads) != 0 ||
        config.head_dim != config.embed_dim / config.num_heads) {
        return nullptr;
    }
    size_t elem_size = 0;
    switch (dtype) {
        case RCRE_KV_F32: elem_size = sizeof(float); break;
        case RCRE_KV_F16: elem_size = sizeof(uint16_t); break;
        case RCRE_KV_Q8:  elem_size = sizeof(int8_t); break;
        default: return nullptr;
    }

    bool owns_heap = (arena == nullptr);
    RCRE_KVCache *cache = (RCRE_KVCache*)rcre_transformer_alloc_mem(arena, sizeof(RCRE_KVCache), alignof(RCRE_KVCache));
    if (!cache) return nullptr;
    memset(cache, 0, sizeof(*cache));

    int L = config.num_layers;
    int H = config.num_heads;
    int max_T = config.seq_len;
    int d_k = config.head_dim;
    size_t slots = (size_t)L * (size_t)H * (size_t)max_T;
    size_t elems = slots * (size_t)d_k;
    size_t data_bytes = elems * elem_size;
    size_t scale_bytes = (dtype == RCRE_KV_Q8) ? (slots * sizeof(float)) : 0;

    cache->dtype = dtype;
    cache->num_layers = L;
    cache->num_heads = H;
    cache->head_dim = d_k;
    cache->max_seq_len = max_T;
    cache->current_pos = 0;
    cache->arena = arena;
    cache->owns_heap = owns_heap;
    cache->storage_bytes = 2u * (data_bytes + scale_bytes);

    cache->k_data = rcre_transformer_alloc_mem(arena, data_bytes, 64);
    cache->v_data = rcre_transformer_alloc_mem(arena, data_bytes, 64);
    if (!cache->k_data || !cache->v_data) {
        rcre_kv_cache_free(cache);
        return nullptr;
    }
    memset(cache->k_data, 0, data_bytes);
    memset(cache->v_data, 0, data_bytes);

    if (dtype == RCRE_KV_Q8) {
        cache->k_scales = (float*)rcre_transformer_alloc_mem(arena, scale_bytes, 64);
        cache->v_scales = (float*)rcre_transformer_alloc_mem(arena, scale_bytes, 64);
        if (!cache->k_scales || !cache->v_scales) {
            rcre_kv_cache_free(cache);
            return nullptr;
        }
        memset(cache->k_scales, 0, scale_bytes);
        memset(cache->v_scales, 0, scale_bytes);
    }

    if (dtype == RCRE_KV_F32) {
        cache->k = (float*)cache->k_data;
        cache->v = (float*)cache->v_data;
    } else {
        cache->k = nullptr;
        cache->v = nullptr;
    }
    return cache;
}

RCRE_KVCache* rcre_kv_cache_create(RCRE_GPTConfig config, RCRE_Arena *arena) {
    return rcre_kv_cache_create_ex(config, RCRE_KV_F32, arena);
}

void rcre_kv_cache_reset(RCRE_KVCache *cache) {
    if (cache) {
        cache->current_pos = 0;
    }
}

void rcre_kv_cache_free(RCRE_KVCache *cache) {
    if (!cache) return;
    if (cache->owns_heap) {
        if (cache->k_data) free(cache->k_data);
        if (cache->v_data) free(cache->v_data);
        if (cache->k_scales) free(cache->k_scales);
        if (cache->v_scales) free(cache->v_scales);
        free(cache);
    }
}

bool rcre_gpt_forward_token(
    RCRE_GPTModel *model,
    RCRE_KVCache *cache,
    int token,
    int pos,
    float *out_logits
) {
    if (!model || !cache || !out_logits) return false;
#ifdef RCRE_ENABLE_PROFILING
    RCRE_ProfScope prof_z = rcre_prof_scope_begin(rcre_prof_global(), "gpt_forward_token");
#endif
    if (!rcre_hal.dot_f32) rcre_hal_init();

    const RCRE_GPTConfig *cfg = &model->config;
    int C = cfg->embed_dim;
    int H = cfg->num_heads;
    int L = cfg->num_layers;
    int M = cfg->mlp_dim;
    int V = cfg->vocab_size;
    int max_T = cfg->seq_len;
    int d_k = cfg->head_dim;
    float scale = 1.0f / sqrtf((float)d_k);

    if (pos < 0 || pos >= max_T || token < 0 || token >= V ||
        cache->num_layers != L || cache->num_heads != H || cache->head_dim != d_k ||
        pos >= cache->max_seq_len) {
#ifdef RCRE_ENABLE_PROFILING
        rcre_prof_scope_end(&prof_z);
#endif
        return false;
    }

    GPTScratch scratch = {0};
    gpt_scratch_begin(&scratch, model->arena);
    float *x        = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)C);
    float *x_norm   = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)C);
    float *q        = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)C);
    float *k        = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)C);
    float *v        = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)C);
    float *att_out  = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)C);
    float *proj_out = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)C);
    float *fc1_out  = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)M);
    float *gelu_out = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)M);
    float *fc2_out  = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)C);
    float *scores   = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)(pos + 1));
    if (!x || !x_norm || !q || !k || !v || !att_out || !proj_out ||
        !fc1_out || !gelu_out || !fc2_out || !scores) {
        gpt_scratch_end(&scratch);
#ifdef RCRE_ENABLE_PROFILING
        rcre_prof_scope_end(&prof_z);
#endif
        return false;
    }
    float mean = 0.0f, rstd = 0.0f;

    /* 1. Embedding: wte[token] + wpe[pos] */
    const float *wte_row = model->wte + (size_t)token * (size_t)C;
    const float *wpe_row = model->wpe + (size_t)pos * (size_t)C;
    for (int c = 0; c < C; c++) {
        x[c] = wte_row[c] + wpe_row[c];
    }

    /* 2. Transformer Blocks */
    for (int l = 0; l < L; l++) {
        RCRE_GPTBlockWeights *w = &model->blocks[l];

        rcre_transformer_layernorm_forward(x_norm, &mean, &rstd, x, w->ln1_w, w->ln1_b, 1, C);

        rcre_transformer_linear_forward(q, x_norm, w->q_w, w->q_b, 1, C, C);
        rcre_transformer_linear_forward(k, x_norm, w->k_w, w->k_b, 1, C, C);
        rcre_transformer_linear_forward(v, x_norm, w->v_w, w->v_b, 1, C, C);

        /* Store k and v into KV-cache at position pos */
        for (int h = 0; h < H; h++) {
            kv_store_vec(cache, false, l, h, pos, k + (size_t)h * (size_t)d_k);
            kv_store_vec(cache, true,  l, h, pos, v + (size_t)h * (size_t)d_k);
        }

        /* SIMD Attention over cached keys and values (row-major AXPY over V) */
        for (int h = 0; h < H; h++) {
            const float *q_head = q + (size_t)h * (size_t)d_k;
            float *out_head = att_out + (size_t)h * (size_t)d_k;

            float max_s = -1e9f;
            for (int s = 0; s <= pos; s++) {
                float dot = kv_dot_slot(cache, l, h, s, q_head) * scale;
                scores[s] = dot;
                if (dot > max_s) max_s = dot;
            }

            float sum = 0.0f;
            for (int s = 0; s <= pos; s++) {
                float e = expf(scores[s] - max_s);
                scores[s] = e;
                sum += e;
            }
            float inv_sum = 1.0f / sum;

            memset(out_head, 0, sizeof(float) * (size_t)d_k);
            for (int s = 0; s <= pos; s++) {
                kv_axpy_slot(cache, l, h, s, scores[s] * inv_sum, out_head);
            }
        }

        rcre_transformer_linear_forward(proj_out, att_out, w->proj_w, w->proj_b, 1, C, C);
        rcre_hal.axpy_f32((size_t)C, 1.0f, proj_out, x);

        rcre_transformer_layernorm_forward(x_norm, &mean, &rstd, x, w->ln2_w, w->ln2_b, 1, C);

        rcre_transformer_linear_forward(fc1_out, x_norm, w->fc1_w, w->fc1_b, 1, C, M);
        rcre_transformer_gelu_forward(gelu_out, fc1_out, M);
        rcre_transformer_linear_forward(fc2_out, gelu_out, w->fc2_w, w->fc2_b, 1, M, C);

        rcre_hal.axpy_f32((size_t)C, 1.0f, fc2_out, x);
    }

    /* 3. Final LayerNorm */
    rcre_transformer_layernorm_forward(x_norm, &mean, &rstd, x, model->ln_f_w, model->ln_f_b, 1, C);

    /* 4. LM Head Projection */
    rcre_transformer_linear_forward(out_logits, x_norm, model->head_w, nullptr, 1, C, V);

    gpt_scratch_end(&scratch);
    cache->current_pos = pos + 1;
#ifdef RCRE_ENABLE_PROFILING
    rcre_prof_scope_end(&prof_z);
#endif
    return true;
}

bool rcre_gpt_forward_tokens(
    RCRE_GPTModel *model,
    RCRE_KVCache *cache,
    const int *tokens,
    int num_tokens,
    int start_pos,
    float *out_last_logits
) {
    if (!model || !cache || !tokens || num_tokens <= 0 || start_pos < 0) return false;
    if (num_tokens == 1 && out_last_logits != nullptr) {
        return rcre_gpt_forward_token(model, cache, tokens[0], start_pos, out_last_logits);
    }

#ifdef RCRE_ENABLE_PROFILING
    RCRE_ProfScope prof_z = rcre_prof_scope_begin(rcre_prof_global(), "gpt_forward_tokens");
#endif
    if (!rcre_hal.dot_f32) rcre_hal_init();

    const RCRE_GPTConfig *cfg = &model->config;
    int C = cfg->embed_dim;
    int H = cfg->num_heads;
    int L = cfg->num_layers;
    int M = cfg->mlp_dim;
    int V = cfg->vocab_size;
    int max_T = cfg->seq_len;
    int d_k = cfg->head_dim;
    int N = num_tokens;
    int total_T = start_pos + N;
    float scale = 1.0f / sqrtf((float)d_k);

    if (total_T > max_T || total_T > cache->max_seq_len ||
        cache->num_layers != L || cache->num_heads != H || cache->head_dim != d_k) {
#ifdef RCRE_ENABLE_PROFILING
        rcre_prof_scope_end(&prof_z);
#endif
        return false;
    }
    for (int t = 0; t < N; t++) {
        if (tokens[t] < 0 || tokens[t] >= V) {
#ifdef RCRE_ENABLE_PROFILING
            rcre_prof_scope_end(&prof_z);
#endif
            return false;
        }
    }

    size_t nc = (size_t)N * (size_t)C;
    size_t nm = (size_t)N * (size_t)M;
    GPTScratch scratch = {0};
    gpt_scratch_begin(&scratch, model->arena);
    float *x        = gpt_scratch_alloc(&scratch, sizeof(float) * nc);
    float *x_norm   = gpt_scratch_alloc(&scratch, sizeof(float) * nc);
    float *q        = gpt_scratch_alloc(&scratch, sizeof(float) * nc);
    float *k        = gpt_scratch_alloc(&scratch, sizeof(float) * nc);
    float *v        = gpt_scratch_alloc(&scratch, sizeof(float) * nc);
    float *att_out  = gpt_scratch_alloc(&scratch, sizeof(float) * nc);
    float *proj_out = gpt_scratch_alloc(&scratch, sizeof(float) * nc);
    float *fc1_out  = gpt_scratch_alloc(&scratch, sizeof(float) * nm);
    float *gelu_out = gpt_scratch_alloc(&scratch, sizeof(float) * nm);
    float *fc2_out  = gpt_scratch_alloc(&scratch, sizeof(float) * nc);
    float *scores   = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)N * (size_t)total_T);
    float *mean     = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)N);
    float *rstd     = gpt_scratch_alloc(&scratch, sizeof(float) * (size_t)N);
    float *k_panel  = nullptr;
    float *v_panel  = nullptr;
    if (cache->dtype != RCRE_KV_F32) {
        size_t panel_bytes = sizeof(float) * (size_t)total_T * (size_t)d_k;
        k_panel = gpt_scratch_alloc(&scratch, panel_bytes);
        v_panel = gpt_scratch_alloc(&scratch, panel_bytes);
    }

    if (!x || !x_norm || !q || !k || !v || !att_out || !proj_out ||
        !fc1_out || !gelu_out || !fc2_out || !scores || !mean || !rstd ||
        (cache->dtype != RCRE_KV_F32 && (!k_panel || !v_panel))) {
        gpt_scratch_end(&scratch);
#ifdef RCRE_ENABLE_PROFILING
        rcre_prof_scope_end(&prof_z);
#endif
        return false;
    }

    /* 1. Batched Embedding: wte[tokens[t]] + wpe[start_pos + t] */
    for (int t = 0; t < N; t++) {
        const float *wte_row = model->wte + (size_t)tokens[t] * (size_t)C;
        const float *wpe_row = model->wpe + (size_t)(start_pos + t) * (size_t)C;
        float *x_row = x + (size_t)t * (size_t)C;
        for (int c = 0; c < C; c++) {
            x_row[c] = wte_row[c] + wpe_row[c];
        }
    }

    /* 2. Batched Transformer Blocks via BLIS-style GEMM */
    for (int l = 0; l < L; l++) {
        RCRE_GPTBlockWeights *w = &model->blocks[l];

        rcre_transformer_layernorm_forward(x_norm, mean, rstd, x, w->ln1_w, w->ln1_b, N, C);
        rcre_transformer_linear_forward(q, x_norm, w->q_w, w->q_b, N, C, C);
        rcre_transformer_linear_forward(k, x_norm, w->k_w, w->k_b, N, C, C);
        rcre_transformer_linear_forward(v, x_norm, w->v_w, w->v_b, N, C, C);

        /* Populate KV-cache for all N tokens */
        for (int t = 0; t < N; t++) {
            const float *k_row = k + (size_t)t * (size_t)C;
            const float *v_row = v + (size_t)t * (size_t)C;
            for (int h = 0; h < H; h++) {
                kv_store_vec(cache, false, l, h, start_pos + t, k_row + (size_t)h * (size_t)d_k);
                kv_store_vec(cache, true,  l, h, start_pos + t, v_row + (size_t)h * (size_t)d_k);
            }
        }

        /* Per-head GEMM Attention: scores = scale * Q_h * K_h^T, att = softmax(scores) * V_h */
        for (int h = 0; h < H; h++) {
            const float *K_h = nullptr;
            const float *V_h = nullptr;
            if (cache->dtype == RCRE_KV_F32) {
                size_t base_off = kv_slot_index(cache, l, h, 0) * (size_t)d_k;
                K_h = (const float*)cache->k_data + base_off;
                V_h = (const float*)cache->v_data + base_off;
            } else {
                kv_dequant_head(cache, false, l, h, total_T, k_panel);
                kv_dequant_head(cache, true,  l, h, total_T, v_panel);
                K_h = k_panel;
                V_h = v_panel;
            }

            rcre_linalg_gemm_f32_ex(
                false, true,
                (size_t)N, (size_t)total_T, (size_t)d_k,
                scale,
                q + (size_t)h * (size_t)d_k, (size_t)C,
                K_h, (size_t)d_k,
                0.0f,
                scores, (size_t)total_T,
                model->arena
            );

            /* Causal mask + softmax per query row */
            for (int tq = 0; tq < N; tq++) {
                int max_k = start_pos + tq;
                float *row = scores + (size_t)tq * (size_t)total_T;
                float max_s = -1e9f;
                for (int tk = 0; tk <= max_k; tk++) {
                    if (row[tk] > max_s) max_s = row[tk];
                }
                float sum = 0.0f;
                for (int tk = 0; tk <= max_k; tk++) {
                    float e = expf(row[tk] - max_s);
                    row[tk] = e;
                    sum += e;
                }
                float inv_sum = 1.0f / sum;
                for (int tk = 0; tk <= max_k; tk++) {
                    row[tk] *= inv_sum;
                }
                for (int tk = max_k + 1; tk < total_T; tk++) {
                    row[tk] = 0.0f;
                }
            }

            rcre_linalg_gemm_f32_ex(
                false, false,
                (size_t)N, (size_t)d_k, (size_t)total_T,
                1.0f,
                scores, (size_t)total_T,
                V_h, (size_t)d_k,
                0.0f,
                att_out + (size_t)h * (size_t)d_k, (size_t)C,
                model->arena
            );
        }

        rcre_transformer_linear_forward(proj_out, att_out, w->proj_w, w->proj_b, N, C, C);
        rcre_hal.axpy_f32(nc, 1.0f, proj_out, x);

        rcre_transformer_layernorm_forward(x_norm, mean, rstd, x, w->ln2_w, w->ln2_b, N, C);
        rcre_transformer_linear_forward(fc1_out, x_norm, w->fc1_w, w->fc1_b, N, C, M);
        rcre_transformer_gelu_forward(gelu_out, fc1_out, N * M);
        rcre_transformer_linear_forward(fc2_out, gelu_out, w->fc2_w, w->fc2_b, N, M, C);
        rcre_hal.axpy_f32(nc, 1.0f, fc2_out, x);
    }

    /* 3 & 4. Final LayerNorm + LM Head on last token only (when requested) */
    if (out_last_logits != nullptr) {
        float m_last = 0.0f, r_last = 0.0f;
        const float *x_last = x + (size_t)(N - 1) * (size_t)C;
        rcre_transformer_layernorm_forward(x_norm, &m_last, &r_last, x_last, model->ln_f_w, model->ln_f_b, 1, C);
        rcre_transformer_linear_forward(out_last_logits, x_norm, model->head_w, nullptr, 1, C, V);
    }

    gpt_scratch_end(&scratch);
    cache->current_pos = total_T;
#ifdef RCRE_ENABLE_PROFILING
    rcre_prof_scope_end(&prof_z);
#endif
    return true;
}
