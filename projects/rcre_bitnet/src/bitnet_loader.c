/**
 * @file bitnet_loader.c
 * @brief Zero-Dependency BitNet b1.58 Engine Loader (SafeTensors + GGUF -> TL1 + Q8_0 Head)
 *        with F16 KV-Cache & Batched TL1 CPU Prefill.
 */

#include "bitnet_loader.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char* bn_read_file_text(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return nullptr; }
    fseek(f, 0, SEEK_SET);
    char* buf = (char*)malloc((size_t)sz + 1U);
    if (!buf) { fclose(f); return nullptr; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[nr] = '\0';
    if (out_len) *out_len = nr;
    return buf;
}

static bool bn_json_get_u64(const char* json, const char* key, uint64_t* out_v) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), ':');
    if (!p) return false;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    char* endp = nullptr;
    unsigned long long v = strtoull(p, &endp, 10);
    if (endp == p) return false;
    *out_v = (uint64_t)v;
    return true;
}

static bool bn_json_get_f32(const char* json, const char* key, float* out_v) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), ':');
    if (!p) return false;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    char* endp = nullptr;
    float v = strtof(p, &endp);
    if (endp == p) return false;
    *out_v = v;
    return true;
}

static size_t bn_resolve_threads(size_t threads) {
    if (threads > 0) return threads;
    RCRE_CpuTopology topo = rcre_cpu_get_topology();
    size_t t = topo.perf_cores > 0 ? topo.perf_cores : (topo.logical_cores > 0 ? topo.logical_cores : 4U);
    if (t > 8U) t = 8U;
    return t;
}

/* ========================================================================= */
/* F16 KV-Cache State                                                        */
/* ========================================================================= */

RCRE_NODISCARD RCRE_BitNetState* rcre_bitnet_state_create(const RCRE_LlamaConfig* cfg) {
    if (!cfg || cfg->dim == 0 || cfg->n_heads == 0 || cfg->n_kv_heads == 0) return nullptr;
    size_t kv_dim = (cfg->dim / cfg->n_heads) * cfg->n_kv_heads;
    size_t kv_elems = cfg->n_layers * cfg->max_seq_len * kv_dim;
    RCRE_BitNetState* s = (RCRE_BitNetState*)calloc(1, sizeof(RCRE_BitNetState));
    if (!s) return nullptr;
    s->cfg = *cfg;
    s->x               = (float*)calloc(cfg->dim, sizeof(float));
    s->xb              = (float*)calloc(cfg->dim, sizeof(float));
    s->xb2             = (float*)calloc(cfg->dim, sizeof(float));
    s->hb              = (float*)calloc(cfg->hidden_dim, sizeof(float));
    s->hb2             = (float*)calloc(cfg->hidden_dim, sizeof(float));
    s->q               = (float*)calloc(cfg->dim, sizeof(float));
    s->k               = (float*)calloc(kv_dim, sizeof(float));
    s->v               = (float*)calloc(kv_dim, sizeof(float));
    s->att_out         = (float*)calloc(cfg->dim, sizeof(float));
    s->logits          = (float*)calloc(cfg->vocab_size, sizeof(float));
    s->key_cache_f16   = (uint16_t*)calloc(kv_elems, sizeof(uint16_t));
    s->value_cache_f16 = (uint16_t*)calloc(kv_elems, sizeof(uint16_t));
    s->kv_bytes        = 2U * kv_elems * sizeof(uint16_t);
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q || !s->k || !s->v ||
        !s->att_out || !s->logits || !s->key_cache_f16 || !s->value_cache_f16) {
        rcre_bitnet_state_free(s);
        return nullptr;
    }
    return s;
}

void rcre_bitnet_state_reset(RCRE_BitNetState* st) {
    if (!st) return;
    size_t kv_dim = (st->cfg.dim / st->cfg.n_heads) * st->cfg.n_kv_heads;
    size_t nbytes = st->cfg.n_layers * st->cfg.max_seq_len * kv_dim * sizeof(uint16_t);
    memset(st->key_cache_f16, 0, nbytes);
    memset(st->value_cache_f16, 0, nbytes);
}

void rcre_bitnet_state_free(RCRE_BitNetState* st) {
    if (!st) return;
    free(st->x); free(st->xb); free(st->xb2);
    free(st->hb); free(st->hb2);
    free(st->q); free(st->k); free(st->v);
    free(st->att_out); free(st->logits);
    free(st->key_cache_f16); free(st->value_cache_f16);
    free(st);
}

static void bn_flash_attention_gqa_f16(
    float* out,
    const float* q,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t seq_len,
    size_t kv_stride_elems
) {
    size_t kv_mul = n_heads / n_kv_heads;
    if (kv_mul == 0) kv_mul = 1;
    float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);
    float kh_f32[256];
    float vh_f32[256];
    if (head_dim > 256U) return;

    for (size_t h = 0; h < n_heads; ++h) {
        const float* qh = q + h * head_dim;
        float* oh = out + h * head_dim;
        size_t kv_h = h / kv_mul;
        for (size_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;

        float m_prev = -1e30f;
        float l_prev = 0.0f;
        for (size_t t = 0; t < seq_len; ++t) {
            rcre_f16_to_f32(k_cache_f16 + t * kv_stride_elems + kv_h * head_dim, kh_f32, head_dim);
            rcre_f16_to_f32(v_cache_f16 + t * kv_stride_elems + kv_h * head_dim, vh_f32, head_dim);
            float score = rcre_hal.dot_f32(qh, kh_f32, head_dim) * inv_sqrt_d;
            float m_new = (score > m_prev) ? score : m_prev;
            float exp_prev = (l_prev > 0.0f) ? expf(m_prev - m_new) : 0.0f;
            float exp_cur  = expf(score - m_new);
            float l_new    = l_prev * exp_prev + exp_cur;
            for (size_t d = 0; d < head_dim; ++d) oh[d] = oh[d] * exp_prev + exp_cur * vh_f32[d];
            m_prev = m_new;
            l_prev = l_new;
        }
        float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        for (size_t d = 0; d < head_dim; ++d) oh[d] *= inv_l;
    }
}

/* ========================================================================= */
/* Weight Allocation & Loaders                                               */
/* ========================================================================= */

static int bn_alloc_layer_arrays(RCRE_BitNetEngine* eng) {
    size_t L = eng->cfg.n_layers;
    eng->rms_att      = (float**)calloc(L, sizeof(float*));
    eng->rms_ffn      = (float**)calloc(L, sizeof(float*));
    eng->rms_attn_sub = (float**)calloc(L, sizeof(float*));
    eng->rms_ffn_sub  = (float**)calloc(L, sizeof(float*));
    eng->wq     = (RCRE_BitNetTL1Weight*)calloc(L, sizeof(RCRE_BitNetTL1Weight));
    eng->wk     = (RCRE_BitNetTL1Weight*)calloc(L, sizeof(RCRE_BitNetTL1Weight));
    eng->wv     = (RCRE_BitNetTL1Weight*)calloc(L, sizeof(RCRE_BitNetTL1Weight));
    eng->wo     = (RCRE_BitNetTL1Weight*)calloc(L, sizeof(RCRE_BitNetTL1Weight));
    eng->w_gate = (RCRE_BitNetTL1Weight*)calloc(L, sizeof(RCRE_BitNetTL1Weight));
    eng->w_up   = (RCRE_BitNetTL1Weight*)calloc(L, sizeof(RCRE_BitNetTL1Weight));
    eng->w_down = (RCRE_BitNetTL1Weight*)calloc(L, sizeof(RCRE_BitNetTL1Weight));
    if (!eng->rms_att || !eng->rms_ffn || !eng->rms_attn_sub || !eng->rms_ffn_sub ||
        !eng->wq || !eng->wk || !eng->wv || !eng->wo ||
        !eng->w_gate || !eng->w_up || !eng->w_down) {
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    size_t max_k = (eng->cfg.dim > eng->cfg.hidden_dim) ? eng->cfg.dim : eng->cfg.hidden_dim;
    size_t kp_pad = (((max_k + 1U) / 2U) + 1U) & ~(size_t)1U;
    /* Sized for B=8 batched TL1 prefill LUTs + Q8_0 head scratch */
    size_t tl1_batch_scratch = 8U * (max_k + 2U * kp_pad * 16U + 128U) + 65536U;
    size_t q8_scratch = ((eng->cfg.dim + 31U) / 32U) * sizeof(RCRE_BlockQ8_0) + 4096U;
    eng->scratch = rcre_arena_create(tl1_batch_scratch > q8_scratch ? tl1_batch_scratch : q8_scratch);
    return eng->scratch ? RCRE_OK : RCRE_ERR_OUT_OF_MEMORY;
}

static size_t bn_estimate_tl1_arena(const RCRE_LlamaConfig* c) {
    size_t kv_dim = (c->dim / c->n_heads) * c->n_kv_heads;
    size_t per_layer = 0;
    per_layer += rcre_bitnet_tl1_nbytes(c->dim, c->dim, nullptr, nullptr) + 64U;
    per_layer += rcre_bitnet_tl1_nbytes(kv_dim, c->dim, nullptr, nullptr) + 64U;
    per_layer += rcre_bitnet_tl1_nbytes(kv_dim, c->dim, nullptr, nullptr) + 64U;
    per_layer += rcre_bitnet_tl1_nbytes(c->dim, c->dim, nullptr, nullptr) + 64U;
    per_layer += rcre_bitnet_tl1_nbytes(c->hidden_dim, c->dim, nullptr, nullptr) + 64U;
    per_layer += rcre_bitnet_tl1_nbytes(c->hidden_dim, c->dim, nullptr, nullptr) + 64U;
    per_layer += rcre_bitnet_tl1_nbytes(c->dim, c->hidden_dim, nullptr, nullptr) + 64U;
    return c->n_layers * per_layer + 4U * 1024U * 1024U;
}

static const RCRE_SafeTensorEntry* bn_find_st_entry(const RCRE_SafeTensorsArchive* st, const char* name) {
    RCRE_Slice target = rcre_slice_from_cstr(name);
    for (size_t i = 0; i < st->num_tensors; ++i) {
        if (rcre_slice_eq(st->entries[i].name, target)) return &st->entries[i];
    }
    return nullptr;
}

static int bn_load_st_f32(const RCRE_SafeTensorsArchive* st, const char* name,
                          RCRE_Arena* tmp, float** out_ptr, size_t expected) {
    const RCRE_SafeTensorEntry* entry = bn_find_st_entry(st, name);
    if (!entry) return RCRE_ERR_IO;
    size_t numel = 1;
    for (uint8_t d = 0; d < entry->ndim; ++d) numel *= entry->shape[d];
    if (numel != expected) return RCRE_ERR_SHAPE_MISMATCH;

    const uint8_t* raw = st->map.data + st->data_base_offset + entry->data_offset;
    float* dst = (float*)malloc(expected * sizeof(float));
    if (!dst) return RCRE_ERR_OUT_OF_MEMORY;

    if (entry->dtype == RCRE_DTYPE_F32) {
        memcpy(dst, raw, expected * sizeof(float));
    } else if (entry->dtype == RCRE_DTYPE_BF16) {
        rcre_bf16_to_f32(raw, dst, expected);
    } else if (entry->dtype == RCRE_DTYPE_F16) {
        rcre_f16_to_f32(raw, dst, expected);
    } else {
        free(dst);
        RCRE_ArenaTemp mk = rcre_arena_temp_begin(tmp);
        RCRE_Tensor t = {0};
        int rc = rcre_io_safetensors_get_tensor_f32(st, name, tmp, &t);
        if (rc != RCRE_OK || t.numel != expected) {
            rcre_arena_temp_end(mk);
            return RCRE_ERR_IO;
        }
        dst = (float*)malloc(expected * sizeof(float));
        if (!dst) { rcre_arena_temp_end(mk); return RCRE_ERR_OUT_OF_MEMORY; }
        memcpy(dst, t.data, expected * sizeof(float));
        rcre_arena_temp_end(mk);
    }
    *out_ptr = dst;
    return RCRE_OK;
}

typedef struct {
    const uint16_t* src_bf16;
    const float*    src_f32;
    uint8_t*        dst_q8;
    size_t          rows;
    size_t          cols;
    size_t          row_bytes;
    size_t          slab_rows;
} BNQuantHeadTask;

static void bn_quant_head_worker(void* arg, size_t task_id) {
    const BNQuantHeadTask* t = (const BNQuantHeadTask*)arg;
    size_t r0 = task_id * t->slab_rows;
    size_t r1 = r0 + t->slab_rows;
    if (r1 > t->rows) r1 = t->rows;
    float stack_row[4096];
    float* row_f32 = (t->cols <= 4096U) ? stack_row : (float*)malloc(t->cols * sizeof(float));
    if (!row_f32) return;
    for (size_t r = r0; r < r1; ++r) {
        const float* src = nullptr;
        if (t->src_bf16) {
            rcre_bf16_to_f32(t->src_bf16 + r * t->cols, row_f32, t->cols);
            src = row_f32;
        } else {
            src = t->src_f32 + r * t->cols;
        }
        rcre_quantize_q8_0(src, t->dst_q8 + r * t->row_bytes, t->cols);
    }
    if (row_f32 != stack_row) free(row_f32);
}

static int bn_quantize_head_q8_0(RCRE_BitNetEngine* eng, size_t rows, size_t cols) {
    size_t row_bytes = ((cols + RCRE_QK8_0 - 1U) / RCRE_QK8_0) * sizeof(RCRE_BlockQ8_0);
    size_t total = rows * row_bytes;
    uint8_t* dst = (uint8_t*)malloc(total);
    if (!dst) return RCRE_ERR_OUT_OF_MEMORY;

    const size_t slab = 256U;
    size_t n_tasks = (rows + slab - 1U) / slab;
    BNQuantHeadTask task = {
        .src_bf16  = eng->tok_emb_bf16,
        .src_f32   = eng->tok_emb,
        .dst_q8    = dst,
        .rows      = rows,
        .cols      = cols,
        .row_bytes = row_bytes,
        .slab_rows = slab
    };
    if (eng->pool && n_tasks >= 2U) {
        rcre_threadpool_parallel_for(eng->pool, n_tasks, bn_quant_head_worker, &task);
    } else {
        for (size_t t = 0; t < n_tasks; ++t) bn_quant_head_worker(&task, t);
    }
    eng->lm_head = dst;
    eng->head_wtype = RCRE_LLM_W_Q8_0;
    eng->head_bytes = total;
    return RCRE_OK;
}

static int bn_load_st_bitlinear_tl1(const RCRE_SafeTensorsArchive* st,
                                    const char* base_name,
                                    size_t rows, size_t cols,
                                    RCRE_Arena* weight_arena,
                                    RCRE_Arena* tmp_arena,
                                    RCRE_BitNetTL1Weight* out_tl1,
                                    size_t* packed_bytes_acc) {
    char wname[256], sname[256];
    snprintf(wname, sizeof(wname), "%s.weight", base_name);
    snprintf(sname, sizeof(sname), "%s.weight_scale", base_name);

    RCRE_ArenaTemp mk = rcre_arena_temp_begin(tmp_arena);
    RCRE_Tensor wt = {0};
    int rc = rcre_io_safetensors_get_tensor(st, wname, tmp_arena, &wt);
    if (rc != RCRE_OK) {
        rcre_arena_temp_end(mk);
        return rc;
    }

    if (wt.dtype == RCRE_DTYPE_U8 && wt.ndim == 2 &&
        wt.shape[0] * 4U == rows && wt.shape[1] == cols) {
        /* HF AutoBitLinear (offline mode) multiplies output directly by weight_scale. */
        float w_scale = 1.0f;
        float* sc_buf = nullptr;
        if (bn_load_st_f32(st, sname, tmp_arena, &sc_buf, 1) == RCRE_OK && sc_buf) {
            w_scale = sc_buf[0];
            free(sc_buf);
        }
        rc = rcre_bitnet_pack_tl1_from_hf_u8((const uint8_t*)wt.data,
                                             wt.shape[0], cols, w_scale,
                                             weight_arena, out_tl1);
    } else {
        RCRE_Tensor wf = {0};
        rc = rcre_io_safetensors_get_tensor_f32(st, wname, tmp_arena, &wf);
        if (rc == RCRE_OK && wf.numel == rows * cols) {
            rc = rcre_bitnet_pack_tl1_from_f32((const float*)wf.data,
                                               rows, cols, weight_arena, out_tl1);
        } else {
            rc = RCRE_ERR_SHAPE_MISMATCH;
        }
    }
    rcre_arena_temp_end(mk);
    if (rc == RCRE_OK && packed_bytes_acc) {
        *packed_bytes_acc += out_tl1->rows_pad * (out_tl1->k_pairs_pad / 2U);
    }
    return rc;
}

RCRE_NODISCARD int rcre_bitnet_engine_load_safetensors_dir(
    const char* dir_path,
    size_t threads,
    RCRE_BitNetEngine* out
) {
    if (!dir_path || !out) return RCRE_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    char cfg_path[512], st_path[512];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", dir_path);
    snprintf(st_path, sizeof(st_path), "%s/model.safetensors", dir_path);

    char* cfg_json = bn_read_file_text(cfg_path, nullptr);
    if (!cfg_json) return RCRE_ERR_IO;

    uint64_t hidden = 0, inter = 0, layers = 0, heads = 0, kv_heads = 0, vocab = 0, max_pos = 4096;
    float eps = 1e-5f, rope_theta = 500000.0f;
    bool ok = bn_json_get_u64(cfg_json, "hidden_size", &hidden) &&
              bn_json_get_u64(cfg_json, "intermediate_size", &inter) &&
              bn_json_get_u64(cfg_json, "num_hidden_layers", &layers) &&
              bn_json_get_u64(cfg_json, "num_attention_heads", &heads) &&
              bn_json_get_u64(cfg_json, "vocab_size", &vocab);
    if (!bn_json_get_u64(cfg_json, "num_key_value_heads", &kv_heads)) kv_heads = heads;
    (void)bn_json_get_u64(cfg_json, "max_position_embeddings", &max_pos);
    (void)bn_json_get_f32(cfg_json, "rms_norm_eps", &eps);
    (void)bn_json_get_f32(cfg_json, "rope_theta", &rope_theta);
    free(cfg_json);
    if (!ok || hidden == 0 || heads == 0 || layers == 0) return RCRE_ERR_IO;

    out->cfg = (RCRE_LlamaConfig){
        .vocab_size  = (size_t)vocab,
        .dim         = (size_t)hidden,
        .hidden_dim  = (size_t)inter,
        .n_layers    = (size_t)layers,
        .n_heads     = (size_t)heads,
        .n_kv_heads  = (size_t)kv_heads,
        .max_seq_len = (size_t)max_pos,
        .rms_eps     = eps,
        .rope_theta  = rope_theta,
        .use_subln   = true,
        .use_relu2   = true
    };
    out->rope_neox = true;

    RCRE_SafeTensorsArchive st = {0};
    int rc = rcre_io_safetensors_open(st_path, &st);
    if (rc != RCRE_OK) return rc;

    out->weight_arena = rcre_arena_create(bn_estimate_tl1_arena(&out->cfg));
    RCRE_Arena* tmp = rcre_arena_create(64U * 1024U * 1024U);
    if (!out->weight_arena || !tmp || bn_alloc_layer_arrays(out) != RCRE_OK) {
        rcre_arena_destroy(tmp);
        rcre_io_safetensors_close(&st);
        rcre_bitnet_engine_free(out);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    size_t n_threads = bn_resolve_threads(threads);
    if (n_threads > 1U) out->pool = rcre_threadpool_create(n_threads);

    size_t D = out->cfg.dim, H = out->cfg.hidden_dim, V = out->cfg.vocab_size;
    size_t kv_dim = (D / out->cfg.n_heads) * out->cfg.n_kv_heads;

    const RCRE_SafeTensorEntry* emb_e = bn_find_st_entry(&st, "model.embed_tokens.weight");
    if (!emb_e) {
        rcre_arena_destroy(tmp);
        rcre_io_safetensors_close(&st);
        rcre_bitnet_engine_free(out);
        return RCRE_ERR_IO;
    }
    const uint8_t* emb_raw = st.map.data + st.data_base_offset + emb_e->data_offset;
    if (emb_e->dtype == RCRE_DTYPE_BF16) {
        size_t nb = V * D * sizeof(uint16_t);
        out->tok_emb_bf16 = (uint16_t*)malloc(nb);
        if (!out->tok_emb_bf16) rc = RCRE_ERR_OUT_OF_MEMORY;
        else { memcpy(out->tok_emb_bf16, emb_raw, nb); out->emb_bytes = nb; }
    } else {
        rc = bn_load_st_f32(&st, "model.embed_tokens.weight", tmp, &out->tok_emb, V * D);
        out->emb_bytes = V * D * sizeof(float);
    }
    if (rc == RCRE_OK) rc = bn_load_st_f32(&st, "model.norm.weight", tmp, &out->rms_final, D);
    if (rc == RCRE_OK) rc = bn_quantize_head_q8_0(out, V, D);
    if (rc != RCRE_OK) {
        rcre_arena_destroy(tmp);
        rcre_io_safetensors_close(&st);
        rcre_bitnet_engine_free(out);
        return rc;
    }
    out->aux_weight_bytes += D * sizeof(float);

    char name[256];
    for (size_t l = 0; l < out->cfg.n_layers && rc == RCRE_OK; ++l) {
        snprintf(name, sizeof(name), "model.layers.%zu.input_layernorm.weight", l);
        rc = bn_load_st_f32(&st, name, tmp, &out->rms_att[l], D);
        if (rc != RCRE_OK) break;
        snprintf(name, sizeof(name), "model.layers.%zu.post_attention_layernorm.weight", l);
        rc = bn_load_st_f32(&st, name, tmp, &out->rms_ffn[l], D);
        if (rc != RCRE_OK) break;
        snprintf(name, sizeof(name), "model.layers.%zu.self_attn.attn_sub_norm.weight", l);
        (void)bn_load_st_f32(&st, name, tmp, &out->rms_attn_sub[l], D);
        snprintf(name, sizeof(name), "model.layers.%zu.mlp.ffn_sub_norm.weight", l);
        (void)bn_load_st_f32(&st, name, tmp, &out->rms_ffn_sub[l], H);
        out->aux_weight_bytes += (3U * D + H) * sizeof(float);

        snprintf(name, sizeof(name), "model.layers.%zu.self_attn.q_proj", l);
        rc = bn_load_st_bitlinear_tl1(&st, name, D, D, out->weight_arena, tmp, &out->wq[l], &out->packed_weight_bytes);
        if (rc != RCRE_OK) break;
        snprintf(name, sizeof(name), "model.layers.%zu.self_attn.k_proj", l);
        rc = bn_load_st_bitlinear_tl1(&st, name, kv_dim, D, out->weight_arena, tmp, &out->wk[l], &out->packed_weight_bytes);
        if (rc != RCRE_OK) break;
        snprintf(name, sizeof(name), "model.layers.%zu.self_attn.v_proj", l);
        rc = bn_load_st_bitlinear_tl1(&st, name, kv_dim, D, out->weight_arena, tmp, &out->wv[l], &out->packed_weight_bytes);
        if (rc != RCRE_OK) break;
        snprintf(name, sizeof(name), "model.layers.%zu.self_attn.o_proj", l);
        rc = bn_load_st_bitlinear_tl1(&st, name, D, D, out->weight_arena, tmp, &out->wo[l], &out->packed_weight_bytes);
        if (rc != RCRE_OK) break;
        snprintf(name, sizeof(name), "model.layers.%zu.mlp.gate_proj", l);
        rc = bn_load_st_bitlinear_tl1(&st, name, H, D, out->weight_arena, tmp, &out->w_gate[l], &out->packed_weight_bytes);
        if (rc != RCRE_OK) break;
        snprintf(name, sizeof(name), "model.layers.%zu.mlp.up_proj", l);
        rc = bn_load_st_bitlinear_tl1(&st, name, H, D, out->weight_arena, tmp, &out->w_up[l], &out->packed_weight_bytes);
        if (rc != RCRE_OK) break;
        snprintf(name, sizeof(name), "model.layers.%zu.mlp.down_proj", l);
        rc = bn_load_st_bitlinear_tl1(&st, name, D, H, out->weight_arena, tmp, &out->w_down[l], &out->packed_weight_bytes);
    }

    rcre_arena_destroy(tmp);
    rcre_io_safetensors_close(&st);
    if (rc != RCRE_OK) rcre_bitnet_engine_free(out);
    return rc;
}

RCRE_NODISCARD int rcre_bitnet_engine_load_gguf(
    const char* gguf_path,
    size_t threads,
    RCRE_BitNetEngine* out
) {
    if (!gguf_path || !out) return RCRE_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    int err = 0;
    RCRE_LlamaModel* m = rcre_llama_load_gguf(gguf_path, &err);
    if (!m) return err;

    out->cfg = m->cfg;
    out->rope_neox = false;
    out->weight_arena = rcre_arena_create(bn_estimate_tl1_arena(&out->cfg));
    if (!out->weight_arena || bn_alloc_layer_arrays(out) != RCRE_OK) {
        rcre_llama_free(m);
        rcre_bitnet_engine_free(out);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    size_t n_threads = bn_resolve_threads(threads);
    if (n_threads > 1U) out->pool = rcre_threadpool_create(n_threads);

    size_t D = m->cfg.dim, H = m->cfg.hidden_dim, V = m->cfg.vocab_size;
    size_t kv_dim = (D / m->cfg.n_heads) * m->cfg.n_kv_heads;
    out->tok_emb   = (float*)malloc(V * D * sizeof(float));
    out->rms_final = (float*)malloc(D * sizeof(float));
    if (!out->tok_emb || !out->rms_final) {
        rcre_llama_free(m);
        rcre_bitnet_engine_free(out);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    memcpy(out->tok_emb, m->tok_emb, V * D * sizeof(float));
    memcpy(out->rms_final, m->rms_final, D * sizeof(float));
    out->emb_bytes = V * D * sizeof(float);
    int rc = bn_quantize_head_q8_0(out, V, D);

    for (size_t l = 0; l < m->cfg.n_layers && rc == RCRE_OK; ++l) {
        const RCRE_LlamaLayerWeights* lw = &m->layers[l];
        out->rms_att[l] = (float*)malloc(D * sizeof(float));
        out->rms_ffn[l] = (float*)malloc(D * sizeof(float));
        memcpy(out->rms_att[l], lw->rms_att, D * sizeof(float));
        memcpy(out->rms_ffn[l], lw->rms_ffn, D * sizeof(float));
        if (lw->rms_attn_sub) {
            out->rms_attn_sub[l] = (float*)malloc(D * sizeof(float));
            memcpy(out->rms_attn_sub[l], lw->rms_attn_sub, D * sizeof(float));
        }
        if (lw->rms_ffn_sub) {
            out->rms_ffn_sub[l] = (float*)malloc(H * sizeof(float));
            memcpy(out->rms_ffn_sub[l], lw->rms_ffn_sub, H * sizeof(float));
        }
        const void* ptrs[7] = { lw->wq, lw->wk, lw->wv, lw->wo, lw->w_gate, lw->w_up, lw->w_down };
        RCRE_BitNetTL1Weight* dsts[7] = { &out->wq[l], &out->wk[l], &out->wv[l], &out->wo[l],
                                          &out->w_gate[l], &out->w_up[l], &out->w_down[l] };
        size_t rs[7] = { D, kv_dim, kv_dim, D, H, H, D };
        size_t cs[7] = { D, D, D, D, D, D, H };
        for (int p = 0; p < 7; ++p) {
            rc = rcre_bitnet_pack_tl1_from_i2_s(ptrs[p], rs[p], cs[p], out->weight_arena, dsts[p]);
            if (rc != RCRE_OK) break;
            out->packed_weight_bytes += dsts[p]->rows_pad * (dsts[p]->k_pairs_pad / 2U);
        }
    }

    rcre_llama_free(m);
    if (rc != RCRE_OK) rcre_bitnet_engine_free(out);
    return rc;
}

void rcre_bitnet_engine_free(RCRE_BitNetEngine* eng) {
    if (!eng) return;
    if (eng->lm_head && eng->lm_head != eng->tok_emb) free(eng->lm_head);
    free(eng->tok_emb);
    free(eng->tok_emb_bf16);
    free(eng->rms_final);
    for (size_t l = 0; l < eng->cfg.n_layers; ++l) {
        if (eng->rms_att) free(eng->rms_att[l]);
        if (eng->rms_ffn) free(eng->rms_ffn[l]);
        if (eng->rms_attn_sub) free(eng->rms_attn_sub[l]);
        if (eng->rms_ffn_sub) free(eng->rms_ffn_sub[l]);
    }
    free(eng->rms_att); free(eng->rms_ffn);
    free(eng->rms_attn_sub); free(eng->rms_ffn_sub);
    free(eng->wq); free(eng->wk); free(eng->wv); free(eng->wo);
    free(eng->w_gate); free(eng->w_up); free(eng->w_down);
    rcre_threadpool_destroy(eng->pool);
    rcre_arena_destroy(eng->scratch);
    rcre_arena_destroy(eng->weight_arena);
    memset(eng, 0, sizeof(*eng));
}

/* ========================================================================= */
/* Single-Token Decode (F16 KV-Cache)                                        */
/* ========================================================================= */

RCRE_NODISCARD int rcre_bitnet_engine_forward_token(
    RCRE_BitNetEngine* eng,
    RCRE_BitNetState* state,
    int32_t token,
    size_t pos
) {
    if (!eng || !state || token < 0 || (size_t)token >= eng->cfg.vocab_size ||
        pos >= eng->cfg.max_seq_len) {
        return RCRE_ERR_INVALID_ARG;
    }
    const RCRE_LlamaConfig* c = &eng->cfg;
    size_t D = c->dim, H = c->hidden_dim, hd = D / c->n_heads;
    size_t kv_dim = hd * c->n_kv_heads;

    if (eng->tok_emb_bf16) {
        rcre_bf16_to_f32(eng->tok_emb_bf16 + (size_t)token * D, state->x, D);
    } else {
        memcpy(state->x, eng->tok_emb + (size_t)token * D, D * sizeof(float));
    }

    for (size_t l = 0; l < c->n_layers; ++l) {
        rcre_llm_rmsnorm(state->xb, state->x, eng->rms_att[l], D, c->rms_eps);
        rcre_bitnet_gemv_tl1(&eng->wq[l], state->xb, state->q, eng->scratch, eng->pool);
        rcre_bitnet_gemv_tl1(&eng->wk[l], state->xb, state->k, eng->scratch, eng->pool);
        rcre_bitnet_gemv_tl1(&eng->wv[l], state->xb, state->v, eng->scratch, eng->pool);

        if (eng->rope_neox) {
            rcre_llm_rope_neox(state->q, state->k, c->n_heads, c->n_kv_heads, hd, pos, c->rope_theta);
        } else {
            rcre_llm_rope(state->q, state->k, c->n_heads, c->n_kv_heads, hd, pos, c->rope_theta);
        }
        size_t loff = l * c->max_seq_len * kv_dim;
        uint16_t* kc = state->key_cache_f16 + loff;
        uint16_t* vc = state->value_cache_f16 + loff;
        rcre_f32_to_f16(state->k, kc + pos * kv_dim, kv_dim);
        rcre_f32_to_f16(state->v, vc + pos * kv_dim, kv_dim);

        bn_flash_attention_gqa_f16(state->att_out, state->q, kc, vc,
                                   c->n_heads, c->n_kv_heads, hd, pos + 1U, kv_dim);
        if (c->use_subln && eng->rms_attn_sub[l]) {
            rcre_llm_rmsnorm(state->att_out, state->att_out, eng->rms_attn_sub[l], D, c->rms_eps);
        }
        rcre_bitnet_gemv_tl1(&eng->wo[l], state->att_out, state->xb2, eng->scratch, eng->pool);
        for (size_t i = 0; i < D; ++i) state->x[i] += state->xb2[i];

        rcre_llm_rmsnorm(state->xb, state->x, eng->rms_ffn[l], D, c->rms_eps);
        rcre_bitnet_gemv_tl1(&eng->w_gate[l], state->xb, state->hb, eng->scratch, eng->pool);
        rcre_bitnet_gemv_tl1(&eng->w_up[l], state->xb, state->hb2, eng->scratch, eng->pool);
        if (c->use_relu2) rcre_llm_relu2_glu(state->hb, state->hb, state->hb2, H);
        else rcre_llm_swiglu(state->hb, state->hb, state->hb2, H);
        if (c->use_subln && eng->rms_ffn_sub[l]) {
            rcre_llm_rmsnorm(state->hb, state->hb, eng->rms_ffn_sub[l], H, c->rms_eps);
        }
        rcre_bitnet_gemv_tl1(&eng->w_down[l], state->hb, state->xb2, eng->scratch, eng->pool);
        for (size_t i = 0; i < D; ++i) state->x[i] += state->xb2[i];
    }

    rcre_llm_rmsnorm(state->xb, state->x, eng->rms_final, D, c->rms_eps);
    if (eng->head_wtype == RCRE_LLM_W_Q8_0) {
        rcre_llm_gemv_q8_0_fast(eng->lm_head, state->xb, state->logits,
                                c->vocab_size, D, eng->scratch, eng->pool);
    } else {
        rcre_llm_gemv_quant(eng->head_wtype, eng->lm_head, state->xb, state->logits,
                            c->vocab_size, D, eng->pool);
    }
    return RCRE_OK;
}

/* ========================================================================= */
/* Batched CPU TL1 Prefill (reads each 16-row TL1 tile once per B tokens!)   */
/* ========================================================================= */

#define BN_PREFILL_B 8U

typedef struct {
    const RCRE_BitNetTL1Weight* w;
    uint8_t* const*             lut_lo;
    uint8_t* const*             lut_hi;
    const float*                scales;
    float*                      Y;
    size_t                      B;
    size_t                      rows;
    size_t                      k_pairs_pad;
    size_t                      num_pp;
} BNTL1BatchTask;

static void bn_tl1_batch_worker(void* arg, size_t task_id) {
    const BNTL1BatchTask* t = (const BNTL1BatchTask*)arg;
    size_t r0 = task_id << 4U;
    size_t rem = t->rows - r0;
    size_t block_rows = (rem < 16U) ? rem : 16U;
    const uint8_t* wp = t->w->data + task_id * t->num_pp * 16U;
    for (size_t b = 0; b < t->B; ++b) {
        rcre_hal.gemv_tl1_i8(block_rows, t->k_pairs_pad, wp,
                             t->lut_lo[b], t->lut_hi[b], t->scales[b],
                             t->Y + b * t->rows + r0);
    }
}

static void bn_tl1_batched_proj(RCRE_BitNetEngine* eng,
                                const RCRE_BitNetTL1Weight* w,
                                const float* X, float* Y, size_t B) {
    RCRE_ArenaTemp mk = rcre_arena_temp_begin(eng->scratch);
    size_t cols = w->cols, kp = w->k_pairs_pad, lut_bytes = kp * 16U;
    uint8_t* lut_lo[BN_PREFILL_B];
    uint8_t* lut_hi[BN_PREFILL_B];
    float scales[BN_PREFILL_B];

    for (size_t b = 0; b < B; ++b) {
        int8_t* xq = (int8_t*)rcre_arena_alloc(eng->scratch, cols, 64);
        lut_lo[b]  = (uint8_t*)rcre_arena_alloc(eng->scratch, lut_bytes, 64);
        lut_hi[b]  = (uint8_t*)rcre_arena_alloc(eng->scratch, lut_bytes, 64);
        if (!xq || !lut_lo[b] || !lut_hi[b]) {
            rcre_arena_temp_end(mk);
            for (size_t bb = 0; bb < B; ++bb) {
                rcre_bitnet_gemv_tl1(w, X + bb * cols, Y + bb * w->rows, eng->scratch, eng->pool);
            }
            return;
        }
        float xs = 0.0f;
        rcre_quantize_act_i8(X + b * cols, xq, cols, &xs, nullptr);
        rcre_bitnet_build_tl1_lut(xq, cols, kp, lut_lo[b], lut_hi[b]);
        scales[b] = w->scale * xs;
    }

    size_t num_rb = (w->rows + 15U) >> 4U;
    BNTL1BatchTask task = {
        .w = w, .lut_lo = lut_lo, .lut_hi = lut_hi, .scales = scales,
        .Y = Y, .B = B, .rows = w->rows, .k_pairs_pad = kp, .num_pp = kp >> 1U
    };
    if (eng->pool && num_rb >= 2U) {
        rcre_threadpool_parallel_for(eng->pool, num_rb, bn_tl1_batch_worker, &task);
    } else {
        for (size_t rb = 0; rb < num_rb; ++rb) bn_tl1_batch_worker(&task, rb);
    }
    rcre_arena_temp_end(mk);
}

RCRE_NODISCARD int rcre_bitnet_engine_prefill_tokens(
    RCRE_BitNetEngine* eng,
    RCRE_BitNetState* state,
    const int32_t* tokens,
    size_t n_tokens,
    size_t start_pos
) {
    if (!eng || !state || !tokens || n_tokens == 0 ||
        start_pos + n_tokens > eng->cfg.max_seq_len) {
        return RCRE_ERR_INVALID_ARG;
    }
    if (n_tokens == 1U) {
        return rcre_bitnet_engine_forward_token(eng, state, tokens[0], start_pos);
    }

    const RCRE_LlamaConfig* c = &eng->cfg;
    size_t D = c->dim, H = c->hidden_dim, hd = D / c->n_heads;
    size_t kv_dim = hd * c->n_kv_heads;

    float* X   = (float*)calloc(BN_PREFILL_B * D, sizeof(float));
    float* XB  = (float*)calloc(BN_PREFILL_B * D, sizeof(float));
    float* XB2 = (float*)calloc(BN_PREFILL_B * D, sizeof(float));
    float* Q   = (float*)calloc(BN_PREFILL_B * D, sizeof(float));
    float* K   = (float*)calloc(BN_PREFILL_B * kv_dim, sizeof(float));
    float* V   = (float*)calloc(BN_PREFILL_B * kv_dim, sizeof(float));
    float* ATT = (float*)calloc(BN_PREFILL_B * D, sizeof(float));
    float* HB  = (float*)calloc(BN_PREFILL_B * H, sizeof(float));
    float* HB2 = (float*)calloc(BN_PREFILL_B * H, sizeof(float));
    if (!X || !XB || !XB2 || !Q || !K || !V || !ATT || !HB || !HB2) {
        free(X); free(XB); free(XB2); free(Q); free(K); free(V);
        free(ATT); free(HB); free(HB2);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    for (size_t off = 0; off < n_tokens; off += BN_PREFILL_B) {
        size_t B = (n_tokens - off < BN_PREFILL_B) ? (n_tokens - off) : BN_PREFILL_B;
        size_t pos0 = start_pos + off;
        for (size_t b = 0; b < B; ++b) {
            int32_t tok = tokens[off + b];
            if (tok < 0 || (size_t)tok >= c->vocab_size) tok = 0;
            if (eng->tok_emb_bf16) {
                rcre_bf16_to_f32(eng->tok_emb_bf16 + (size_t)tok * D, X + b * D, D);
            } else {
                memcpy(X + b * D, eng->tok_emb + (size_t)tok * D, D * sizeof(float));
            }
        }

        for (size_t l = 0; l < c->n_layers; ++l) {
            for (size_t b = 0; b < B; ++b) {
                rcre_llm_rmsnorm(XB + b * D, X + b * D, eng->rms_att[l], D, c->rms_eps);
            }
            bn_tl1_batched_proj(eng, &eng->wq[l], XB, Q, B);
            bn_tl1_batched_proj(eng, &eng->wk[l], XB, K, B);
            bn_tl1_batched_proj(eng, &eng->wv[l], XB, V, B);

            size_t loff = l * c->max_seq_len * kv_dim;
            uint16_t* kc = state->key_cache_f16 + loff;
            uint16_t* vc = state->value_cache_f16 + loff;
            for (size_t b = 0; b < B; ++b) {
                size_t p = pos0 + b;
                if (eng->rope_neox) {
                    rcre_llm_rope_neox(Q + b * D, K + b * kv_dim, c->n_heads, c->n_kv_heads, hd, p, c->rope_theta);
                } else {
                    rcre_llm_rope(Q + b * D, K + b * kv_dim, c->n_heads, c->n_kv_heads, hd, p, c->rope_theta);
                }
                rcre_f32_to_f16(K + b * kv_dim, kc + p * kv_dim, kv_dim);
                rcre_f32_to_f16(V + b * kv_dim, vc + p * kv_dim, kv_dim);
                bn_flash_attention_gqa_f16(ATT + b * D, Q + b * D, kc, vc,
                                           c->n_heads, c->n_kv_heads, hd, p + 1U, kv_dim);
                if (c->use_subln && eng->rms_attn_sub[l]) {
                    rcre_llm_rmsnorm(ATT + b * D, ATT + b * D, eng->rms_attn_sub[l], D, c->rms_eps);
                }
            }
            bn_tl1_batched_proj(eng, &eng->wo[l], ATT, XB2, B);
            for (size_t i = 0; i < B * D; ++i) X[i] += XB2[i];

            for (size_t b = 0; b < B; ++b) {
                rcre_llm_rmsnorm(XB + b * D, X + b * D, eng->rms_ffn[l], D, c->rms_eps);
            }
            bn_tl1_batched_proj(eng, &eng->w_gate[l], XB, HB, B);
            bn_tl1_batched_proj(eng, &eng->w_up[l], XB, HB2, B);
            for (size_t b = 0; b < B; ++b) {
                float* hb = HB + b * H;
                float* hb2 = HB2 + b * H;
                if (c->use_relu2) rcre_llm_relu2_glu(hb, hb, hb2, H);
                else rcre_llm_swiglu(hb, hb, hb2, H);
                if (c->use_subln && eng->rms_ffn_sub[l]) {
                    rcre_llm_rmsnorm(hb, hb, eng->rms_ffn_sub[l], H, c->rms_eps);
                }
            }
            bn_tl1_batched_proj(eng, &eng->w_down[l], HB, XB2, B);
            for (size_t i = 0; i < B * D; ++i) X[i] += XB2[i];
        }

        if (off + B == n_tokens) {
            memcpy(state->x, X + (B - 1U) * D, D * sizeof(float));
        }
    }

    free(X); free(XB); free(XB2); free(Q); free(K); free(V);
    free(ATT); free(HB); free(HB2);

    /* Compute LM head ONLY on the final prompt token! */
    rcre_llm_rmsnorm(state->xb, state->x, eng->rms_final, D, c->rms_eps);
    if (eng->head_wtype == RCRE_LLM_W_Q8_0) {
        rcre_llm_gemv_q8_0_fast(eng->lm_head, state->xb, state->logits,
                                c->vocab_size, D, eng->scratch, eng->pool);
    } else {
        rcre_llm_gemv_quant(eng->head_wtype, eng->lm_head, state->xb, state->logits,
                            c->vocab_size, D, eng->pool);
    }
    return RCRE_OK;
}
