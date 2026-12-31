/**
 * @file bitnet_metal.m
 * @brief Resident Zero-Sync Apple Metal Inference Engine for BitNet-b1.58-2B-4T.
 *
 * Encodes all 30 transformer layers + final RMSNorm + Q8_0 128K LM head +
 * Argmax into ONE MTLCommandBuffer per token step (zero CPU-GPU stalls).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "bitnet_metal.h"
#include "bitnet_metal_shaders.h"
#include "rcre_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(RCRE_BITNET_METAL) && RCRE_BITNET_METAL

#define BNM_MAX_PREFILL 512U

typedef struct { uint32_t M, N, K; float w_scale; uint32_t add_res; } BNMatParamsC;
typedef struct { uint32_t M, D; float eps; } BNRmsParamsC;
typedef struct { uint32_t M, n_heads, n_kv_heads, head_dim, max_seq, pos0; float theta; } BNRopeParamsC;
typedef struct { uint32_t M, n_heads, n_kv_heads, head_dim, max_seq, pos0; } BNAttnParamsC;
typedef struct { uint32_t V, D; } BNHeadParamsC;

typedef struct {
    id<MTLBuffer> w;
    float         scale;
    uint32_t      rows;
    uint32_t      cols;
} BNMWeight;

typedef struct {
    id<MTLBuffer> rms_att;
    id<MTLBuffer> rms_ffn;
    id<MTLBuffer> rms_attn_sub;
    id<MTLBuffer> rms_ffn_sub;
    BNMWeight     wq, wk, wv, wo;
    BNMWeight     w_gate, w_up, w_down;
    id<MTLBuffer> k_cache; /* [n_kv_heads, max_seq, head_dim] F16 */
    id<MTLBuffer> v_cache; /* [n_kv_heads, max_seq, head_dim] F16 */
} BNMLayer;

struct RCRE_BitNetMetal {
    RCRE_LlamaConfig            cfg;
    id<MTLDevice>               dev;
    id<MTLCommandQueue>         queue;
    id<MTLComputePipelineState> p_embed;
    id<MTLComputePipelineState> p_rmsnorm_qa8;
    id<MTLComputePipelineState> p_i2_mv;
    id<MTLComputePipelineState> p_i2_mm4;
    id<MTLComputePipelineState> p_rope_kv;
    id<MTLComputePipelineState> p_attn_f16;
    id<MTLComputePipelineState> p_relu2_subln_qa8;
    id<MTLComputePipelineState> p_rmsnorm_f32;
    id<MTLComputePipelineState> p_lm_head;
    id<MTLComputePipelineState> p_argmax;

    id<MTLBuffer> emb_bf16;
    id<MTLBuffer> rms_final;
    id<MTLBuffer> head_qs;
    id<MTLBuffer> head_sc;
    BNMLayer*     layers;

    /* Reusable activation scratch buffers (sized for BNM_MAX_PREFILL) */
    id<MTLBuffer> b_toks;
    id<MTLBuffer> b_x;
    id<MTLBuffer> b_xq;
    id<MTLBuffer> b_meta;
    id<MTLBuffer> b_q;
    id<MTLBuffer> b_k;
    id<MTLBuffer> b_v;
    id<MTLBuffer> b_att;
    id<MTLBuffer> b_hb;
    id<MTLBuffer> b_hb2;
    id<MTLBuffer> b_tmp;
    id<MTLBuffer> b_xb_final;
    id<MTLBuffer> b_logits;
    id<MTLBuffer> b_argmax;
};

static char* bnm_read_text(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return nullptr; }
    rewind(f);
    char* buf = (char*)malloc((size_t)sz + 1U);
    if (!buf) { fclose(f); return nullptr; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[nr] = '\0';
    return buf;
}

static bool bnm_json_u64(const char* json, const char* key, uint64_t* out) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), ':');
    if (!p) return false;
    char* endp = nullptr;
    unsigned long long v = strtoull(p + 1, &endp, 10);
    if (endp == p + 1) return false;
    *out = (uint64_t)v;
    return true;
}

static bool bnm_json_f32(const char* json, const char* key, float* out) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), ':');
    if (!p) return false;
    char* endp = nullptr;
    float v = strtof(p + 1, &endp);
    if (endp == p + 1) return false;
    *out = v;
    return true;
}

static const RCRE_SafeTensorEntry* bnm_find_entry(const RCRE_SafeTensorsArchive* st, const char* name) {
    RCRE_Slice target = rcre_slice_from_cstr(name);
    for (size_t i = 0; i < st->num_tensors; ++i) {
        if (rcre_slice_eq(st->entries[i].name, target)) return &st->entries[i];
    }
    return nullptr;
}

static id<MTLBuffer> bnm_load_norm_f32(id<MTLDevice> dev, const RCRE_SafeTensorsArchive* st,
                                       const char* name, size_t expected) {
    const RCRE_SafeTensorEntry* e = bnm_find_entry(st, name);
    if (!e) return nil;
    id<MTLBuffer> buf = [dev newBufferWithLength:expected * sizeof(float)
                                         options:MTLResourceStorageModeShared];
    if (!buf) return nil;
    const uint8_t* raw = st->map.data + st->data_base_offset + e->data_offset;
    float* dst = (float*)buf.contents;
    if (e->dtype == RCRE_DTYPE_BF16) rcre_bf16_to_f32(raw, dst, expected);
    else if (e->dtype == RCRE_DTYPE_F32) memcpy(dst, raw, expected * sizeof(float));
    else if (e->dtype == RCRE_DTYPE_F16) rcre_f16_to_f32(raw, dst, expected);
    else return nil;
    return buf;
}

/* Pack HF [out/4, in] U8 ternary weights into row-major uint32 (16 consecutive cols/word, LSB-first) */
static bool bnm_load_bitlinear_i2(id<MTLDevice> dev, const RCRE_SafeTensorsArchive* st,
                                  const char* base, size_t rows, size_t cols,
                                  BNMWeight* out, size_t* acc_bytes) {
    char wn[256], sn[256];
    snprintf(wn, sizeof(wn), "%s.weight", base);
    snprintf(sn, sizeof(sn), "%s.weight_scale", base);
    const RCRE_SafeTensorEntry* we = bnm_find_entry(st, wn);
    const RCRE_SafeTensorEntry* se = bnm_find_entry(st, sn);
    if (!we || !se || we->dtype != RCRE_DTYPE_U8 || we->ndim != 2 ||
        we->shape[0] * 4U != rows || we->shape[1] != cols || (cols & 15U) != 0U) {
        return false;
    }
    size_t packed_rows = we->shape[0];
    size_t n_words = cols >> 4U;
    size_t nbytes = rows * n_words * sizeof(uint32_t);
    id<MTLBuffer> buf = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    if (!buf) return false;

    const uint8_t* src = st->map.data + st->data_base_offset + we->data_offset;
    uint32_t* dst = (uint32_t*)buf.contents;
    for (size_t r = 0; r < rows; ++r) {
        size_t grp = r / packed_rows;
        size_t pr  = r % packed_rows;
        unsigned shift = (unsigned)(grp * 2U);
        const uint8_t* srow = src + pr * cols;
        uint32_t* drow = dst + r * n_words;
        for (size_t wi = 0; wi < n_words; ++wi) {
            uint32_t word = 0U;
            size_t c0 = wi << 4U;
            for (unsigned k = 0; k < 16U; ++k) {
                uint32_t code = (uint32_t)((srow[c0 + k] >> shift) & 3U);
                if (code == 3U) code = 1U;
                word |= (code << (k * 2U));
            }
            drow[wi] = word;
        }
    }

    float scale = 1.0f;
    const uint8_t* sraw = st->map.data + st->data_base_offset + se->data_offset;
    if (se->dtype == RCRE_DTYPE_BF16) rcre_bf16_to_f32(sraw, &scale, 1);
    else if (se->dtype == RCRE_DTYPE_F32) memcpy(&scale, sraw, sizeof(float));
    else if (se->dtype == RCRE_DTYPE_F16) rcre_f16_to_f32(sraw, &scale, 1);

    out->w = buf;
    out->scale = scale;
    out->rows = (uint32_t)rows;
    out->cols = (uint32_t)cols;
    if (acc_bytes) *acc_bytes += nbytes;
    return true;
}

typedef struct {
    const uint16_t* emb_bf16;
    int8_t*         qs;
    uint16_t*       sc_f16;
    size_t          V, D, nb, slab;
} BNMHeadQuantTask;

static void bnm_head_quant_worker(void* arg, size_t task_id) {
    const BNMHeadQuantTask* t = (const BNMHeadQuantTask*)arg;
    size_t r0 = task_id * t->slab;
    size_t r1 = r0 + t->slab;
    if (r1 > t->V) r1 = t->V;
    float row[4096];
    for (size_t r = r0; r < r1; ++r) {
        rcre_bf16_to_f32(t->emb_bf16 + r * t->D, row, t->D);
        int8_t* qrow = t->qs + r * t->D;
        uint16_t* srow = t->sc_f16 + r * t->nb;
        for (size_t b = 0; b < t->nb; ++b) {
            const float* xb = row + b * 32U;
            float amax = 0.0f;
            for (size_t j = 0; j < 32U; ++j) {
                float a = fabsf(xb[j]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            rcre_f32_to_f16(&d, &srow[b], 1);
            for (size_t j = 0; j < 32U; ++j) {
                int v = (int)lrintf(xb[j] * id);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qrow[b * 32U + j] = (int8_t)v;
            }
        }
    }
}

static id<MTLComputePipelineState> bnm_make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        fprintf(stderr, "Metal missing function: %s\n", name);
        return nil;
    }
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) {
        fprintf(stderr, "Metal pipeline error (%s): %s\n", name,
                err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return ps;
}

RCRE_NODISCARD RCRE_BitNetMetal* rcre_bitnet_metal_create_from_safetensors(
    const char* dir_path,
    char* gpu_name_out,
    size_t gpu_name_cap,
    size_t* out_body_bytes,
    size_t* out_head_bytes,
    size_t* out_emb_bytes,
    size_t* out_kv_bytes
) {
    if (!dir_path) return nullptr;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;
        if (gpu_name_out && gpu_name_cap > 0) {
            snprintf(gpu_name_out, gpu_name_cap, "%s", [[dev name] UTF8String]);
        }

        char cfg_path[512], st_path[512];
        snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", dir_path);
        snprintf(st_path, sizeof(st_path), "%s/model.safetensors", dir_path);
        char* cfg_json = bnm_read_text(cfg_path);
        if (!cfg_json) return nullptr;

        uint64_t hidden = 0, inter = 0, layers = 0, heads = 0, kv_heads = 0, vocab = 0, max_pos = 4096;
        float eps = 1e-5f, rope_theta = 500000.0f;
        bool ok = bnm_json_u64(cfg_json, "hidden_size", &hidden) &&
                  bnm_json_u64(cfg_json, "intermediate_size", &inter) &&
                  bnm_json_u64(cfg_json, "num_hidden_layers", &layers) &&
                  bnm_json_u64(cfg_json, "num_attention_heads", &heads) &&
                  bnm_json_u64(cfg_json, "vocab_size", &vocab);
        if (!bnm_json_u64(cfg_json, "num_key_value_heads", &kv_heads)) kv_heads = heads;
        (void)bnm_json_u64(cfg_json, "max_position_embeddings", &max_pos);
        (void)bnm_json_f32(cfg_json, "rms_norm_eps", &eps);
        (void)bnm_json_f32(cfg_json, "rope_theta", &rope_theta);
        free(cfg_json);
        if (!ok || hidden == 0 || layers == 0 || (hidden / heads) != 128U) return nullptr;

        RCRE_SafeTensorsArchive st = {0};
        if (rcre_io_safetensors_open(st_path, &st) != RCRE_OK) return nullptr;

        NSMutableString* src = [NSMutableString string];
        [src appendString:[NSString stringWithUTF8String:kBitNetMetalSrc_Part1]];
        [src appendString:[NSString stringWithUTF8String:kBitNetMetalSrc_Part2]];
        [src appendString:[NSString stringWithUTF8String:kBitNetMetalSrc_Part2b]];
        [src appendString:[NSString stringWithUTF8String:kBitNetMetalSrc_Part3]];
        [src appendString:[NSString stringWithUTF8String:kBitNetMetalSrc_Part4]];
        [src appendString:[NSString stringWithUTF8String:kBitNetMetalSrc_Part5]];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "Metal shader compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            rcre_io_safetensors_close(&st);
            return nullptr;
        }

        RCRE_BitNetMetal* m = (RCRE_BitNetMetal*)calloc(1, sizeof(RCRE_BitNetMetal));
        if (!m) { rcre_io_safetensors_close(&st); return nullptr; }
        m->dev = dev;
        m->queue = [dev newCommandQueue];
        m->cfg = (RCRE_LlamaConfig){
            .vocab_size = (size_t)vocab, .dim = (size_t)hidden, .hidden_dim = (size_t)inter,
            .n_layers = (size_t)layers, .n_heads = (size_t)heads, .n_kv_heads = (size_t)kv_heads,
            .max_seq_len = (size_t)max_pos, .rms_eps = eps, .rope_theta = rope_theta,
            .use_subln = true, .use_relu2 = true
        };

        m->p_embed           = bnm_make_pipe(dev, lib, "embed_bf16_gather");
        m->p_rmsnorm_qa8     = bnm_make_pipe(dev, lib, "rmsnorm_quant_a8");
        m->p_i2_mv           = bnm_make_pipe(dev, lib, "bitnet_i2_matvec");
        m->p_i2_mm4          = bnm_make_pipe(dev, lib, "bitnet_i2_matmul_t4");
        m->p_rope_kv         = bnm_make_pipe(dev, lib, "rope_neox_kv_write");
        m->p_attn_f16        = bnm_make_pipe(dev, lib, "gqa_attention_f16");
        m->p_relu2_subln_qa8 = bnm_make_pipe(dev, lib, "relu2_glu_subln_quant_a8");
        m->p_rmsnorm_f32     = bnm_make_pipe(dev, lib, "rmsnorm_f32");
        m->p_lm_head         = bnm_make_pipe(dev, lib, "q8_0_lm_head");
        m->p_argmax          = bnm_make_pipe(dev, lib, "logits_argmax");
        if (!m->p_embed || !m->p_rmsnorm_qa8 || !m->p_i2_mv || !m->p_i2_mm4 ||
            !m->p_rope_kv || !m->p_attn_f16 || !m->p_relu2_subln_qa8 ||
            !m->p_rmsnorm_f32 || !m->p_lm_head || !m->p_argmax) {
            rcre_io_safetensors_close(&st);
            rcre_bitnet_metal_free(m);
            return nullptr;
        }

        size_t D = m->cfg.dim, H = m->cfg.hidden_dim, V = m->cfg.vocab_size;
        size_t hd = D / m->cfg.n_heads;
        size_t kv_dim = hd * m->cfg.n_kv_heads;

        const RCRE_SafeTensorEntry* emb_e = bnm_find_entry(&st, "model.embed_tokens.weight");
        if (!emb_e || emb_e->dtype != RCRE_DTYPE_BF16) {
            rcre_io_safetensors_close(&st); rcre_bitnet_metal_free(m); return nullptr;
        }
        size_t emb_bytes = V * D * sizeof(uint16_t);
        m->emb_bf16 = [dev newBufferWithBytes:st.map.data + st.data_base_offset + emb_e->data_offset
                                       length:emb_bytes options:MTLResourceStorageModeShared];
        m->rms_final = bnm_load_norm_f32(dev, &st, "model.norm.weight", D);

        /* Separated Q8_0 tied LM head */
        size_t nb = D >> 5U;
        size_t qs_bytes = V * D;
        size_t sc_bytes = V * nb * sizeof(uint16_t);
        m->head_qs = [dev newBufferWithLength:qs_bytes options:MTLResourceStorageModeShared];
        m->head_sc = [dev newBufferWithLength:sc_bytes options:MTLResourceStorageModeShared];
        if (!m->emb_bf16 || !m->rms_final || !m->head_qs || !m->head_sc) {
            rcre_io_safetensors_close(&st); rcre_bitnet_metal_free(m); return nullptr;
        }
        RCRE_ThreadPool* qpool = rcre_threadpool_create(8);
        BNMHeadQuantTask qtask = {
            .emb_bf16 = (const uint16_t*)m->emb_bf16.contents,
            .qs = (int8_t*)m->head_qs.contents,
            .sc_f16 = (uint16_t*)m->head_sc.contents,
            .V = V, .D = D, .nb = nb, .slab = 256U
        };
        size_t nt = (V + 255U) / 256U;
        if (qpool) { rcre_threadpool_parallel_for(qpool, nt, bnm_head_quant_worker, &qtask); rcre_threadpool_destroy(qpool); }
        else { for (size_t i = 0; i < nt; ++i) bnm_head_quant_worker(&qtask, i); }

        m->layers = (BNMLayer*)calloc(m->cfg.n_layers, sizeof(BNMLayer));
        size_t body_bytes = 0, kv_bytes = 0;
        size_t kv_layer_bytes = m->cfg.n_kv_heads * m->cfg.max_seq_len * hd * sizeof(uint16_t);
        char name[256];
        for (size_t l = 0; l < m->cfg.n_layers; ++l) {
            BNMLayer* ly = &m->layers[l];
            snprintf(name, sizeof(name), "model.layers.%zu.input_layernorm.weight", l);
            ly->rms_att = bnm_load_norm_f32(dev, &st, name, D);
            snprintf(name, sizeof(name), "model.layers.%zu.post_attention_layernorm.weight", l);
            ly->rms_ffn = bnm_load_norm_f32(dev, &st, name, D);
            snprintf(name, sizeof(name), "model.layers.%zu.self_attn.attn_sub_norm.weight", l);
            ly->rms_attn_sub = bnm_load_norm_f32(dev, &st, name, D);
            snprintf(name, sizeof(name), "model.layers.%zu.mlp.ffn_sub_norm.weight", l);
            ly->rms_ffn_sub = bnm_load_norm_f32(dev, &st, name, H);
            bool lok = ly->rms_att && ly->rms_ffn && ly->rms_attn_sub && ly->rms_ffn_sub;
            snprintf(name, sizeof(name), "model.layers.%zu.self_attn.q_proj", l);
            lok = lok && bnm_load_bitlinear_i2(dev, &st, name, D, D, &ly->wq, &body_bytes);
            snprintf(name, sizeof(name), "model.layers.%zu.self_attn.k_proj", l);
            lok = lok && bnm_load_bitlinear_i2(dev, &st, name, kv_dim, D, &ly->wk, &body_bytes);
            snprintf(name, sizeof(name), "model.layers.%zu.self_attn.v_proj", l);
            lok = lok && bnm_load_bitlinear_i2(dev, &st, name, kv_dim, D, &ly->wv, &body_bytes);
            snprintf(name, sizeof(name), "model.layers.%zu.self_attn.o_proj", l);
            lok = lok && bnm_load_bitlinear_i2(dev, &st, name, D, D, &ly->wo, &body_bytes);
            snprintf(name, sizeof(name), "model.layers.%zu.mlp.gate_proj", l);
            lok = lok && bnm_load_bitlinear_i2(dev, &st, name, H, D, &ly->w_gate, &body_bytes);
            snprintf(name, sizeof(name), "model.layers.%zu.mlp.up_proj", l);
            lok = lok && bnm_load_bitlinear_i2(dev, &st, name, H, D, &ly->w_up, &body_bytes);
            snprintf(name, sizeof(name), "model.layers.%zu.mlp.down_proj", l);
            lok = lok && bnm_load_bitlinear_i2(dev, &st, name, D, H, &ly->w_down, &body_bytes);
            ly->k_cache = [dev newBufferWithLength:kv_layer_bytes options:MTLResourceStorageModePrivate];
            ly->v_cache = [dev newBufferWithLength:kv_layer_bytes options:MTLResourceStorageModePrivate];
            kv_bytes += 2U * kv_layer_bytes;
            if (!lok || !ly->k_cache || !ly->v_cache) {
                rcre_io_safetensors_close(&st); rcre_bitnet_metal_free(m); return nullptr;
            }
        }
        rcre_io_safetensors_close(&st);

        size_t max_k = (D > H) ? D : H;
        m->b_toks     = [dev newBufferWithLength:BNM_MAX_PREFILL * sizeof(int32_t) options:MTLResourceStorageModeShared];
        m->b_x        = [dev newBufferWithLength:BNM_MAX_PREFILL * D * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_xq       = [dev newBufferWithLength:BNM_MAX_PREFILL * max_k options:MTLResourceStorageModePrivate];
        m->b_meta     = [dev newBufferWithLength:BNM_MAX_PREFILL * 2U * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_q        = [dev newBufferWithLength:BNM_MAX_PREFILL * D * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_k        = [dev newBufferWithLength:BNM_MAX_PREFILL * kv_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_v        = [dev newBufferWithLength:BNM_MAX_PREFILL * kv_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_att      = [dev newBufferWithLength:BNM_MAX_PREFILL * D * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_hb       = [dev newBufferWithLength:BNM_MAX_PREFILL * H * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_hb2      = [dev newBufferWithLength:BNM_MAX_PREFILL * H * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_tmp      = [dev newBufferWithLength:BNM_MAX_PREFILL * H * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_xb_final = [dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModePrivate];
        m->b_logits   = [dev newBufferWithLength:V * sizeof(float) options:MTLResourceStorageModeShared];
        m->b_argmax   = [dev newBufferWithLength:sizeof(int32_t) options:MTLResourceStorageModeShared];

        if (out_body_bytes) *out_body_bytes = body_bytes;
        if (out_head_bytes) *out_head_bytes = qs_bytes + sc_bytes;
        if (out_emb_bytes)  *out_emb_bytes  = emb_bytes;
        if (out_kv_bytes)   *out_kv_bytes   = kv_bytes;
        return m;
    }
}

void rcre_bitnet_metal_reset(RCRE_BitNetMetal* m) {
    (void)m; /* Causal attention bounds seq_len = pos0 + m + 1 so old slots are never read. */
}

void rcre_bitnet_metal_free(RCRE_BitNetMetal* m) {
    if (!m) return;
    @autoreleasepool {
        free(m->layers);
        free(m);
    }
}

const RCRE_LlamaConfig* rcre_bitnet_metal_config(const RCRE_BitNetMetal* m) {
    return m ? &m->cfg : nullptr;
}

static void bnm_encode_proj(RCRE_BitNetMetal* m, id<MTLComputeCommandEncoder> enc,
                            const BNMWeight* w, id<MTLBuffer> Y, uint32_t M, uint32_t add_res) {
    BNMatParamsC p = { .M = M, .N = w->rows, .K = w->cols, .w_scale = w->scale, .add_res = add_res };
    [enc setBuffer:m->b_xq offset:0 atIndex:0];
    [enc setBuffer:m->b_meta offset:0 atIndex:1];
    [enc setBuffer:w->w offset:0 atIndex:2];
    [enc setBuffer:Y offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    if (M == 1U) {
        [enc setComputePipelineState:m->p_i2_mv];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 7U) / 8U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:m->p_i2_mm4];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 3U) / 4U, (M + 3U) / 4U, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static int bnm_run_batch(RCRE_BitNetMetal* m, const int32_t* tokens, size_t M_sz,
                         size_t pos0_sz, float* out_logits, int32_t* out_argmax) {
    if (!m || !tokens || M_sz == 0 || M_sz > BNM_MAX_PREFILL ||
        pos0_sz + M_sz > m->cfg.max_seq_len) {
        return RCRE_ERR_INVALID_ARG;
    }
    @autoreleasepool {
        uint32_t M = (uint32_t)M_sz;
        uint32_t D = (uint32_t)m->cfg.dim;
        uint32_t H = (uint32_t)m->cfg.hidden_dim;
        uint32_t V = (uint32_t)m->cfg.vocab_size;
        uint32_t nh = (uint32_t)m->cfg.n_heads;
        uint32_t nkv = (uint32_t)m->cfg.n_kv_heads;
        uint32_t hd = D / nh;
        uint32_t max_seq = (uint32_t)m->cfg.max_seq_len;
        uint32_t pos0 = (uint32_t)pos0_sz;

        memcpy(m->b_toks.contents, tokens, M * sizeof(int32_t));

        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        /* 1. Gather BF16 token embeddings */
        [enc setComputePipelineState:m->p_embed];
        [enc setBuffer:m->b_toks offset:0 atIndex:0];
        [enc setBuffer:m->emb_bf16 offset:0 atIndex:1];
        [enc setBuffer:m->b_x offset:0 atIndex:2];
        [enc setBytes:&D length:sizeof(D) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        /* 2. All 30 transformer layers in ONE CommandBuffer */
        for (size_t l = 0; l < m->cfg.n_layers; ++l) {
            const BNMLayer* ly = &m->layers[l];
            BNRmsParamsC rp_d = { .M = M, .D = D, .eps = m->cfg.rms_eps };
            BNRmsParamsC rp_h = { .M = M, .D = H, .eps = m->cfg.rms_eps };

            [enc setComputePipelineState:m->p_rmsnorm_qa8];
            [enc setBuffer:m->b_x offset:0 atIndex:0];
            [enc setBuffer:ly->rms_att offset:0 atIndex:1];
            [enc setBuffer:m->b_xq offset:0 atIndex:2];
            [enc setBuffer:m->b_meta offset:0 atIndex:3];
            [enc setBytes:&rp_d length:sizeof(rp_d) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            bnm_encode_proj(m, enc, &ly->wq, m->b_q, M, 0);
            bnm_encode_proj(m, enc, &ly->wk, m->b_k, M, 0);
            bnm_encode_proj(m, enc, &ly->wv, m->b_v, M, 0);

            BNRopeParamsC rop = { .M = M, .n_heads = nh, .n_kv_heads = nkv, .head_dim = hd,
                                  .max_seq = max_seq, .pos0 = pos0, .theta = m->cfg.rope_theta };
            [enc setComputePipelineState:m->p_rope_kv];
            [enc setBuffer:m->b_q offset:0 atIndex:0];
            [enc setBuffer:m->b_k offset:0 atIndex:1];
            [enc setBuffer:m->b_v offset:0 atIndex:2];
            [enc setBuffer:ly->k_cache offset:0 atIndex:3];
            [enc setBuffer:ly->v_cache offset:0 atIndex:4];
            [enc setBytes:&rop length:sizeof(rop) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(hd >> 1U, 1, 1)];

            BNAttnParamsC ap = { .M = M, .n_heads = nh, .n_kv_heads = nkv, .head_dim = hd,
                                 .max_seq = max_seq, .pos0 = pos0 };
            [enc setComputePipelineState:m->p_attn_f16];
            [enc setBuffer:m->b_q offset:0 atIndex:0];
            [enc setBuffer:ly->k_cache offset:0 atIndex:1];
            [enc setBuffer:ly->v_cache offset:0 atIndex:2];
            [enc setBuffer:m->b_att offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];

            [enc setComputePipelineState:m->p_rmsnorm_qa8];
            [enc setBuffer:m->b_att offset:0 atIndex:0];
            [enc setBuffer:ly->rms_attn_sub offset:0 atIndex:1];
            [enc setBuffer:m->b_xq offset:0 atIndex:2];
            [enc setBuffer:m->b_meta offset:0 atIndex:3];
            [enc setBytes:&rp_d length:sizeof(rp_d) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            bnm_encode_proj(m, enc, &ly->wo, m->b_x, M, 1);

            [enc setComputePipelineState:m->p_rmsnorm_qa8];
            [enc setBuffer:m->b_x offset:0 atIndex:0];
            [enc setBuffer:ly->rms_ffn offset:0 atIndex:1];
            [enc setBuffer:m->b_xq offset:0 atIndex:2];
            [enc setBuffer:m->b_meta offset:0 atIndex:3];
            [enc setBytes:&rp_d length:sizeof(rp_d) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            bnm_encode_proj(m, enc, &ly->w_gate, m->b_hb, M, 0);
            bnm_encode_proj(m, enc, &ly->w_up, m->b_hb2, M, 0);

            [enc setComputePipelineState:m->p_relu2_subln_qa8];
            [enc setBuffer:m->b_hb offset:0 atIndex:0];
            [enc setBuffer:m->b_hb2 offset:0 atIndex:1];
            [enc setBuffer:ly->rms_ffn_sub offset:0 atIndex:2];
            [enc setBuffer:m->b_tmp offset:0 atIndex:3];
            [enc setBuffer:m->b_xq offset:0 atIndex:4];
            [enc setBuffer:m->b_meta offset:0 atIndex:5];
            [enc setBytes:&rp_h length:sizeof(rp_h) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            bnm_encode_proj(m, enc, &ly->w_down, m->b_x, M, 1);
        }

        /* 3. Final RMSNorm (last token only) + Q8_0 LM head + GPU Argmax */
        BNRmsParamsC rp_f = { .M = M - 1U, .D = D, .eps = m->cfg.rms_eps };
        [enc setComputePipelineState:m->p_rmsnorm_f32];
        [enc setBuffer:m->b_x offset:0 atIndex:0];
        [enc setBuffer:m->rms_final offset:0 atIndex:1];
        [enc setBuffer:m->b_xb_final offset:0 atIndex:2];
        [enc setBytes:&rp_f length:sizeof(rp_f) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        BNHeadParamsC hp = { .V = V, .D = D };
        [enc setComputePipelineState:m->p_lm_head];
        [enc setBuffer:m->b_xb_final offset:0 atIndex:0];
        [enc setBuffer:m->head_qs offset:0 atIndex:1];
        [enc setBuffer:m->head_sc offset:0 atIndex:2];
        [enc setBuffer:m->b_logits offset:0 atIndex:3];
        [enc setBytes:&hp length:sizeof(hp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((V + 7U) / 8U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (out_argmax) {
            [enc setComputePipelineState:m->p_argmax];
            [enc setBuffer:m->b_logits offset:0 atIndex:0];
            [enc setBuffer:m->b_argmax offset:0 atIndex:1];
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return RCRE_ERR_IO;
        }
        if (out_logits) memcpy(out_logits, m->b_logits.contents, V * sizeof(float));
        if (out_argmax) *out_argmax = ((const int32_t*)m->b_argmax.contents)[0];
        return RCRE_OK;
    }
}

RCRE_NODISCARD int rcre_bitnet_metal_prefill(
    RCRE_BitNetMetal* m,
    const int32_t* tokens,
    size_t n_tokens,
    float* out_logits,
    int32_t* out_argmax
) {
    return bnm_run_batch(m, tokens, n_tokens, 0, out_logits, out_argmax);
}

RCRE_NODISCARD int rcre_bitnet_metal_decode_token(
    RCRE_BitNetMetal* m,
    int32_t token,
    size_t pos,
    float* out_logits,
    int32_t* out_argmax
) {
    return bnm_run_batch(m, &token, 1, pos, out_logits, out_argmax);
}

#endif /* RCRE_BITNET_METAL */
