/**
 * @file flux_lora.c
 * @brief Commercial Multi-LoRA Runtime Composition & Dual-Format I/O
 *        (.rlora GGUF v3 + Industry-Standard .safetensors Interop).
 */

#include "flux_ops.h"
#include "rng_internal.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* Internal Helpers                                                          */
/* ========================================================================= */

static void copy_str_safe(char* dst, size_t dst_sz, const char* src) {
    if (!dst || dst_sz == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= dst_sz) n = dst_sz - 1U;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static void strip_weight_suffix(const char* name, char* out, size_t out_sz) {
    size_t len = strlen(name);
    if (len > 7U && strcmp(name + len - 7U, ".weight") == 0) {
        len -= 7U;
    }
    if (len >= out_sz) len = out_sz - 1U;
    memcpy(out, name, len);
    out[len] = '\0';
}

static int lora_push_layer(
    RCRE_FluxLoRA* lora,
    const char* target,
    size_t in_dim,
    size_t out_dim,
    size_t rank,
    float alpha,
    RCRE_FluxLoRALayer** out_ptr)
{
    if (lora->n_layers >= lora->cap_layers) {
        size_t ncap = lora->cap_layers ? (lora->cap_layers * 2U) : 64U;
        RCRE_FluxLoRALayer* nl = (RCRE_FluxLoRALayer*)realloc(lora->layers, ncap * sizeof(RCRE_FluxLoRALayer));
        if (!nl) return RCRE_ERR_OUT_OF_MEMORY;
        lora->layers = nl;
        lora->cap_layers = ncap;
    }
    RCRE_FluxLoRALayer* lay = &lora->layers[lora->n_layers];
    memset(lay, 0, sizeof(*lay));
    copy_str_safe(lay->target, sizeof(lay->target), target);
    lay->in_dim  = in_dim;
    lay->out_dim = out_dim;
    lay->rank    = rank;
    lay->alpha   = alpha;
    lay->A = (float*)calloc(rank * in_dim, sizeof(float));
    lay->B = (float*)calloc(out_dim * rank, sizeof(float));
    if (!lay->A || !lay->B) {
        free(lay->A); free(lay->B);
        lay->A = nullptr; lay->B = nullptr;
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    lora->n_layers++;
    if (out_ptr) *out_ptr = lay;
    return RCRE_OK;
}

static int add_dit_target(
    RCRE_FluxLoRA* lora,
    const RCRE_GGUFFile* dit,
    const char* target,
    uint32_t rank,
    float alpha,
    uint64_t* rng)
{
    char wn[128];
    snprintf(wn, sizeof(wn), "%s.weight", target);
    const RCRE_GGUFTensorInfo* ti = rcre_gguf_find_tensor(dit, wn);
    if (!ti || ti->n_dims < 2U) return RCRE_ERR_INVALID_ARG;
    size_t in_dim  = (size_t)ti->dims[0];
    size_t out_dim = (size_t)ti->dims[1];

    RCRE_FluxLoRALayer* lay = nullptr;
    int rc = lora_push_layer(lora, target, in_dim, out_dim, rank, alpha, &lay);
    if (rc != RCRE_OK) return rc;

    /* Standard LoRA initialization: A ~ N(0, 1/sqrt(in_dim)), B = 0 (identity start) */
    float std = 1.0f / sqrtf((float)in_dim);
    size_t nA = (size_t)rank * in_dim;
    for (size_t i = 0; i < nA; ++i) {
        lay->A[i] = rcre_rng_gaussian_f32(rng, 0.0f, std);
    }
    /* B is already zero-initialized by calloc */
    return RCRE_OK;
}

/* ========================================================================= */
/* Lifecycle & Lookup                                                        */
/* ========================================================================= */

int rcre_flux_lora_create_for_dit(
    const RCRE_GGUFFile* dit,
    uint32_t rank,
    float alpha,
    RCRE_FluxLoRATargetPreset preset,
    uint64_t seed,
    RCRE_FluxLoRA* out_lora)
{
    if (!dit || !out_lora || rank == 0) return RCRE_ERR_INVALID_ARG;
    memset(out_lora, 0, sizeof(*out_lora));
    if (alpha <= 0.0f) alpha = (float)rank;

    copy_str_safe(out_lora->meta.base_model, sizeof(out_lora->meta.base_model), "FLUX.1-schnell");
    copy_str_safe(out_lora->meta.license, sizeof(out_lora->meta.license), "Apache-2.0");
    out_lora->meta.rank  = rank;
    out_lora->meta.alpha = alpha;

    uint64_t rng = seed ? ((seed * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL)
                        : 0x9E3779B97F4A7C15ULL;

    char name[96];
    int rc = RCRE_OK;

    /* 19 Double-Stream Blocks */
    for (int b = 0; b < 19 && rc == RCRE_OK; ++b) {
        static const char* const attn_suffixes[] = {
            "img_attn.qkv", "img_attn.proj", "txt_attn.qkv", "txt_attn.proj"
        };
        for (size_t s = 0; s < 4 && rc == RCRE_OK; ++s) {
            snprintf(name, sizeof(name), "double_blocks.%d.%s", b, attn_suffixes[s]);
            rc = add_dit_target(out_lora, dit, name, rank, alpha, &rng);
        }
        if (preset == RCRE_FLUX_LORA_TARGET_ALL) {
            static const char* const mlp_suffixes[] = {
                "img_mlp.0", "img_mlp.2", "txt_mlp.0", "txt_mlp.2"
            };
            for (size_t s = 0; s < 4 && rc == RCRE_OK; ++s) {
                snprintf(name, sizeof(name), "double_blocks.%d.%s", b, mlp_suffixes[s]);
                rc = add_dit_target(out_lora, dit, name, rank, alpha, &rng);
            }
        }
    }

    /* 38 Single-Stream Blocks (included in ATTN and ALL presets) */
    if (preset != RCRE_FLUX_LORA_TARGET_DOUBLE_ATTN) {
        for (int b = 0; b < 38 && rc == RCRE_OK; ++b) {
            snprintf(name, sizeof(name), "single_blocks.%d.linear1", b);
            rc = add_dit_target(out_lora, dit, name, rank, alpha, &rng);
            if (rc == RCRE_OK) {
                snprintf(name, sizeof(name), "single_blocks.%d.linear2", b);
                rc = add_dit_target(out_lora, dit, name, rank, alpha, &rng);
            }
        }
    }

    if (rc != RCRE_OK) {
        rcre_flux_lora_free(out_lora);
    }
    return rc;
}

void rcre_flux_lora_free(RCRE_FluxLoRA* lora) {
    if (!lora) return;
    for (size_t i = 0; i < lora->n_layers; ++i) {
        free(lora->layers[i].A);
        free(lora->layers[i].B);
    }
    free(lora->layers);
    memset(lora, 0, sizeof(*lora));
}

RCRE_FluxLoRALayer* rcre_flux_lora_find_mut(RCRE_FluxLoRA* lora, const char* target_or_wname) {
    if (!lora || !target_or_wname) return nullptr;
    char key[128];
    strip_weight_suffix(target_or_wname, key, sizeof(key));
    for (size_t i = 0; i < lora->n_layers; ++i) {
        if (strcmp(lora->layers[i].target, key) == 0) {
            return &lora->layers[i];
        }
    }
    return nullptr;
}

const RCRE_FluxLoRALayer* rcre_flux_lora_find(const RCRE_FluxLoRA* lora, const char* target_or_wname) {
    if (!lora || !target_or_wname) return nullptr;
    char key[128];
    strip_weight_suffix(target_or_wname, key, sizeof(key));
    for (size_t i = 0; i < lora->n_layers; ++i) {
        if (strcmp(lora->layers[i].target, key) == 0) {
            return &lora->layers[i];
        }
    }
    return nullptr;
}

/* ========================================================================= */
/* Multi-LoRA Additive Runtime Composition                                   */
/* ========================================================================= */

int rcre_flux_lora_apply_linear(
    const RCRE_FluxLoRASet* loras,
    const char* w_name,
    const float* X,
    size_t M, size_t K, size_t N,
    float* Y)
{
    if (!loras || loras->count == 0 || !w_name || !X || !Y) return RCRE_OK;

    float* H = nullptr;
    size_t cap_H = 0;
    float* dY = nullptr;

    for (size_t a = 0; a < loras->count; ++a) {
        const RCRE_FluxLoRA* ad = loras->adapters[a];
        float adapter_scale = loras->scales[a];
        if (!ad || fabsf(adapter_scale) < 1e-8f) continue;

        const RCRE_FluxLoRALayer* lay = rcre_flux_lora_find(ad, w_name);
        if (!lay || !lay->A || !lay->B || lay->rank == 0) continue;
        if (lay->in_dim != K || lay->out_dim != N) {
            free(H); free(dY);
            return RCRE_ERR_SHAPE_MISMATCH;
        }

        size_t r = lay->rank;
        if (M * r > cap_H) {
            float* nH = (float*)realloc(H, M * r * sizeof(float));
            if (!nH) { free(H); free(dY); return RCRE_ERR_OUT_OF_MEMORY; }
            H = nH;
            cap_H = M * r;
        }
        if (!dY) {
            dY = (float*)malloc(M * N * sizeof(float));
            if (!dY) { free(H); return RCRE_ERR_OUT_OF_MEMORY; }
        }

        /* H[M, r] = X[M, K] @ A[r, K]^T */
        int rc = rcre_gpu_gemm_nt_f32(M, r, K, X, lay->A, nullptr, H);
        if (rc != RCRE_OK) { free(H); free(dY); return rc; }

        /* dY[M, N] = H[M, r] @ B[N, r]^T */
        rc = rcre_gpu_gemm_nt_f32(M, N, r, H, lay->B, nullptr, dY);
        if (rc != RCRE_OK) { free(H); free(dY); return rc; }

        float s = adapter_scale * (lay->alpha / (float)r);
        size_t mn = M * N;
        for (size_t i = 0; i < mn; ++i) {
            Y[i] += s * dY[i];
        }
    }

    free(H);
    free(dY);
    return RCRE_OK;
}

/* ========================================================================= */
/* Native .rlora (GGUF v3) Save & Load                                       */
/* ========================================================================= */

int rcre_flux_lora_save_rlora(const RCRE_FluxLoRA* lora, const char* path, bool save_f16) {
    if (!lora || !path || lora->n_layers == 0) return RCRE_ERR_INVALID_ARG;

    RCRE_GGUFWriteKV kvs[9];
    size_t nk = 0;
    kvs[nk++] = (RCRE_GGUFWriteKV){ .key = "general.architecture", .str_val = "flux-lora", .is_str = true };
    kvs[nk++] = (RCRE_GGUFWriteKV){ .key = "rcre.lora.rank",       .u32_val = lora->meta.rank };
    kvs[nk++] = (RCRE_GGUFWriteKV){ .key = "rcre.lora.alpha",      .f32_val = lora->meta.alpha, .is_float = true };
    kvs[nk++] = (RCRE_GGUFWriteKV){ .key = "rcre.lora.steps",      .u32_val = lora->meta.train_steps };
    kvs[nk++] = (RCRE_GGUFWriteKV){ .key = "rcre.lora.base_model", .str_val = lora->meta.base_model[0] ? lora->meta.base_model : "FLUX.1-schnell", .is_str = true };
    kvs[nk++] = (RCRE_GGUFWriteKV){ .key = "rcre.lora.base_sha256",.str_val = lora->meta.base_sha256, .is_str = true };
    kvs[nk++] = (RCRE_GGUFWriteKV){ .key = "rcre.lora.dataset_sha256", .str_val = lora->meta.dataset_sha256, .is_str = true };
    kvs[nk++] = (RCRE_GGUFWriteKV){ .key = "rcre.lora.trigger",    .str_val = lora->meta.trigger_word, .is_str = true };
    kvs[nk++] = (RCRE_GGUFWriteKV){ .key = "rcre.lora.license",    .str_val = lora->meta.license[0] ? lora->meta.license : "Apache-2.0", .is_str = true };

    size_t n_tensors = lora->n_layers * 2U;
    RCRE_GGUFWriteTensor* wt = (RCRE_GGUFWriteTensor*)calloc(n_tensors, sizeof(RCRE_GGUFWriteTensor));
    char (*names)[128] = (char (*)[128])calloc(n_tensors, 128U);
    void** tmp_bufs = (void**)calloc(n_tensors, sizeof(void*));
    if (!wt || !names || !tmp_bufs) {
        free(wt); free(names); free(tmp_bufs);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    int rc = RCRE_OK;
    for (size_t i = 0; i < lora->n_layers; ++i) {
        const RCRE_FluxLoRALayer* lay = &lora->layers[i];
        size_t idxA = i * 2U;
        size_t idxB = i * 2U + 1U;
        snprintf(names[idxA], 128U, "%s.lora_A", lay->target);
        snprintf(names[idxB], 128U, "%s.lora_B", lay->target);

        size_t nA = lay->rank * lay->in_dim;
        size_t nB = lay->out_dim * lay->rank;
        const void* dataA = lay->A;
        const void* dataB = lay->B;
        size_t bytesA = nA * sizeof(float);
        size_t bytesB = nB * sizeof(float);
        RCRE_GGMLType dtype = RCRE_GGML_TYPE_F32;

        if (save_f16) {
            dtype = RCRE_GGML_TYPE_F16;
            bytesA = nA * sizeof(uint16_t);
            bytesB = nB * sizeof(uint16_t);
            tmp_bufs[idxA] = malloc(bytesA);
            tmp_bufs[idxB] = malloc(bytesB);
            if (!tmp_bufs[idxA] || !tmp_bufs[idxB]) { rc = RCRE_ERR_OUT_OF_MEMORY; break; }
            rcre_f32_to_f16(lay->A, tmp_bufs[idxA], nA);
            rcre_f32_to_f16(lay->B, tmp_bufs[idxB], nB);
            dataA = tmp_bufs[idxA];
            dataB = tmp_bufs[idxB];
        }

        wt[idxA] = (RCRE_GGUFWriteTensor){
            .name   = names[idxA],
            .type   = dtype,
            .n_dims = 2,
            .dims   = { (uint64_t)lay->in_dim, (uint64_t)lay->rank, 0, 0 },
            .data   = dataA,
            .nbytes = bytesA
        };
        wt[idxB] = (RCRE_GGUFWriteTensor){
            .name   = names[idxB],
            .type   = dtype,
            .n_dims = 2,
            .dims   = { (uint64_t)lay->rank, (uint64_t)lay->out_dim, 0, 0 },
            .data   = dataB,
            .nbytes = bytesB
        };
    }

    if (rc == RCRE_OK) {
        rc = rcre_gguf_save_v3(path, kvs, nk, wt, n_tensors);
    }

    for (size_t i = 0; i < n_tensors; ++i) free(tmp_bufs[i]);
    free(tmp_bufs);
    free(names);
    free(wt);
    return rc;
}

static void slice_to_cstr(RCRE_Slice s, char* dst, size_t dst_sz) {
    if (!dst || dst_sz == 0) return;
    size_t n = (s.len < dst_sz - 1U) ? s.len : (dst_sz - 1U);
    if (s.data && n > 0) memcpy(dst, s.data, n);
    dst[n] = '\0';
}

int rcre_flux_lora_load_rlora(const char* path, RCRE_FluxLoRA* out_lora) {
    if (!path || !out_lora) return RCRE_ERR_INVALID_ARG;
    memset(out_lora, 0, sizeof(*out_lora));

    RCRE_GGUFFile g;
    int rc = rcre_gguf_open(path, &g);
    if (rc != RCRE_OK) return rc;

    (void)rcre_gguf_get_u32(&g, "rcre.lora.rank",  &out_lora->meta.rank);
    (void)rcre_gguf_get_f32(&g, "rcre.lora.alpha", &out_lora->meta.alpha);
    (void)rcre_gguf_get_u32(&g, "rcre.lora.steps", &out_lora->meta.train_steps);
    RCRE_Slice sv;
    if (rcre_gguf_get_str(&g, "rcre.lora.base_model",     &sv)) slice_to_cstr(sv, out_lora->meta.base_model,     sizeof(out_lora->meta.base_model));
    if (rcre_gguf_get_str(&g, "rcre.lora.base_sha256",    &sv)) slice_to_cstr(sv, out_lora->meta.base_sha256,    sizeof(out_lora->meta.base_sha256));
    if (rcre_gguf_get_str(&g, "rcre.lora.dataset_sha256", &sv)) slice_to_cstr(sv, out_lora->meta.dataset_sha256, sizeof(out_lora->meta.dataset_sha256));
    if (rcre_gguf_get_str(&g, "rcre.lora.trigger",        &sv)) slice_to_cstr(sv, out_lora->meta.trigger_word,   sizeof(out_lora->meta.trigger_word));
    if (rcre_gguf_get_str(&g, "rcre.lora.license",        &sv)) slice_to_cstr(sv, out_lora->meta.license,        sizeof(out_lora->meta.license));

    for (uint64_t i = 0; i < g.n_tensors && rc == RCRE_OK; ++i) {
        const RCRE_GGUFTensorInfo* tiA = &g.tensors[i];
        if (tiA->name.len <= 7U || memcmp((const char*)tiA->name.data + tiA->name.len - 7U, ".lora_A", 7U) != 0) {
            continue;
        }
        char target[96];
        size_t tlen = tiA->name.len - 7U;
        if (tlen >= sizeof(target)) tlen = sizeof(target) - 1U;
        memcpy(target, tiA->name.data, tlen);
        target[tlen] = '\0';

        char nameB[128];
        snprintf(nameB, sizeof(nameB), "%s.lora_B", target);
        const RCRE_GGUFTensorInfo* tiB = rcre_gguf_find_tensor(&g, nameB);
        if (!tiB || tiA->n_dims < 2U || tiB->n_dims < 2U) {
            rc = RCRE_ERR_INVALID_ARG;
            break;
        }

        size_t in_dim  = (size_t)tiA->dims[0];
        size_t rank    = (size_t)tiA->dims[1];
        size_t out_dim = (size_t)tiB->dims[1];
        if ((size_t)tiB->dims[0] != rank) {
            rc = RCRE_ERR_SHAPE_MISMATCH;
            break;
        }
        float alpha = out_lora->meta.alpha > 0.0f ? out_lora->meta.alpha : (float)rank;
        if (out_lora->meta.rank == 0) out_lora->meta.rank = (uint32_t)rank;
        if (out_lora->meta.alpha <= 0.0f) out_lora->meta.alpha = alpha;

        RCRE_FluxLoRALayer* lay = nullptr;
        rc = lora_push_layer(out_lora, target, in_dim, out_dim, rank, alpha, &lay);
        if (rc != RCRE_OK) break;

        const void* rawA = rcre_gguf_tensor_data(&g, tiA);
        const void* rawB = rcre_gguf_tensor_data(&g, tiB);
        size_t nA = rank * in_dim;
        size_t nB = out_dim * rank;
        if (tiA->type == RCRE_GGML_TYPE_F32)       memcpy(lay->A, rawA, nA * sizeof(float));
        else if (tiA->type == RCRE_GGML_TYPE_F16)  rcre_f16_to_f32(rawA, lay->A, nA);
        else if (tiA->type == RCRE_GGML_TYPE_BF16) rcre_bf16_to_f32(rawA, lay->A, nA);
        else { rc = RCRE_ERR_UNSUPPORTED_OP; break; }

        if (tiB->type == RCRE_GGML_TYPE_F32)       memcpy(lay->B, rawB, nB * sizeof(float));
        else if (tiB->type == RCRE_GGML_TYPE_F16)  rcre_f16_to_f32(rawB, lay->B, nB);
        else if (tiB->type == RCRE_GGML_TYPE_BF16) rcre_bf16_to_f32(rawB, lay->B, nB);
        else { rc = RCRE_ERR_UNSUPPORTED_OP; break; }
    }

    rcre_gguf_close(&g);
    if (rc != RCRE_OK || out_lora->n_layers == 0) {
        rcre_flux_lora_free(out_lora);
        return (rc == RCRE_OK) ? RCRE_ERR_INVALID_ARG : rc;
    }
    return RCRE_OK;
}

/* ========================================================================= */
/* Industry-Standard .safetensors Save & Load (Pure ISO C23)                 */
/* ========================================================================= */

static void json_escape_append(char** buf, size_t* len, size_t* cap, const char* s) {
    if (!s) return;
    for (const char* p = s; *p; ++p) {
        if (*len + 4U >= *cap) {
            *cap = (*cap) ? (*cap * 2U) : 4096U;
            *buf = (char*)realloc(*buf, *cap);
        }
        if (*p == '"' || *p == '\\') {
            (*buf)[(*len)++] = '\\';
            (*buf)[(*len)++] = *p;
        } else if ((unsigned char)*p >= 0x20U) {
            (*buf)[(*len)++] = *p;
        }
    }
    (*buf)[*len] = '\0';
}

static void sb_append(char** buf, size_t* len, size_t* cap, const char* s) {
    size_t sl = strlen(s);
    while (*len + sl + 1U >= *cap) {
        *cap = (*cap) ? (*cap * 2U) : 4096U;
        *buf = (char*)realloc(*buf, *cap);
    }
    memcpy(*buf + *len, s, sl);
    *len += sl;
    (*buf)[*len] = '\0';
}

int rcre_flux_lora_save_safetensors(const RCRE_FluxLoRA* lora, const char* path, bool save_f16) {
    if (!lora || !path || lora->n_layers == 0) return RCRE_ERR_INVALID_ARG;

    const char* dtype_str = save_f16 ? "F16" : "F32";
    size_t elem_sz = save_f16 ? sizeof(uint16_t) : sizeof(float);

    char* hdr = nullptr;
    size_t hlen = 0, hcap = 0;
    sb_append(&hdr, &hlen, &hcap, "{\"__metadata__\":{\"rcre_format\":\"flux_lora_v1\",\"base_model\":\"");
    json_escape_append(&hdr, &hlen, &hcap, lora->meta.base_model[0] ? lora->meta.base_model : "FLUX.1-schnell");
    sb_append(&hdr, &hlen, &hcap, "\",\"base_sha256\":\"");
    json_escape_append(&hdr, &hlen, &hcap, lora->meta.base_sha256);
    sb_append(&hdr, &hlen, &hcap, "\",\"dataset_sha256\":\"");
    json_escape_append(&hdr, &hlen, &hcap, lora->meta.dataset_sha256);
    sb_append(&hdr, &hlen, &hcap, "\",\"trigger_word\":\"");
    json_escape_append(&hdr, &hlen, &hcap, lora->meta.trigger_word);
    sb_append(&hdr, &hlen, &hcap, "\",\"license\":\"");
    json_escape_append(&hdr, &hlen, &hcap, lora->meta.license[0] ? lora->meta.license : "Apache-2.0");
    char num_meta[128];
    snprintf(num_meta, sizeof(num_meta),
             "\",\"lora_rank\":\"%u\",\"lora_alpha\":\"%.6g\",\"train_steps\":\"%u\"}",
             lora->meta.rank, (double)lora->meta.alpha, lora->meta.train_steps);
    sb_append(&hdr, &hlen, &hcap, num_meta);

    uint64_t off = 0;
    char entry[512];
    for (size_t i = 0; i < lora->n_layers; ++i) {
        const RCRE_FluxLoRALayer* lay = &lora->layers[i];
        uint64_t bytesA = (uint64_t)lay->rank * (uint64_t)lay->in_dim * elem_sz;
        uint64_t bytesB = (uint64_t)lay->out_dim * (uint64_t)lay->rank * elem_sz;

        snprintf(entry, sizeof(entry),
                 ",\"%s.lora_A.weight\":{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"data_offsets\":[%llu,%llu]}",
                 lay->target, dtype_str, lay->rank, lay->in_dim,
                 (unsigned long long)off, (unsigned long long)(off + bytesA));
        sb_append(&hdr, &hlen, &hcap, entry);
        off += bytesA;

        snprintf(entry, sizeof(entry),
                 ",\"%s.lora_B.weight\":{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"data_offsets\":[%llu,%llu]}",
                 lay->target, dtype_str, lay->out_dim, lay->rank,
                 (unsigned long long)off, (unsigned long long)(off + bytesB));
        sb_append(&hdr, &hlen, &hcap, entry);
        off += bytesB;
    }
    sb_append(&hdr, &hlen, &hcap, "}");

    /* Pad header with spaces to 8-byte alignment per SafeTensors best practice */
    while ((hlen & 7U) != 0) sb_append(&hdr, &hlen, &hcap, " ");

    FILE* fp = fopen(path, "wb");
    if (!fp) { free(hdr); return RCRE_ERR_IO; }

    uint64_t hdr_len_le = (uint64_t)hlen;
    int rc = RCRE_OK;
    if (fwrite(&hdr_len_le, 8, 1, fp) != 1 || fwrite(hdr, 1, hlen, fp) != hlen) {
        rc = RCRE_ERR_IO;
    }
    free(hdr);

    uint16_t* f16_tmp = nullptr;
    size_t f16_cap = 0;
    for (size_t i = 0; i < lora->n_layers && rc == RCRE_OK; ++i) {
        const RCRE_FluxLoRALayer* lay = &lora->layers[i];
        size_t nA = lay->rank * lay->in_dim;
        size_t nB = lay->out_dim * lay->rank;
        if (save_f16) {
            size_t need = (nA > nB) ? nA : nB;
            if (need > f16_cap) {
                uint16_t* nt = (uint16_t*)realloc(f16_tmp, need * sizeof(uint16_t));
                if (!nt) { rc = RCRE_ERR_OUT_OF_MEMORY; break; }
                f16_tmp = nt; f16_cap = need;
            }
            rcre_f32_to_f16(lay->A, f16_tmp, nA);
            if (fwrite(f16_tmp, sizeof(uint16_t), nA, fp) != nA) { rc = RCRE_ERR_IO; break; }
            rcre_f32_to_f16(lay->B, f16_tmp, nB);
            if (fwrite(f16_tmp, sizeof(uint16_t), nB, fp) != nB) { rc = RCRE_ERR_IO; break; }
        } else {
            if (fwrite(lay->A, sizeof(float), nA, fp) != nA ||
                fwrite(lay->B, sizeof(float), nB, fp) != nB) {
                rc = RCRE_ERR_IO;
                break;
            }
        }
    }

    free(f16_tmp);
    if (fclose(fp) != 0 && rc == RCRE_OK) rc = RCRE_ERR_IO;
    return rc;
}

/* Minimal, strict JSON tokenizer for SafeTensors header */
typedef struct {
    const char* s;
    size_t      len;
    size_t      pos;
} StJson;

static void st_skip_ws(StJson* j) {
    while (j->pos < j->len && (j->s[j->pos] == ' ' || j->s[j->pos] == '\t' ||
                               j->s[j->pos] == '\r' || j->s[j->pos] == '\n')) {
        j->pos++;
    }
}

static bool st_read_string(StJson* j, char* out, size_t out_sz) {
    st_skip_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '"') return false;
    j->pos++;
    size_t oi = 0;
    while (j->pos < j->len && j->s[j->pos] != '"') {
        char c = j->s[j->pos++];
        if (c == '\\' && j->pos < j->len) {
            c = j->s[j->pos++];
        }
        if (out && oi + 1U < out_sz) out[oi++] = c;
    }
    if (j->pos >= j->len || j->s[j->pos] != '"') return false;
    j->pos++;
    if (out && out_sz > 0) out[oi] = '\0';
    return true;
}

static bool st_read_u64(StJson* j, uint64_t* out) {
    st_skip_ws(j);
    if (j->pos >= j->len || !isdigit((unsigned char)j->s[j->pos])) return false;
    uint64_t v = 0;
    while (j->pos < j->len && isdigit((unsigned char)j->s[j->pos])) {
        v = v * 10ULL + (uint64_t)(j->s[j->pos++] - '0');
    }
    if (out) *out = v;
    return true;
}

static bool st_skip_value(StJson* j) {
    st_skip_ws(j);
    if (j->pos >= j->len) return false;
    char c = j->s[j->pos];
    if (c == '"') return st_read_string(j, nullptr, 0);
    if (c == '{') {
        j->pos++;
        st_skip_ws(j);
        if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return true; }
        while (j->pos < j->len) {
            if (!st_read_string(j, nullptr, 0)) return false;
            st_skip_ws(j);
            if (j->pos >= j->len || j->s[j->pos++] != ':') return false;
            if (!st_skip_value(j)) return false;
            st_skip_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
            if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        j->pos++;
        st_skip_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return true; }
        while (j->pos < j->len) {
            if (!st_skip_value(j)) return false;
            st_skip_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
            if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return true; }
            return false;
        }
        return false;
    }
    while (j->pos < j->len && j->s[j->pos] != ',' && j->s[j->pos] != '}' &&
           j->s[j->pos] != ']' && !isspace((unsigned char)j->s[j->pos])) {
        j->pos++;
    }
    return true;
}

typedef struct {
    char     name[192];
    char     dtype[16];
    size_t   n_dims;
    uint64_t shape[4];
    uint64_t off_start;
    uint64_t off_end;
} StEntry;

/**
 * Normalizes PEFT / BFL / Diffusers / Kohya-ss FLUX LoRA keys into canonical
 * BFL target name + kind ('A', 'B', 'a' for alpha, 0 for unknown).
 */
static char normalize_st_key(const char* raw_key, char* out_target, size_t out_sz) {
    const char* p = raw_key;
    if (strncmp(p, "diffusion_model.", 16) == 0) p += 16;
    else if (strncmp(p, "transformer.", 12) == 0) p += 12;
    else if (strncmp(p, "model.", 6) == 0) p += 6;

    size_t len = strlen(p);
    char kind = 0;
    size_t base_len = len;
    if (len > 14U && strcmp(p + len - 14U, ".lora_A.weight") == 0)         { kind = 'A'; base_len = len - 14U; }
    else if (len > 14U && strcmp(p + len - 14U, ".lora_B.weight") == 0)    { kind = 'B'; base_len = len - 14U; }
    else if (len > 17U && strcmp(p + len - 17U, ".lora_down.weight") == 0) { kind = 'A'; base_len = len - 17U; }
    else if (len > 15U && strcmp(p + len - 15U, ".lora_up.weight") == 0)   { kind = 'B'; base_len = len - 15U; }
    else if (len > 7U  && strcmp(p + len - 7U,  ".lora_A") == 0)           { kind = 'A'; base_len = len - 7U; }
    else if (len > 7U  && strcmp(p + len - 7U,  ".lora_B") == 0)           { kind = 'B'; base_len = len - 7U; }
    else if (len > 6U  && strcmp(p + len - 6U,  ".alpha") == 0)            { kind = 'a'; base_len = len - 6U; }
    else return 0;

    char base[192];
    if (base_len >= sizeof(base)) base_len = sizeof(base) - 1U;
    memcpy(base, p, base_len);
    base[base_len] = '\0';

    /* Normalize Kohya-style underscore names: lora_unet_double_blocks_0_img_attn_qkv */
    if (strncmp(base, "lora_unet_", 10) == 0) {
        const char* q = base + 10;
        int blk = -1;
        char rest[128] = {0};
        if (sscanf(q, "double_blocks_%d_%127s", &blk, rest) == 2) {
            if (strcmp(rest, "img_attn_qkv") == 0)       snprintf(out_target, out_sz, "double_blocks.%d.img_attn.qkv", blk);
            else if (strcmp(rest, "img_attn_proj") == 0) snprintf(out_target, out_sz, "double_blocks.%d.img_attn.proj", blk);
            else if (strcmp(rest, "txt_attn_qkv") == 0)  snprintf(out_target, out_sz, "double_blocks.%d.txt_attn.qkv", blk);
            else if (strcmp(rest, "txt_attn_proj") == 0) snprintf(out_target, out_sz, "double_blocks.%d.txt_attn.proj", blk);
            else if (strcmp(rest, "img_mlp_0") == 0)     snprintf(out_target, out_sz, "double_blocks.%d.img_mlp.0", blk);
            else if (strcmp(rest, "img_mlp_2") == 0)     snprintf(out_target, out_sz, "double_blocks.%d.img_mlp.2", blk);
            else if (strcmp(rest, "txt_mlp_0") == 0)     snprintf(out_target, out_sz, "double_blocks.%d.txt_mlp.0", blk);
            else if (strcmp(rest, "txt_mlp_2") == 0)     snprintf(out_target, out_sz, "double_blocks.%d.txt_mlp.2", blk);
            else if (strcmp(rest, "img_mod_lin") == 0)   snprintf(out_target, out_sz, "double_blocks.%d.img_mod.lin", blk);
            else if (strcmp(rest, "txt_mod_lin") == 0)   snprintf(out_target, out_sz, "double_blocks.%d.txt_mod.lin", blk);
            else copy_str_safe(out_target, out_sz, base);
            return kind;
        }
        if (sscanf(q, "single_blocks_%d_%127s", &blk, rest) == 2) {
            if (strcmp(rest, "linear1") == 0)            snprintf(out_target, out_sz, "single_blocks.%d.linear1", blk);
            else if (strcmp(rest, "linear2") == 0)       snprintf(out_target, out_sz, "single_blocks.%d.linear2", blk);
            else if (strcmp(rest, "modulation_lin") == 0)snprintf(out_target, out_sz, "single_blocks.%d.modulation.lin", blk);
            else copy_str_safe(out_target, out_sz, base);
            return kind;
        }
    }

    copy_str_safe(out_target, out_sz, base);
    return kind;
}

static int st_decode_f32(const uint8_t* raw, const char* dtype, size_t n, float* dst) {
    if (strcmp(dtype, "F32") == 0)       { memcpy(dst, raw, n * sizeof(float)); return RCRE_OK; }
    if (strcmp(dtype, "F16") == 0)       { rcre_f16_to_f32(raw, dst, n); return RCRE_OK; }
    if (strcmp(dtype, "BF16") == 0)      { rcre_bf16_to_f32(raw, dst, n); return RCRE_OK; }
    return RCRE_ERR_UNSUPPORTED_OP;
}

int rcre_flux_lora_load_safetensors(const char* path, RCRE_FluxLoRA* out_lora) {
    if (!path || !out_lora) return RCRE_ERR_INVALID_ARG;
    memset(out_lora, 0, sizeof(*out_lora));

    FILE* fp = fopen(path, "rb");
    if (!fp) return RCRE_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return RCRE_ERR_IO; }
    long fsz_l = ftell(fp);
    if (fsz_l < 16) { fclose(fp); return RCRE_ERR_INVALID_ARG; }
    size_t fsz = (size_t)fsz_l;
    rewind(fp);

    uint64_t hdr_len = 0;
    if (fread(&hdr_len, 8, 1, fp) != 1 || hdr_len == 0 || hdr_len > 64ULL * 1024 * 1024 || 8ULL + hdr_len > fsz) {
        fclose(fp);
        return RCRE_ERR_INVALID_ARG;
    }

    char* hdr = (char*)malloc((size_t)hdr_len + 1U);
    if (!hdr) { fclose(fp); return RCRE_ERR_OUT_OF_MEMORY; }
    if (fread(hdr, 1, (size_t)hdr_len, fp) != (size_t)hdr_len) {
        free(hdr); fclose(fp); return RCRE_ERR_IO;
    }
    hdr[hdr_len] = '\0';

    size_t data_base = 8U + (size_t)hdr_len;
    size_t data_size = fsz - data_base;
    uint8_t* data_blob = (uint8_t*)malloc(data_size ? data_size : 1U);
    if (!data_blob) { free(hdr); fclose(fp); return RCRE_ERR_OUT_OF_MEMORY; }
    if (data_size > 0 && fread(data_blob, 1, data_size, fp) != data_size) {
        free(data_blob); free(hdr); fclose(fp); return RCRE_ERR_IO;
    }
    fclose(fp);

    StJson j = { .s = hdr, .len = (size_t)hdr_len, .pos = 0 };
    StEntry* entries = nullptr;
    size_t n_ent = 0, cap_ent = 0;
    bool ok = true;

    st_skip_ws(&j);
    if (j.pos >= j.len || j.s[j.pos++] != '{') ok = false;

    while (ok && j.pos < j.len) {
        st_skip_ws(&j);
        if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; break; }

        char key[192];
        if (!st_read_string(&j, key, sizeof(key))) { ok = false; break; }
        st_skip_ws(&j);
        if (j.pos >= j.len || j.s[j.pos++] != ':') { ok = false; break; }
        st_skip_ws(&j);

        if (strcmp(key, "__metadata__") == 0) {
            if (j.pos >= j.len || j.s[j.pos++] != '{') { ok = false; break; }
            while (ok && j.pos < j.len) {
                st_skip_ws(&j);
                if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; break; }
                char mk[64], mv[256];
                if (!st_read_string(&j, mk, sizeof(mk))) { ok = false; break; }
                st_skip_ws(&j);
                if (j.pos >= j.len || j.s[j.pos++] != ':') { ok = false; break; }
                if (!st_read_string(&j, mv, sizeof(mv))) { ok = false; break; }

                if (strcmp(mk, "base_model") == 0)     copy_str_safe(out_lora->meta.base_model,     sizeof(out_lora->meta.base_model),     mv);
                else if (strcmp(mk, "base_sha256") == 0)    copy_str_safe(out_lora->meta.base_sha256,    sizeof(out_lora->meta.base_sha256),    mv);
                else if (strcmp(mk, "dataset_sha256") == 0) copy_str_safe(out_lora->meta.dataset_sha256, sizeof(out_lora->meta.dataset_sha256), mv);
                else if (strcmp(mk, "trigger_word") == 0)   copy_str_safe(out_lora->meta.trigger_word,   sizeof(out_lora->meta.trigger_word),   mv);
                else if (strcmp(mk, "license") == 0)        copy_str_safe(out_lora->meta.license,        sizeof(out_lora->meta.license),        mv);
                else if (strcmp(mk, "lora_rank") == 0)      out_lora->meta.rank = (uint32_t)strtoul(mv, nullptr, 10);
                else if (strcmp(mk, "lora_alpha") == 0)     out_lora->meta.alpha = strtof(mv, nullptr);
                else if (strcmp(mk, "train_steps") == 0)    out_lora->meta.train_steps = (uint32_t)strtoul(mv, nullptr, 10);

                st_skip_ws(&j);
                if (j.pos < j.len && j.s[j.pos] == ',') j.pos++;
            }
        } else {
            if (j.pos >= j.len || j.s[j.pos++] != '{') { ok = false; break; }
            StEntry e;
            memset(&e, 0, sizeof(e));
            copy_str_safe(e.name, sizeof(e.name), key);
            while (ok && j.pos < j.len) {
                st_skip_ws(&j);
                if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; break; }
                char fk[64];
                if (!st_read_string(&j, fk, sizeof(fk))) { ok = false; break; }
                st_skip_ws(&j);
                if (j.pos >= j.len || j.s[j.pos++] != ':') { ok = false; break; }
                if (strcmp(fk, "dtype") == 0) {
                    if (!st_read_string(&j, e.dtype, sizeof(e.dtype))) { ok = false; break; }
                } else if (strcmp(fk, "shape") == 0) {
                    st_skip_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != '[') { ok = false; break; }
                    st_skip_ws(&j);
                    if (j.pos < j.len && j.s[j.pos] == ']') { j.pos++; }
                    else {
                        while (ok && j.pos < j.len) {
                            uint64_t dim = 0;
                            if (!st_read_u64(&j, &dim)) { ok = false; break; }
                            if (e.n_dims < 4U) e.shape[e.n_dims++] = dim;
                            st_skip_ws(&j);
                            if (j.pos < j.len && j.s[j.pos] == ',') { j.pos++; continue; }
                            if (j.pos < j.len && j.s[j.pos] == ']') { j.pos++; break; }
                            ok = false; break;
                        }
                    }
                } else if (strcmp(fk, "data_offsets") == 0) {
                    st_skip_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != '[') { ok = false; break; }
                    if (!st_read_u64(&j, &e.off_start)) { ok = false; break; }
                    st_skip_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != ',') { ok = false; break; }
                    if (!st_read_u64(&j, &e.off_end)) { ok = false; break; }
                    st_skip_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != ']') { ok = false; break; }
                } else {
                    if (!st_skip_value(&j)) { ok = false; break; }
                }
                st_skip_ws(&j);
                if (j.pos < j.len && j.s[j.pos] == ',') j.pos++;
            }
            if (ok) {
                if (n_ent >= cap_ent) {
                    size_t ncap = cap_ent ? (cap_ent * 2U) : 128U;
                    StEntry* ne = (StEntry*)realloc(entries, ncap * sizeof(StEntry));
                    if (!ne) { ok = false; break; }
                    entries = ne; cap_ent = ncap;
                }
                entries[n_ent++] = e;
            }
        }

        st_skip_ws(&j);
        if (j.pos < j.len && j.s[j.pos] == ',') j.pos++;
    }

    int rc = ok ? RCRE_OK : RCRE_ERR_INVALID_ARG;

    /* Pair lora_A / lora_B (and optional scalar .alpha) entries */
    for (size_t i = 0; i < n_ent && rc == RCRE_OK; ++i) {
        char tgtA[96];
        char kindA = normalize_st_key(entries[i].name, tgtA, sizeof(tgtA));
        if (kindA != 'A' || entries[i].n_dims != 2U) continue;

        /* Find matching B and optional alpha */
        const StEntry* entB = nullptr;
        const StEntry* entAlpha = nullptr;
        for (size_t k = 0; k < n_ent; ++k) {
            char tgtK[96];
            char kindK = normalize_st_key(entries[k].name, tgtK, sizeof(tgtK));
            if (strcmp(tgtK, tgtA) != 0) continue;
            if (kindK == 'B') entB = &entries[k];
            else if (kindK == 'a') entAlpha = &entries[k];
        }
        if (!entB || entB->n_dims != 2U) { rc = RCRE_ERR_INVALID_ARG; break; }

        size_t rank    = (size_t)entries[i].shape[0];
        size_t in_dim  = (size_t)entries[i].shape[1];
        size_t out_dim = (size_t)entB->shape[0];
        if ((size_t)entB->shape[1] != rank) { rc = RCRE_ERR_SHAPE_MISMATCH; break; }
        if (entries[i].off_end > data_size || entB->off_end > data_size ||
            entries[i].off_start > entries[i].off_end || entB->off_start > entB->off_end) {
            rc = RCRE_ERR_INVALID_ARG;
            break;
        }

        float alpha = out_lora->meta.alpha > 0.0f ? out_lora->meta.alpha : (float)rank;
        if (entAlpha && entAlpha->off_end <= data_size) {
            float a_val = 0.0f;
            if (st_decode_f32(data_blob + entAlpha->off_start, entAlpha->dtype, 1, &a_val) == RCRE_OK && a_val > 0.0f) {
                alpha = a_val;
            }
        }
        if (out_lora->meta.rank == 0) out_lora->meta.rank = (uint32_t)rank;
        if (out_lora->meta.alpha <= 0.0f) out_lora->meta.alpha = alpha;

        RCRE_FluxLoRALayer* lay = nullptr;
        rc = lora_push_layer(out_lora, tgtA, in_dim, out_dim, rank, alpha, &lay);
        if (rc != RCRE_OK) break;

        rc = st_decode_f32(data_blob + entries[i].off_start, entries[i].dtype, rank * in_dim, lay->A);
        if (rc == RCRE_OK) {
            rc = st_decode_f32(data_blob + entB->off_start, entB->dtype, out_dim * rank, lay->B);
        }
    }

    free(entries);
    free(data_blob);
    free(hdr);

    if (rc != RCRE_OK || out_lora->n_layers == 0) {
        rcre_flux_lora_free(out_lora);
        return (rc == RCRE_OK) ? RCRE_ERR_INVALID_ARG : rc;
    }
    return RCRE_OK;
}

int rcre_flux_lora_load(const char* path, RCRE_FluxLoRA* out_lora) {
    if (!path || !out_lora) return RCRE_ERR_INVALID_ARG;
    FILE* fp = fopen(path, "rb");
    if (!fp) return RCRE_ERR_IO;
    uint8_t magic[4] = {0};
    size_t got = fread(magic, 1, 4, fp);
    fclose(fp);
    if (got < 4) return RCRE_ERR_INVALID_ARG;
    if (magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F') {
        return rcre_flux_lora_load_rlora(path, out_lora);
    }
    return rcre_flux_lora_load_safetensors(path, out_lora);
}
