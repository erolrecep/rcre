/**
 * @file safetensors_loader.c
 * @brief Multi-Shard Zero-Copy SafeTensors Loader + Direct-NVMe Engram Streamer (ISO C23).
 */

#include "safetensors_loader.h"

#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline float bf16_to_f32_one(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float f16_to_f32_one(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x0400U) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFU;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000U | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint64_t fnv1a_str(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

/* Minimal strict JSON scanner for SafeTensors headers */
typedef struct {
    const char* s;
    size_t      len;
    size_t      pos;
} JsonScan;

static void js_ws(JsonScan* j) {
    while (j->pos < j->len && (j->s[j->pos] == ' ' || j->s[j->pos] == '\t' ||
                               j->s[j->pos] == '\r' || j->s[j->pos] == '\n')) {
        j->pos++;
    }
}

static bool js_str(JsonScan* j, char* out, size_t cap) {
    js_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '"') return false;
    j->pos++;
    size_t o = 0;
    while (j->pos < j->len && j->s[j->pos] != '"') {
        char c = j->s[j->pos++];
        if (c == '\\' && j->pos < j->len) c = j->s[j->pos++];
        if (out && o + 1U < cap) out[o++] = c;
    }
    if (j->pos >= j->len || j->s[j->pos] != '"') return false;
    j->pos++;
    if (out && cap > 0) out[o] = '\0';
    return true;
}

static bool js_u64(JsonScan* j, uint64_t* out) {
    js_ws(j);
    if (j->pos >= j->len || !isdigit((unsigned char)j->s[j->pos])) return false;
    uint64_t v = 0;
    while (j->pos < j->len && isdigit((unsigned char)j->s[j->pos])) {
        v = v * 10ULL + (uint64_t)(j->s[j->pos++] - '0');
    }
    if (out) *out = v;
    return true;
}

static bool js_skip(JsonScan* j) {
    js_ws(j);
    if (j->pos >= j->len) return false;
    char c = j->s[j->pos];
    if (c == '"') return js_str(j, nullptr, 0);
    if (c == '{') {
        j->pos++;
        js_ws(j);
        if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return true; }
        while (j->pos < j->len) {
            if (!js_str(j, nullptr, 0)) return false;
            js_ws(j);
            if (j->pos >= j->len || j->s[j->pos++] != ':') return false;
            if (!js_skip(j)) return false;
            js_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
            if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        j->pos++;
        js_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return true; }
        while (j->pos < j->len) {
            if (!js_skip(j)) return false;
            js_ws(j);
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

static ST_DType parse_dtype(const char* s) {
    if (strcmp(s, "F32")  == 0) return ST_DTYPE_F32;
    if (strcmp(s, "F16")  == 0) return ST_DTYPE_F16;
    if (strcmp(s, "BF16") == 0) return ST_DTYPE_BF16;
    if (strcmp(s, "U32")  == 0) return ST_DTYPE_U32;
    if (strcmp(s, "I64")  == 0) return ST_DTYPE_I64;
    if (strcmp(s, "U8")   == 0) return ST_DTYPE_U8;
    return ST_DTYPE_UNKNOWN;
}

static int cmp_str(const void* a, const void* b) {
    return strcmp(*(const char* const*)a, *(const char* const*)b);
}

static int parse_shard_header(ST_Model* m, uint32_t shard_idx) {
    ST_Shard* sh = &m->shards[shard_idx];
    if (sh->file_size < 16U) return -1;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, sh->mmap_base, 8);
    if (hdr_len == 0 || 8ULL + hdr_len > sh->file_size) return -1;

    uint64_t data_base = 8ULL + hdr_len;
    JsonScan j = { .s = (const char*)(sh->mmap_base + 8U), .len = (size_t)hdr_len, .pos = 0 };
    js_ws(&j);
    if (j.pos >= j.len || j.s[j.pos++] != '{') return -1;

    while (j.pos < j.len) {
        js_ws(&j);
        if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; break; }

        char key[256];
        if (!js_str(&j, key, sizeof(key))) return -1;
        js_ws(&j);
        if (j.pos >= j.len || j.s[j.pos++] != ':') return -1;
        js_ws(&j);

        if (strcmp(key, "__metadata__") == 0) {
            if (!js_skip(&j)) return -1;
        } else {
            if (j.pos >= j.len || j.s[j.pos++] != '{') return -1;
            ST_TensorInfo ti;
            memset(&ti, 0, sizeof(ti));
            ti.shard_idx = shard_idx;
            uint64_t off0 = 0, off1 = 0;

            while (j.pos < j.len) {
                js_ws(&j);
                if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; break; }
                char fk[64];
                if (!js_str(&j, fk, sizeof(fk))) return -1;
                js_ws(&j);
                if (j.pos >= j.len || j.s[j.pos++] != ':') return -1;

                if (strcmp(fk, "dtype") == 0) {
                    char dt[32];
                    if (!js_str(&j, dt, sizeof(dt))) return -1;
                    ti.dtype = parse_dtype(dt);
                } else if (strcmp(fk, "shape") == 0) {
                    js_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != '[') return -1;
                    js_ws(&j);
                    if (j.pos < j.len && j.s[j.pos] == ']') { j.pos++; }
                    else {
                        while (j.pos < j.len) {
                            uint64_t d = 0;
                            if (!js_u64(&j, &d)) return -1;
                            if (ti.n_dims < 4U) ti.shape[ti.n_dims++] = d;
                            js_ws(&j);
                            if (j.pos < j.len && j.s[j.pos] == ',') { j.pos++; continue; }
                            if (j.pos < j.len && j.s[j.pos] == ']') { j.pos++; break; }
                            return -1;
                        }
                    }
                } else if (strcmp(fk, "data_offsets") == 0) {
                    js_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != '[') return -1;
                    if (!js_u64(&j, &off0)) return -1;
                    js_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != ',') return -1;
                    if (!js_u64(&j, &off1)) return -1;
                    js_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != ']') return -1;
                } else {
                    if (!js_skip(&j)) return -1;
                }
                js_ws(&j);
                if (j.pos < j.len && j.s[j.pos] == ',') j.pos++;
            }

            ti.file_offset = data_base + off0;
            ti.nbytes      = (off1 >= off0) ? (off1 - off0) : 0;
            ti.name        = strdup(key);
            if (!ti.name) return -1;

            if (m->n_tensors >= m->cap_tensors) {
                size_t nc = m->cap_tensors ? (m->cap_tensors * 2U) : 1024U;
                ST_TensorInfo* nt = (ST_TensorInfo*)realloc(m->tensors, nc * sizeof(ST_TensorInfo));
                if (!nt) { free(ti.name); return -1; }
                m->tensors = nt;
                m->cap_tensors = nc;
            }
            m->tensors[m->n_tensors++] = ti;
        }
        js_ws(&j);
        if (j.pos < j.len && j.s[j.pos] == ',') j.pos++;
    }
    return 0;
}

int st_model_open_dir(const char* model_dir, ST_Model* out_model) {
    if (!model_dir || !out_model) return -1;
    memset(out_model, 0, sizeof(*out_model));

    DIR* dir = opendir(model_dir);
    if (!dir) {
        fprintf(stderr, "[ST] Cannot open model directory: %s\n", model_dir);
        return -1;
    }

    char** files = nullptr;
    size_t nf = 0, capf = 0;
    struct dirent* e;
    while ((e = readdir(dir)) != nullptr) {
        size_t len = strlen(e->d_name);
        if (len > 12U && strcmp(e->d_name + len - 12U, ".safetensors") == 0) {
            if (nf >= capf) {
                capf = capf ? capf * 2U : 16U;
                files = (char**)realloc(files, capf * sizeof(char*));
            }
            files[nf++] = strdup(e->d_name);
        }
    }
    closedir(dir);

    if (nf == 0) {
        fprintf(stderr, "[ST] No .safetensors files in %s\n", model_dir);
        free(files);
        return -1;
    }
    qsort(files, nf, sizeof(char*), cmp_str);

    out_model->shards = (ST_Shard*)calloc(nf, sizeof(ST_Shard));
    out_model->n_shards = nf;

    for (size_t i = 0; i < nf; ++i) {
        char full[1024];
        snprintf(full, sizeof(full), "%s/%s", model_dir, files[i]);
        free(files[i]);

        ST_Shard* sh = &out_model->shards[i];
        sh->path = strdup(full);
        sh->fd_mmap = open(full, O_RDONLY);
        sh->fd_nocache = open(full, O_RDONLY);
        if (sh->fd_mmap < 0 || sh->fd_nocache < 0) {
            fprintf(stderr, "[ST] Failed to open %s\n", full);
            st_model_close(out_model);
            free(files);
            return -1;
        }
#ifdef F_NOCACHE
        (void)fcntl(sh->fd_nocache, F_NOCACHE, 1);
#endif
        struct stat st;
        if (fstat(sh->fd_mmap, &st) != 0 || st.st_size < 16) {
            st_model_close(out_model);
            free(files);
            return -1;
        }
        sh->file_size = (size_t)st.st_size;
        sh->mmap_base = (uint8_t*)mmap(nullptr, sh->file_size, PROT_READ, MAP_PRIVATE, sh->fd_mmap, 0);
        if (sh->mmap_base == MAP_FAILED) {
            sh->mmap_base = nullptr;
            st_model_close(out_model);
            free(files);
            return -1;
        }
        if (parse_shard_header(out_model, (uint32_t)i) != 0) {
            fprintf(stderr, "[ST] Failed to parse header of %s\n", full);
            st_model_close(out_model);
            free(files);
            return -1;
        }
    }
    free(files);

    /* Build O(1) open-addressing hash table */
    size_t hcap = 1024U;
    while (hcap < out_model->n_tensors * 2U) hcap <<= 1;
    out_model->hash_slots = (uint32_t*)calloc(hcap, sizeof(uint32_t));
    out_model->hash_cap   = hcap;
    size_t mask = hcap - 1U;
    for (size_t i = 0; i < out_model->n_tensors; ++i) {
        size_t slot = (size_t)(fnv1a_str(out_model->tensors[i].name) & mask);
        while (out_model->hash_slots[slot] != 0) slot = (slot + 1U) & mask;
        out_model->hash_slots[slot] = (uint32_t)(i + 1U);
    }
    return 0;
}

void st_model_close(ST_Model* m) {
    if (!m) return;
    for (size_t i = 0; i < m->n_tensors; ++i) free(m->tensors[i].name);
    free(m->tensors);
    free(m->hash_slots);
    for (size_t i = 0; i < m->n_shards; ++i) {
        if (m->shards[i].mmap_base) munmap(m->shards[i].mmap_base, m->shards[i].file_size);
        if (m->shards[i].fd_mmap >= 0) close(m->shards[i].fd_mmap);
        if (m->shards[i].fd_nocache >= 0) close(m->shards[i].fd_nocache);
        free(m->shards[i].path);
    }
    free(m->shards);
    memset(m, 0, sizeof(*m));
}

const ST_TensorInfo* st_find(const ST_Model* m, const char* name) {
    if (!m || !name || !m->hash_slots) return nullptr;
    size_t mask = m->hash_cap - 1U;
    size_t slot = (size_t)(fnv1a_str(name) & mask);
    while (m->hash_slots[slot] != 0) {
        uint32_t idx = m->hash_slots[slot] - 1U;
        if (strcmp(m->tensors[idx].name, name) == 0) return &m->tensors[idx];
        slot = (slot + 1U) & mask;
    }
    return nullptr;
}

const void* st_data_ptr(const ST_Model* m, const ST_TensorInfo* ti) {
    if (!m || !ti || ti->shard_idx >= m->n_shards) return nullptr;
    return m->shards[ti->shard_idx].mmap_base + ti->file_offset;
}

bool st_resolve_qweight(const ST_Model* m, const char* prefix, ST_QWeight* out_qw) {
    if (!m || !prefix || !out_qw) return false;
    memset(out_qw, 0, sizeof(*out_qw));
    char nw[256], ns[256], nb[256];
    snprintf(nw, sizeof(nw), "%s.weight", prefix);
    snprintf(ns, sizeof(ns), "%s.scales", prefix);
    snprintf(nb, sizeof(nb), "%s.biases", prefix);
    out_qw->weight = st_find(m, nw);
    out_qw->scales = st_find(m, ns);
    out_qw->biases = st_find(m, nb);
    if (!out_qw->weight || !out_qw->scales || !out_qw->biases) return false;

    const ST_TensorInfo* w = out_qw->weight;
    const ST_TensorInfo* s = out_qw->scales;
    out_qw->group_size = 64U;
    if (w->n_dims == 2U) {
        out_qw->n_experts = 1U;
        out_qw->out_dim   = (uint32_t)w->shape[0];
        uint32_t n_groups = (uint32_t)s->shape[1];
        out_qw->in_dim    = n_groups * out_qw->group_size;
        uint32_t w_u32    = (uint32_t)w->shape[1];
        out_qw->bits      = (w_u32 * 32U) / out_qw->in_dim;
    } else if (w->n_dims == 3U) {
        out_qw->n_experts = (uint32_t)w->shape[0];
        out_qw->out_dim   = (uint32_t)w->shape[1];
        uint32_t n_groups = (uint32_t)s->shape[2];
        out_qw->in_dim    = n_groups * out_qw->group_size;
        uint32_t w_u32    = (uint32_t)w->shape[2];
        out_qw->bits      = (w_u32 * 32U) / out_qw->in_dim;
    } else {
        return false;
    }
    return (out_qw->bits == 4U || out_qw->bits == 8U);
}

float* st_load_f32(const ST_Model* m, const char* name, size_t* out_numel) {
    const ST_TensorInfo* ti = st_find(m, name);
    if (!ti) return nullptr;
    size_t n = 1;
    for (uint32_t i = 0; i < ti->n_dims; ++i) n *= (size_t)ti->shape[i];
    float* out = (float*)malloc(n * sizeof(float));
    if (!out) return nullptr;
    const void* raw = st_data_ptr(m, ti);
    if (ti->dtype == ST_DTYPE_F32) {
        memcpy(out, raw, n * sizeof(float));
    } else if (ti->dtype == ST_DTYPE_BF16) {
        const uint16_t* p = (const uint16_t*)raw;
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_one(p[i]);
    } else if (ti->dtype == ST_DTYPE_F16) {
        const uint16_t* p = (const uint16_t*)raw;
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32_one(p[i]);
    } else {
        free(out);
        return nullptr;
    }
    if (out_numel) *out_numel = n;
    return out;
}

int64_t* st_load_i64(const ST_Model* m, const char* name, size_t* out_numel) {
    const ST_TensorInfo* ti = st_find(m, name);
    if (!ti || ti->dtype != ST_DTYPE_I64) return nullptr;
    size_t n = 1;
    for (uint32_t i = 0; i < ti->n_dims; ++i) n *= (size_t)ti->shape[i];
    int64_t* out = (int64_t*)malloc(n * sizeof(int64_t));
    if (!out) return nullptr;
    memcpy(out, st_data_ptr(m, ti), n * sizeof(int64_t));
    if (out_numel) *out_numel = n;
    return out;
}

static void dequant_affine_row(
    const uint32_t* w_row, const uint16_t* s_row, const uint16_t* b_row,
    uint32_t in_dim, uint32_t bits, uint32_t group_size, float* dst)
{
    uint32_t n_groups = in_dim / group_size;
    if (bits == 4U) {
        uint32_t words_per_grp = group_size / 8U;
        for (uint32_t g = 0; g < n_groups; ++g) {
            float sc = bf16_to_f32_one(s_row[g]);
            float bi = bf16_to_f32_one(b_row[g]);
            const uint32_t* wg = w_row + g * words_per_grp;
            float* dg = dst + g * group_size;
            for (uint32_t j = 0; j < words_per_grp; ++j) {
                uint32_t word = wg[j];
                dg[j * 8U + 0] = (float)((word >>  0) & 0xFU) * sc + bi;
                dg[j * 8U + 1] = (float)((word >>  4) & 0xFU) * sc + bi;
                dg[j * 8U + 2] = (float)((word >>  8) & 0xFU) * sc + bi;
                dg[j * 8U + 3] = (float)((word >> 12) & 0xFU) * sc + bi;
                dg[j * 8U + 4] = (float)((word >> 16) & 0xFU) * sc + bi;
                dg[j * 8U + 5] = (float)((word >> 20) & 0xFU) * sc + bi;
                dg[j * 8U + 6] = (float)((word >> 24) & 0xFU) * sc + bi;
                dg[j * 8U + 7] = (float)((word >> 28) & 0xFU) * sc + bi;
            }
        }
    } else {
        uint32_t words_per_grp = group_size / 4U;
        for (uint32_t g = 0; g < n_groups; ++g) {
            float sc = bf16_to_f32_one(s_row[g]);
            float bi = bf16_to_f32_one(b_row[g]);
            const uint32_t* wg = w_row + g * words_per_grp;
            float* dg = dst + g * group_size;
            for (uint32_t j = 0; j < words_per_grp; ++j) {
                uint32_t word = wg[j];
                dg[j * 4U + 0] = (float)((word >>  0) & 0xFFU) * sc + bi;
                dg[j * 4U + 1] = (float)((word >>  8) & 0xFFU) * sc + bi;
                dg[j * 4U + 2] = (float)((word >> 16) & 0xFFU) * sc + bi;
                dg[j * 4U + 3] = (float)((word >> 24) & 0xFFU) * sc + bi;
            }
        }
    }
}

void st_dequant_row_f32(const ST_Model* m, const ST_QWeight* qw, uint64_t row, float* dst) {
    uint64_t w_stride = qw->weight->shape[1];
    uint64_t s_stride = qw->scales->shape[1];
    const uint32_t* w = (const uint32_t*)st_data_ptr(m, qw->weight) + row * w_stride;
    const uint16_t* s = (const uint16_t*)st_data_ptr(m, qw->scales) + row * s_stride;
    const uint16_t* b = (const uint16_t*)st_data_ptr(m, qw->biases) + row * s_stride;
    dequant_affine_row(w, s, b, qw->in_dim, qw->bits, qw->group_size, dst);
}

/* ========================================================================= */
/* Direct-NVMe / mmap 128-Shard Engram (PLE) N-gram Embedding                */
/* ========================================================================= */

int st_engram_init(const ST_Model* model, bool use_nvme_nocache, ST_EngramTable* tbl) {
    if (!model || !tbl) return -1;
    memset(tbl, 0, sizeof(*tbl));
    tbl->model = model;
    tbl->use_nvme_nocache = use_nvme_nocache;
    tbl->eos_token_id = 248044LL;
    tbl->n_shards = 128U;

    size_t nm = 0, no = 0, nv = 0;
    int64_t* mult = st_load_i64(model, "language_model.model.layers.1.ple.ple_embedding.layer_multipliers", &nm);
    int64_t* offs = st_load_i64(model, "language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets", &no);
    int64_t* vocs = st_load_i64(model, "language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", &nv);
    if (!mult || !offs || !vocs || nm != 3U || no != 16U || nv != 16U) {
        free(mult); free(offs); free(vocs);
        return -1;
    }
    memcpy(tbl->multipliers, mult, 3U * sizeof(int64_t));
    memcpy(tbl->head_offsets, offs, 16U * sizeof(int64_t));
    memcpy(tbl->head_vocab_sizes, vocs, 16U * sizeof(int64_t));
    free(mult); free(offs); free(vocs);

    uint64_t acc = 0;
    char pfx[160];
    for (size_t i = 0; i < 128U; ++i) {
        snprintf(pfx, sizeof(pfx), "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.%zu", i);
        if (!st_resolve_qweight(model, pfx, &tbl->shards[i])) {
            fprintf(stderr, "[ENGRAM] Missing shard %zu\n", i);
            return -1;
        }
        tbl->shard_offsets[i] = acc;
        acc += tbl->shards[i].out_dim;
    }
    tbl->shard_offsets[128] = acc;
    st_engram_reset(tbl);
    return 0;
}

void st_engram_reset(ST_EngramTable* tbl) {
    if (!tbl) return;
    tbl->prev_tokens[0] = tbl->eos_token_id;
    tbl->prev_tokens[1] = tbl->eos_token_id;
}

static size_t find_shard(const ST_EngramTable* tbl, uint64_t global_row) {
    size_t lo = 0, hi = tbl->n_shards;
    while (lo + 1U < hi) {
        size_t mid = (lo + hi) >> 1;
        if (tbl->shard_offsets[mid] <= global_row) lo = mid;
        else hi = mid;
    }
    return lo;
}

int st_engram_lookup(ST_EngramTable* tbl, const int32_t* token_ids, size_t seq_len, float* out_emb) {
    if (!tbl || !token_ids || !out_emb || seq_len == 0) return -1;
    double t0 = now_ms();

    /* Build token history = [prev[0], prev[1], token_ids[0..seq_len-1]] */
    size_t hlen = seq_len + 2U;
    int64_t* hist = (int64_t*)malloc(hlen * sizeof(int64_t));
    if (!hist) return -1;
    hist[0] = tbl->prev_tokens[0];
    hist[1] = tbl->prev_tokens[1];
    for (size_t i = 0; i < seq_len; ++i) hist[i + 2U] = (int64_t)token_ids[i];

    /* Update rolling context for next decode call */
    tbl->prev_tokens[0] = hist[hlen - 2U];
    tbl->prev_tokens[1] = hist[hlen - 1U];

    /* Track last EOS position strictly before each index in hist (matches _shift_right_ignore_eos) */
    int64_t last_eos = -1;
    for (size_t p = 0; p < hlen; ++p) {
        int64_t seg_pos = (int64_t)p - (last_eos + 1LL);
        if (p >= 2U) {
            size_t tok_idx = p - 2U;
            int64_t t0_id = hist[p];
            int64_t t1_id = (seg_pos >= 1LL) ? hist[p - 1U] : tbl->eos_token_id;
            int64_t t2_id = (seg_pos >= 2LL) ? hist[p - 2U] : tbl->eos_token_id;

            int64_t mix2 = (t0_id * tbl->multipliers[0]) ^ (t1_id * tbl->multipliers[1]);
            int64_t mix3 = mix2 ^ (t2_id * tbl->multipliers[2]);

            float* dst_tok = out_emb + tok_idx * 2048U;

#ifdef __APPLE__
            if (tbl->use_nvme_nocache) {
                __block int io_err = 0;
                dispatch_apply(16U, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h) {
                    int64_t mixed = (h < 8U) ? mix2 : mix3;
                    int64_t mod   = mixed % tbl->head_vocab_sizes[h];
                    if (mod < 0) mod += tbl->head_vocab_sizes[h];
                    uint64_t global_row = (uint64_t)(mod + tbl->head_offsets[h]);

                    size_t si = find_shard(tbl, global_row);
                    uint64_t local_row = global_row - tbl->shard_offsets[si];
                    const ST_QWeight* qw = &tbl->shards[si];
                    float* dst_head = dst_tok + h * 128U;

                    uint32_t w_buf[16];
                    uint16_t s_buf[2];
                    uint16_t b_buf[2];
                    const ST_Shard* sh_w = &tbl->model->shards[qw->weight->shard_idx];
                    const ST_Shard* sh_s = &tbl->model->shards[qw->scales->shard_idx];
                    const ST_Shard* sh_b = &tbl->model->shards[qw->biases->shard_idx];
                    off_t off_w = (off_t)(qw->weight->file_offset + local_row * 64ULL);
                    off_t off_s = (off_t)(qw->scales->file_offset + local_row * 4ULL);
                    off_t off_b = (off_t)(qw->biases->file_offset + local_row * 4ULL);
                    if (pread(sh_w->fd_nocache, w_buf, sizeof(w_buf), off_w) != (ssize_t)sizeof(w_buf) ||
                        pread(sh_s->fd_nocache, s_buf, sizeof(s_buf), off_s) != (ssize_t)sizeof(s_buf) ||
                        pread(sh_b->fd_nocache, b_buf, sizeof(b_buf), off_b) != (ssize_t)sizeof(b_buf)) {
                        io_err = -1;
                        return;
                    }
                    dequant_affine_row(w_buf, s_buf, b_buf, 128U, 4U, 64U, dst_head);
                });
                if (io_err != 0) { free(hist); return -1; }
                tbl->total_bytes_read += 16ULL * 72ULL;
                tbl->total_rows_read  += 16ULL;
            } else
#endif
            for (size_t h = 0; h < 16U; ++h) {
                int64_t mixed = (h < 8U) ? mix2 : mix3;
                int64_t mod   = mixed % tbl->head_vocab_sizes[h];
                if (mod < 0) mod += tbl->head_vocab_sizes[h];
                uint64_t global_row = (uint64_t)(mod + tbl->head_offsets[h]);

                size_t si = find_shard(tbl, global_row);
                uint64_t local_row = global_row - tbl->shard_offsets[si];
                const ST_QWeight* qw = &tbl->shards[si];
                float* dst_head = dst_tok + h * 128U;

                st_dequant_row_f32(tbl->model, qw, local_row, dst_head);
                tbl->total_bytes_read += 72ULL;
                tbl->total_rows_read++;
            }
        }
        if (hist[p] == tbl->eos_token_id) last_eos = (int64_t)p;
    }

    free(hist);
    tbl->total_read_ms += (now_ms() - t0);
    return 0;
}
