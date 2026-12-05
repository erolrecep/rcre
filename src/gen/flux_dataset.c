/**
 * @file flux_dataset.c
 * @brief Commercial Dataset Caching (.rcache) & Cryptographic Provenance Pipeline
 *        for RCRE FLUX.1-schnell QLoRA Fine-Tuning.
 */

#include "flux_ops.h"
#include "rcre_codec.h"

#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double ds_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool has_ext_ci(const char* name, const char* ext) {
    size_t nl = strlen(name), el = strlen(ext);
    if (nl <= el) return false;
    const char* p = name + nl - el;
    for (size_t i = 0; i < el; ++i) {
        if (tolower((unsigned char)p[i]) != tolower((unsigned char)ext[i])) return false;
    }
    return true;
}

static int cmp_str_ptr(const void* a, const void* b) {
    const char* sa = *(const char* const*)a;
    const char* sb = *(const char* const*)b;
    return strcmp(sa, sb);
}

static void json_fprint_escaped(FILE* fp, const char* s) {
    fputc('"', fp);
    if (s) {
        for (const char* p = s; *p; ++p) {
            if (*p == '"' || *p == '\\') { fputc('\\', fp); fputc(*p, fp); }
            else if (*p == '\n') fputs("\\n", fp);
            else if (*p == '\r') fputs("\\r", fp);
            else if (*p == '\t') fputs("\\t", fp);
            else if ((unsigned char)*p >= 0x20U) fputc(*p, fp);
        }
    }
    fputc('"', fp);
}

/**
 * Center-crops src RGB [src_h, src_w, 3] to target aspect ratio and resizes
 * cleanly via bilinear filtering into dst [dst_h, dst_w, 3].
 */
static void center_crop_resize_rgb(
    const uint8_t* src, size_t src_h, size_t src_w,
    uint8_t* dst, size_t dst_h, size_t dst_w)
{
    double src_ar = (double)src_w / (double)src_h;
    double dst_ar = (double)dst_w / (double)dst_h;
    double crop_w = (double)src_w;
    double crop_h = (double)src_h;
    if (src_ar > dst_ar) {
        crop_w = (double)src_h * dst_ar;
    } else {
        crop_h = (double)src_w / dst_ar;
    }
    double x0 = 0.5 * ((double)src_w - crop_w);
    double y0 = 0.5 * ((double)src_h - crop_h);

    for (size_t dy = 0; dy < dst_h; ++dy) {
        double sy = y0 + ((double)dy + 0.5) * (crop_h / (double)dst_h) - 0.5;
        if (sy < 0.0) sy = 0.0;
        if (sy > (double)(src_h - 1U)) sy = (double)(src_h - 1U);
        size_t iy0 = (size_t)sy;
        size_t iy1 = (iy0 + 1U < src_h) ? (iy0 + 1U) : iy0;
        double wy = sy - (double)iy0;

        for (size_t dx = 0; dx < dst_w; ++dx) {
            double sx = x0 + ((double)dx + 0.5) * (crop_w / (double)dst_w) - 0.5;
            if (sx < 0.0) sx = 0.0;
            if (sx > (double)(src_w - 1U)) sx = (double)(src_w - 1U);
            size_t ix0 = (size_t)sx;
            size_t ix1 = (ix0 + 1U < src_w) ? (ix0 + 1U) : ix0;
            double wx = sx - (double)ix0;

            const uint8_t* p00 = src + (iy0 * src_w + ix0) * 3U;
            const uint8_t* p01 = src + (iy0 * src_w + ix1) * 3U;
            const uint8_t* p10 = src + (iy1 * src_w + ix0) * 3U;
            const uint8_t* p11 = src + (iy1 * src_w + ix1) * 3U;
            uint8_t* out = dst + (dy * dst_w + dx) * 3U;

            for (size_t c = 0; c < 3U; ++c) {
                double top = (1.0 - wx) * p00[c] + wx * p01[c];
                double bot = (1.0 - wx) * p10[c] + wx * p11[c];
                double v = (1.0 - wy) * top + wy * bot + 0.5;
                if (v < 0.0) v = 0.0;
                if (v > 255.0) v = 255.0;
                out[c] = (uint8_t)v;
            }
        }
    }
}

static int load_image_as_rgb_u8(const char* img_path, uint8_t** out_rgb, size_t* out_h, size_t* out_w) {
    RCRE_Arena* arena = rcre_arena_create(128ULL * 1024 * 1024);
    if (!arena) return RCRE_ERR_OUT_OF_MEMORY;

    RCRE_Tensor img;
    memset(&img, 0, sizeof(img));
    int rc = RCRE_ERR_UNSUPPORTED_OP;
    if (has_ext_ci(img_path, ".png"))      rc = rcre_codec_load_png(img_path, arena, &img);
    else if (has_ext_ci(img_path, ".jpg") || has_ext_ci(img_path, ".jpeg"))
                                           rc = rcre_codec_load_jpeg(img_path, arena, &img);
    else if (has_ext_ci(img_path, ".bmp")) rc = rcre_codec_load_bmp(img_path, arena, &img);
    else if (has_ext_ci(img_path, ".ppm")) rc = rcre_codec_load_ppm(img_path, arena, &img);

    if (rc != RCRE_OK || !img.data || img.ndim < 2U) {
        rcre_arena_destroy(arena);
        return (rc == RCRE_OK) ? RCRE_ERR_INVALID_ARG : rc;
    }

    size_t H = img.shape[0];
    size_t W = img.shape[1];
    size_t C = (img.ndim >= 3U) ? img.shape[2] : 1U;
    uint8_t* rgb = (uint8_t*)malloc(H * W * 3U);
    if (!rgb) { rcre_arena_destroy(arena); return RCRE_ERR_OUT_OF_MEMORY; }

    const uint8_t* src = (const uint8_t*)img.data;
    if (C == 3U) {
        memcpy(rgb, src, H * W * 3U);
    } else if (C == 4U) {
        for (size_t i = 0; i < H * W; ++i) {
            rgb[i * 3U + 0] = src[i * 4U + 0];
            rgb[i * 3U + 1] = src[i * 4U + 1];
            rgb[i * 3U + 2] = src[i * 4U + 2];
        }
    } else if (C == 1U) {
        for (size_t i = 0; i < H * W; ++i) {
            rgb[i * 3U + 0] = src[i];
            rgb[i * 3U + 1] = src[i];
            rgb[i * 3U + 2] = src[i];
        }
    } else {
        free(rgb);
        rcre_arena_destroy(arena);
        return RCRE_ERR_UNSUPPORTED_OP;
    }

    rcre_arena_destroy(arena);
    *out_rgb = rgb;
    *out_h = H;
    *out_w = W;
    return RCRE_OK;
}

static char* read_trimmed_caption(const char* txt_path) {
    FILE* fp = fopen(txt_path, "rb");
    if (!fp) return nullptr;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return nullptr; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 65536) { fclose(fp); return nullptr; }
    rewind(fp);
    char* s = (char*)malloc((size_t)sz + 1U);
    if (!s) { fclose(fp); return nullptr; }
    size_t got = fread(s, 1, (size_t)sz, fp);
    fclose(fp);
    s[got] = '\0';
    while (got > 0 && isspace((unsigned char)s[got - 1U])) s[--got] = '\0';
    size_t lead = 0;
    while (s[lead] && isspace((unsigned char)s[lead])) lead++;
    if (lead > 0) memmove(s, s + lead, strlen(s + lead) + 1U);
    if (s[0] == '\0') { free(s); return nullptr; }
    return s;
}

/* ========================================================================= */
/* Dataset Cache Writer (.rcache + .provenance.json)                         */
/* ========================================================================= */

int rcre_flux_cache_dataset(
    RCRE_FluxPipeline* pipe,
    const char* dataset_dir,
    const char* cache_out_path,
    uint32_t width,
    uint32_t height,
    uint32_t t5_len,
    uint32_t num_threads)
{
    if (!pipe || !dataset_dir || !cache_out_path) return RCRE_ERR_INVALID_ARG;
    if (width == 0)  width = 512U;
    if (height == 0) height = 512U;
    if (t5_len == 0) t5_len = 256U;
    if ((width % 16U) != 0 || (height % 16U) != 0) return RCRE_ERR_INVALID_ARG;

    const RCRE_GGUFFile* vae_g  = rcre_flux_pipe_vae(pipe);
    const RCRE_GGUFFile* clip_g = rcre_flux_pipe_clip(pipe);
    const RCRE_GGUFFile* t5_g   = rcre_flux_pipe_t5(pipe);
    const RCRE_ClipTokenizer* clip_tok = flux_pipe_clip_tok(pipe);
    const RCRE_T5Tokenizer*   t5_tok   = flux_pipe_t5_tok(pipe);
    if (!vae_g || !clip_g || !t5_g || !clip_tok || !t5_tok) return RCRE_ERR_INVALID_ARG;

    /* 1. Discover image + .txt pairs in dataset_dir */
    DIR* dir = opendir(dataset_dir);
    if (!dir) {
        fprintf(stderr, "[RCRE CACHE] Failed to open dataset dir: %s\n", dataset_dir);
        return RCRE_ERR_IO;
    }

    char** filenames = nullptr;
    size_t n_files = 0, cap_files = 0;
    struct dirent* ent;
    while ((ent = readdir(dir)) != nullptr) {
        const char* fn = ent->d_name;
        if (fn[0] == '.') continue;
        if (!has_ext_ci(fn, ".png") && !has_ext_ci(fn, ".jpg") &&
            !has_ext_ci(fn, ".jpeg") && !has_ext_ci(fn, ".bmp") && !has_ext_ci(fn, ".ppm")) {
            continue;
        }
        if (n_files >= cap_files) {
            size_t ncap = cap_files ? cap_files * 2U : 32U;
            char** nf = (char**)realloc(filenames, ncap * sizeof(char*));
            if (!nf) { closedir(dir); return RCRE_ERR_OUT_OF_MEMORY; }
            filenames = nf; cap_files = ncap;
        }
        filenames[n_files] = (char*)malloc(strlen(fn) + 1U);
        if (filenames[n_files]) strcpy(filenames[n_files], fn);
        n_files++;
    }
    closedir(dir);

    if (n_files == 0) {
        fprintf(stderr, "[RCRE CACHE] No supported images found in %s\n", dataset_dir);
        free(filenames);
        return RCRE_ERR_INVALID_ARG;
    }
    qsort(filenames, n_files, sizeof(char*), cmp_str_ptr);

    /* Filter to images that have a valid paired .txt caption */
    char** valid_files = (char**)calloc(n_files, sizeof(char*));
    char** captions    = (char**)calloc(n_files, sizeof(char*));
    char (*img_hashes)[65] = (char (*)[65])calloc(n_files, 65U);
    if (!valid_files || !captions || !img_hashes) {
        for (size_t i = 0; i < n_files; ++i) free(filenames[i]);
        free(filenames); free(valid_files); free(captions); free(img_hashes);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    size_t n_valid = 0;
    char img_path[1024], txt_path[1024];
    for (size_t i = 0; i < n_files; ++i) {
        snprintf(img_path, sizeof(img_path), "%s/%s", dataset_dir, filenames[i]);
        const char* dot = strrchr(filenames[i], '.');
        size_t stem_len = dot ? (size_t)(dot - filenames[i]) : strlen(filenames[i]);
        snprintf(txt_path, sizeof(txt_path), "%s/%.*s.txt", dataset_dir, (int)stem_len, filenames[i]);
        char* cap = read_trimmed_caption(txt_path);
        if (!cap) continue;
        if (rcre_flux_sha256_file(img_path, img_hashes[n_valid]) != RCRE_OK) {
            free(cap);
            continue;
        }
        valid_files[n_valid] = filenames[i];
        captions[n_valid]    = cap;
        n_valid++;
    }

    if (n_valid == 0) {
        fprintf(stderr, "[RCRE CACHE] No image+.txt pairs found in %s\n", dataset_dir);
        for (size_t i = 0; i < n_files; ++i) free(filenames[i]);
        free(filenames); free(valid_files); free(captions); free(img_hashes);
        return RCRE_ERR_INVALID_ARG;
    }

    /* 2. Compute cryptographic dataset SHA-256 and base DiT SHA-256 */
    char base_sha256[65];
    memset(base_sha256, 0, sizeof(base_sha256));
    const char* dit_path = flux_pipe_dit_path(pipe);
    printf("[RCRE CACHE] Computing base model SHA-256 (%s)...\n", dit_path);
    if (dit_path[0] && rcre_flux_sha256_file(dit_path, base_sha256) != RCRE_OK) {
        snprintf(base_sha256, sizeof(base_sha256), "unknown");
    }

    size_t manifest_cap = n_valid * 512U + 1024U;
    char* manifest = (char*)malloc(manifest_cap);
    size_t mlen = 0;
    for (size_t i = 0; i < n_valid && manifest; ++i) {
        size_t need = strlen(valid_files[i]) + 65U + strlen(captions[i]) + 16U;
        if (mlen + need >= manifest_cap) {
            manifest_cap = (mlen + need) * 2U;
            manifest = (char*)realloc(manifest, manifest_cap);
        }
        if (manifest) {
            mlen += (size_t)snprintf(manifest + mlen, manifest_cap - mlen,
                                     "%s|%s|%s\n", valid_files[i], img_hashes[i], captions[i]);
        }
    }
    char dataset_sha256[65];
    rcre_flux_sha256_bytes(manifest ? manifest : "", mlen, dataset_sha256);
    free(manifest);

    printf("[RCRE CACHE] Found %zu valid image+caption pairs (dataset SHA-256: %.16s...)\n",
           n_valid, dataset_sha256);

    /* 3. Open output .rcache and write header */
    FILE* fp = fopen(cache_out_path, "wb");
    if (!fp) {
        fprintf(stderr, "[RCRE CACHE] Cannot create %s\n", cache_out_path);
        for (size_t i = 0; i < n_valid; ++i) free(captions[i]);
        for (size_t i = 0; i < n_files; ++i) free(filenames[i]);
        free(filenames); free(valid_files); free(captions); free(img_hashes);
        return RCRE_ERR_IO;
    }

    uint32_t lat_h = height / 8U;
    uint32_t lat_w = width / 8U;
    uint32_t hdr[7] = {
        0x434C4652U, /* "RFLC" LE */
        1U,          /* version */
        width,
        height,
        lat_h,
        lat_w,
        t5_len
    };
    uint32_t n_samples_u32 = (uint32_t)n_valid;
    int rc = RCRE_OK;
    if (fwrite(hdr, sizeof(uint32_t), 7, fp) != 7 ||
        fwrite(&n_samples_u32, sizeof(uint32_t), 1, fp) != 1 ||
        fwrite(base_sha256, 1, 65, fp) != 65 ||
        fwrite(dataset_sha256, 1, 65, fp) != 65) {
        rc = RCRE_ERR_IO;
    }

    /* 4. Encode each sample via VAE + CLIP-L + T5-XXL */
    rcre_hal_init();
    RCRE_ThreadPool* pool = rcre_threadpool_create(num_threads ? num_threads : 0);

    size_t lat_n = 16U * (size_t)lat_h * (size_t)lat_w;
    size_t t5_n  = (size_t)t5_len * 4096U;
    uint8_t*  resized   = (uint8_t*)malloc((size_t)width * (size_t)height * 3U);
    float*    latent    = (float*)malloc(lat_n * sizeof(float));
    float*    t5_hidden = (float*)malloc(t5_n * sizeof(float));
    uint16_t* t5_f16    = (uint16_t*)malloc(t5_n * sizeof(uint16_t));
    uint32_t* t5_ids    = (uint32_t*)calloc(t5_len, sizeof(uint32_t));
    if (!resized || !latent || !t5_hidden || !t5_f16 || !t5_ids) rc = RCRE_ERR_OUT_OF_MEMORY;

    double t_start = ds_now_s();
    for (size_t i = 0; i < n_valid && rc == RCRE_OK; ++i) {
        double ts = ds_now_s();
        snprintf(img_path, sizeof(img_path), "%s/%s", dataset_dir, valid_files[i]);
        uint8_t* raw_rgb = nullptr;
        size_t raw_h = 0, raw_w = 0;
        rc = load_image_as_rgb_u8(img_path, &raw_rgb, &raw_h, &raw_w);
        if (rc != RCRE_OK) {
            fprintf(stderr, "[RCRE CACHE] Failed to decode image %s (rc=%d)\n", img_path, rc);
            break;
        }
        center_crop_resize_rgb(raw_rgb, raw_h, raw_w, resized, height, width);
        free(raw_rgb);

        /* VAE Encode */
        rc = rcre_flux_vae_encode(vae_g, resized, height, width, pool, latent);
        if (rc != RCRE_OK) break;

        /* CLIP-L Encode */
        uint32_t clip_ids[77];
        size_t eos = rcre_clip_tok_encode(clip_tok, captions[i], clip_ids);
        float clip_pooled[768];
        rc = rcre_flux_clip_encode(clip_g, clip_ids, eos, pool, clip_pooled);
        if (rc != RCRE_OK) break;

        /* T5-XXL Encode */
        memset(t5_ids, 0, t5_len * sizeof(uint32_t));
        (void)rcre_t5_tok_encode(t5_tok, captions[i], t5_ids, t5_len);
        rc = rcre_flux_t5_encode(t5_g, t5_ids, t5_len, pool, t5_hidden);
        if (rc != RCRE_OK) break;

        rcre_f32_to_f16(t5_hidden, t5_f16, t5_n);

        uint32_t cap_len = (uint32_t)strlen(captions[i]);
        if (fwrite(&cap_len, sizeof(uint32_t), 1, fp) != 1 ||
            fwrite(captions[i], 1, cap_len, fp) != cap_len ||
            fwrite(img_hashes[i], 1, 65, fp) != 65 ||
            fwrite(latent, sizeof(float), lat_n, fp) != lat_n ||
            fwrite(clip_pooled, sizeof(float), 768, fp) != 768 ||
            fwrite(t5_f16, sizeof(uint16_t), t5_n, fp) != t5_n) {
            rc = RCRE_ERR_IO;
            break;
        }
        printf("  [%2zu/%2zu] %-28s (%.1fs) | \"%.52s%s\"\n",
               i + 1U, n_valid, valid_files[i], ds_now_s() - ts,
               captions[i], strlen(captions[i]) > 52U ? "..." : "");
        fflush(stdout);
    }

    if (fclose(fp) != 0 && rc == RCRE_OK) rc = RCRE_ERR_IO;
    if (pool) rcre_threadpool_destroy(pool);
    free(resized); free(latent); free(t5_hidden); free(t5_f16); free(t5_ids);

    /* 5. Write commercial provenance JSON sidecar */
    if (rc == RCRE_OK) {
        char prov_path[1088];
        snprintf(prov_path, sizeof(prov_path), "%s.provenance.json", cache_out_path);
        FILE* pj = fopen(prov_path, "wb");
        if (pj) {
            fprintf(pj, "{\n  \"format\": \"rcre_flux_cache_v1\",\n");
            fprintf(pj, "  \"dataset_dir\": "); json_fprint_escaped(pj, dataset_dir); fprintf(pj, ",\n");
            fprintf(pj, "  \"width\": %u,\n  \"height\": %u,\n  \"t5_len\": %u,\n  \"n_samples\": %zu,\n",
                    width, height, t5_len, n_valid);
            fprintf(pj, "  \"base_model\": \"FLUX.1-schnell\",\n");
            fprintf(pj, "  \"base_license\": \"Apache-2.0\",\n");
            fprintf(pj, "  \"base_sha256\": \"%s\",\n", base_sha256);
            fprintf(pj, "  \"dataset_sha256\": \"%s\",\n", dataset_sha256);
            fprintf(pj, "  \"samples\": [\n");
            for (size_t i = 0; i < n_valid; ++i) {
                fprintf(pj, "    {\"file\": "); json_fprint_escaped(pj, valid_files[i]);
                fprintf(pj, ", \"image_sha256\": \"%s\", \"caption\": ", img_hashes[i]);
                json_fprint_escaped(pj, captions[i]);
                fprintf(pj, "}%s\n", (i + 1U < n_valid) ? "," : "");
            }
            fprintf(pj, "  ]\n}\n");
            fclose(pj);
            printf("[RCRE CACHE] Wrote %s + %s (%.1fs total)\n",
                   cache_out_path, prov_path, ds_now_s() - t_start);
        }
    }

    for (size_t i = 0; i < n_valid; ++i) free(captions[i]);
    for (size_t i = 0; i < n_files; ++i) free(filenames[i]);
    free(filenames); free(valid_files); free(captions); free(img_hashes);
    return rc;
}

/* ========================================================================= */
/* Dataset Cache Reader (.rcache)                                            */
/* ========================================================================= */

int rcre_flux_cache_load(const char* cache_path, RCRE_FluxDatasetCache* out_cache) {
    if (!cache_path || !out_cache) return RCRE_ERR_INVALID_ARG;
    memset(out_cache, 0, sizeof(*out_cache));

    FILE* fp = fopen(cache_path, "rb");
    if (!fp) return RCRE_ERR_IO;

    uint32_t hdr[7] = {0};
    uint32_t n_samples = 0;
    if (fread(hdr, sizeof(uint32_t), 7, fp) != 7 ||
        hdr[0] != 0x434C4652U || hdr[1] != 1U ||
        fread(&n_samples, sizeof(uint32_t), 1, fp) != 1 ||
        n_samples == 0 ||
        fread(out_cache->base_sha256, 1, 65, fp) != 65 ||
        fread(out_cache->dataset_sha256, 1, 65, fp) != 65) {
        fclose(fp);
        return RCRE_ERR_INVALID_ARG;
    }

    out_cache->base_sha256[64]    = '\0';
    out_cache->dataset_sha256[64] = '\0';
    out_cache->width   = hdr[2];
    out_cache->height  = hdr[3];
    out_cache->lat_h   = hdr[4];
    out_cache->lat_w   = hdr[5];
    out_cache->t5_len  = hdr[6];
    out_cache->n_samples = n_samples;

    out_cache->samples = (RCRE_FluxCachedSample*)calloc(n_samples, sizeof(RCRE_FluxCachedSample));
    if (!out_cache->samples) { fclose(fp); return RCRE_ERR_OUT_OF_MEMORY; }

    size_t lat_n = 16U * (size_t)out_cache->lat_h * (size_t)out_cache->lat_w;
    size_t t5_n  = (size_t)out_cache->t5_len * 4096U;
    uint16_t* t5_f16 = (uint16_t*)malloc(t5_n * sizeof(uint16_t));
    if (!t5_f16) { fclose(fp); rcre_flux_cache_free(out_cache); return RCRE_ERR_OUT_OF_MEMORY; }

    int rc = RCRE_OK;
    for (size_t i = 0; i < n_samples; ++i) {
        RCRE_FluxCachedSample* s = &out_cache->samples[i];
        uint32_t cap_len = 0;
        if (fread(&cap_len, sizeof(uint32_t), 1, fp) != 1 || cap_len > 65536U) { rc = RCRE_ERR_IO; break; }
        s->caption     = (char*)malloc(cap_len + 1U);
        s->latent      = (float*)malloc(lat_n * sizeof(float));
        s->clip_pooled = (float*)malloc(768U * sizeof(float));
        s->t5_hidden   = (float*)malloc(t5_n * sizeof(float));
        if (!s->caption || !s->latent || !s->clip_pooled || !s->t5_hidden) {
            rc = RCRE_ERR_OUT_OF_MEMORY;
            break;
        }
        if (fread(s->caption, 1, cap_len, fp) != cap_len ||
            fread(s->image_sha256, 1, 65, fp) != 65 ||
            fread(s->latent, sizeof(float), lat_n, fp) != lat_n ||
            fread(s->clip_pooled, sizeof(float), 768, fp) != 768 ||
            fread(t5_f16, sizeof(uint16_t), t5_n, fp) != t5_n) {
            rc = RCRE_ERR_IO;
            break;
        }
        s->caption[cap_len] = '\0';
        s->image_sha256[64] = '\0';
        rcre_f16_to_f32(t5_f16, s->t5_hidden, t5_n);
    }

    free(t5_f16);
    fclose(fp);
    if (rc != RCRE_OK) rcre_flux_cache_free(out_cache);
    return rc;
}

void rcre_flux_cache_free(RCRE_FluxDatasetCache* cache) {
    if (!cache) return;
    for (size_t i = 0; i < cache->n_samples; ++i) {
        free(cache->samples[i].caption);
        free(cache->samples[i].latent);
        free(cache->samples[i].clip_pooled);
        free(cache->samples[i].t5_hidden);
    }
    free(cache->samples);
    memset(cache, 0, sizeof(*cache));
}
