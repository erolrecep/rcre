/**
 * @file rm_ops_palette.c
 * @brief Optimal k-color palette quantization via RCRE e-Means clustering.
 *
 * Uses rcre_ml_emeans_fit_ex() + rcre_ml_emeans_assign() directly on an RCRE_Arena,
 * preserving alpha untouched and optionally applying Floyd-Steinberg error diffusion.
 */

#include "rcre_magick.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float clamp01f(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static uint32_t nearest_centroid(const float* centroids, uint32_t k, float r, float g, float b) {
    uint32_t best = 0;
    float best_d = 1e30f;
    for (uint32_t j = 0; j < k; ++j) {
        float dr = r - centroids[j * 3 + 0];
        float dg = g - centroids[j * 3 + 1];
        float db = b - centroids[j * 3 + 2];
        float d = dr * dr + dg * dg + db * db;
        if (d < best_d) { best_d = d; best = j; }
    }
    return best;
}

RM_Status rm_op_palette(const RM_Image* src, RM_Image* dst,
                        uint32_t k, float epochs, uint64_t seed,
                        bool dither, RCRE_ThreadPool* pool) {
    if (!src || !src->data || !dst || k < 2) return RM_ERR_ARG;
    const size_t npx = (size_t)src->w * (size_t)src->h;
    if (npx < k) k = (uint32_t)npx;
    if (!(epochs > 0.0f)) epochs = 5.0f;
    if (epochs > 16.0f) epochs = 16.0f;
    if (seed == 0) seed = 1234ULL;

    const bool gray = (src->channels == 1);
    const size_t d = gray ? 1U : 3U;

    /* Allocate generous arena for X, centroids, labels, and e-means scratch */
    size_t x_bytes = npx * d * sizeof(float);
    size_t c_bytes = (size_t)k * d * sizeof(float);
    size_t l_bytes = npx * sizeof(int32_t);
    size_t scratch = (x_bytes + c_bytes + l_bytes) * 3U + 16U * 1024U * 1024U;
    uint8_t* arena_mem = (uint8_t*)malloc(scratch);
    if (!arena_mem) return RM_ERR_MEMORY;

    RCRE_Arena arena;
    if (rcre_arena_from_buffer(&arena, arena_mem, scratch) != RCRE_OK) {
        free(arena_mem); return RM_ERR_MEMORY;
    }

    size_t x_shape[2] = { npx, d };
    size_t c_shape[2] = { k, d };
    size_t l_shape[2] = { npx, 1 };

    RCRE_Tensor X = rcre_tensor_create(x_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, &arena);
    RCRE_Tensor centroids = rcre_tensor_create(c_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, &arena);
    RCRE_Tensor labels = rcre_tensor_create(l_shape, 2, RCRE_DTYPE_I32, RCRE_LAYOUT_TABULAR, &arena);
    if (!X.data || !centroids.data || !labels.data) { free(arena_mem); return RM_ERR_MEMORY; }
    int rc = RCRE_OK;

    float* xd = (float*)X.data;
    if (gray) {
        for (size_t i = 0; i < npx; ++i) xd[i] = src->data[i * 4U];
    } else {
        for (size_t i = 0; i < npx; ++i) {
            xd[i * 3U + 0] = src->data[i * 4U + 0];
            xd[i * 3U + 1] = src->data[i * 4U + 1];
            xd[i * 3U + 2] = src->data[i * 4U + 2];
        }
    }

    RCRE_EMMeansParams params = rcre_ml_emeans_params_default();
    params.nepochs = epochs;
    params.seed    = seed;
    params.capture_labels = false;

    rc = rcre_ml_emeans_fit_ex(&X, k, &params, &centroids, nullptr, nullptr, nullptr, &arena, pool);
    if (rc != RCRE_OK) { free(arena_mem); return RM_ERR_MEMORY; }

    if (!dither) {
        rc = rcre_ml_emeans_assign(&X, &centroids, &labels, nullptr, &arena);
        if (rc != RCRE_OK) { free(arena_mem); return RM_ERR_MEMORY; }
    }

    RM_Image out_tmp;
    bool in_place = (dst == src);
    RM_Image* out = in_place ? &out_tmp : dst;
    RM_Status st = rm_image_create(out, src->w, src->h, src->channels, src->bit_depth);
    if (st != RM_OK) { free(arena_mem); return st; }
    out->colorspace = src->colorspace;

    const float* cd = (const float*)centroids.data;
    if (!dither) {
        const int32_t* ld = (const int32_t*)labels.data;
        for (size_t i = 0; i < npx; ++i) {
            int32_t cid = ld[i];
            if (cid < 0 || (uint32_t)cid >= k) cid = 0;
            if (gray) {
                float v = clamp01f(cd[cid]);
                out->data[i * 4U + 0] = v;
                out->data[i * 4U + 1] = v;
                out->data[i * 4U + 2] = v;
            } else {
                out->data[i * 4U + 0] = clamp01f(cd[(size_t)cid * 3U + 0]);
                out->data[i * 4U + 1] = clamp01f(cd[(size_t)cid * 3U + 1]);
                out->data[i * 4U + 2] = clamp01f(cd[(size_t)cid * 3U + 2]);
            }
            out->data[i * 4U + 3] = src->data[i * 4U + 3];
        }
    } else {
        memcpy(out->data, src->data, npx * 4U * sizeof(float));
        const uint32_t w = out->w, h = out->h;
        float* od = out->data;
        for (uint32_t y = 0; y < h; ++y) {
            bool rev = (y & 1U) != 0U;
            int32_t start = rev ? (int32_t)w - 1 : 0;
            int32_t end   = rev ? -1 : (int32_t)w;
            int32_t step  = rev ? -1 : 1;
            for (int32_t x = start; x != end; x += step) {
                float* p = od + ((size_t)y * w + (size_t)x) * 4U;
                float r = clamp01f(p[0]), g = clamp01f(p[1]), b = clamp01f(p[2]);
                float nr, ng, nb;
                if (gray) {
                    uint32_t best = 0;
                    float bd = 1e30f;
                    for (uint32_t j = 0; j < k; ++j) {
                        float diff = fabsf(r - cd[j]);
                        if (diff < bd) { bd = diff; best = j; }
                    }
                    nr = ng = nb = clamp01f(cd[best]);
                } else {
                    uint32_t cid = nearest_centroid(cd, k, r, g, b);
                    nr = clamp01f(cd[(size_t)cid * 3U + 0]);
                    ng = clamp01f(cd[(size_t)cid * 3U + 1]);
                    nb = clamp01f(cd[(size_t)cid * 3U + 2]);
                }
                float err[3] = { r - nr, g - ng, b - nb };
                p[0] = nr; p[1] = ng; p[2] = nb;
                int32_t nx = x + step;
                if (nx >= 0 && nx < (int32_t)w) {
                    for (int ch = 0; ch < 3; ++ch)
                        od[((size_t)y * w + (size_t)nx) * 4U + ch] += err[ch] * (7.0f / 16.0f);
                }
                if (y + 1U < h) {
                    int32_t px = x - step;
                    if (px >= 0 && px < (int32_t)w) {
                        for (int ch = 0; ch < 3; ++ch)
                            od[((size_t)(y + 1U) * w + (size_t)px) * 4U + ch] += err[ch] * (3.0f / 16.0f);
                    }
                    for (int ch = 0; ch < 3; ++ch)
                        od[((size_t)(y + 1U) * w + (size_t)x) * 4U + ch] += err[ch] * (5.0f / 16.0f);
                    if (nx >= 0 && nx < (int32_t)w) {
                        for (int ch = 0; ch < 3; ++ch)
                            od[((size_t)(y + 1U) * w + (size_t)nx) * 4U + ch] += err[ch] * (1.0f / 16.0f);
                    }
                }
            }
        }
    }

    free(arena_mem);
    if (in_place) { rm_image_destroy(dst); *dst = out_tmp; }
    return RM_OK;
}
