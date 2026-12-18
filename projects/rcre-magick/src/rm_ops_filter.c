/**
 * @file rm_ops_filter.c
 * @brief Parallel SIMD 3x3 & general convolution, TRUE separable H->V Gaussian blur
 *        (zero RotateImage transpositions), sharpen, unsharp mask & O(r) morphology.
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

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* GM-style 1D Gaussian kernel with 3-point lattice quadrature per tap */
int rm_build_gaussian_kernel1d(double sigma, float* out_k, int max_radius) {
    if (!out_k || !(sigma > 0.0) || max_radius < 1) return -1;
    int r = (int)ceil(3.0 * sigma);
    if (r < 1) r = 1;
    if (r > max_radius) r = max_radius;

    const double two_s2 = 2.0 * sigma * sigma;
    double sum = 0.0;
    for (int i = -r; i <= r; ++i) {
        double d0 = (double)i - 1.0 / 3.0;
        double d1 = (double)i;
        double d2 = (double)i + 1.0 / 3.0;
        double v = (exp(-(d0 * d0) / two_s2) + exp(-(d1 * d1) / two_s2) + exp(-(d2 * d2) / two_s2)) / 3.0;
        out_k[i + r] = (float)v;
        sum += v;
    }
    if (sum > 0.0) {
        for (int i = 0; i <= 2 * r; ++i) {
            out_k[i] = (float)((double)out_k[i] / sum);
        }
    }
    return r;
}

typedef struct {
    const float* src;
    float*       dst;
    uint32_t     w, h;
    uint32_t     chunk;
    const float* k;
    int          ksize;
    int          radius;
    bool         preserve_alpha;
    bool         is_dilate;
} FilterTaskCtx;

static void conv3x3_task(void* arg, size_t task_id) {
    FilterTaskCtx* c = (FilterTaskCtx*)arg;
    uint32_t y0 = (uint32_t)(task_id * c->chunk);
    uint32_t y1 = y0 + c->chunk;
    if (y1 > c->h) y1 = c->h;
    rm_simd_convolve3x3_rows(c->dst, c->src, c->w, c->h, y0, y1, c->k, c->preserve_alpha);
}

static void convgen_task(void* arg, size_t task_id) {
    FilterTaskCtx* c = (FilterTaskCtx*)arg;
    uint32_t y0 = (uint32_t)(task_id * c->chunk);
    uint32_t y1 = y0 + c->chunk;
    if (y1 > c->h) y1 = c->h;
    const int r = c->radius;
    const int32_t wi = (int32_t)c->w;
    const int32_t hi = (int32_t)c->h;

    for (uint32_t y = y0; y < y1; ++y) {
        float* drow = c->dst + (size_t)y * c->w * 4U;
        for (int32_t x = 0; x < wi; ++x) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int ky = -r; ky <= r; ++ky) {
                int32_t sy = clamp_i32((int32_t)y + ky, 0, hi - 1);
                const float* srow = c->src + (size_t)sy * c->w * 4U;
                const float* krow = c->k + (size_t)(ky + r) * (size_t)c->ksize;
                for (int kx = -r; kx <= r; ++kx) {
                    int32_t sx = clamp_i32(x + kx, 0, wi - 1);
                    const float* sp = srow + (size_t)sx * 4U;
                    float kv = krow[kx + r];
                    acc[0] += sp[0] * kv;
                    acc[1] += sp[1] * kv;
                    acc[2] += sp[2] * kv;
                    acc[3] += sp[3] * kv;
                }
            }
            float* dp = drow + (size_t)x * 4U;
            dp[0] = clamp01f(acc[0]);
            dp[1] = clamp01f(acc[1]);
            dp[2] = clamp01f(acc[2]);
            dp[3] = c->preserve_alpha ? c->src[((size_t)y * c->w + (size_t)x) * 4U + 3] : clamp01f(acc[3]);
        }
    }
}

RM_Status rm_op_convolve(const RM_Image* src, RM_Image* dst,
                         const float* kernel, int ksize,
                         bool auto_normalize, bool preserve_alpha,
                         RCRE_ThreadPool* pool) {
    if (!src || !src->data || !dst || !kernel || ksize < 1 || (ksize % 2) == 0 || ksize > 31) {
        return RM_ERR_ARG;
    }
    const int n = ksize * ksize;
    float knorm[31 * 31];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        knorm[i] = kernel[i];
        sum += (double)kernel[i];
    }
    if (auto_normalize && fabs(sum) > 1e-8) {
        for (int i = 0; i < n; ++i) {
            knorm[i] = (float)((double)knorm[i] / sum);
        }
    }

    RM_Image tmp;
    RM_Image* out = dst;
    bool in_place = (dst == src);
    if (in_place) {
        RM_Status st = rm_image_create(&tmp, src->w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) return st;
        tmp.colorspace = src->colorspace;
        out = &tmp;
    } else {
        RM_Status st = rm_image_create(dst, src->w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) return st;
        dst->colorspace = src->colorspace;
    }

    FilterTaskCtx ctx = {
        .src            = src->data,
        .dst            = out->data,
        .w              = src->w,
        .h              = src->h,
        .chunk          = 32,
        .k              = knorm,
        .ksize          = ksize,
        .radius         = ksize / 2,
        .preserve_alpha = preserve_alpha
    };
    size_t tasks = (src->h + ctx.chunk - 1U) / ctx.chunk;
    rm_parallel_for(pool, tasks, (ksize == 3) ? conv3x3_task : convgen_task, &ctx);

    if (in_place) {
        rm_image_destroy(dst);
        *dst = tmp;
    }
    return RM_OK;
}

static void blur_h_task(void* arg, size_t task_id) {
    FilterTaskCtx* c = (FilterTaskCtx*)arg;
    uint32_t y0 = (uint32_t)(task_id * c->chunk);
    uint32_t y1 = y0 + c->chunk;
    if (y1 > c->h) y1 = c->h;
    rm_simd_blur_h_rows(c->dst, c->src, c->w, y0, y1, c->k, c->radius, c->preserve_alpha);
}

static void blur_v_task(void* arg, size_t task_id) {
    FilterTaskCtx* c = (FilterTaskCtx*)arg;
    uint32_t y0 = (uint32_t)(task_id * c->chunk);
    uint32_t y1 = y0 + c->chunk;
    if (y1 > c->h) y1 = c->h;
    rm_simd_blur_v_rows(c->dst, c->src, c->w, c->h, y0, y1, c->k, c->radius, c->preserve_alpha);
}

RM_Status rm_op_blur(const RM_Image* src, RM_Image* dst, double sigma, RCRE_ThreadPool* pool) {
    if (!src || !src->data || !dst || !(sigma > 0.0) || sigma > 64.0) return RM_ERR_ARG;

    float k[129];
    int r = rm_build_gaussian_kernel1d(sigma, k, 64);
    if (r < 1) return RM_ERR_ARG;

    RM_Image mid;
    RM_Status st = rm_image_create(&mid, src->w, src->h, src->channels, src->bit_depth);
    if (st != RM_OK) return st;

    RM_Image* out = dst;
    RM_Image tmp;
    bool in_place = (dst == src);
    if (in_place) {
        st = rm_image_create(&tmp, src->w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) { rm_image_destroy(&mid); return st; }
        tmp.colorspace = src->colorspace;
        out = &tmp;
    } else {
        st = rm_image_create(dst, src->w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) { rm_image_destroy(&mid); return st; }
        dst->colorspace = src->colorspace;
    }

    FilterTaskCtx ctx = {
        .src            = src->data,
        .dst            = mid.data,
        .w              = src->w,
        .h              = src->h,
        .chunk          = 32,
        .k              = k,
        .radius         = r,
        .preserve_alpha = true
    };
    size_t tasks = (src->h + ctx.chunk - 1U) / ctx.chunk;
    /* True separable H -> V pass: zero RotateImage transpositions! */
    rm_parallel_for(pool, tasks, blur_h_task, &ctx);
    ctx.src = mid.data;
    ctx.dst = out->data;
    rm_parallel_for(pool, tasks, blur_v_task, &ctx);

    rm_image_destroy(&mid);
    if (in_place) {
        rm_image_destroy(dst);
        *dst = tmp;
    }
    return RM_OK;
}

RM_Status rm_op_unsharp(const RM_Image* src, RM_Image* dst,
                        double sigma, double amount, float threshold,
                        RCRE_ThreadPool* pool) {
    if (!src || !src->data || !dst || !(sigma > 0.0)) return RM_ERR_ARG;
    RM_Image blurred;
    RM_Status st = rm_op_blur(src, &blurred, sigma, pool);
    if (st != RM_OK) return st;

    RM_Image* out = dst;
    RM_Image tmp;
    bool in_place = (dst == src);
    if (in_place) {
        st = rm_image_create(&tmp, src->w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) { rm_image_destroy(&blurred); return st; }
        tmp.colorspace = src->colorspace;
        out = &tmp;
    } else {
        st = rm_image_create(dst, src->w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) { rm_image_destroy(&blurred); return st; }
        dst->colorspace = src->colorspace;
    }

    const size_t npx = (size_t)src->w * (size_t)src->h;
    const float amt = (float)amount;
    for (size_t i = 0; i < npx; ++i) {
        for (int c = 0; c < 3; ++c) {
            float o = src->data[i * 4 + c];
            float b = blurred.data[i * 4 + c];
            float diff = o - b;
            out->data[i * 4 + c] = (fabsf(diff) >= threshold) ? clamp01f(o + amt * diff) : o;
        }
        out->data[i * 4 + 3] = src->data[i * 4 + 3];
    }

    rm_image_destroy(&blurred);
    if (in_place) {
        rm_image_destroy(dst);
        *dst = tmp;
    }
    return RM_OK;
}

RM_Status rm_op_sharpen(const RM_Image* src, RM_Image* dst,
                        double sigma, double amount, RCRE_ThreadPool* pool) {
    return rm_op_unsharp(src, dst, sigma, amount, 0.0f, pool);
}

void rm_morph_h_rows(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1,
                     int radius, bool is_dilate) {
    const int32_t wi = (int32_t)w;
    for (uint32_t y = y0; y < y1; ++y) {
        const float* srow = src + (size_t)y * w * 4U;
        float* drow       = dst + (size_t)y * w * 4U;
        for (int32_t x = 0; x < wi; ++x) {
            int32_t x_lo = clamp_i32(x - radius, 0, wi - 1);
            int32_t x_hi = clamp_i32(x + radius, 0, wi - 1);
            float r = srow[(size_t)x_lo * 4U + 0];
            float g = srow[(size_t)x_lo * 4U + 1];
            float b = srow[(size_t)x_lo * 4U + 2];
            for (int32_t sx = x_lo + 1; sx <= x_hi; ++sx) {
                const float* p = srow + (size_t)sx * 4U;
                if (is_dilate) {
                    if (p[0] > r) r = p[0];
                    if (p[1] > g) g = p[1];
                    if (p[2] > b) b = p[2];
                } else {
                    if (p[0] < r) r = p[0];
                    if (p[1] < g) g = p[1];
                    if (p[2] < b) b = p[2];
                }
            }
            drow[(size_t)x * 4U + 0] = r;
            drow[(size_t)x * 4U + 1] = g;
            drow[(size_t)x * 4U + 2] = b;
            drow[(size_t)x * 4U + 3] = srow[(size_t)x * 4U + 3];
        }
    }
}

void rm_morph_v_rows(float* dst, const float* src, uint32_t w, uint32_t h,
                     uint32_t y0, uint32_t y1, int radius, bool is_dilate) {
    const int32_t hi = (int32_t)h;
    const size_t stride = (size_t)w * 4U;
    for (uint32_t y = y0; y < y1; ++y) {
        int32_t y_lo = clamp_i32((int32_t)y - radius, 0, hi - 1);
        int32_t y_hi = clamp_i32((int32_t)y + radius, 0, hi - 1);
        float* drow = dst + (size_t)y * stride;
        const float* srow_c = src + (size_t)y * stride;
        for (uint32_t x = 0; x < w; ++x) {
            const size_t xo = (size_t)x * 4U;
            const float* p0 = src + (size_t)y_lo * stride + xo;
            float r = p0[0], g = p0[1], b = p0[2];
            for (int32_t sy = y_lo + 1; sy <= y_hi; ++sy) {
                const float* p = src + (size_t)sy * stride + xo;
                if (is_dilate) {
                    if (p[0] > r) r = p[0];
                    if (p[1] > g) g = p[1];
                    if (p[2] > b) b = p[2];
                } else {
                    if (p[0] < r) r = p[0];
                    if (p[1] < g) g = p[1];
                    if (p[2] < b) b = p[2];
                }
            }
            drow[xo + 0] = r;
            drow[xo + 1] = g;
            drow[xo + 2] = b;
            drow[xo + 3] = srow_c[xo + 3];
        }
    }
}

static void morph_h_task(void* arg, size_t task_id) {
    FilterTaskCtx* c = (FilterTaskCtx*)arg;
    uint32_t y0 = (uint32_t)(task_id * c->chunk);
    uint32_t y1 = y0 + c->chunk;
    if (y1 > c->h) y1 = c->h;
    rm_morph_h_rows(c->dst, c->src, c->w, y0, y1, c->radius, c->is_dilate);
}

static void morph_v_task(void* arg, size_t task_id) {
    FilterTaskCtx* c = (FilterTaskCtx*)arg;
    uint32_t y0 = (uint32_t)(task_id * c->chunk);
    uint32_t y1 = y0 + c->chunk;
    if (y1 > c->h) y1 = c->h;
    rm_morph_v_rows(c->dst, c->src, c->w, c->h, y0, y1, c->radius, c->is_dilate);
}

static RM_Status morph_single(const RM_Image* src, RM_Image* dst,
                              int radius, bool is_dilate, RCRE_ThreadPool* pool) {
    RM_Image mid;
    RM_Status st = rm_image_create(&mid, src->w, src->h, src->channels, src->bit_depth);
    if (st != RM_OK) return st;

    RM_Image tmp;
    RM_Image* out = dst;
    bool in_place = (dst == src);
    if (in_place) {
        st = rm_image_create(&tmp, src->w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) { rm_image_destroy(&mid); return st; }
        tmp.colorspace = src->colorspace;
        out = &tmp;
    } else {
        st = rm_image_create(dst, src->w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) { rm_image_destroy(&mid); return st; }
        dst->colorspace = src->colorspace;
    }

    FilterTaskCtx ctx = {
        .src       = src->data,
        .dst       = mid.data,
        .w         = src->w,
        .h         = src->h,
        .chunk     = 32,
        .radius    = radius,
        .is_dilate = is_dilate
    };
    size_t tasks = (src->h + ctx.chunk - 1U) / ctx.chunk;
    rm_parallel_for(pool, tasks, morph_h_task, &ctx);
    ctx.src = mid.data;
    ctx.dst = out->data;
    rm_parallel_for(pool, tasks, morph_v_task, &ctx);

    rm_image_destroy(&mid);
    if (in_place) {
        rm_image_destroy(dst);
        *dst = tmp;
    }
    return RM_OK;
}

RM_Status rm_op_morphology(const RM_Image* src, RM_Image* dst,
                           RM_MorphOp op, int radius, RCRE_ThreadPool* pool) {
    if (!src || !src->data || !dst || radius < 1 || radius > 32) return RM_ERR_ARG;
    if (op == RM_MORPH_ERODE)  return morph_single(src, dst, radius, false, pool);
    if (op == RM_MORPH_DILATE) return morph_single(src, dst, radius, true, pool);
    if (op == RM_MORPH_OPEN) {
        RM_Image mid;
        RM_Status st = morph_single(src, &mid, radius, false, pool);
        if (st != RM_OK) return st;
        st = morph_single(&mid, dst, radius, true, pool);
        rm_image_destroy(&mid);
        return st;
    }
    if (op == RM_MORPH_CLOSE) {
        RM_Image mid;
        RM_Status st = morph_single(src, &mid, radius, true, pool);
        if (st != RM_OK) return st;
        st = morph_single(&mid, dst, radius, false, pool);
        rm_image_destroy(&mid);
        return st;
    }
    return RM_ERR_ARG;
}
