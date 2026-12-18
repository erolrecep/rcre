/**
 * @file rm_ops_color.c
 * @brief Parallel color & tone operators (GM-exact HSL modulate, colorspace,
 *        gamma, level, contrast, negate, threshold, Floyd-Steinberg dither).
 */

#include "rcre_magick.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double RM_GM_EPS = 1.0e-12;

static inline float clamp01f(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static inline double clamp01d(double v) {
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

/* GM 1.3.49 TransformHSL (magick/gem.c) */
static void rgb2hsl(double r, double g, double b, double* hh, double* ss, double* ll) {
    const double mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const double mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    *ll = (mn + mx) * 0.5;
    *hh = 0.0;
    *ss = 0.0;
    const double d = mx - mn;
    if (d != 0.0) {
        *ss = d / ((*ll <= 0.5) ? (mn + mx) : (2.0 - mx - mn));
        if (mx == r)      *hh = (g == mn ? 5.0 + (mx - b) / d : 1.0 - (mx - g) / d);
        else if (mx == g) *hh = (b == mn ? 1.0 + (mx - r) / d : 3.0 - (mx - b) / d);
        else              *hh = (r == mn ? 3.0 + (mx - g) / d : 5.0 - (mx - r) / d);
        *hh /= 6.0;
    }
    *hh = clamp01d(*hh);
    *ss = clamp01d(*ss);
    *ll = clamp01d(*ll);
}

/* GM 1.3.49 HSLTransform (magick/gem.c) */
static void hsl2rgb(double hh, double ss, double ll, double* rr, double* gg, double* bb) {
    if (ss == 0.0) {
        *rr = *gg = *bb = ll;
        return;
    }
    const double v = (ll <= 0.5) ? ll * (1.0 + ss) : ll + ss - ll * ss;
    const double h6 = 6.0 * hh;
    int sext = (int)h6;
    if (sext < 0) sext += 6;
    if (sext > 5) sext = 5;
    const double hf = h6 - sext;
    const double y = ll + ll - v;
    const double vsf = (v - y) * hf;
    const double x = y + vsf;
    const double z = v - vsf;
    switch (sext) {
    case 0:  *rr = v; *gg = x; *bb = y; break;
    case 1:  *rr = z; *gg = v; *bb = y; break;
    case 2:  *rr = y; *gg = v; *bb = x; break;
    case 3:  *rr = y; *gg = z; *bb = v; break;
    case 4:  *rr = x; *gg = y; *bb = v; break;
    default: *rr = v; *gg = y; *bb = z; break;
    }
}

static void rgb2hsv(float r, float g, float b, float* hh, float* ss, float* vv) {
    float mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    float mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    float d = mx - mn;
    *vv = mx;
    *ss = (mx > 1e-7f) ? (d / mx) : 0.0f;
    if (d <= 1e-7f) {
        *hh = 0.0f;
    } else if (mx == r) {
        float h = (g - b) / d;
        if (h < 0.0f) h += 6.0f;
        *hh = h / 6.0f;
    } else if (mx == g) {
        *hh = ((b - r) / d + 2.0f) / 6.0f;
    } else {
        *hh = ((r - g) / d + 4.0f) / 6.0f;
    }
}

void rm_row_colorspace(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1,
                       RM_ColorSpace target) {
    for (uint32_t y = y0; y < y1; ++y) {
        const float* s = src + (size_t)y * w * 4U;
        float* d       = dst + (size_t)y * w * 4U;
        if (target == RM_CS_GRAY) {
            for (uint32_t x = 0; x < w; ++x) {
                float r = s[x * 4 + 0], g = s[x * 4 + 1], b = s[x * 4 + 2];
                float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                luma = clamp01f(luma);
                d[x * 4 + 0] = luma;
                d[x * 4 + 1] = luma;
                d[x * 4 + 2] = luma;
                d[x * 4 + 3] = s[x * 4 + 3];
            }
        } else if (target == RM_CS_HSV) {
            for (uint32_t x = 0; x < w; ++x) {
                float h, sat, v;
                rgb2hsv(s[x * 4 + 0], s[x * 4 + 1], s[x * 4 + 2], &h, &sat, &v);
                d[x * 4 + 0] = h;
                d[x * 4 + 1] = sat;
                d[x * 4 + 2] = v;
                d[x * 4 + 3] = s[x * 4 + 3];
            }
        } else if (target == RM_CS_LINEAR) {
            for (uint32_t x = 0; x < w; ++x) {
                for (int c = 0; c < 3; ++c) {
                    float v = clamp01f(s[x * 4 + c]);
                    d[x * 4 + c] = (v <= 0.04045f) ? (v / 12.92f) : powf((v + 0.055f) / 1.055f, 2.4f);
                }
                d[x * 4 + 3] = s[x * 4 + 3];
            }
        } else {
            for (uint32_t x = 0; x < w; ++x) {
                d[x * 4 + 0] = s[x * 4 + 0];
                d[x * 4 + 1] = s[x * 4 + 1];
                d[x * 4 + 2] = s[x * 4 + 2];
                d[x * 4 + 3] = s[x * 4 + 3];
            }
        }
    }
}

void rm_row_modulate(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1,
                     double pb, double ps, double ph, bool gray) {
    for (uint32_t y = y0; y < y1; ++y) {
        const float* s = src + (size_t)y * w * 4U;
        float* d       = dst + (size_t)y * w * 4U;
        for (uint32_t x = 0; x < w; ++x) {
            double r = (double)s[x * 4 + 0];
            double g = gray ? r : (double)s[x * 4 + 1];
            double b = gray ? r : (double)s[x * 4 + 2];
            double h, sat, l;
            rgb2hsl(r, g, b, &h, &sat, &l);
            l   *= (0.01 + RM_GM_EPS) * pb; if (l > 1.0) l = 1.0;
            sat *= (0.01 + RM_GM_EPS) * ps; if (sat > 1.0) sat = 1.0;
            if (!gray) {
                h += ph / 200.0 - 0.5;
                h = fmod(h, 1.0);
                if (h < 0.0) h += 1.0;
            }
            hsl2rgb(h, sat, l, &r, &g, &b);
            d[x * 4 + 0] = clamp01f((float)r);
            d[x * 4 + 1] = gray ? clamp01f((float)r) : clamp01f((float)g);
            d[x * 4 + 2] = gray ? clamp01f((float)r) : clamp01f((float)b);
            d[x * 4 + 3] = s[x * 4 + 3];
        }
    }
}

void rm_row_gamma(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1,
                  float inv_gamma) {
    for (uint32_t y = y0; y < y1; ++y) {
        const float* s = src + (size_t)y * w * 4U;
        float* d       = dst + (size_t)y * w * 4U;
        for (uint32_t x = 0; x < w; ++x) {
            d[x * 4 + 0] = powf(clamp01f(s[x * 4 + 0]), inv_gamma);
            d[x * 4 + 1] = powf(clamp01f(s[x * 4 + 1]), inv_gamma);
            d[x * 4 + 2] = powf(clamp01f(s[x * 4 + 2]), inv_gamma);
            d[x * 4 + 3] = s[x * 4 + 3];
        }
    }
}

void rm_row_level(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1,
                  float b, float wp, float inv_g) {
    const float span = (wp - b > 1e-7f) ? (wp - b) : 1e-7f;
    for (uint32_t y = y0; y < y1; ++y) {
        const float* s = src + (size_t)y * w * 4U;
        float* d       = dst + (size_t)y * w * 4U;
        for (uint32_t x = 0; x < w; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = clamp01f((s[x * 4 + c] - b) / span);
                d[x * 4 + c] = (fabsf(inv_g - 1.0f) < 1e-6f) ? v : powf(v, inv_g);
            }
            d[x * 4 + 3] = s[x * 4 + 3];
        }
    }
}

void rm_row_contrast(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1,
                     float amount) {
    /* Smooth sigmoidal contrast around midpoint 0.5; amount > 0 increases contrast */
    const float factor = (amount >= 0.0f) ? (1.0f + amount) : (1.0f / (1.0f - amount));
    for (uint32_t y = y0; y < y1; ++y) {
        const float* s = src + (size_t)y * w * 4U;
        float* d       = dst + (size_t)y * w * 4U;
        for (uint32_t x = 0; x < w; ++x) {
            d[x * 4 + 0] = clamp01f((s[x * 4 + 0] - 0.5f) * factor + 0.5f);
            d[x * 4 + 1] = clamp01f((s[x * 4 + 1] - 0.5f) * factor + 0.5f);
            d[x * 4 + 2] = clamp01f((s[x * 4 + 2] - 0.5f) * factor + 0.5f);
            d[x * 4 + 3] = s[x * 4 + 3];
        }
    }
}

void rm_row_negate(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1) {
    for (uint32_t y = y0; y < y1; ++y) {
        const float* s = src + (size_t)y * w * 4U;
        float* d       = dst + (size_t)y * w * 4U;
        for (uint32_t x = 0; x < w; ++x) {
            d[x * 4 + 0] = 1.0f - clamp01f(s[x * 4 + 0]);
            d[x * 4 + 1] = 1.0f - clamp01f(s[x * 4 + 1]);
            d[x * 4 + 2] = 1.0f - clamp01f(s[x * 4 + 2]);
            d[x * 4 + 3] = s[x * 4 + 3];
        }
    }
}

void rm_row_threshold(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1,
                      float thresh01) {
    for (uint32_t y = y0; y < y1; ++y) {
        const float* s = src + (size_t)y * w * 4U;
        float* d       = dst + (size_t)y * w * 4U;
        for (uint32_t x = 0; x < w; ++x) {
            float luma = 0.2126f * s[x * 4 + 0] + 0.7152f * s[x * 4 + 1] + 0.0722f * s[x * 4 + 2];
            float v = (luma >= thresh01) ? 1.0f : 0.0f;
            d[x * 4 + 0] = v;
            d[x * 4 + 1] = v;
            d[x * 4 + 2] = v;
            d[x * 4 + 3] = s[x * 4 + 3];
        }
    }
}

typedef struct {
    const float*  src;
    float*        dst;
    uint32_t      w, h;
    uint32_t      chunk;
    int           op;
    RM_ColorSpace cs;
    double        pb, ps, ph;
    bool          gray;
    float         f0, f1, f2;
} ColorTaskCtx;

static void color_task(void* arg, size_t task_id) {
    ColorTaskCtx* c = (ColorTaskCtx*)arg;
    uint32_t y0 = (uint32_t)(task_id * c->chunk);
    uint32_t y1 = y0 + c->chunk;
    if (y1 > c->h) y1 = c->h;
    if (y0 >= y1) return;

    switch (c->op) {
    case 0: rm_row_colorspace(c->dst, c->src, c->w, y0, y1, c->cs); break;
    case 1: rm_row_modulate(c->dst, c->src, c->w, y0, y1, c->pb, c->ps, c->ph, c->gray); break;
    case 2: rm_row_gamma(c->dst, c->src, c->w, y0, y1, c->f0); break;
    case 3: rm_row_level(c->dst, c->src, c->w, y0, y1, c->f0, c->f1, c->f2); break;
    case 4: rm_row_contrast(c->dst, c->src, c->w, y0, y1, c->f0); break;
    case 5: rm_row_negate(c->dst, c->src, c->w, y0, y1); break;
    case 6: rm_row_threshold(c->dst, c->src, c->w, y0, y1, c->f0); break;
    default: break;
    }
}

static RM_Status dispatch_color(const RM_Image* src, RM_Image* dst,
                                ColorTaskCtx* ctx, RCRE_ThreadPool* pool) {
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    RM_Status st = RM_OK;
    if (dst != src) {
        st = rm_image_create(dst, src->w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) return st;
        dst->colorspace = src->colorspace;
    }
    ctx->src   = src->data;
    ctx->dst   = dst->data;
    ctx->w     = src->w;
    ctx->h     = src->h;
    ctx->chunk = 32;
    size_t tasks = (src->h + ctx->chunk - 1U) / ctx->chunk;
    rm_parallel_for(pool, tasks, color_task, ctx);
    return RM_OK;
}

RM_Status rm_op_colorspace(const RM_Image* src, RM_Image* dst,
                           RM_ColorSpace target, RCRE_ThreadPool* pool) {
    ColorTaskCtx ctx = { .op = 0, .cs = target };
    RM_Status st = dispatch_color(src, dst, &ctx, pool);
    if (st == RM_OK) {
        dst->colorspace = target;
        if (target == RM_CS_GRAY) dst->channels = (src->channels == 4) ? 4 : 1;
    }
    return st;
}

RM_Status rm_op_gray2rgb(const RM_Image* src, RM_Image* dst, RCRE_ThreadPool* pool) {
    (void)pool;
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    RM_Status st = (dst == src) ? RM_OK : rm_image_clone(src, dst);
    if (st != RM_OK) return st;
    if (dst->channels == 1) dst->channels = 3;
    dst->colorspace = RM_CS_SRGB;
    return RM_OK;
}

RM_Status rm_op_modulate(const RM_Image* src, RM_Image* dst,
                         double pct_b, double pct_s, double pct_h,
                         RCRE_ThreadPool* pool) {
    if (pct_b < 0.0 || pct_s < 0.0 || pct_h < 0.0) return RM_ERR_ARG;
    ColorTaskCtx ctx = {
        .op   = 1,
        .pb   = pct_b > 200.0 ? 200.0 : pct_b,
        .ps   = pct_s > 200.0 ? 200.0 : pct_s,
        .ph   = pct_h > 200.0 ? 200.0 : pct_h,
        .gray = (src && src->channels == 1)
    };
    return dispatch_color(src, dst, &ctx, pool);
}

RM_Status rm_op_gamma(const RM_Image* src, RM_Image* dst,
                      double gamma, RCRE_ThreadPool* pool) {
    if (!(gamma > 0.0)) return RM_ERR_ARG;
    ColorTaskCtx ctx = { .op = 2, .f0 = (float)(1.0 / gamma) };
    return dispatch_color(src, dst, &ctx, pool);
}

RM_Status rm_op_level(const RM_Image* src, RM_Image* dst,
                      float black_pt, float white_pt, double gamma,
                      RCRE_ThreadPool* pool) {
    if (!(gamma > 0.0) || white_pt <= black_pt) return RM_ERR_ARG;
    ColorTaskCtx ctx = { .op = 3, .f0 = black_pt, .f1 = white_pt, .f2 = (float)(1.0 / gamma) };
    return dispatch_color(src, dst, &ctx, pool);
}

RM_Status rm_op_contrast(const RM_Image* src, RM_Image* dst,
                         float amount, RCRE_ThreadPool* pool) {
    ColorTaskCtx ctx = { .op = 4, .f0 = amount };
    return dispatch_color(src, dst, &ctx, pool);
}

RM_Status rm_op_negate(const RM_Image* src, RM_Image* dst, RCRE_ThreadPool* pool) {
    ColorTaskCtx ctx = { .op = 5 };
    return dispatch_color(src, dst, &ctx, pool);
}

RM_Status rm_op_threshold(const RM_Image* src, RM_Image* dst,
                          float thresh01, RCRE_ThreadPool* pool) {
    ColorTaskCtx ctx = { .op = 6, .f0 = clamp01f(thresh01) };
    RM_Status st = dispatch_color(src, dst, &ctx, pool);
    if (st == RM_OK) dst->colorspace = RM_CS_GRAY;
    return st;
}

RM_Status rm_op_dither_fs(const RM_Image* src, RM_Image* dst, uint32_t levels) {
    if (!src || !src->data || !dst || levels < 2) return RM_ERR_ARG;
    RM_Status st = (dst == src) ? RM_OK : rm_image_clone(src, dst);
    if (st != RM_OK) return st;

    const float scale = (float)(levels - 1U);
    const float inv_scale = 1.0f / scale;
    const uint32_t w = dst->w, h = dst->h;
    float* d = dst->data;

    for (uint32_t y = 0; y < h; ++y) {
        const bool rev = (y & 1U) != 0U;
        const int32_t start = rev ? (int32_t)w - 1 : 0;
        const int32_t end   = rev ? -1 : (int32_t)w;
        const int32_t step  = rev ? -1 : 1;

        for (int32_t x = start; x != end; x += step) {
            float* p = d + ((size_t)y * w + (size_t)x) * 4U;
            for (int c = 0; c < 3; ++c) {
                float oldv = clamp01f(p[c]);
                float newv = floorf(oldv * scale + 0.5f) * inv_scale;
                float err  = oldv - newv;
                p[c] = newv;
                int32_t nx = x + step;
                if (nx >= 0 && nx < (int32_t)w) {
                    d[((size_t)y * w + (size_t)nx) * 4U + c] += err * (7.0f / 16.0f);
                }
                if (y + 1U < h) {
                    int32_t px = x - step;
                    if (px >= 0 && px < (int32_t)w) {
                        d[((size_t)(y + 1U) * w + (size_t)px) * 4U + c] += err * (3.0f / 16.0f);
                    }
                    d[((size_t)(y + 1U) * w + (size_t)x) * 4U + c] += err * (5.0f / 16.0f);
                    if (nx >= 0 && nx < (int32_t)w) {
                        d[((size_t)(y + 1U) * w + (size_t)nx) * 4U + c] += err * (1.0f / 16.0f);
                    }
                }
            }
        }
    }
    return RM_OK;
}
