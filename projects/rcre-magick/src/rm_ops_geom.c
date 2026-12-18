/**
 * @file rm_ops_geom.c
 * @brief Parallel 16-filter GM-exact continuous resampler, crop, flip, flop,
 *        rotate90, arbitrary rotate, trim, extent, border, flatten, composite,
 *        append & montage.
 */

#include "rcre_magick.h"

#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double RM_GM_EPS = 1.0e-12;
static const double RM_GM_PI  = 3.14159265358979323846264338327950288419716939937510;

static inline float clamp01f(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static bool str_eq_ci(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        ++a; ++b;
    }
    return *a == '\0' && *b == '\0';
}

RM_Filter rm_filter_from_name(const char* name) {
    if (!name) return RM_FILTER_LANCZOS;
    if (str_eq_ci(name, "point") || str_eq_ci(name, "nn") || str_eq_ci(name, "nearest")) return RM_FILTER_POINT;
    if (str_eq_ci(name, "box") || str_eq_ci(name, "area"))        return RM_FILTER_BOX;
    if (str_eq_ci(name, "triangle") || str_eq_ci(name, "bilinear") || str_eq_ci(name, "linear")) return RM_FILTER_TRIANGLE;
    if (str_eq_ci(name, "hermite"))   return RM_FILTER_HERMITE;
    if (str_eq_ci(name, "hanning"))   return RM_FILTER_HANNING;
    if (str_eq_ci(name, "hamming"))   return RM_FILTER_HAMMING;
    if (str_eq_ci(name, "blackman"))  return RM_FILTER_BLACKMAN;
    if (str_eq_ci(name, "gaussian"))  return RM_FILTER_GAUSSIAN;
    if (str_eq_ci(name, "quadratic")) return RM_FILTER_QUADRATIC;
    if (str_eq_ci(name, "cubic"))     return RM_FILTER_CUBIC;
    if (str_eq_ci(name, "catrom"))    return RM_FILTER_CATROM;
    if (str_eq_ci(name, "mitchell"))  return RM_FILTER_MITCHELL;
    if (str_eq_ci(name, "lanczos"))   return RM_FILTER_LANCZOS;
    if (str_eq_ci(name, "bessel") || str_eq_ci(name, "blackmanbessel")) return RM_FILTER_BESSEL;
    if (str_eq_ci(name, "sinc") || str_eq_ci(name, "blackmansinc"))     return RM_FILTER_SINC;
    return RM_FILTER_LANCZOS;
}

const char* rm_filter_name(RM_Filter f) {
    switch (f) {
    case RM_FILTER_POINT:     return "point";
    case RM_FILTER_BOX:       return "box";
    case RM_FILTER_TRIANGLE:  return "triangle";
    case RM_FILTER_HERMITE:   return "hermite";
    case RM_FILTER_HANNING:   return "hanning";
    case RM_FILTER_HAMMING:   return "hamming";
    case RM_FILTER_BLACKMAN:  return "blackman";
    case RM_FILTER_GAUSSIAN:  return "gaussian";
    case RM_FILTER_QUADRATIC: return "quadratic";
    case RM_FILTER_CUBIC:     return "cubic";
    case RM_FILTER_CATROM:    return "catrom";
    case RM_FILTER_MITCHELL:  return "mitchell";
    case RM_FILTER_LANCZOS:   return "lanczos";
    case RM_FILTER_BESSEL:    return "bessel";
    case RM_FILTER_SINC:      return "sinc";
    default:                  return "lanczos";
    }
}

/* ---------------------------------------------------------------------
 * GM 1.3.49 Bessel J1 polynomials (Cephes port)
 * ------------------------------------------------------------------ */
static double gm_j1(double x) {
    static const double Pone[] = {
        0.581199354001606143928050809e+21, -0.6672106568924916298020941484e+20,
        0.2316433580634002297931815435e+19, -0.3588817569910106050743641413e+17,
        0.2908795263834775409737601689e+15, -0.1322983480332126453125473247e+13,
        0.3413234182301700539091292655e+10, -0.4695753530642995859767162166e+7,
        0.270112271089232341485679099e+4
    };
    static const double Qone[] = {
        0.11623987080032122878585294e+22, 0.1185770712190320999837113348e+20,
        0.6092061398917521746105196863e+17, 0.2081661221307607351240184229e+15,
        0.5243710262167649715406728642e+12, 0.1013863514358673989967045588e+10,
        0.1501793594998585505921097578e+7, 0.1606931573481487801970916749e+4,
        1.0
    };
    double p = Pone[8], q = Qone[8];
    for (int i = 7; i >= 0; --i) {
        p = p * x * x + Pone[i];
        q = q * x * x + Qone[i];
    }
    return p / q;
}

static double gm_p1(double x) {
    static const double Pone[] = {
        0.352246649133679798341724373e+5, 0.62758845247161281269005675e+5,
        0.313539631109159574238669888e+5, 0.49854832060594338434500455e+4,
        0.2111529182853962382105718e+3, 0.12571716929145341558495e+1
    };
    static const double Qone[] = {
        0.352246649133679798068390431e+5, 0.626943469593560511888833731e+5,
        0.312404063819041039923015703e+5, 0.4930396490181088979386097e+4,
        0.2030775189134759322293574e+3, 1.0
    };
    const double r = 8.0 / x;
    double p = Pone[5], q = Qone[5];
    for (int i = 4; i >= 0; --i) {
        p = p * r * r + Pone[i];
        q = q * r * r + Qone[i];
    }
    return p / q;
}

static double gm_q1(double x) {
    static const double Pone[] = {
        0.3511751914303552822533318e+3, 0.7210391804904475039280863e+3,
        0.4259873011654442389886993e+3, 0.831898957673850827325226e+2,
        0.45681716295512267064405e+1, 0.3532840052740123642735e-1
    };
    static const double Qone[] = {
        0.74917374171809127714519505e+4, 0.154141773392650970499848051e+5,
        0.91522317015169922705904727e+4, 0.18111867005523513506724158e+4,
        0.1038187585462133728776636e+3, 1.0
    };
    const double r = 8.0 / x;
    double p = Pone[5], q = Qone[5];
    for (int i = 4; i >= 0; --i) {
        p = p * r * r + Pone[i];
        q = q * r * r + Qone[i];
    }
    return p / q;
}

static double gm_bessel1(double x) {
    if (x == 0.0) return 0.0;
    const double p = x;
    if (x < 0.0) x = -x;
    if (x < 8.0) return p * gm_j1(x);
    const double sq2 = 1.0 / sqrt(2.0);
    const double s = sin(x), c = cos(x);
    const double q = sqrt(2.0 / (RM_GM_PI * x)) *
        (gm_p1(x) * (sq2 * (s - c)) - 8.0 / x * gm_q1(x) * (-sq2 * (s + c)));
    return (p < 0.0) ? -q : q;
}

static double gm_support(RM_Filter f) {
    switch (f) {
    case RM_FILTER_POINT:     return 0.0;
    case RM_FILTER_BOX:       return 0.5;
    case RM_FILTER_TRIANGLE:  return 1.0;
    case RM_FILTER_HERMITE:   return 1.0;
    case RM_FILTER_HANNING:   return 1.0;
    case RM_FILTER_HAMMING:   return 1.0;
    case RM_FILTER_BLACKMAN:  return 1.0;
    case RM_FILTER_GAUSSIAN:  return 1.25;
    case RM_FILTER_QUADRATIC: return 1.5;
    case RM_FILTER_CUBIC:     return 2.0;
    case RM_FILTER_CATROM:    return 2.0;
    case RM_FILTER_MITCHELL:  return 2.0;
    case RM_FILTER_LANCZOS:   return 3.0;
    case RM_FILTER_BESSEL:    return 3.2383;
    case RM_FILTER_SINC:      return 4.0;
    default:                  return 3.0;
    }
}

static double gm_filter_eval(RM_Filter f, double x, double sup) {
    switch (f) {
    case RM_FILTER_POINT:
    case RM_FILTER_BOX:
        return (x < -0.5) ? 0.0 : ((x < 0.5) ? 1.0 : 0.0);
    case RM_FILTER_TRIANGLE:
        if (x < -1.0) return 0.0;
        if (x < 0.0)  return 1.0 + x;
        if (x < 1.0)  return 1.0 - x;
        return 0.0;
    case RM_FILTER_HERMITE:
        if (x < -1.0) return 0.0;
        if (x < 0.0)  { double u = -x; return (2.0 * u - 3.0) * u * u + 1.0; }
        if (x < 1.0)  return (2.0 * x - 3.0) * x * x + 1.0;
        return 0.0;
    case RM_FILTER_HANNING:
        return 0.5 + 0.5 * cos(RM_GM_PI * x);
    case RM_FILTER_HAMMING:
        return 0.54 + 0.46 * cos(RM_GM_PI * x);
    case RM_FILTER_BLACKMAN:
        return 0.42 + 0.5 * cos(RM_GM_PI * x) + 0.08 * cos(2.0 * RM_GM_PI * x);
    case RM_FILTER_GAUSSIAN:
        return exp(-2.0 * x * x) * sqrt(2.0 / RM_GM_PI);
    case RM_FILTER_QUADRATIC:
        if (x < -1.5) return 0.0;
        if (x < -0.5) return 0.5 * (x + 1.5) * (x + 1.5);
        if (x <  0.5) return 0.75 - x * x;
        if (x <  1.5) return 0.5 * (x - 1.5) * (x - 1.5);
        return 0.0;
    case RM_FILTER_CUBIC:
        if (x < -2.0) return 0.0;
        if (x < -1.0) { double u = 2.0 + x; return u * u * u / 6.0; }
        if (x <  0.0) return (4.0 + x * x * (-6.0 - 3.0 * x)) / 6.0;
        if (x <  1.0) return (4.0 + x * x * (-6.0 + 3.0 * x)) / 6.0;
        if (x <  2.0) { double u = 2.0 - x; return u * u * u / 6.0; }
        return 0.0;
    case RM_FILTER_CATROM:
        if (x < -2.0) return 0.0;
        if (x < -1.0) return 0.5 * (4.0 + x * (8.0 + x * (5.0 + x)));
        if (x <  0.0) return 0.5 * (2.0 + x * x * (-5.0 - 3.0 * x));
        if (x <  1.0) return 0.5 * (2.0 + x * x * (-5.0 + 3.0 * x));
        if (x <  2.0) return 0.5 * (4.0 + x * (-8.0 + x * (5.0 - x)));
        return 0.0;
    case RM_FILTER_MITCHELL: {
        const double B = 1.0 / 3.0, C = 1.0 / 3.0;
        const double P0 = (6.0 - 2.0 * B) / 6.0;
        const double P2 = (-18.0 + 12.0 * B + 6.0 * C) / 6.0;
        const double P3 = (12.0 - 9.0 * B - 6.0 * C) / 6.0;
        const double Q0 = (8.0 * B + 24.0 * C) / 6.0;
        const double Q1 = (-12.0 * B - 48.0 * C) / 6.0;
        const double Q2 = (6.0 * B + 30.0 * C) / 6.0;
        const double Q3 = (-1.0 * B - 6.0 * C) / 6.0;
        if (x < -2.0) return 0.0;
        if (x < -1.0) return Q0 - x * (Q1 - x * (Q2 - x * Q3));
        if (x <  0.0) return P0 + x * x * (P2 - x * P3);
        if (x <  1.0) return P0 + x * x * (P2 + x * P3);
        if (x <  2.0) return Q0 + x * (Q1 + x * (Q2 + x * Q3));
        return 0.0;
    }
    case RM_FILTER_LANCZOS: {
        if (x < -3.0 || x >= 3.0) return 0.0;
        double a = (x == 0.0) ? 1.0 : sin(RM_GM_PI * x) / (RM_GM_PI * x);
        double x3 = x / 3.0;
        double b = (x3 == 0.0) ? 1.0 : sin(RM_GM_PI * x3) / (RM_GM_PI * x3);
        return a * b;
    }
    case RM_FILTER_BESSEL: {
        double bm = 0.42 + 0.5 * cos(RM_GM_PI * (x / sup)) + 0.08 * cos(2.0 * RM_GM_PI * (x / sup));
        double bs = (x == 0.0) ? (RM_GM_PI / 4.0) : (gm_bessel1(RM_GM_PI * x) / (2.0 * x));
        return bm * bs;
    }
    case RM_FILTER_SINC: {
        double bm = 0.42 + 0.5 * cos(RM_GM_PI * (x / sup)) + 0.08 * cos(2.0 * RM_GM_PI * (x / sup));
        double sc = (x == 0.0) ? 1.0 : sin(RM_GM_PI * x) / (RM_GM_PI * x);
        return bm * sc;
    }
    default:
        return 0.0;
    }
}

typedef struct {
    int32_t* starts;
    int32_t* counts;
    float*   weights;
    size_t   max_taps;
    bool     arena_backed;
} TapTable;

static void tap_table_free(TapTable* tt) {
    if (!tt->arena_backed) {
        free(tt->starts);
        free(tt->counts);
        free(tt->weights);
    }
    memset(tt, 0, sizeof(*tt));
}

static RM_Status build_tap_table(TapTable* tt, uint32_t dst_len, uint32_t src_len,
                                 RM_Filter filter, RCRE_Arena* arena) {
    const double f = (double)dst_len / (double)src_len;
    const double invf = 1.0 / f;
    const double s_pre = (invf > 1.0) ? invf : 1.0;
    const double fsup = gm_support(filter);
    double support = s_pre * fsup;
    double scale;
    if (support <= 0.5) {
        support = 0.5 + RM_GM_EPS;
        scale = 1.0;
    } else {
        scale = 1.0 / s_pre;
    }
    const size_t max_taps = (size_t)ceil(2.0 * support + 2.0);
    if (max_taps < 1) return RM_ERR_ARG;

    memset(tt, 0, sizeof(*tt));
    tt->max_taps = max_taps;
    tt->arena_backed = (arena != nullptr);
    size_t i_bytes = (size_t)dst_len * sizeof(int32_t);
    size_t w_bytes = (size_t)dst_len * max_taps * sizeof(float);

    if (arena) {
        tt->starts  = (int32_t*)rcre_arena_alloc(arena, i_bytes, 16);
        tt->counts  = (int32_t*)rcre_arena_alloc(arena, i_bytes, 16);
        tt->weights = (float*)rcre_arena_alloc(arena, w_bytes, 16);
    } else {
        tt->starts  = (int32_t*)malloc(i_bytes);
        tt->counts  = (int32_t*)malloc(i_bytes);
        tt->weights = (float*)malloc(w_bytes);
    }
    if (!tt->starts || !tt->counts || !tt->weights) {
        tap_table_free(tt);
        return RM_ERR_MEMORY;
    }

    for (uint32_t x = 0; x < dst_len; ++x) {
        const double center = ((double)x + 0.5) * invf;
        long start = (long)(center - support + 0.5);
        long stop  = (long)(center + support + 0.5);
        if (start < 0) start = 0;
        if (stop > (long)src_len) stop = (long)src_len;
        long nt = stop - start;
        if (nt <= 0) {
            start = (long)center;
            if (start < 0) start = 0;
            if (start >= (long)src_len) start = (long)src_len - 1;
            tt->starts[x] = (int32_t)start;
            tt->counts[x] = 1;
            tt->weights[(size_t)x * max_taps] = 1.0f;
            continue;
        }
        tt->starts[x] = (int32_t)start;
        tt->counts[x] = (int32_t)nt;
        float* wg = tt->weights + (size_t)x * max_taps;
        double density = 0.0;
        double tmp_w[512];
        double* dw = (nt <= 512) ? tmp_w : (double*)malloc((size_t)nt * sizeof(double));
        if (!dw) {
            tap_table_free(tt);
            return RM_ERR_MEMORY;
        }
        for (long i = 0; i < nt; ++i) {
            double p = scale * ((double)(start + i) + 0.5 - center);
            dw[i] = gm_filter_eval(filter, p, fsup);
            density += dw[i];
        }
        if (density != 0.0 && density != 1.0) {
            double inv_d = 1.0 / density;
            for (long i = 0; i < nt; ++i) wg[i] = (float)(dw[i] * inv_d);
        } else {
            for (long i = 0; i < nt; ++i) wg[i] = (float)dw[i];
        }
        if (dw != tmp_w) free(dw);
    }
    return RM_OK;
}

typedef struct {
    const float*    src;
    float*          dst;
    uint32_t        src_w, src_h;
    uint32_t        dst_w, dst_h;
    const TapTable* tt;
} ResizeCtx;

static void resize_h_task(void* arg, size_t y) {
    ResizeCtx* c = (ResizeCtx*)arg;
    const float* srow = c->src + y * (size_t)c->src_w * 4U;
    float* drow       = c->dst + y * (size_t)c->dst_w * 4U;
    rm_simd_resample_h_row(drow, srow, c->dst_w, (int32_t)c->src_w,
                           c->tt->starts, c->tt->counts, c->tt->weights, c->tt->max_taps);
}

static void resize_v_task(void* arg, size_t y) {
    ResizeCtx* c = (ResizeCtx*)arg;
    float* drow = c->dst + y * (size_t)c->dst_w * 4U;
    rm_simd_resample_v_row(drow, c->src, c->dst_w, c->src_h,
                           c->tt->starts[y], c->tt->counts[y],
                           c->tt->weights + y * c->tt->max_taps);
}

RM_Status rm_op_resize(const RM_Image* src, RM_Image* dst,
                       uint32_t dst_w, uint32_t dst_h,
                       RM_Filter filter, RCRE_Arena* arena,
                       RCRE_ThreadPool* pool) {
    if (!src || !src->data || !dst || dst_w == 0 || dst_h == 0) return RM_ERR_ARG;

    if (src->w == dst_w && src->h == dst_h) {
        return (dst == src) ? RM_OK : rm_image_clone(src, dst);
    }

    TapTable th = {0}, tv = {0};
    RM_Status st = build_tap_table(&th, dst_w, src->w, filter, arena);
    if (st != RM_OK) return st;
    st = build_tap_table(&tv, dst_h, src->h, filter, arena);
    if (st != RM_OK) { tap_table_free(&th); return st; }

    /* GM 1.3.49 pass ordering heuristic (minimizes intermediate pixels) */
    const uint64_t cost_h_first = (uint64_t)dst_w * ((uint64_t)src->h + dst_h);
    const uint64_t cost_v_first = (uint64_t)dst_h * ((uint64_t)src->w + dst_w);
    const bool h_first = (cost_h_first >= cost_v_first);

    RM_Image mid, out_tmp;
    bool in_place = (dst == src);
    RM_Image* out = in_place ? &out_tmp : dst;

    st = rm_image_create(out, dst_w, dst_h, src->channels, src->bit_depth);
    if (st != RM_OK) { tap_table_free(&th); tap_table_free(&tv); return st; }
    out->colorspace = src->colorspace;

    if (h_first) {
        st = rm_image_create(&mid, dst_w, src->h, src->channels, src->bit_depth);
        if (st != RM_OK) {
            rm_image_destroy(out); tap_table_free(&th); tap_table_free(&tv); return st;
        }
        ResizeCtx ch = { .src = src->data, .dst = mid.data, .src_w = src->w, .src_h = src->h,
                         .dst_w = dst_w, .dst_h = src->h, .tt = &th };
        rm_parallel_for(pool, src->h, resize_h_task, &ch);
        ResizeCtx cv = { .src = mid.data, .dst = out->data, .src_w = dst_w, .src_h = src->h,
                         .dst_w = dst_w, .dst_h = dst_h, .tt = &tv };
        rm_parallel_for(pool, dst_h, resize_v_task, &cv);
        rm_image_destroy(&mid);
    } else {
        st = rm_image_create(&mid, src->w, dst_h, src->channels, src->bit_depth);
        if (st != RM_OK) {
            rm_image_destroy(out); tap_table_free(&th); tap_table_free(&tv); return st;
        }
        ResizeCtx cv = { .src = src->data, .dst = mid.data, .src_w = src->w, .src_h = src->h,
                         .dst_w = src->w, .dst_h = dst_h, .tt = &tv };
        rm_parallel_for(pool, dst_h, resize_v_task, &cv);
        ResizeCtx ch = { .src = mid.data, .dst = out->data, .src_w = src->w, .src_h = dst_h,
                         .dst_w = dst_w, .dst_h = dst_h, .tt = &th };
        rm_parallel_for(pool, dst_h, resize_h_task, &ch);
        rm_image_destroy(&mid);
    }

    tap_table_free(&th);
    tap_table_free(&tv);
    if (in_place) {
        rm_image_destroy(dst);
        *dst = out_tmp;
    }
    return RM_OK;
}

RM_Status rm_op_crop(const RM_Image* src, RM_Image* dst,
                     uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (!src || !src->data || !dst || w == 0 || h == 0) return RM_ERR_ARG;
    if (x >= src->w || y >= src->h) return RM_ERR_ARG;
    if (x + w > src->w) w = src->w - x;
    if (y + h > src->h) h = src->h - y;

    RM_Image tmp;
    bool in_place = (dst == src);
    RM_Image* out = in_place ? &tmp : dst;
    RM_Status st = rm_image_create(out, w, h, src->channels, src->bit_depth);
    if (st != RM_OK) return st;
    out->colorspace = src->colorspace;

    for (uint32_t row = 0; row < h; ++row) {
        memcpy(out->data + (size_t)row * w * 4U,
               src->data + ((size_t)(y + row) * src->w + x) * 4U,
               (size_t)w * 4U * sizeof(float));
    }
    if (in_place) { rm_image_destroy(dst); *dst = tmp; }
    return RM_OK;
}

RM_Status rm_op_flip(const RM_Image* src, RM_Image* dst) {
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    RM_Image tmp;
    bool in_place = (dst == src);
    RM_Image* out = in_place ? &tmp : dst;
    RM_Status st = rm_image_create(out, src->w, src->h, src->channels, src->bit_depth);
    if (st != RM_OK) return st;
    out->colorspace = src->colorspace;
    const size_t row_bytes = (size_t)src->w * 4U * sizeof(float);
    for (uint32_t y = 0; y < src->h; ++y) {
        memcpy(out->data + (size_t)y * src->w * 4U,
               src->data + (size_t)(src->h - 1U - y) * src->w * 4U,
               row_bytes);
    }
    if (in_place) { rm_image_destroy(dst); *dst = tmp; }
    return RM_OK;
}

RM_Status rm_op_flop(const RM_Image* src, RM_Image* dst) {
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    RM_Image tmp;
    bool in_place = (dst == src);
    RM_Image* out = in_place ? &tmp : dst;
    RM_Status st = rm_image_create(out, src->w, src->h, src->channels, src->bit_depth);
    if (st != RM_OK) return st;
    out->colorspace = src->colorspace;
    for (uint32_t y = 0; y < src->h; ++y) {
        const float* srow = src->data + (size_t)y * src->w * 4U;
        float* drow       = out->data + (size_t)y * src->w * 4U;
        for (uint32_t x = 0; x < src->w; ++x) {
            memcpy(drow + (size_t)x * 4U, srow + (size_t)(src->w - 1U - x) * 4U, 4U * sizeof(float));
        }
    }
    if (in_place) { rm_image_destroy(dst); *dst = tmp; }
    return RM_OK;
}

RM_Status rm_op_rotate90(const RM_Image* src, RM_Image* dst, int degrees_cw) {
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    int norm = ((degrees_cw % 360) + 360) % 360;
    if (norm != 0 && norm != 90 && norm != 180 && norm != 270) return RM_ERR_ARG;
    if (norm == 0) return (dst == src) ? RM_OK : rm_image_clone(src, dst);

    uint32_t dw = (norm == 180) ? src->w : src->h;
    uint32_t dh = (norm == 180) ? src->h : src->w;
    RM_Image tmp;
    bool in_place = (dst == src);
    RM_Image* out = in_place ? &tmp : dst;
    RM_Status st = rm_image_create(out, dw, dh, src->channels, src->bit_depth);
    if (st != RM_OK) return st;
    out->colorspace = src->colorspace;

    for (uint32_t y = 0; y < src->h; ++y) {
        for (uint32_t x = 0; x < src->w; ++x) {
            uint32_t dx, dy;
            if (norm == 90)       { dx = src->h - 1U - y; dy = x; }
            else if (norm == 180) { dx = src->w - 1U - x; dy = src->h - 1U - y; }
            else                  { dx = y;               dy = src->w - 1U - x; }
            memcpy(out->data + ((size_t)dy * dw + dx) * 4U,
                   src->data + ((size_t)y * src->w + x) * 4U,
                   4U * sizeof(float));
        }
    }
    if (in_place) { rm_image_destroy(dst); *dst = tmp; }
    return RM_OK;
}

typedef struct {
    const float* src;
    float*       dst;
    uint32_t     sw, sh, dw, dh;
    double       cx_s, cy_s, cx_d, cy_d, c, s;
    float        bg[4];
} RotCtx;

static void rot_task(void* arg, size_t y) {
    RotCtx* r = (RotCtx*)arg;
    float* drow = r->dst + y * (size_t)r->dw * 4U;
    double dy = (double)y - r->cy_d;
    for (uint32_t x = 0; x < r->dw; ++x) {
        double dx = (double)x - r->cx_d;
        double sx = r->cx_s + dx * r->c + dy * r->s;
        double sy = r->cy_s - dx * r->s + dy * r->c;
        if (sx < 0.0 || sy < 0.0 || sx > (double)(r->sw - 1U) || sy > (double)(r->sh - 1U)) {
            memcpy(drow + (size_t)x * 4U, r->bg, 4U * sizeof(float));
            continue;
        }
        uint32_t x0 = (uint32_t)floor(sx), y0 = (uint32_t)floor(sy);
        uint32_t x1 = (x0 + 1U < r->sw) ? (x0 + 1U) : x0;
        uint32_t y1 = (y0 + 1U < r->sh) ? (y0 + 1U) : y0;
        float fx = (float)(sx - x0), fy = (float)(sy - y0);
        const float* p00 = r->src + ((size_t)y0 * r->sw + x0) * 4U;
        const float* p10 = r->src + ((size_t)y0 * r->sw + x1) * 4U;
        const float* p01 = r->src + ((size_t)y1 * r->sw + x0) * 4U;
        const float* p11 = r->src + ((size_t)y1 * r->sw + x1) * 4U;
        for (int ch = 0; ch < 4; ++ch) {
            float top = p00[ch] * (1.0f - fx) + p10[ch] * fx;
            float bot = p01[ch] * (1.0f - fx) + p11[ch] * fx;
            drow[(size_t)x * 4U + ch] = clamp01f(top * (1.0f - fy) + bot * fy);
        }
    }
}

RM_Status rm_op_rotate(const RM_Image* src, RM_Image* dst,
                       double degrees_cw, const float bg_rgba[4],
                       RCRE_ThreadPool* pool) {
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    double norm = fmod(fmod(degrees_cw, 360.0) + 360.0, 360.0);
    if (fabs(norm - 0.0)   < 1e-6) return rm_op_rotate90(src, dst, 0);
    if (fabs(norm - 90.0)  < 1e-6) return rm_op_rotate90(src, dst, 90);
    if (fabs(norm - 180.0) < 1e-6) return rm_op_rotate90(src, dst, 180);
    if (fabs(norm - 270.0) < 1e-6) return rm_op_rotate90(src, dst, 270);

    double rad = norm * RM_GM_PI / 180.0;
    double c = cos(rad), s = sin(rad);
    uint32_t dw = (uint32_t)ceil(fabs((double)src->w * c) + fabs((double)src->h * s));
    uint32_t dh = (uint32_t)ceil(fabs((double)src->w * s) + fabs((double)src->h * c));
    if (dw == 0) dw = 1;
    if (dh == 0) dh = 1;

    RM_Image tmp;
    bool in_place = (dst == src);
    RM_Image* out = in_place ? &tmp : dst;
    RM_Status st = rm_image_create(out, dw, dh, 4, src->bit_depth);
    if (st != RM_OK) return st;
    out->colorspace = src->colorspace;

    RotCtx ctx = {
        .src = src->data, .dst = out->data,
        .sw = src->w, .sh = src->h, .dw = dw, .dh = dh,
        .cx_s = 0.5 * (double)(src->w - 1U), .cy_s = 0.5 * (double)(src->h - 1U),
        .cx_d = 0.5 * (double)(dw - 1U),     .cy_d = 0.5 * (double)(dh - 1U),
        .c = c, .s = s
    };
    if (bg_rgba) memcpy(ctx.bg, bg_rgba, 4 * sizeof(float));
    else { ctx.bg[0] = ctx.bg[1] = ctx.bg[2] = 0.0f; ctx.bg[3] = 0.0f; }

    rm_parallel_for(pool, dh, rot_task, &ctx);
    if (in_place) { rm_image_destroy(dst); *dst = tmp; }
    return RM_OK;
}

static bool px_close(const float* a, const float* b, float tol) {
    return fabsf(a[0] - b[0]) <= tol && fabsf(a[1] - b[1]) <= tol &&
           fabsf(a[2] - b[2]) <= tol && fabsf(a[3] - b[3]) <= tol;
}

RM_Status rm_op_trim(const RM_Image* src, RM_Image* dst, float tolerance) {
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    const float* ref = src->data;
    uint32_t x0 = src->w, x1 = 0, y0 = src->h, y1 = 0;
    for (uint32_t y = 0; y < src->h; ++y) {
        for (uint32_t x = 0; x < src->w; ++x) {
            if (!px_close(src->data + ((size_t)y * src->w + x) * 4U, ref, tolerance)) {
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
        }
    }
    if (x0 > x1 || y0 > y1) return (dst == src) ? RM_OK : rm_image_clone(src, dst);
    return rm_op_crop(src, dst, x0, y0, x1 - x0 + 1U, y1 - y0 + 1U);
}

RM_Status rm_op_extent(const RM_Image* src, RM_Image* dst,
                       uint32_t new_w, uint32_t new_h, const float bg_rgba[4]) {
    if (!src || !src->data || !dst || new_w == 0 || new_h == 0) return RM_ERR_ARG;
    float bg[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (bg_rgba) memcpy(bg, bg_rgba, sizeof(bg));

    RM_Image tmp;
    bool in_place = (dst == src);
    RM_Image* out = in_place ? &tmp : dst;
    RM_Status st = rm_image_create(out, new_w, new_h, src->channels, src->bit_depth);
    if (st != RM_OK) return st;
    out->colorspace = src->colorspace;

    size_t npx = (size_t)new_w * new_h;
    for (size_t i = 0; i < npx; ++i) memcpy(out->data + i * 4U, bg, sizeof(bg));

    int32_t ox = ((int32_t)new_w - (int32_t)src->w) / 2;
    int32_t oy = ((int32_t)new_h - (int32_t)src->h) / 2;
    for (uint32_t y = 0; y < src->h; ++y) {
        int32_t dy = (int32_t)y + oy;
        if (dy < 0 || dy >= (int32_t)new_h) continue;
        for (uint32_t x = 0; x < src->w; ++x) {
            int32_t dx = (int32_t)x + ox;
            if (dx < 0 || dx >= (int32_t)new_w) continue;
            memcpy(out->data + ((size_t)dy * new_w + (size_t)dx) * 4U,
                   src->data + ((size_t)y * src->w + x) * 4U, 4U * sizeof(float));
        }
    }
    if (in_place) { rm_image_destroy(dst); *dst = tmp; }
    return RM_OK;
}

RM_Status rm_op_border(const RM_Image* src, RM_Image* dst,
                       uint32_t pad_x, uint32_t pad_y, const float color_rgba[4]) {
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    return rm_op_extent(src, dst, src->w + 2U * pad_x, src->h + 2U * pad_y, color_rgba);
}

RM_Status rm_op_flatten(const RM_Image* src, RM_Image* dst, const float bg_rgba[4]) {
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    float bg[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (bg_rgba) memcpy(bg, bg_rgba, sizeof(bg));

    RM_Status st = (dst == src) ? RM_OK : rm_image_clone(src, dst);
    if (st != RM_OK) return st;
    size_t npx = (size_t)dst->w * dst->h;
    for (size_t i = 0; i < npx; ++i) {
        float* p = dst->data + i * 4U;
        float a = clamp01f(p[3]);
        p[0] = clamp01f(p[0] * a + bg[0] * (1.0f - a));
        p[1] = clamp01f(p[1] * a + bg[1] * (1.0f - a));
        p[2] = clamp01f(p[2] * a + bg[2] * (1.0f - a));
        p[3] = 1.0f;
    }
    return RM_OK;
}

RM_Status rm_op_composite(const RM_Image* base, const RM_Image* over,
                          RM_Image* dst, int32_t off_x, int32_t off_y,
                          RM_CompositeOp op, float opacity) {
    if (!base || !base->data || !over || !over->data || !dst) return RM_ERR_ARG;
    opacity = clamp01f(opacity);
    RM_Status st = (dst == base) ? RM_OK : rm_image_clone(base, dst);
    if (st != RM_OK) return st;

    for (uint32_t y = 0; y < over->h; ++y) {
        int32_t dy = (int32_t)y + off_y;
        if (dy < 0 || dy >= (int32_t)dst->h) continue;
        for (uint32_t x = 0; x < over->w; ++x) {
            int32_t dx = (int32_t)x + off_x;
            if (dx < 0 || dx >= (int32_t)dst->w) continue;
            const float* sp = over->data + ((size_t)y * over->w + x) * 4U;
            float* dp       = dst->data  + ((size_t)dy * dst->w + (size_t)dx) * 4U;
            float sa = clamp01f(sp[3] * opacity);
            float da = clamp01f(dp[3]);
            float out_a = sa + da * (1.0f - sa);
            for (int ch = 0; ch < 3; ++ch) {
                float b = dp[ch], f = sp[ch], blended = f;
                if (op == RM_COMP_MULTIPLY)    blended = b * f;
                else if (op == RM_COMP_SCREEN) blended = 1.0f - (1.0f - b) * (1.0f - f);
                else if (op == RM_COMP_ADD)    blended = clamp01f(b + f);
                dp[ch] = clamp01f(blended * sa + b * (1.0f - sa));
            }
            dp[3] = out_a;
        }
    }
    return RM_OK;
}

RM_Status rm_op_append(const RM_Image* imgs, size_t count,
                       RM_Image* dst, bool vertical, const float bg_rgba[4]) {
    if (!imgs || count == 0 || !dst) return RM_ERR_ARG;
    uint32_t total_w = 0, total_h = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!imgs[i].data) return RM_ERR_ARG;
        if (vertical) {
            if (imgs[i].w > total_w) total_w = imgs[i].w;
            total_h += imgs[i].h;
        } else {
            total_w += imgs[i].w;
            if (imgs[i].h > total_h) total_h = imgs[i].h;
        }
    }
    float bg[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (bg_rgba) memcpy(bg, bg_rgba, sizeof(bg));

    RM_Status st = rm_image_create(dst, total_w, total_h, 4, 8);
    if (st != RM_OK) return st;
    size_t npx = (size_t)total_w * total_h;
    for (size_t i = 0; i < npx; ++i) memcpy(dst->data + i * 4U, bg, sizeof(bg));

    uint32_t cur_x = 0, cur_y = 0;
    for (size_t i = 0; i < count; ++i) {
        for (uint32_t y = 0; y < imgs[i].h; ++y) {
            memcpy(dst->data + ((size_t)(cur_y + y) * total_w + cur_x) * 4U,
                   imgs[i].data + (size_t)y * imgs[i].w * 4U,
                   (size_t)imgs[i].w * 4U * sizeof(float));
        }
        if (vertical) cur_y += imgs[i].h;
        else          cur_x += imgs[i].w;
    }
    return RM_OK;
}

RM_Status rm_op_montage(const RM_Image* imgs, size_t count,
                        RM_Image* dst, uint32_t cols,
                        uint32_t tile_w, uint32_t tile_h,
                        uint32_t gap, const float bg_rgba[4],
                        RM_Filter filter, RCRE_ThreadPool* pool) {
    if (!imgs || count == 0 || !dst || tile_w == 0 || tile_h == 0) return RM_ERR_ARG;
    if (cols == 0) cols = (uint32_t)ceil(sqrt((double)count));
    uint32_t rows = (uint32_t)((count + cols - 1U) / cols);
    uint32_t out_w = cols * tile_w + (cols + 1U) * gap;
    uint32_t out_h = rows * tile_h + (rows + 1U) * gap;

    float bg[4] = {0.07f, 0.08f, 0.11f, 1.0f};
    if (bg_rgba) memcpy(bg, bg_rgba, sizeof(bg));

    RM_Status st = rm_image_create(dst, out_w, out_h, 4, 8);
    if (st != RM_OK) return st;
    size_t npx = (size_t)out_w * out_h;
    for (size_t i = 0; i < npx; ++i) memcpy(dst->data + i * 4U, bg, sizeof(bg));

    for (size_t i = 0; i < count; ++i) {
        if (!imgs[i].data) continue;
        RM_Image tile;
        st = rm_op_resize(&imgs[i], &tile, tile_w, tile_h, filter, nullptr, pool);
        if (st != RM_OK) { rm_image_destroy(dst); return st; }
        uint32_t col = (uint32_t)(i % cols);
        uint32_t row = (uint32_t)(i / cols);
        uint32_t ox = gap + col * (tile_w + gap);
        uint32_t oy = gap + row * (tile_h + gap);
        for (uint32_t y = 0; y < tile_h; ++y) {
            memcpy(dst->data + ((size_t)(oy + y) * out_w + ox) * 4U,
                   tile.data + (size_t)y * tile_w * 4U,
                   (size_t)tile_w * 4U * sizeof(float));
        }
        rm_image_destroy(&tile);
    }
    return RM_OK;
}
