/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file denoise.c
 * @brief Phase R1: Integral-Image (SAT) Non-Local Means & 2-Stage BM3D/CBM3D
 */

#include "rcre_recon.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ========================================================================= */
/* Internal Helpers (unique prefix: recon_denoise_)                          */
/* ========================================================================= */

static inline ptrdiff_t recon_denoise_reflect(ptrdiff_t idx, ptrdiff_t n) {
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx - 1;
        if (idx >= n) idx = 2 * n - idx - 1;
    }
    return idx;
}

/* ========================================================================= */
/* 1. Integral-Image (SAT) Accelerated Non-Local Means (Bit-Identical MT)    */
/* ========================================================================= */

typedef struct {
    const float*  in;
    const double* sat;       /* [(H + 2*p + 1) * (W + 2*p + 1)]              */
    double*       acc_num;   /* [C * H * W]                                  */
    double*       acc_den;   /* [H * W]                                      */
    size_t        channels;
    size_t        h;
    size_t        w;
    size_t        p;         /* patch_rad                                    */
    size_t        sat_w;     /* W + 2*p + 1                                  */
    ptrdiff_t     dy;
    ptrdiff_t     dx;
    double        inv_patch_elems;
    double        bias_2sig2;
    double        inv_h2;
} ReconNLMPassCtx;

static void recon_denoise_nlm_row_task(void* arg, size_t y) {
    ReconNLMPassCtx* ctx = (ReconNLMPassCtx*)arg;
    size_t H = ctx->h, W = ctx->w, C = ctx->channels, p = ctx->p;
    size_t sw = ctx->sat_w;
    size_t hw = H * W;
    size_t k = 2 * p + 1;
    size_t sy = (size_t)recon_denoise_reflect((ptrdiff_t)y + ctx->dy, (ptrdiff_t)H);

    const double* row_top = ctx->sat + y * sw;
    const double* row_bot = ctx->sat + (y + k) * sw;
    double* den_row = ctx->acc_den + y * W;

    for (size_t x = 0; x < W; ++x) {
        double patch_sum = row_bot[x + k] - row_top[x + k] - row_bot[x] + row_top[x];
        double mse = patch_sum * ctx->inv_patch_elems;
        double adj = mse - ctx->bias_2sig2;
        if (adj < 0.0) adj = 0.0;
        double wgt = exp(-adj * ctx->inv_h2);
        den_row[x] += wgt;
        size_t sx = (size_t)recon_denoise_reflect((ptrdiff_t)x + ctx->dx, (ptrdiff_t)W);
        for (size_t c = 0; c < C; ++c) {
            ctx->acc_num[c * hw + y * W + x] += wgt * (double)ctx->in[c * hw + sy * W + sx];
        }
    }
}

bool rcre_recon_denoise_nlm(
    RCRE_Arena* scratch,
    const float* in,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    const RCRE_ReconNLMConfig* cfg_in
) {
    if (!scratch || !in || !out || channels == 0 || height == 0 || width == 0) return false;

    RCRE_ReconNLMConfig cfg = {
        .patch_rad = 2,
        .search_rad = 7,
        .h = 0.08f,
        .sigma = 0.0f,
        .pool = nullptr
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.h <= 1e-6f) cfg.h = 0.05f;

    size_t p = cfg.patch_rad;
    size_t s = cfg.search_rad;
    size_t hw = height * width;
    size_t pad_h = height + 2 * p;
    size_t pad_w = width + 2 * p;
    size_t sat_h = pad_h + 1;
    size_t sat_w = pad_w + 1;

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    double* sat = (double*)rcre_arena_alloc(scratch, sat_h * sat_w * sizeof(double), 64);
    double* acc_num = (double*)rcre_arena_alloc(scratch, channels * hw * sizeof(double), 64);
    double* acc_den = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    if (!sat || !acc_num || !acc_den) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    memset(acc_num, 0, channels * hw * sizeof(double));
    memset(acc_den, 0, hw * sizeof(double));

    double patch_elems = (double)((2 * p + 1) * (2 * p + 1) * channels);
    ReconNLMPassCtx pass = {
        .in = in,
        .sat = sat,
        .acc_num = acc_num,
        .acc_den = acc_den,
        .channels = channels,
        .h = height,
        .w = width,
        .p = p,
        .sat_w = sat_w,
        .dy = 0,
        .dx = 0,
        .inv_patch_elems = 1.0 / patch_elems,
        .bias_2sig2 = 2.0 * (double)cfg.sigma * (double)cfg.sigma,
        .inv_h2 = 1.0 / ((double)cfg.h * (double)cfg.h)
    };

    /* Iterate displacements in fixed deterministic order; parallelize across output rows */
    for (ptrdiff_t dy = -(ptrdiff_t)s; dy <= (ptrdiff_t)s; ++dy) {
        for (ptrdiff_t dx = -(ptrdiff_t)s; dx <= (ptrdiff_t)s; ++dx) {
            /* Build 2D SAT of squared pixel differences for displacement (dy, dx) */
            memset(sat, 0, sat_w * sizeof(double));
            for (size_t py = 0; py < pad_h; ++py) {
                ptrdiff_t iy = (ptrdiff_t)py - (ptrdiff_t)p;
                size_t y0 = (size_t)recon_denoise_reflect(iy, (ptrdiff_t)height);
                size_t y1 = (size_t)recon_denoise_reflect(iy + dy, (ptrdiff_t)height);
                double* s_cur = sat + (py + 1) * sat_w;
                const double* s_prev = sat + py * sat_w;
                s_cur[0] = 0.0;
                double row_sum = 0.0;
                for (size_t px = 0; px < pad_w; ++px) {
                    ptrdiff_t ix = (ptrdiff_t)px - (ptrdiff_t)p;
                    size_t x0 = (size_t)recon_denoise_reflect(ix, (ptrdiff_t)width);
                    size_t x1 = (size_t)recon_denoise_reflect(ix + dx, (ptrdiff_t)width);
                    double d2 = 0.0;
                    for (size_t c = 0; c < channels; ++c) {
                        double d = (double)in[c * hw + y0 * width + x0] -
                                   (double)in[c * hw + y1 * width + x1];
                        d2 += d * d;
                    }
                    row_sum += d2;
                    s_cur[px + 1] = s_prev[px + 1] + row_sum;
                }
            }

            pass.dy = dy;
            pass.dx = dx;
            if (cfg.pool) {
                rcre_threadpool_parallel_for(cfg.pool, height, recon_denoise_nlm_row_task, &pass);
            } else {
                for (size_t y = 0; y < height; ++y) {
                    recon_denoise_nlm_row_task(&pass, y);
                }
            }
        }
    }

    for (size_t c = 0; c < channels; ++c) {
        for (size_t i = 0; i < hw; ++i) {
            double d = acc_den[i] > 1e-12 ? acc_den[i] : 1.0;
            out[c * hw + i] = (float)(acc_num[c * hw + i] / d);
        }
    }

    rcre_arena_temp_end(tmp);
    return true;
}

/* ========================================================================= */
/* 2. 2-Stage BM3D / CBM3D Collaborative Filtering (Dabov et al., 2007)      */
/* ========================================================================= */

#define RECON_BM3D_MAX_N1 8
#define RECON_BM3D_MAX_N2 16

typedef struct {
    size_t y;
    size_t x;
    double dist;
} ReconBM3DMatch;

static void recon_denoise_build_dct_mat(double* C, size_t n) {
    double s0 = sqrt(1.0 / (double)n);
    double sk = sqrt(2.0 / (double)n);
    for (size_t k = 0; k < n; ++k) {
        double scale = (k == 0) ? s0 : sk;
        for (size_t i = 0; i < n; ++i) {
            C[k * n + i] = scale * cos(M_PI * (2.0 * (double)i + 1.0) * (double)k / (2.0 * (double)n));
        }
    }
}

static void recon_denoise_dct2d_fwd(const double* C, const double* in, double* out, size_t n) {
    double tmp[RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    /* tmp = C * in */
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (size_t k = 0; k < n; ++k) acc += C[r * n + k] * in[k * n + c];
            tmp[r * n + c] = acc;
        }
    }
    /* out = tmp * C^T */
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (size_t k = 0; k < n; ++k) acc += tmp[r * n + k] * C[c * n + k];
            out[r * n + c] = acc;
        }
    }
}

static void recon_denoise_dct2d_inv(const double* C, const double* in, double* out, size_t n) {
    double tmp[RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    /* tmp = C^T * in */
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (size_t k = 0; k < n; ++k) acc += C[k * n + r] * in[k * n + c];
            tmp[r * n + c] = acc;
        }
    }
    /* out = tmp * C */
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (size_t k = 0; k < n; ++k) acc += tmp[r * n + k] * C[k * n + c];
            out[r * n + c] = acc;
        }
    }
}

/** Orthonormal 1D Walsh-Hadamard Transform (self-inverse!) for power-of-2 m <= 16 */
static void recon_denoise_wht1d_ortho(double* v, size_t m) {
    if (m <= 1) return;
    for (size_t len = 1; len < m; len <<= 1) {
        for (size_t i = 0; i < m; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    double inv_sqrt = 1.0 / sqrt((double)m);
    for (size_t i = 0; i < m; ++i) v[i] *= inv_sqrt;
}

static double recon_denoise_bessel_i0(double x) {
    double sum = 1.0;
    double term = 1.0;
    double half_x = 0.5 * x;
    for (int k = 1; k <= 16; ++k) {
        term *= (half_x / (double)k) * (half_x / (double)k);
        sum += term;
    }
    return sum;
}

static void recon_denoise_build_kaiser2d(double* win, size_t n, double beta) {
    double w1d[RECON_BM3D_MAX_N1];
    double denom = recon_denoise_bessel_i0(beta);
    for (size_t i = 0; i < n; ++i) {
        double t = (n > 1) ? (2.0 * (double)i / (double)(n - 1) - 1.0) : 0.0;
        double arg = 1.0 - t * t;
        w1d[i] = recon_denoise_bessel_i0(beta * sqrt(arg > 0.0 ? arg : 0.0)) / denom;
    }
    for (size_t y = 0; y < n; ++y) {
        for (size_t x = 0; x < n; ++x) {
            win[y * n + x] = w1d[y] * w1d[x];
        }
    }
}

static size_t recon_denoise_floor_pow2(size_t n) {
    size_t p = 1;
    while ((p << 1) <= n) p <<= 1;
    return p;
}

static size_t recon_denoise_find_matches(
    const float* ref_plane,
    size_t h,
    size_t w,
    size_t ry,
    size_t rx,
    size_t n1,
    size_t search_rad,
    size_t max_group,
    double tau_match,
    ReconBM3DMatch* out_matches
) {
    size_t max_y = h - n1;
    size_t max_x = w - n1;
    size_t y0 = (ry > search_rad) ? (ry - search_rad) : 0;
    size_t y1 = (ry + search_rad < max_y) ? (ry + search_rad) : max_y;
    size_t x0 = (rx > search_rad) ? (rx - search_rad) : 0;
    size_t x1 = (rx + search_rad < max_x) ? (rx + search_rad) : max_x;

    size_t count = 0;
    double inv_n1_sq = 1.0 / (double)(n1 * n1);

    /* Reference patch is always match 0 with distance 0 */
    out_matches[count++] = (ReconBM3DMatch){ .y = ry, .x = rx, .dist = 0.0 };

    for (size_t cy = y0; cy <= y1; ++cy) {
        for (size_t cx = x0; cx <= x1; ++cx) {
            if (cy == ry && cx == rx) continue;
            double d2 = 0.0;
            for (size_t py = 0; py < n1; ++py) {
                const float* rp = ref_plane + (ry + py) * w + rx;
                const float* cp = ref_plane + (cy + py) * w + cx;
                for (size_t px = 0; px < n1; ++px) {
                    double d = (double)rp[px] - (double)cp[px];
                    d2 += d * d;
                }
            }
            double mse = d2 * inv_n1_sq;
            if (mse > tau_match) continue;

            if (count < max_group) {
                /* Insertion sort by ascending distance */
                size_t pos = count++;
                while (pos > 1 && out_matches[pos - 1].dist > mse) {
                    out_matches[pos] = out_matches[pos - 1];
                    pos--;
                }
                out_matches[pos] = (ReconBM3DMatch){ .y = cy, .x = cx, .dist = mse };
            } else if (mse < out_matches[max_group - 1].dist) {
                size_t pos = max_group - 1;
                while (pos > 1 && out_matches[pos - 1].dist > mse) {
                    out_matches[pos] = out_matches[pos - 1];
                    pos--;
                }
                out_matches[pos] = (ReconBM3DMatch){ .y = cy, .x = cx, .dist = mse };
            }
        }
    }
    return recon_denoise_floor_pow2(count);
}

static void recon_denoise_bm3d_stage1_channel(
    const float* noisy_ch,
    const float* guide_ch,
    float* basic_ch,
    double* num_buf,
    double* den_buf,
    size_t h,
    size_t w,
    size_t n1,
    size_t search_rad,
    size_t step,
    size_t max_group,
    double sigma,
    double hard_thresh,
    const double* dct_c,
    const double* kaiser
) {
    size_t hw = h * w;
    size_t n1_sq = n1 * n1;
    memset(num_buf, 0, hw * sizeof(double));
    memset(den_buf, 0, hw * sizeof(double));

    double tau_match = 2.5 * sigma * sigma + 0.03;
    double thresh = hard_thresh * sigma;
    double inv_sig2 = 1.0 / (sigma * sigma > 1e-12 ? sigma * sigma : 1e-12);

    double group_dct[RECON_BM3D_MAX_N2 * RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    double patch_in[RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    double patch_out[RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    double z_vec[RECON_BM3D_MAX_N2];
    ReconBM3DMatch matches[RECON_BM3D_MAX_N2];

    size_t max_y = h - n1;
    size_t max_x = w - n1;

    for (size_t ry = 0; ; ry += step) {
        if (ry > max_y) ry = max_y;
        for (size_t rx = 0; ; rx += step) {
            if (rx > max_x) rx = max_x;

            size_t M = recon_denoise_find_matches(
                guide_ch, h, w, ry, rx, n1, search_rad, max_group, tau_match, matches
            );

            /* 2D DCT of every patch in group */
            for (size_t m = 0; m < M; ++m) {
                for (size_t py = 0; py < n1; ++py) {
                    const float* row = noisy_ch + (matches[m].y + py) * w + matches[m].x;
                    for (size_t px = 0; px < n1; ++px) patch_in[py * n1 + px] = (double)row[px];
                }
                recon_denoise_dct2d_fwd(dct_c, patch_in, group_dct + m * n1_sq, n1);
            }

            /* 1D WHT along 3rd dimension + hard thresholding + inverse 1D WHT */
            size_t nz_count = 0;
            for (size_t p = 0; p < n1_sq; ++p) {
                for (size_t m = 0; m < M; ++m) z_vec[m] = group_dct[m * n1_sq + p];
                recon_denoise_wht1d_ortho(z_vec, M);
                for (size_t m = 0; m < M; ++m) {
                    /* Preserve 3D DC coefficient (p == 0 && m == 0) */
                    if ((p == 0 && m == 0) || fabs(z_vec[m]) >= thresh) {
                        nz_count++;
                    } else {
                        z_vec[m] = 0.0;
                    }
                }
                recon_denoise_wht1d_ortho(z_vec, M);
                for (size_t m = 0; m < M; ++m) group_dct[m * n1_sq + p] = z_vec[m];
            }

            double group_w = (nz_count > 0) ? (inv_sig2 / (double)nz_count) : inv_sig2;

            /* Inverse 2D DCT + Kaiser-weighted aggregation */
            for (size_t m = 0; m < M; ++m) {
                recon_denoise_dct2d_inv(dct_c, group_dct + m * n1_sq, patch_out, n1);
                for (size_t py = 0; py < n1; ++py) {
                    size_t dst_row = (matches[m].y + py) * w + matches[m].x;
                    for (size_t px = 0; px < n1; ++px) {
                        double wk = group_w * kaiser[py * n1 + px];
                        num_buf[dst_row + px] += wk * patch_out[py * n1 + px];
                        den_buf[dst_row + px] += wk;
                    }
                }
            }

            if (rx == max_x) break;
        }
        if (ry == max_y) break;
    }

    for (size_t i = 0; i < hw; ++i) {
        basic_ch[i] = (den_buf[i] > 1e-12) ? (float)(num_buf[i] / den_buf[i]) : noisy_ch[i];
    }
}

static void recon_denoise_bm3d_stage2_channel(
    const float* noisy_ch,
    const float* basic_ch,
    const float* guide_basic,
    float* out_ch,
    double* num_buf,
    double* den_buf,
    size_t h,
    size_t w,
    size_t n1,
    size_t search_rad,
    size_t step,
    size_t max_group,
    double sigma,
    const double* dct_c,
    const double* kaiser
) {
    size_t hw = h * w;
    size_t n1_sq = n1 * n1;
    memset(num_buf, 0, hw * sizeof(double));
    memset(den_buf, 0, hw * sizeof(double));

    double sig2 = sigma * sigma > 1e-12 ? sigma * sigma : 1e-12;
    double tau_match = 1.5 * sig2 + 0.004;

    double g_noisy[RECON_BM3D_MAX_N2 * RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    double g_basic[RECON_BM3D_MAX_N2 * RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    double patch_in[RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    double patch_out[RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    double zn[RECON_BM3D_MAX_N2];
    double zb[RECON_BM3D_MAX_N2];
    ReconBM3DMatch matches[RECON_BM3D_MAX_N2];

    size_t max_y = h - n1;
    size_t max_x = w - n1;

    for (size_t ry = 0; ; ry += step) {
        if (ry > max_y) ry = max_y;
        for (size_t rx = 0; ; rx += step) {
            if (rx > max_x) rx = max_x;

            size_t M = recon_denoise_find_matches(
                guide_basic, h, w, ry, rx, n1, search_rad, max_group, tau_match, matches
            );

            for (size_t m = 0; m < M; ++m) {
                for (size_t py = 0; py < n1; ++py) {
                    const float* rn = noisy_ch + (matches[m].y + py) * w + matches[m].x;
                    for (size_t px = 0; px < n1; ++px) patch_in[py * n1 + px] = (double)rn[px];
                }
                recon_denoise_dct2d_fwd(dct_c, patch_in, g_noisy + m * n1_sq, n1);

                for (size_t py = 0; py < n1; ++py) {
                    const float* rb = basic_ch + (matches[m].y + py) * w + matches[m].x;
                    for (size_t px = 0; px < n1; ++px) patch_in[py * n1 + px] = (double)rb[px];
                }
                recon_denoise_dct2d_fwd(dct_c, patch_in, g_basic + m * n1_sq, n1);
            }

            /* Empirical 3D Wiener shrinkage */
            double wie_sum_sq = 0.0;
            for (size_t p = 0; p < n1_sq; ++p) {
                for (size_t m = 0; m < M; ++m) {
                    zn[m] = g_noisy[m * n1_sq + p];
                    zb[m] = g_basic[m * n1_sq + p];
                }
                recon_denoise_wht1d_ortho(zn, M);
                recon_denoise_wht1d_ortho(zb, M);
                for (size_t m = 0; m < M; ++m) {
                    double b2 = zb[m] * zb[m];
                    double w_wie = (p == 0 && m == 0) ? 1.0 : (b2 / (b2 + sig2));
                    zn[m] *= w_wie;
                    wie_sum_sq += w_wie * w_wie;
                }
                recon_denoise_wht1d_ortho(zn, M);
                for (size_t m = 0; m < M; ++m) g_noisy[m * n1_sq + p] = zn[m];
            }

            double group_w = (wie_sum_sq > 1e-12) ? (1.0 / (sig2 * wie_sum_sq)) : (1.0 / sig2);

            for (size_t m = 0; m < M; ++m) {
                recon_denoise_dct2d_inv(dct_c, g_noisy + m * n1_sq, patch_out, n1);
                for (size_t py = 0; py < n1; ++py) {
                    size_t dst_row = (matches[m].y + py) * w + matches[m].x;
                    for (size_t px = 0; px < n1; ++px) {
                        double wk = group_w * kaiser[py * n1 + px];
                        num_buf[dst_row + px] += wk * patch_out[py * n1 + px];
                        den_buf[dst_row + px] += wk;
                    }
                }
            }

            if (rx == max_x) break;
        }
        if (ry == max_y) break;
    }

    for (size_t i = 0; i < hw; ++i) {
        out_ch[i] = (den_buf[i] > 1e-12) ? (float)(num_buf[i] / den_buf[i]) : basic_ch[i];
    }
}

bool rcre_recon_denoise_bm3d(
    RCRE_Arena* scratch,
    const float* in,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    const RCRE_ReconBM3DConfig* cfg_in
) {
    if (!scratch || !in || !out || channels == 0 || height == 0 || width == 0) return false;

    RCRE_ReconBM3DConfig cfg = {
        .sigma = 0.05f,
        .patch_size = 8,
        .search_rad = 10,
        .step = 3,
        .max_group = 16,
        .hard_thresh = 2.7f
    };
    if (cfg_in) cfg = *cfg_in;
    if (cfg.sigma <= 0.0f) {
        memcpy(out, in, channels * height * width * sizeof(float));
        return true;
    }

    size_t n1 = cfg.patch_size == 4 ? 4 : 8;
    if (height < n1 || width < n1) n1 = 4;
    if (height < n1 || width < n1) return false;

    size_t step = cfg.step > 0 ? cfg.step : 3;
    size_t max_group = cfg.max_group;
    if (max_group == 0 || max_group > RECON_BM3D_MAX_N2) max_group = RECON_BM3D_MAX_N2;
    max_group = recon_denoise_floor_pow2(max_group);
    double hard_thresh = cfg.hard_thresh > 0.0f ? (double)cfg.hard_thresh : 2.7;

    double dct_c[RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    double kaiser[RECON_BM3D_MAX_N1 * RECON_BM3D_MAX_N1];
    recon_denoise_build_dct_mat(dct_c, n1);
    recon_denoise_build_kaiser2d(kaiser, n1, 2.0);

    size_t hw = height * width;
    size_t n = channels * hw;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* work_in = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* basic = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    float* work_out = (float*)rcre_arena_alloc(scratch, n * sizeof(float), 64);
    double* num_buf = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* den_buf = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    if (!work_in || !basic || !work_out || !num_buf || !den_buf) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    if (channels == 3) {
        /* Exact orthonormal Opponent Color Transform (Q^T Q = I) for CBM3D:
         * preserves IID N(0, sigma^2) noise independence & variance across all 3 channels. */
        const double inv_s3 = 1.0 / sqrt(3.0);
        const double inv_s2 = 1.0 / sqrt(2.0);
        const double inv_s6 = 1.0 / sqrt(6.0);
        const float* R = in;
        const float* G = in + hw;
        const float* B = in + 2 * hw;
        float* Y = work_in;
        float* U = work_in + hw;
        float* V = work_in + 2 * hw;
        for (size_t i = 0; i < hw; ++i) {
            double r = R[i], g = G[i], b = B[i];
            Y[i] = (float)(inv_s3 * (r + g + b));
            U[i] = (float)(inv_s2 * (r - b));
            V[i] = (float)(inv_s6 * (r - 2.0 * g + b));
        }
        /* Collaboratively filter decorrelated Opponent channels (Y, U, V) with exact sigma */
        for (size_t c = 0; c < 3; ++c) {
            recon_denoise_bm3d_stage1_channel(
                work_in + c * hw, work_in + c * hw, basic + c * hw, num_buf, den_buf,
                height, width, n1, cfg.search_rad, step, max_group,
                (double)cfg.sigma, hard_thresh, dct_c, kaiser
            );
        }
        for (size_t c = 0; c < 3; ++c) {
            recon_denoise_bm3d_stage2_channel(
                work_in + c * hw, basic + c * hw, basic + c * hw, work_out + c * hw, num_buf, den_buf,
                height, width, n1, cfg.search_rad, step, max_group,
                (double)cfg.sigma, dct_c, kaiser
            );
        }
        /* Exact transpose inverse Q^T -> RGB */
        float* Ro = out;
        float* Go = out + hw;
        float* Bo = out + 2 * hw;
        const float* Yo = work_out;
        const float* Uo = work_out + hw;
        const float* Vo = work_out + 2 * hw;
        for (size_t i = 0; i < hw; ++i) {
            double yv = Yo[i], uv = Uo[i], vv = Vo[i];
            Ro[i] = (float)(inv_s3 * yv + inv_s2 * uv + inv_s6 * vv);
            Go[i] = (float)(inv_s3 * yv - 2.0 * inv_s6 * vv);
            Bo[i] = (float)(inv_s3 * yv - inv_s2 * uv + inv_s6 * vv);
        }
    } else {
        for (size_t c = 0; c < channels; ++c) {
            recon_denoise_bm3d_stage1_channel(
                in + c * hw, in + c * hw, basic + c * hw, num_buf, den_buf,
                height, width, n1, cfg.search_rad, step, max_group,
                (double)cfg.sigma, hard_thresh, dct_c, kaiser
            );
            recon_denoise_bm3d_stage2_channel(
                in + c * hw, basic + c * hw, basic + c * hw, out + c * hw, num_buf, den_buf,
                height, width, n1, cfg.search_rad, step, max_group,
                (double)cfg.sigma, dct_c, kaiser
            );
        }
    }

    rcre_arena_temp_end(tmp);
    return true;
}
