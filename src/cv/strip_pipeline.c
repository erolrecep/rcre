/**
 * @file strip_pipeline.c
 * @brief Bounded Strip-Streaming CV DAG Pipeline Executor over RCRE_Tensor.
 *
 * Fuses contiguous point and local-stencil stages into horizontal strips inside
 * bounded per-worker RCRE_Arena ping-pong buffers with exact cumulative halo
 * padding and top/bottom edge re-clamping after each stage.
 */

#include "rcre.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define RCRE_CV_STRIP_SIMD_NEON 1
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define RCRE_CV_STRIP_SIMD_WASM 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define RCRE_CV_STRIP_SIMD_AVX2 1
#endif

static double cv_strip_now_ms(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
#else
    return (double)clock() * 1e3 / (double)CLOCKS_PER_SEC;
#endif
}

static inline float cv_strip_clamp01(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static inline size_t cv_strip_clamp_idx(int idx, size_t len) {
    if (idx < 0) return 0;
    if ((size_t)idx >= len) return len - 1U;
    return (size_t)idx;
}

static int cv_strip_stage_halo(const RCRE_CV_StripStage* st) {
    switch (st->type) {
    case RCRE_CV_STAGE_CONVOLVE_2D:
        return st->p.convolve.ksize / 2;
    case RCRE_CV_STAGE_GAUSSIAN_BLUR: {
        int r = (int)ceilf(3.0f * st->p.blur.sigma);
        if (r < 1) r = 1;
        if (r > 64) r = 64;
        return r;
    }
    case RCRE_CV_STAGE_SHARPEN: {
        int r = (int)ceilf(3.0f * st->p.sharpen.sigma);
        if (r < 1) r = 1;
        if (r > 64) r = 64;
        return r;
    }
    case RCRE_CV_STAGE_SOBEL_MAG:
        return 1;
    case RCRE_CV_STAGE_MORPHOLOGY:
        return (st->p.morph.op == RCRE_CV_MORPH_OPEN || st->p.morph.op == RCRE_CV_MORPH_CLOSE)
               ? (2 * st->p.morph.radius)
               : st->p.morph.radius;
    case RCRE_CV_STAGE_CUSTOM:
        return st->p.custom.halo_radius;
    default:
        return 0;
    }
}

static int cv_strip_build_gauss1d(float sigma, float* out_k, int max_radius) {
    int r = (int)ceilf(3.0f * sigma);
    if (r < 1) r = 1;
    if (r > max_radius) r = max_radius;
    int ksize = 2 * r + 1;
    double sum = 0.0;
    double inv_2s2 = 1.0 / (2.0 * (double)sigma * (double)sigma);
    for (int i = 0; i < ksize; ++i) {
        double d = (double)(i - r);
        double w = exp(-(d * d) * inv_2s2);
        out_k[i] = (float)w;
        sum += w;
    }
    if (sum > 0.0) {
        for (int i = 0; i < ksize; ++i) {
            out_k[i] = (float)((double)out_k[i] / sum);
        }
    }
    return r;
}

static void cv_strip_blur_h(float* dst, const float* src, size_t w, size_t h,
                            size_t c, const float* k, int r, bool preserve_alpha) {
    size_t alpha_ch = (preserve_alpha && c == 4U) ? 3U : c;
#if defined(RCRE_CV_STRIP_SIMD_NEON)
    if (c == 4U && w >= 2U) {
        for (size_t y = 0; y < h; ++y) {
            const float* srow = src + y * w * 4U;
            float* drow = dst + y * w * 4U;
            for (size_t x = 0; x < w; ++x) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int dx = -r; dx <= r; ++dx) {
                    size_t sx = cv_strip_clamp_idx((int)x + dx, w);
                    acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(srow + sx * 4U),
                                                   vdupq_n_f32(k[dx + r])));
                }
                if (preserve_alpha) {
                    acc = vsetq_lane_f32(srow[x * 4U + 3U], acc, 3);
                }
                vst1q_f32(drow + x * 4U, acc);
            }
        }
        return;
    }
#elif defined(RCRE_CV_STRIP_SIMD_WASM)
    if (c == 4U && w >= 2U) {
        for (size_t y = 0; y < h; ++y) {
            const float* srow = src + y * w * 4U;
            float* drow = dst + y * w * 4U;
            for (size_t x = 0; x < w; ++x) {
                v128_t acc = wasm_f32x4_splat(0.0f);
                for (int dx = -r; dx <= r; ++dx) {
                    size_t sx = cv_strip_clamp_idx((int)x + dx, w);
                    acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(srow + sx * 4U),
                                                             wasm_f32x4_splat(k[dx + r])));
                }
                if (preserve_alpha) {
                    acc = wasm_f32x4_replace_lane(acc, 3, srow[x * 4U + 3U]);
                }
                wasm_v128_store(drow + x * 4U, acc);
            }
        }
        return;
    }
#elif defined(RCRE_CV_STRIP_SIMD_AVX2)
    if (c == 4U && w >= 2U) {
        for (size_t y = 0; y < h; ++y) {
            const float* srow = src + y * w * 4U;
            float* drow = dst + y * w * 4U;
            size_t x = 0;
            size_t x_hi = (w > (size_t)r) ? (w - (size_t)r) : 0U;
            for (; x < (size_t)r && x < w; ++x) {
                __m128 acc = _mm_setzero_ps();
                for (int dx = -r; dx <= r; ++dx) {
                    size_t sx = cv_strip_clamp_idx((int)x + dx, w);
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(srow + sx * 4U),
                                                     _mm_set1_ps(k[dx + r])));
                }
                _mm_storeu_ps(drow + x * 4U, acc);
                if (preserve_alpha) drow[x * 4U + 3U] = srow[x * 4U + 3U];
            }
            for (; x + 1U < x_hi; x += 2U) {
                __m256 acc = _mm256_setzero_ps();
                for (int dx = -r; dx <= r; ++dx) {
                    size_t sx = (size_t)((int)x + dx);
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(srow + sx * 4U),
                                                           _mm256_set1_ps(k[dx + r])));
                }
                _mm256_storeu_ps(drow + x * 4U, acc);
                if (preserve_alpha) {
                    drow[x * 4U + 3U] = srow[x * 4U + 3U];
                    drow[(x + 1U) * 4U + 3U] = srow[(x + 1U) * 4U + 3U];
                }
            }
            for (; x < w; ++x) {
                __m128 acc = _mm_setzero_ps();
                for (int dx = -r; dx <= r; ++dx) {
                    size_t sx = cv_strip_clamp_idx((int)x + dx, w);
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(srow + sx * 4U),
                                                     _mm_set1_ps(k[dx + r])));
                }
                _mm_storeu_ps(drow + x * 4U, acc);
                if (preserve_alpha) drow[x * 4U + 3U] = srow[x * 4U + 3U];
            }
        }
        return;
    }
#endif
    for (size_t y = 0; y < h; ++y) {
        const float* srow = src + y * w * c;
        float* drow = dst + y * w * c;
        for (size_t x = 0; x < w; ++x) {
            for (size_t ch = 0; ch < alpha_ch; ++ch) {
                float acc = 0.0f;
                for (int dx = -r; dx <= r; ++dx) {
                    size_t sx = cv_strip_clamp_idx((int)x + dx, w);
                    acc += srow[sx * c + ch] * k[dx + r];
                }
                drow[x * c + ch] = acc;
            }
            if (alpha_ch < c) drow[x * c + 3U] = srow[x * c + 3U];
        }
    }
}

static void cv_strip_blur_v(float* dst, const float* src, size_t w, size_t h,
                            size_t c, const float* k, int r, bool preserve_alpha) {
    size_t alpha_ch = (preserve_alpha && c == 4U) ? 3U : c;
#if defined(RCRE_CV_STRIP_SIMD_NEON)
    if (c == 4U) {
        for (size_t y = 0; y < h; ++y) {
            float* drow = dst + y * w * 4U;
            const float* orig_row = src + y * w * 4U;
            for (size_t x = 0; x < w; ++x) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int dy = -r; dy <= r; ++dy) {
                    size_t sy = cv_strip_clamp_idx((int)y + dy, h);
                    acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(src + (sy * w + x) * 4U),
                                                   vdupq_n_f32(k[dy + r])));
                }
                if (preserve_alpha) {
                    acc = vsetq_lane_f32(orig_row[x * 4U + 3U], acc, 3);
                }
                vst1q_f32(drow + x * 4U, acc);
            }
        }
        return;
    }
#elif defined(RCRE_CV_STRIP_SIMD_WASM)
    if (c == 4U) {
        for (size_t y = 0; y < h; ++y) {
            float* drow = dst + y * w * 4U;
            const float* orig_row = src + y * w * 4U;
            for (size_t x = 0; x < w; ++x) {
                v128_t acc = wasm_f32x4_splat(0.0f);
                for (int dy = -r; dy <= r; ++dy) {
                    size_t sy = cv_strip_clamp_idx((int)y + dy, h);
                    acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(src + (sy * w + x) * 4U),
                                                             wasm_f32x4_splat(k[dy + r])));
                }
                if (preserve_alpha) {
                    acc = wasm_f32x4_replace_lane(acc, 3, orig_row[x * 4U + 3U]);
                }
                wasm_v128_store(drow + x * 4U, acc);
            }
        }
        return;
    }
#elif defined(RCRE_CV_STRIP_SIMD_AVX2)
    if (c == 4U) {
        for (size_t y = 0; y < h; ++y) {
            float* drow = dst + y * w * 4U;
            const float* orig_row = src + y * w * 4U;
            size_t x = 0;
            for (; x + 1U < w; x += 2U) {
                __m256 acc = _mm256_setzero_ps();
                for (int dy = -r; dy <= r; ++dy) {
                    size_t sy = cv_strip_clamp_idx((int)y + dy, h);
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(src + (sy * w + x) * 4U),
                                                           _mm256_set1_ps(k[dy + r])));
                }
                _mm256_storeu_ps(drow + x * 4U, acc);
                if (preserve_alpha) {
                    drow[x * 4U + 3U] = orig_row[x * 4U + 3U];
                    drow[(x + 1U) * 4U + 3U] = orig_row[(x + 1U) * 4U + 3U];
                }
            }
            for (; x < w; ++x) {
                __m128 acc = _mm_setzero_ps();
                for (int dy = -r; dy <= r; ++dy) {
                    size_t sy = cv_strip_clamp_idx((int)y + dy, h);
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(src + (sy * w + x) * 4U),
                                                     _mm_set1_ps(k[dy + r])));
                }
                _mm_storeu_ps(drow + x * 4U, acc);
                if (preserve_alpha) drow[x * 4U + 3U] = orig_row[x * 4U + 3U];
            }
        }
        return;
    }
#endif
    for (size_t y = 0; y < h; ++y) {
        float* drow = dst + y * w * c;
        const float* orig_row = src + y * w * c;
        for (size_t x = 0; x < w; ++x) {
            for (size_t ch = 0; ch < alpha_ch; ++ch) {
                float acc = 0.0f;
                for (int dy = -r; dy <= r; ++dy) {
                    size_t sy = cv_strip_clamp_idx((int)y + dy, h);
                    acc += src[(sy * w + x) * c + ch] * k[dy + r];
                }
                drow[x * c + ch] = acc;
            }
            if (alpha_ch < c) drow[x * c + 3U] = orig_row[x * c + 3U];
        }
    }
}

static void cv_strip_morph_h(float* dst, const float* src, size_t w, size_t h,
                             size_t c, int r, bool is_dilate, bool preserve_alpha) {
    size_t alpha_ch = (preserve_alpha && c == 4U) ? 3U : c;
    for (size_t y = 0; y < h; ++y) {
        const float* srow = src + y * w * c;
        float* drow = dst + y * w * c;
        for (size_t x = 0; x < w; ++x) {
            for (size_t ch = 0; ch < alpha_ch; ++ch) {
                float best = srow[x * c + ch];
                for (int dx = -r; dx <= r; ++dx) {
                    size_t sx = cv_strip_clamp_idx((int)x + dx, w);
                    float v = srow[sx * c + ch];
                    if (is_dilate ? (v > best) : (v < best)) best = v;
                }
                drow[x * c + ch] = best;
            }
            if (alpha_ch < c) drow[x * c + 3U] = srow[x * c + 3U];
        }
    }
}

static void cv_strip_morph_v(float* dst, const float* src, size_t w, size_t h,
                             size_t c, int r, bool is_dilate, bool preserve_alpha) {
    size_t alpha_ch = (preserve_alpha && c == 4U) ? 3U : c;
    for (size_t y = 0; y < h; ++y) {
        float* drow = dst + y * w * c;
        const float* orig_row = src + y * w * c;
        for (size_t x = 0; x < w; ++x) {
            for (size_t ch = 0; ch < alpha_ch; ++ch) {
                float best = orig_row[x * c + ch];
                for (int dy = -r; dy <= r; ++dy) {
                    size_t sy = cv_strip_clamp_idx((int)y + dy, h);
                    float v = src[(sy * w + x) * c + ch];
                    if (is_dilate ? (v > best) : (v < best)) best = v;
                }
                drow[x * c + ch] = best;
            }
            if (alpha_ch < c) drow[x * c + 3U] = orig_row[x * c + 3U];
        }
    }
}

static void cv_strip_conv3x3(float* dst, const float* src, size_t w, size_t h,
                             size_t c, const float k[9], bool clamp01,
                             bool preserve_alpha) {
    size_t alpha_ch = (preserve_alpha && c == 4U) ? 3U : c;
#if defined(RCRE_CV_STRIP_SIMD_NEON)
    if (c == 4U && w >= 4U) {
        const float32x4_t zero = vdupq_n_f32(0.0f);
        const float32x4_t one  = vdupq_n_f32(1.0f);
        const float32x4_t k0 = vdupq_n_f32(k[0]), k1 = vdupq_n_f32(k[1]), k2 = vdupq_n_f32(k[2]);
        const float32x4_t k3 = vdupq_n_f32(k[3]), k4 = vdupq_n_f32(k[4]), k5 = vdupq_n_f32(k[5]);
        const float32x4_t k6 = vdupq_n_f32(k[6]), k7 = vdupq_n_f32(k[7]), k8 = vdupq_n_f32(k[8]);
        for (size_t y = 0; y < h; ++y) {
            const float* r0 = src + cv_strip_clamp_idx((int)y - 1, h) * w * 4U;
            const float* r1 = src + y * w * 4U;
            const float* r2 = src + cv_strip_clamp_idx((int)y + 1, h) * w * 4U;
            float* drow = dst + y * w * 4U;

            float32x4_t a0 = vld1q_f32(r0), b0 = a0, c0 = vld1q_f32(r0 + 4U);
            float32x4_t a1 = vld1q_f32(r1), b1 = a1, c1 = vld1q_f32(r1 + 4U);
            float32x4_t a2 = vld1q_f32(r2), b2 = a2, c2 = vld1q_f32(r2 + 4U);
            for (size_t x = 0; x < w; ++x) {
                float32x4_t acc = vmulq_f32(a0, k0);
                acc = vaddq_f32(acc, vmulq_f32(b0, k1));
                acc = vaddq_f32(acc, vmulq_f32(c0, k2));
                acc = vaddq_f32(acc, vmulq_f32(a1, k3));
                acc = vaddq_f32(acc, vmulq_f32(b1, k4));
                acc = vaddq_f32(acc, vmulq_f32(c1, k5));
                acc = vaddq_f32(acc, vmulq_f32(a2, k6));
                acc = vaddq_f32(acc, vmulq_f32(b2, k7));
                acc = vaddq_f32(acc, vmulq_f32(c2, k8));
                if (clamp01) acc = vminq_f32(vmaxq_f32(acc, zero), one);
                if (preserve_alpha) acc = vsetq_lane_f32(vgetq_lane_f32(b1, 3), acc, 3);
                vst1q_f32(drow + x * 4U, acc);

                a0 = b0; b0 = c0;
                a1 = b1; b1 = c1;
                a2 = b2; b2 = c2;
                size_t nx = x + 2U;
                if (nx < w) {
                    c0 = vld1q_f32(r0 + nx * 4U);
                    c1 = vld1q_f32(r1 + nx * 4U);
                    c2 = vld1q_f32(r2 + nx * 4U);
                }
            }
        }
        return;
    }
#elif defined(RCRE_CV_STRIP_SIMD_WASM)
    if (c == 4U && w >= 4U) {
        const v128_t zero = wasm_f32x4_splat(0.0f);
        const v128_t one  = wasm_f32x4_splat(1.0f);
        const v128_t k0 = wasm_f32x4_splat(k[0]), k1 = wasm_f32x4_splat(k[1]), k2 = wasm_f32x4_splat(k[2]);
        const v128_t k3 = wasm_f32x4_splat(k[3]), k4 = wasm_f32x4_splat(k[4]), k5 = wasm_f32x4_splat(k[5]);
        const v128_t k6 = wasm_f32x4_splat(k[6]), k7 = wasm_f32x4_splat(k[7]), k8 = wasm_f32x4_splat(k[8]);
        for (size_t y = 0; y < h; ++y) {
            const float* r0 = src + cv_strip_clamp_idx((int)y - 1, h) * w * 4U;
            const float* r1 = src + y * w * 4U;
            const float* r2 = src + cv_strip_clamp_idx((int)y + 1, h) * w * 4U;
            float* drow = dst + y * w * 4U;

            v128_t a0 = wasm_v128_load(r0), b0 = a0, c0 = wasm_v128_load(r0 + 4U);
            v128_t a1 = wasm_v128_load(r1), b1 = a1, c1 = wasm_v128_load(r1 + 4U);
            v128_t a2 = wasm_v128_load(r2), b2 = a2, c2 = wasm_v128_load(r2 + 4U);
            for (size_t x = 0; x < w; ++x) {
                v128_t acc = wasm_f32x4_mul(a0, k0);
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(b0, k1));
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(c0, k2));
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(a1, k3));
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(b1, k4));
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(c1, k5));
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(a2, k6));
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(b2, k7));
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(c2, k8));
                if (clamp01) acc = wasm_f32x4_min(wasm_f32x4_max(acc, zero), one);
                if (preserve_alpha) acc = wasm_f32x4_replace_lane(acc, 3, wasm_f32x4_extract_lane(b1, 3));
                wasm_v128_store(drow + x * 4U, acc);

                a0 = b0; b0 = c0;
                a1 = b1; b1 = c1;
                a2 = b2; b2 = c2;
                size_t nx = x + 2U;
                if (nx < w) {
                    c0 = wasm_v128_load(r0 + nx * 4U);
                    c1 = wasm_v128_load(r1 + nx * 4U);
                    c2 = wasm_v128_load(r2 + nx * 4U);
                }
            }
        }
        return;
    }
#elif defined(RCRE_CV_STRIP_SIMD_AVX2)
    if (c == 4U && w >= 4U) {
        const __m256 zero = _mm256_setzero_ps();
        const __m256 one  = _mm256_set1_ps(1.0f);
        const __m256 k0 = _mm256_set1_ps(k[0]), k1 = _mm256_set1_ps(k[1]), k2 = _mm256_set1_ps(k[2]);
        const __m256 k3 = _mm256_set1_ps(k[3]), k4 = _mm256_set1_ps(k[4]), k5 = _mm256_set1_ps(k[5]);
        const __m256 k6 = _mm256_set1_ps(k[6]), k7 = _mm256_set1_ps(k[7]), k8 = _mm256_set1_ps(k[8]);
        for (size_t y = 0; y < h; ++y) {
            const float* r0 = src + cv_strip_clamp_idx((int)y - 1, h) * w * 4U;
            const float* r1 = src + y * w * 4U;
            const float* r2 = src + cv_strip_clamp_idx((int)y + 1, h) * w * 4U;
            float* drow = dst + y * w * 4U;

            /* Left border pixel x = 0 */
            {
                float* dp = drow;
                for (size_t ch = 0; ch < alpha_ch; ++ch) {
                    float acc = r0[ch] * k[0] + r0[ch] * k[1] + r0[4U + ch] * k[2]
                              + r1[ch] * k[3] + r1[ch] * k[4] + r1[4U + ch] * k[5]
                              + r2[ch] * k[6] + r2[ch] * k[7] + r2[4U + ch] * k[8];
                    dp[ch] = clamp01 ? cv_strip_clamp01(acc) : acc;
                }
                if (preserve_alpha) dp[3U] = r1[3U];
            }

            size_t x = 1U;
            for (; x + 2U < w; x += 2U) {
                __m256 b1 = _mm256_loadu_ps(r1 + x * 4U);
                __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(r0 + (x - 1U) * 4U), k0);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r0 + x * 4U), k1));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r0 + (x + 1U) * 4U), k2));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r1 + (x - 1U) * 4U), k3));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(b1, k4));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r1 + (x + 1U) * 4U), k5));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r2 + (x - 1U) * 4U), k6));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r2 + x * 4U), k7));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r2 + (x + 1U) * 4U), k8));
                if (clamp01) acc = _mm256_min_ps(_mm256_max_ps(acc, zero), one);
                _mm256_storeu_ps(drow + x * 4U, acc);
                if (preserve_alpha) {
                    drow[x * 4U + 3U] = r1[x * 4U + 3U];
                    drow[(x + 1U) * 4U + 3U] = r1[(x + 1U) * 4U + 3U];
                }
            }
            for (; x < w; ++x) {
                size_t xm1 = cv_strip_clamp_idx((int)x - 1, w);
                size_t xp1 = cv_strip_clamp_idx((int)x + 1, w);
                float* dp = drow + x * 4U;
                for (size_t ch = 0; ch < alpha_ch; ++ch) {
                    float acc = r0[xm1 * 4U + ch] * k[0] + r0[x * 4U + ch] * k[1] + r0[xp1 * 4U + ch] * k[2]
                              + r1[xm1 * 4U + ch] * k[3] + r1[x * 4U + ch] * k[4] + r1[xp1 * 4U + ch] * k[5]
                              + r2[xm1 * 4U + ch] * k[6] + r2[x * 4U + ch] * k[7] + r2[xp1 * 4U + ch] * k[8];
                    dp[ch] = clamp01 ? cv_strip_clamp01(acc) : acc;
                }
                if (preserve_alpha) dp[3U] = r1[x * 4U + 3U];
            }
        }
        return;
    }
#endif
    for (size_t y = 0; y < h; ++y) {
        size_t ym1 = cv_strip_clamp_idx((int)y - 1, h);
        size_t yp1 = cv_strip_clamp_idx((int)y + 1, h);
        for (size_t x = 0; x < w; ++x) {
            size_t xm1 = cv_strip_clamp_idx((int)x - 1, w);
            size_t xp1 = cv_strip_clamp_idx((int)x + 1, w);
            const float* r00 = src + (ym1 * w + xm1) * c;
            const float* r01 = src + (ym1 * w + x)   * c;
            const float* r02 = src + (ym1 * w + xp1) * c;
            const float* r10 = src + (y   * w + xm1) * c;
            const float* r11 = src + (y   * w + x)   * c;
            const float* r12 = src + (y   * w + xp1) * c;
            const float* r20 = src + (yp1 * w + xm1) * c;
            const float* r21 = src + (yp1 * w + x)   * c;
            const float* r22 = src + (yp1 * w + xp1) * c;
            float* dp = dst + (y * w + x) * c;
            for (size_t ch = 0; ch < alpha_ch; ++ch) {
                float acc = r00[ch] * k[0] + r01[ch] * k[1] + r02[ch] * k[2]
                          + r10[ch] * k[3] + r11[ch] * k[4] + r12[ch] * k[5]
                          + r20[ch] * k[6] + r21[ch] * k[7] + r22[ch] * k[8];
                dp[ch] = clamp01 ? cv_strip_clamp01(acc) : acc;
            }
            if (alpha_ch < c) dp[3U] = r11[3U];
        }
    }
}

static void cv_strip_apply_stage(const RCRE_CV_StripStage* st, const float* src,
                                 float* dst, float* aux,
                                 size_t w, size_t buf_h, size_t c) {
    size_t npx = w * buf_h;
    size_t total = npx * c;
    switch (st->type) {
    case RCRE_CV_STAGE_SCALE_SHIFT: {
        int ch_sel = st->p.scale_shift.channel;
        float sc = st->p.scale_shift.scale;
        float sh = st->p.scale_shift.shift;
        if (ch_sel < 0) {
            for (size_t i = 0; i < total; ++i) dst[i] = src[i] * sc + sh;
        } else if ((size_t)ch_sel < c) {
            size_t target = (size_t)ch_sel;
            for (size_t i = 0; i < npx; ++i) {
                for (size_t ch = 0; ch < c; ++ch) {
                    float v = src[i * c + ch];
                    dst[i * c + ch] = (ch == target) ? (v * sc + sh) : v;
                }
            }
        } else {
            memcpy(dst, src, total * sizeof(float));
        }
        break;
    }
    case RCRE_CV_STAGE_CLAMP: {
        float lo = st->p.clamp.min_val;
        float hi = st->p.clamp.max_val;
        for (size_t i = 0; i < total; ++i) {
            float v = src[i];
            if (v < lo) v = lo;
            if (v > hi) v = hi;
            dst[i] = v;
        }
        break;
    }
    case RCRE_CV_STAGE_GAMMA: {
        float inv_g = 1.0f / st->p.gamma.gamma;
        size_t active = (st->p.gamma.preserve_alpha && c == 4U) ? 3U : c;
        for (size_t i = 0; i < npx; ++i) {
            for (size_t ch = 0; ch < active; ++ch) {
                float v = cv_strip_clamp01(src[i * c + ch]);
                dst[i * c + ch] = powf(v, inv_g);
            }
            if (active < c) dst[i * c + 3U] = src[i * c + 3U];
        }
        break;
    }
    case RCRE_CV_STAGE_CONTRAST: {
        float amt = st->p.contrast.amount;
        size_t active = (st->p.contrast.preserve_alpha && c == 4U) ? 3U : c;
        for (size_t i = 0; i < npx; ++i) {
            for (size_t ch = 0; ch < active; ++ch) {
                float v = src[i * c + ch];
                dst[i * c + ch] = cv_strip_clamp01((v - 0.5f) * amt + 0.5f);
            }
            if (active < c) dst[i * c + 3U] = src[i * c + 3U];
        }
        break;
    }
    case RCRE_CV_STAGE_NEGATE: {
        size_t active = (st->p.negate.preserve_alpha && c == 4U) ? 3U : c;
        for (size_t i = 0; i < npx; ++i) {
            for (size_t ch = 0; ch < active; ++ch) {
                dst[i * c + ch] = 1.0f - src[i * c + ch];
            }
            if (active < c) dst[i * c + 3U] = src[i * c + 3U];
        }
        break;
    }
    case RCRE_CV_STAGE_THRESHOLD: {
        float t = st->p.threshold.thresh;
        size_t active = (st->p.threshold.preserve_alpha && c == 4U) ? 3U : c;
        for (size_t i = 0; i < npx; ++i) {
            if (c >= 3U) {
                float lum = 0.299f * src[i * c] + 0.587f * src[i * c + 1U] + 0.114f * src[i * c + 2U];
                float bw = (lum >= t) ? 1.0f : 0.0f;
                for (size_t ch = 0; ch < active; ++ch) dst[i * c + ch] = bw;
            } else {
                for (size_t ch = 0; ch < active; ++ch) {
                    dst[i * c + ch] = (src[i * c + ch] >= t) ? 1.0f : 0.0f;
                }
            }
            if (active < c) dst[i * c + 3U] = src[i * c + 3U];
        }
        break;
    }
    case RCRE_CV_STAGE_RGB_TO_GRAY: {
        size_t active = (st->p.rgb_to_gray.preserve_alpha && c == 4U) ? 3U : c;
        for (size_t i = 0; i < npx; ++i) {
            if (c >= 3U) {
                float lum = 0.299f * src[i * c] + 0.587f * src[i * c + 1U] + 0.114f * src[i * c + 2U];
                for (size_t ch = 0; ch < active; ++ch) dst[i * c + ch] = lum;
            } else {
                for (size_t ch = 0; ch < active; ++ch) dst[i * c + ch] = src[i * c + ch];
            }
            if (active < c) dst[i * c + 3U] = src[i * c + 3U];
        }
        break;
    }
    case RCRE_CV_STAGE_CONVOLVE_2D: {
        int ks = st->p.convolve.ksize;
        int n = ks * ks;
        float knorm[49];
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            knorm[i] = st->p.convolve.k[i];
            sum += (double)knorm[i];
        }
        if (st->p.convolve.auto_norm && fabs(sum) > 1e-8) {
            for (int i = 0; i < n; ++i) knorm[i] = (float)((double)knorm[i] / sum);
        }
        if (ks == 3) {
            cv_strip_conv3x3(dst, src, w, buf_h, c, knorm,
                             st->p.convolve.clamp_01, st->p.convolve.preserve_alpha);
        } else {
            int r = ks / 2;
            size_t active = (st->p.convolve.preserve_alpha && c == 4U) ? 3U : c;
            for (size_t y = 0; y < buf_h; ++y) {
                for (size_t x = 0; x < w; ++x) {
                    float* dp = dst + (y * w + x) * c;
                    for (size_t ch = 0; ch < active; ++ch) {
                        float acc = 0.0f;
                        for (int ky = -r; ky <= r; ++ky) {
                            size_t sy = cv_strip_clamp_idx((int)y + ky, buf_h);
                            for (int kx = -r; kx <= r; ++kx) {
                                size_t sx = cv_strip_clamp_idx((int)x + kx, w);
                                float kv = knorm[(ky + r) * ks + (kx + r)];
                                acc += src[(sy * w + sx) * c + ch] * kv;
                            }
                        }
                        dp[ch] = st->p.convolve.clamp_01 ? cv_strip_clamp01(acc) : acc;
                    }
                    if (active < c) dp[3U] = src[(y * w + x) * c + 3U];
                }
            }
        }
        break;
    }
    case RCRE_CV_STAGE_GAUSSIAN_BLUR: {
        float k[129];
        int r = cv_strip_build_gauss1d(st->p.blur.sigma, k, 64);
        cv_strip_blur_h(aux, src, w, buf_h, c, k, r, st->p.blur.preserve_alpha);
        cv_strip_blur_v(dst, aux, w, buf_h, c, k, r, st->p.blur.preserve_alpha);
        break;
    }
    case RCRE_CV_STAGE_SHARPEN: {
        float k[129];
        int r = cv_strip_build_gauss1d(st->p.sharpen.sigma, k, 64);
        cv_strip_blur_h(aux, src, w, buf_h, c, k, r, st->p.sharpen.preserve_alpha);
        cv_strip_blur_v(dst, aux, w, buf_h, c, k, r, st->p.sharpen.preserve_alpha);
        float amt = st->p.sharpen.amount;
        bool clamp01 = st->p.sharpen.clamp_01;
        size_t active = (st->p.sharpen.preserve_alpha && c == 4U) ? 3U : c;
        for (size_t i = 0; i < npx; ++i) {
            for (size_t ch = 0; ch < active; ++ch) {
                float o = src[i * c + ch];
                float v = o + amt * (o - dst[i * c + ch]);
                dst[i * c + ch] = clamp01 ? cv_strip_clamp01(v) : v;
            }
            if (active < c) dst[i * c + 3U] = src[i * c + 3U];
        }
        break;
    }
    case RCRE_CV_STAGE_SOBEL_MAG: {
        size_t active = (st->p.sobel.preserve_alpha && c == 4U) ? 3U : c;
        for (size_t y = 0; y < buf_h; ++y) {
            size_t ym1 = cv_strip_clamp_idx((int)y - 1, buf_h);
            size_t yp1 = cv_strip_clamp_idx((int)y + 1, buf_h);
            for (size_t x = 0; x < w; ++x) {
                size_t xm1 = cv_strip_clamp_idx((int)x - 1, w);
                size_t xp1 = cv_strip_clamp_idx((int)x + 1, w);
                const float* r00 = src + (ym1 * w + xm1) * c;
                const float* r01 = src + (ym1 * w + x)   * c;
                const float* r02 = src + (ym1 * w + xp1) * c;
                const float* r10 = src + (y   * w + xm1) * c;
                const float* r11 = src + (y   * w + x)   * c;
                const float* r12 = src + (y   * w + xp1) * c;
                const float* r20 = src + (yp1 * w + xm1) * c;
                const float* r21 = src + (yp1 * w + x)   * c;
                const float* r22 = src + (yp1 * w + xp1) * c;
                float* dp = dst + (y * w + x) * c;
                for (size_t ch = 0; ch < active; ++ch) {
                    float gx = (r02[ch] - r00[ch]) + 2.0f * (r12[ch] - r10[ch]) + (r22[ch] - r20[ch]);
                    float gy = (r20[ch] - r00[ch]) + 2.0f * (r21[ch] - r01[ch]) + (r22[ch] - r02[ch]);
                    dp[ch] = sqrtf(gx * gx + gy * gy);
                }
                if (active < c) dp[3U] = r11[3U];
            }
        }
        break;
    }
    case RCRE_CV_STAGE_MORPHOLOGY: {
        int rad = st->p.morph.radius;
        bool pa = st->p.morph.preserve_alpha;
        if (st->p.morph.op == RCRE_CV_MORPH_ERODE || st->p.morph.op == RCRE_CV_MORPH_DILATE) {
            bool dil = (st->p.morph.op == RCRE_CV_MORPH_DILATE);
            cv_strip_morph_h(aux, src, w, buf_h, c, rad, dil, pa);
            cv_strip_morph_v(dst, aux, w, buf_h, c, rad, dil, pa);
        } else {
            bool first_dil = (st->p.morph.op == RCRE_CV_MORPH_CLOSE);
            cv_strip_morph_h(aux, src, w, buf_h, c, rad, first_dil, pa);
            cv_strip_morph_v(dst, aux, w, buf_h, c, rad, first_dil, pa);
            cv_strip_morph_h(aux, dst, w, buf_h, c, rad, !first_dil, pa);
            cv_strip_morph_v(dst, aux, w, buf_h, c, rad, !first_dil, pa);
        }
        break;
    }
    case RCRE_CV_STAGE_CUSTOM:
        st->p.custom.fn(dst, src, aux, w, buf_h, c, st->p.custom.user_data);
        break;
    default:
        memcpy(dst, src, total * sizeof(float));
        break;
    }
}

static bool cv_strip_validate_tensor(const RCRE_Tensor* t, size_t* out_h, size_t* out_w, size_t* out_c) {
    if (!t || !t->data || t->dtype != RCRE_DTYPE_F32) return false;
    if (t->ndim == 2) {
        size_t h = t->shape[0], w = t->shape[1];
        if (h == 0 || w == 0) return false;
        if (t->strides[1] != 1 || t->strides[0] != (int64_t)w) return false;
        *out_h = h; *out_w = w; *out_c = 1U;
        return true;
    }
    if (t->ndim == 3) {
        size_t h = t->shape[0], w = t->shape[1], c = t->shape[2];
        if (h == 0 || w == 0 || c == 0) return false;
        if (t->strides[2] != 1 || t->strides[1] != (int64_t)c || t->strides[0] != (int64_t)(w * c)) {
            return false;
        }
        *out_h = h; *out_w = w; *out_c = c;
        return true;
    }
    return false;
}

void rcre_cv_strip_pipeline_init(RCRE_CV_StripPipeline* p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->strip_height = 64U;
}

RCRE_NODISCARD int rcre_cv_strip_pipeline_add(RCRE_CV_StripPipeline* p, RCRE_CV_StripStage stage) {
    if (!p || p->count >= RCRE_CV_STRIP_MAX_STAGES) return RCRE_ERR_INVALID_ARG;
    switch (stage.type) {
    case RCRE_CV_STAGE_SCALE_SHIFT:
    case RCRE_CV_STAGE_CLAMP:
    case RCRE_CV_STAGE_CONTRAST:
    case RCRE_CV_STAGE_NEGATE:
    case RCRE_CV_STAGE_THRESHOLD:
    case RCRE_CV_STAGE_RGB_TO_GRAY:
    case RCRE_CV_STAGE_SOBEL_MAG:
        break;
    case RCRE_CV_STAGE_GAMMA:
        if (stage.p.gamma.gamma <= 0.0f) return RCRE_ERR_INVALID_ARG;
        break;
    case RCRE_CV_STAGE_CONVOLVE_2D:
        if (stage.p.convolve.ksize < 1 || stage.p.convolve.ksize > 7 ||
            (stage.p.convolve.ksize % 2) == 0) {
            return RCRE_ERR_INVALID_ARG;
        }
        break;
    case RCRE_CV_STAGE_GAUSSIAN_BLUR:
        if (stage.p.blur.sigma <= 0.0f) return RCRE_ERR_INVALID_ARG;
        break;
    case RCRE_CV_STAGE_SHARPEN:
        if (stage.p.sharpen.sigma <= 0.0f) return RCRE_ERR_INVALID_ARG;
        break;
    case RCRE_CV_STAGE_MORPHOLOGY:
        if (stage.p.morph.radius < 1 || stage.p.morph.radius > 64) return RCRE_ERR_INVALID_ARG;
        break;
    case RCRE_CV_STAGE_CUSTOM:
        if (!stage.p.custom.fn || stage.p.custom.halo_radius < 0 || stage.p.custom.halo_radius > 128) {
            return RCRE_ERR_INVALID_ARG;
        }
        break;
    default:
        return RCRE_ERR_INVALID_ARG;
    }
    p->stages[p->count++] = stage;
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_cv_strip_pipeline_halo(const RCRE_CV_StripPipeline* p) {
    if (!p) return 0;
    int halo = 0;
    for (size_t i = 0; i < p->count; ++i) {
        halo += cv_strip_stage_halo(&p->stages[i]);
    }
    return halo;
}

RCRE_NODISCARD size_t rcre_cv_strip_pipeline_scratch_bytes(const RCRE_CV_StripPipeline* p,
                                                           size_t width, size_t channels,
                                                           size_t num_workers) {
    if (!p || width == 0 || channels == 0) return 0;
    size_t strip_h = p->strip_height ? p->strip_height : 64U;
    int halo = rcre_cv_strip_pipeline_halo(p);
    size_t buf_h = strip_h + 2U * (size_t)halo;
    size_t per_worker = width * buf_h * channels * sizeof(float) * 3U + 4096U;
    if (num_workers == 0) num_workers = 1U;
    return per_worker * num_workers;
}

typedef struct {
    const RCRE_CV_StripPipeline* pipe;
    const float* src;
    float*       dst;
    size_t       w, h, c;
    size_t       strip_h;
    int          halo;
    uint8_t**    worker_arenas;
    size_t       arena_bytes;
} CVStripCtx;

static void cv_strip_reclamp_edges(float* buf, size_t w, size_t buf_h, size_t c,
                                   size_t y0, size_t h, size_t halo) {
    if (halo == 0 || buf_h == 0) return;
    size_t row_elems = w * c;
    size_t row_bytes = row_elems * sizeof(float);
    if (y0 < halo) {
        size_t top_idx = halo - y0;
        if (top_idx < buf_h) {
            const float* src_row = buf + top_idx * row_elems;
            for (size_t by = 0; by < top_idx; ++by) {
                memcpy(buf + by * row_elems, src_row, row_bytes);
            }
        }
    }
    size_t max_sy = y0 + buf_h - 1U;
    if (max_sy >= halo + h) {
        size_t bot_idx = halo + (h - 1U) - y0;
        if (bot_idx + 1U < buf_h) {
            const float* src_row = buf + bot_idx * row_elems;
            for (size_t by = bot_idx + 1U; by < buf_h; ++by) {
                memcpy(buf + by * row_elems, src_row, row_bytes);
            }
        }
    }
}

static void cv_strip_worker_task(void* arg, size_t task_id, size_t worker_id) {
    CVStripCtx* ctx = (CVStripCtx*)arg;
    size_t y0 = task_id * ctx->strip_h;
    size_t y1 = y0 + ctx->strip_h;
    if (y1 > ctx->h) y1 = ctx->h;
    if (y0 >= y1) return;

    size_t out_h = y1 - y0;
    size_t halo = (size_t)ctx->halo;
    size_t buf_h = out_h + 2U * halo;
    size_t row_elems = ctx->w * ctx->c;
    size_t row_bytes = row_elems * sizeof(float);
    size_t buf_bytes = buf_h * row_bytes;

    RCRE_Arena local;
    if (rcre_arena_from_buffer(&local, ctx->worker_arenas[worker_id], ctx->arena_bytes) != RCRE_OK) {
        return;
    }
    float* a   = (float*)rcre_arena_alloc(&local, buf_bytes, 64);
    float* b   = (float*)rcre_arena_alloc(&local, buf_bytes, 64);
    float* aux = (float*)rcre_arena_alloc(&local, buf_bytes, 64);
    if (!a || !b || !aux) return;

    for (size_t by = 0; by < buf_h; ++by) {
        int sy_raw = (int)y0 + (int)by - ctx->halo;
        size_t sy = cv_strip_clamp_idx(sy_raw, ctx->h);
        memcpy(a + by * row_elems, ctx->src + sy * row_elems, row_bytes);
    }

    float* cur = a;
    float* nxt = b;
    for (size_t i = 0; i < ctx->pipe->count; ++i) {
        const RCRE_CV_StripStage* st = &ctx->pipe->stages[i];
        if (st->type == RCRE_CV_STAGE_MORPHOLOGY &&
            (st->p.morph.op == RCRE_CV_MORPH_OPEN || st->p.morph.op == RCRE_CV_MORPH_CLOSE)) {
            int rad = st->p.morph.radius;
            bool pa = st->p.morph.preserve_alpha;
            bool first_dil = (st->p.morph.op == RCRE_CV_MORPH_CLOSE);
            cv_strip_morph_h(aux, cur, ctx->w, buf_h, ctx->c, rad, first_dil, pa);
            cv_strip_morph_v(nxt, aux, ctx->w, buf_h, ctx->c, rad, first_dil, pa);
            cv_strip_reclamp_edges(nxt, ctx->w, buf_h, ctx->c, y0, ctx->h, halo);
            float* tmp0 = cur; cur = nxt; nxt = tmp0;
            cv_strip_morph_h(aux, cur, ctx->w, buf_h, ctx->c, rad, !first_dil, pa);
            cv_strip_morph_v(nxt, aux, ctx->w, buf_h, ctx->c, rad, !first_dil, pa);
        } else {
            cv_strip_apply_stage(st, cur, nxt, aux, ctx->w, buf_h, ctx->c);
        }
        float* tmp = cur;
        cur = nxt;
        nxt = tmp;

        /* Re-clamp all out-of-image rows (even for strips near, not touching, edges) */
        cv_strip_reclamp_edges(cur, ctx->w, buf_h, ctx->c, y0, ctx->h, halo);
    }

    memcpy(ctx->dst + y0 * row_elems, cur + halo * row_elems, out_h * row_bytes);
}

RCRE_NODISCARD int rcre_cv_strip_pipeline_run(const RCRE_CV_StripPipeline* p,
                                              const RCRE_Tensor* src, RCRE_Tensor* dst,
                                              RCRE_ThreadPool* pool, RCRE_Arena* scratch,
                                              RCRE_CV_StripStats* stats) {
    size_t sh = 0, sw = 0, sc = 0;
    size_t dh = 0, dw = 0, dc = 0;
    if (!p || !cv_strip_validate_tensor(src, &sh, &sw, &sc) ||
        !cv_strip_validate_tensor(dst, &dh, &dw, &dc)) {
        return RCRE_ERR_INVALID_ARG;
    }
    if (sh != dh || sw != dw || sc != dc) {
        return RCRE_ERR_SHAPE_MISMATCH;
    }

    double t0 = cv_strip_now_ms();
    RCRE_CV_StripStats st_out;
    memset(&st_out, 0, sizeof(st_out));

    int halo = rcre_cv_strip_pipeline_halo(p);
    if (p->count == 0) {
        if (dst->data != src->data) {
            memcpy(dst->data, src->data, sh * sw * sc * sizeof(float));
        }
        st_out.elapsed_ms = cv_strip_now_ms() - t0;
        if (stats) *stats = st_out;
        return RCRE_OK;
    }
    if (src->data == dst->data && halo > 0) {
        return RCRE_ERR_INVALID_ARG;
    }

    size_t strip_h = p->strip_height ? p->strip_height : 64U;
    size_t n_strips = (sh + strip_h - 1U) / strip_h;
    size_t n_workers = 1U;
#ifndef __EMSCRIPTEN__
    if (pool && n_strips >= 2U) {
        n_workers = rcre_threadpool_worker_count(pool);
    }
#endif
    size_t buf_h = strip_h + 2U * (size_t)halo;
    size_t per_worker_arena = sw * buf_h * sc * sizeof(float) * 3U + 4096U;
    size_t total_needed = n_workers * (per_worker_arena + 64U);

    bool used_arena = false;
    RCRE_ArenaTemp arena_tmp = {0};
    uint8_t** arenas = NULL;

    if (scratch && scratch->buffer && scratch->capacity >= scratch->offset) {
        size_t rem = scratch->capacity - scratch->offset;
        size_t hdr_bytes = n_workers * sizeof(uint8_t*) + 64U;
        if (rem >= hdr_bytes + total_needed) {
            arena_tmp = rcre_arena_temp_begin(scratch);
            arenas = (uint8_t**)rcre_arena_alloc(scratch, n_workers * sizeof(uint8_t*), 64);
            if (arenas) {
                bool ok = true;
                for (size_t w = 0; w < n_workers; ++w) {
                    arenas[w] = (uint8_t*)rcre_arena_alloc(scratch, per_worker_arena, 64);
                    if (!arenas[w]) { ok = false; break; }
                }
                if (ok) {
                    used_arena = true;
                } else {
                    rcre_arena_temp_end(arena_tmp);
                    arenas = NULL;
                }
            } else {
                rcre_arena_temp_end(arena_tmp);
            }
        }
    }

    if (!used_arena) {
        arenas = (uint8_t**)calloc(n_workers, sizeof(uint8_t*));
        if (!arenas) return RCRE_ERR_OUT_OF_MEMORY;
        for (size_t w = 0; w < n_workers; ++w) {
            arenas[w] = (uint8_t*)malloc(per_worker_arena);
            if (!arenas[w]) {
                for (size_t j = 0; j < w; ++j) free(arenas[j]);
                free(arenas);
                return RCRE_ERR_OUT_OF_MEMORY;
            }
        }
    }

    CVStripCtx ctx = {
        .pipe          = p,
        .src           = (const float*)src->data,
        .dst           = (float*)dst->data,
        .w             = sw,
        .h             = sh,
        .c             = sc,
        .strip_h       = strip_h,
        .halo          = halo,
        .worker_arenas = arenas,
        .arena_bytes   = per_worker_arena
    };

#ifdef __EMSCRIPTEN__
    for (size_t s = 0; s < n_strips; ++s) cv_strip_worker_task(&ctx, s, 0);
#else
    if (!pool || n_strips < 2U) {
        for (size_t s = 0; s < n_strips; ++s) cv_strip_worker_task(&ctx, s, 0);
    } else {
        rcre_threadpool_parallel_for_indexed(pool, n_strips, cv_strip_worker_task, &ctx);
    }
#endif

    if (used_arena) {
        rcre_arena_temp_end(arena_tmp);
    } else {
        for (size_t w = 0; w < n_workers; ++w) free(arenas[w]);
        free(arenas);
    }

    st_out.peak_scratch_bytes = per_worker_arena;
    st_out.total_scratch_bytes = per_worker_arena * n_workers;
    st_out.eager_equiv_bytes = p->count * sh * sw * sc * sizeof(float);
    st_out.strips_processed = n_strips;
    st_out.cumulative_halo = halo;
    st_out.elapsed_ms = cv_strip_now_ms() - t0;
    if (stats) *stats = st_out;
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_cv_strip_pipeline_run_eager(const RCRE_CV_StripPipeline* p,
                                                    const RCRE_Tensor* src, RCRE_Tensor* dst,
                                                    RCRE_Arena* scratch,
                                                    RCRE_CV_StripStats* stats) {
    size_t sh = 0, sw = 0, sc = 0;
    size_t dh = 0, dw = 0, dc = 0;
    if (!p || !cv_strip_validate_tensor(src, &sh, &sw, &sc) ||
        !cv_strip_validate_tensor(dst, &dh, &dw, &dc)) {
        return RCRE_ERR_INVALID_ARG;
    }
    if (sh != dh || sw != dw || sc != dc) {
        return RCRE_ERR_SHAPE_MISMATCH;
    }

    double t0 = cv_strip_now_ms();
    RCRE_CV_StripStats st_out;
    memset(&st_out, 0, sizeof(st_out));

    size_t plane_bytes = sh * sw * sc * sizeof(float);
    int halo = rcre_cv_strip_pipeline_halo(p);
    if (p->count == 0) {
        if (dst->data != src->data) memcpy(dst->data, src->data, plane_bytes);
        st_out.elapsed_ms = cv_strip_now_ms() - t0;
        if (stats) *stats = st_out;
        return RCRE_OK;
    }

    bool used_arena = false;
    RCRE_ArenaTemp arena_tmp = {0};
    float* a = NULL;
    float* b = NULL;
    float* aux = NULL;

    if (scratch && scratch->buffer && scratch->capacity >= scratch->offset &&
        (scratch->capacity - scratch->offset) >= (plane_bytes * 3U + 192U)) {
        arena_tmp = rcre_arena_temp_begin(scratch);
        a   = (float*)rcre_arena_alloc(scratch, plane_bytes, 64);
        b   = (float*)rcre_arena_alloc(scratch, plane_bytes, 64);
        aux = (float*)rcre_arena_alloc(scratch, plane_bytes, 64);
        if (a && b && aux) {
            used_arena = true;
        } else {
            rcre_arena_temp_end(arena_tmp);
            a = b = aux = NULL;
        }
    }
    if (!used_arena) {
        a   = (float*)malloc(plane_bytes);
        b   = (float*)malloc(plane_bytes);
        aux = (float*)malloc(plane_bytes);
        if (!a || !b || !aux) {
            free(a); free(b); free(aux);
            return RCRE_ERR_OUT_OF_MEMORY;
        }
    }

    memcpy(a, src->data, plane_bytes);
    float* cur = a;
    float* nxt = b;
    for (size_t i = 0; i < p->count; ++i) {
        cv_strip_apply_stage(&p->stages[i], cur, nxt, aux, sw, sh, sc);
        float* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    memcpy(dst->data, cur, plane_bytes);

    if (used_arena) {
        rcre_arena_temp_end(arena_tmp);
    } else {
        free(a); free(b); free(aux);
    }

    st_out.peak_scratch_bytes = plane_bytes * 3U;
    st_out.total_scratch_bytes = plane_bytes * 3U;
    st_out.eager_equiv_bytes = p->count * plane_bytes;
    st_out.strips_processed = 1U;
    st_out.cumulative_halo = halo;
    st_out.elapsed_ms = cv_strip_now_ms() - t0;
    if (stats) *stats = st_out;
    return RCRE_OK;
}
