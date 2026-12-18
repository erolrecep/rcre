/**
 * @file rm_simd.c
 * @brief Hardware-specialized RGBA float32 raster micro-kernels.
 *
 * Implements the K3b sliding-window insight: one RGBA pixel occupies exactly
 * one 128-bit SIMD register (R, G, B, A lanes), keeping 2 adjacent pixels in
 * registers across columns to eliminate redundant loads and AoS<->SoA transposes.
 *
 * Backends:
 *   - ARM NEON 128-bit  (__aarch64__ / __ARM_NEON)
 *   - x86 AVX2 256-bit  (__AVX2__)
 *   - WASM SIMD128      (__wasm_simd128__)
 *   - ISO C23 Scalar    (portable reference fallback)
 */

#include "rcre_magick.h"

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define RM_USE_NEON 1
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define RM_USE_WASM_SIMD 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define RM_USE_AVX2 1
#endif

const char* rm_simd_backend_name(void) {
#if defined(RM_USE_NEON)
    return "ARM NEON 128-bit (RGBA-in-register)";
#elif defined(RM_USE_AVX2)
    return "x86 AVX2 256-bit (2xRGBA)";
#elif defined(RM_USE_WASM_SIMD)
    return "WASM SIMD128 (RGBA-in-register)";
#else
    return "ISO C23 Scalar";
#endif
}

static inline float clamp01(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

void rm_simd_convolve3x3_scalar_rows(float* dst, const float* src,
                                     uint32_t w, uint32_t h,
                                     uint32_t y0, uint32_t y1,
                                     const float k[9], bool preserve_alpha) {
    const int32_t wi = (int32_t)w;
    const int32_t hi = (int32_t)h;
    for (uint32_t y = y0; y < y1; ++y) {
        const int32_t ym = clamp_i32((int32_t)y - 1, 0, hi - 1);
        const int32_t yc = (int32_t)y;
        const int32_t yp = clamp_i32((int32_t)y + 1, 0, hi - 1);
        const float* r0 = src + (size_t)ym * w * 4U;
        const float* r1 = src + (size_t)yc * w * 4U;
        const float* r2 = src + (size_t)yp * w * 4U;
        float* drow = dst + (size_t)y * w * 4U;

        for (int32_t x = 0; x < wi; ++x) {
            const int32_t xm = clamp_i32(x - 1, 0, wi - 1);
            const int32_t xp = clamp_i32(x + 1, 0, wi - 1);
            const float* p00 = r0 + (size_t)xm * 4U;
            const float* p01 = r0 + (size_t)x  * 4U;
            const float* p02 = r0 + (size_t)xp * 4U;
            const float* p10 = r1 + (size_t)xm * 4U;
            const float* p11 = r1 + (size_t)x  * 4U;
            const float* p12 = r1 + (size_t)xp * 4U;
            const float* p20 = r2 + (size_t)xm * 4U;
            const float* p21 = r2 + (size_t)x  * 4U;
            const float* p22 = r2 + (size_t)xp * 4U;

            float* dp = drow + (size_t)x * 4U;
            for (int c = 0; c < 4; ++c) {
                float acc = p00[c] * k[0] + p01[c] * k[1] + p02[c] * k[2]
                          + p10[c] * k[3] + p11[c] * k[4] + p12[c] * k[5]
                          + p20[c] * k[6] + p21[c] * k[7] + p22[c] * k[8];
                dp[c] = clamp01(acc);
            }
            if (preserve_alpha) dp[3] = p11[3];
        }
    }
}

void rm_simd_convolve3x3_rows(float* dst, const float* src,
                              uint32_t w, uint32_t h,
                              uint32_t y0, uint32_t y1,
                              const float k[9], bool preserve_alpha) {
#if defined(RM_USE_NEON)
    if (w < 3) {
        rm_simd_convolve3x3_scalar_rows(dst, src, w, h, y0, y1, k, preserve_alpha);
        return;
    }
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t k0 = vdupq_n_f32(k[0]), k1 = vdupq_n_f32(k[1]), k2 = vdupq_n_f32(k[2]);
    const float32x4_t k3 = vdupq_n_f32(k[3]), k4 = vdupq_n_f32(k[4]), k5 = vdupq_n_f32(k[5]);
    const float32x4_t k6 = vdupq_n_f32(k[6]), k7 = vdupq_n_f32(k[7]), k8 = vdupq_n_f32(k[8]);
    const int32_t hi = (int32_t)h;

    for (uint32_t y = y0; y < y1; ++y) {
        const float* r0 = src + (size_t)clamp_i32((int32_t)y - 1, 0, hi - 1) * w * 4U;
        const float* r1 = src + (size_t)y * w * 4U;
        const float* r2 = src + (size_t)clamp_i32((int32_t)y + 1, 0, hi - 1) * w * 4U;
        float* drow = dst + (size_t)y * w * 4U;

        /* Left border pixel x = 0 */
        float32x4_t a0 = vld1q_f32(r0);
        float32x4_t b0 = a0;
        float32x4_t c0 = vld1q_f32(r0 + 4);
        float32x4_t a1 = vld1q_f32(r1);
        float32x4_t b1 = a1;
        float32x4_t c1 = vld1q_f32(r1 + 4);
        float32x4_t a2 = vld1q_f32(r2);
        float32x4_t b2 = a2;
        float32x4_t c2 = vld1q_f32(r2 + 4);

        for (uint32_t x = 0; x < w; ++x) {
            float32x4_t acc = vmulq_f32(a0, k0);
            acc = vaddq_f32(acc, vmulq_f32(b0, k1));
            acc = vaddq_f32(acc, vmulq_f32(c0, k2));
            acc = vaddq_f32(acc, vmulq_f32(a1, k3));
            acc = vaddq_f32(acc, vmulq_f32(b1, k4));
            acc = vaddq_f32(acc, vmulq_f32(c1, k5));
            acc = vaddq_f32(acc, vmulq_f32(a2, k6));
            acc = vaddq_f32(acc, vmulq_f32(b2, k7));
            acc = vaddq_f32(acc, vmulq_f32(c2, k8));
            acc = vminq_f32(vmaxq_f32(acc, zero), one);
            if (preserve_alpha) acc = vsetq_lane_f32(vgetq_lane_f32(b1, 3), acc, 3);
            vst1q_f32(drow + (size_t)x * 4U, acc);

            /* Slide register window forward by 1 pixel (only 3 loads per pixel!) */
            a0 = b0; b0 = c0;
            a1 = b1; b1 = c1;
            a2 = b2; b2 = c2;
            uint32_t nx = x + 2;
            if (nx < w) {
                c0 = vld1q_f32(r0 + (size_t)nx * 4U);
                c1 = vld1q_f32(r1 + (size_t)nx * 4U);
                c2 = vld1q_f32(r2 + (size_t)nx * 4U);
            }
        }
    }
#elif defined(RM_USE_WASM_SIMD)
    if (w < 3) {
        rm_simd_convolve3x3_scalar_rows(dst, src, w, h, y0, y1, k, preserve_alpha);
        return;
    }
    const v128_t zero = wasm_f32x4_splat(0.0f);
    const v128_t one  = wasm_f32x4_splat(1.0f);
    const v128_t k0 = wasm_f32x4_splat(k[0]), k1 = wasm_f32x4_splat(k[1]), k2 = wasm_f32x4_splat(k[2]);
    const v128_t k3 = wasm_f32x4_splat(k[3]), k4 = wasm_f32x4_splat(k[4]), k5 = wasm_f32x4_splat(k[5]);
    const v128_t k6 = wasm_f32x4_splat(k[6]), k7 = wasm_f32x4_splat(k[7]), k8 = wasm_f32x4_splat(k[8]);
    const int32_t hi = (int32_t)h;

    for (uint32_t y = y0; y < y1; ++y) {
        const float* r0 = src + (size_t)clamp_i32((int32_t)y - 1, 0, hi - 1) * w * 4U;
        const float* r1 = src + (size_t)y * w * 4U;
        const float* r2 = src + (size_t)clamp_i32((int32_t)y + 1, 0, hi - 1) * w * 4U;
        float* drow = dst + (size_t)y * w * 4U;

        v128_t a0 = wasm_v128_load(r0), b0 = a0, c0 = wasm_v128_load(r0 + 4);
        v128_t a1 = wasm_v128_load(r1), b1 = a1, c1 = wasm_v128_load(r1 + 4);
        v128_t a2 = wasm_v128_load(r2), b2 = a2, c2 = wasm_v128_load(r2 + 4);

        for (uint32_t x = 0; x < w; ++x) {
            v128_t acc = wasm_f32x4_mul(a0, k0);
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(b0, k1));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(c0, k2));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(a1, k3));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(b1, k4));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(c1, k5));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(a2, k6));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(b2, k7));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(c2, k8));
            acc = wasm_f32x4_min(wasm_f32x4_max(acc, zero), one);
            if (preserve_alpha) acc = wasm_f32x4_replace_lane(acc, 3, wasm_f32x4_extract_lane(b1, 3));
            wasm_v128_store(drow + (size_t)x * 4U, acc);

            a0 = b0; b0 = c0;
            a1 = b1; b1 = c1;
            a2 = b2; b2 = c2;
            uint32_t nx = x + 2;
            if (nx < w) {
                c0 = wasm_v128_load(r0 + (size_t)nx * 4U);
                c1 = wasm_v128_load(r1 + (size_t)nx * 4U);
                c2 = wasm_v128_load(r2 + (size_t)nx * 4U);
            }
        }
    }
#elif defined(RM_USE_AVX2)
    if (w < 4) {
        rm_simd_convolve3x3_scalar_rows(dst, src, w, h, y0, y1, k, preserve_alpha);
        return;
    }
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 k0 = _mm256_set1_ps(k[0]), k1 = _mm256_set1_ps(k[1]), k2 = _mm256_set1_ps(k[2]);
    const __m256 k3 = _mm256_set1_ps(k[3]), k4 = _mm256_set1_ps(k[4]), k5 = _mm256_set1_ps(k[5]);
    const __m256 k6 = _mm256_set1_ps(k[6]), k7 = _mm256_set1_ps(k[7]), k8 = _mm256_set1_ps(k[8]);
    const int32_t hi = (int32_t)h;

    for (uint32_t y = y0; y < y1; ++y) {
        const float* r0 = src + (size_t)clamp_i32((int32_t)y - 1, 0, hi - 1) * w * 4U;
        const float* r1 = src + (size_t)y * w * 4U;
        const float* r2 = src + (size_t)clamp_i32((int32_t)y + 1, 0, hi - 1) * w * 4U;
        float* drow = dst + (size_t)y * w * 4U;

        rm_simd_convolve3x3_scalar_rows(dst, src, w, h, y, y + 1, k, preserve_alpha);
        uint32_t x = 1;
        for (; x + 1 < w - 1; x += 2) {
            const size_t o = (size_t)x * 4U;
            __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(r0 + o - 4), k0);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r0 + o), k1));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r0 + o + 4), k2));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r1 + o - 4), k3));
            __m256 c1 = _mm256_loadu_ps(r1 + o);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(c1, k4));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r1 + o + 4), k5));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r2 + o - 4), k6));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r2 + o), k7));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(r2 + o + 4), k8));
            acc = _mm256_min_ps(_mm256_max_ps(acc, zero), one);
            _mm256_storeu_ps(drow + o, acc);
            if (preserve_alpha) {
                drow[o + 3] = r1[o + 3];
                drow[o + 7] = r1[o + 7];
            }
        }
    }
#else
    rm_simd_convolve3x3_scalar_rows(dst, src, w, h, y0, y1, k, preserve_alpha);
#endif
}

void rm_simd_blur_h_rows(float* dst, const float* src,
                         uint32_t w, uint32_t y0, uint32_t y1,
                         const float* k, int radius, bool preserve_alpha) {
    const int32_t wi = (int32_t)w;
#if defined(RM_USE_NEON)
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    for (uint32_t y = y0; y < y1; ++y) {
        const float* srow = src + (size_t)y * w * 4U;
        float* drow = dst + (size_t)y * w * 4U;
        /* Interior fast path: zero clamping branches */
        int32_t x_lo = (radius < wi) ? radius : wi;
        int32_t x_hi = (wi > radius) ? (wi - radius) : 0;

        for (int32_t x = 0; x < x_lo; ++x) {
            float32x4_t acc = zero;
            for (int t = -radius; t <= radius; ++t) {
                int32_t sx = clamp_i32(x + t, 0, wi - 1);
                acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(srow + (size_t)sx * 4U), vdupq_n_f32(k[t + radius])));
            }
            acc = vminq_f32(vmaxq_f32(acc, zero), one);
            if (preserve_alpha) acc = vsetq_lane_f32(srow[(size_t)x * 4U + 3], acc, 3);
            vst1q_f32(drow + (size_t)x * 4U, acc);
        }
        for (int32_t x = x_lo; x < x_hi; ++x) {
            float32x4_t acc = zero;
            const float* base = srow + (size_t)(x - radius) * 4U;
            const int n = 2 * radius + 1;
            for (int i = 0; i < n; ++i) {
                acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(base + (size_t)i * 4U), vdupq_n_f32(k[i])));
            }
            acc = vminq_f32(vmaxq_f32(acc, zero), one);
            if (preserve_alpha) acc = vsetq_lane_f32(srow[(size_t)x * 4U + 3], acc, 3);
            vst1q_f32(drow + (size_t)x * 4U, acc);
        }
        for (int32_t x = (x_hi > x_lo ? x_hi : x_lo); x < wi; ++x) {
            float32x4_t acc = zero;
            for (int t = -radius; t <= radius; ++t) {
                int32_t sx = clamp_i32(x + t, 0, wi - 1);
                acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(srow + (size_t)sx * 4U), vdupq_n_f32(k[t + radius])));
            }
            acc = vminq_f32(vmaxq_f32(acc, zero), one);
            if (preserve_alpha) acc = vsetq_lane_f32(srow[(size_t)x * 4U + 3], acc, 3);
            vst1q_f32(drow + (size_t)x * 4U, acc);
        }
    }
#elif defined(RM_USE_WASM_SIMD)
    const v128_t zero = wasm_f32x4_splat(0.0f);
    const v128_t one  = wasm_f32x4_splat(1.0f);
    for (uint32_t y = y0; y < y1; ++y) {
        const float* srow = src + (size_t)y * w * 4U;
        float* drow = dst + (size_t)y * w * 4U;
        for (int32_t x = 0; x < wi; ++x) {
            v128_t acc = zero;
            for (int t = -radius; t <= radius; ++t) {
                int32_t sx = clamp_i32(x + t, 0, wi - 1);
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(srow + (size_t)sx * 4U),
                                                         wasm_f32x4_splat(k[t + radius])));
            }
            acc = wasm_f32x4_min(wasm_f32x4_max(acc, zero), one);
            if (preserve_alpha) acc = wasm_f32x4_replace_lane(acc, 3, srow[(size_t)x * 4U + 3]);
            wasm_v128_store(drow + (size_t)x * 4U, acc);
        }
    }
#else
    for (uint32_t y = y0; y < y1; ++y) {
        const float* srow = src + (size_t)y * w * 4U;
        float* drow = dst + (size_t)y * w * 4U;
        for (int32_t x = 0; x < wi; ++x) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int t = -radius; t <= radius; ++t) {
                int32_t sx = clamp_i32(x + t, 0, wi - 1);
                float kv = k[t + radius];
                const float* p = srow + (size_t)sx * 4U;
                acc[0] += p[0] * kv;
                acc[1] += p[1] * kv;
                acc[2] += p[2] * kv;
                acc[3] += p[3] * kv;
            }
            float* dp = drow + (size_t)x * 4U;
            dp[0] = clamp01(acc[0]);
            dp[1] = clamp01(acc[1]);
            dp[2] = clamp01(acc[2]);
            dp[3] = preserve_alpha ? srow[(size_t)x * 4U + 3] : clamp01(acc[3]);
        }
    }
#endif
}

void rm_simd_blur_v_rows(float* dst, const float* src,
                         uint32_t w, uint32_t h,
                         uint32_t y0, uint32_t y1,
                         const float* k, int radius, bool preserve_alpha) {
    const int32_t hi = (int32_t)h;
    const size_t stride = (size_t)w * 4U;
    const int n = 2 * radius + 1;
#if defined(RM_USE_NEON)
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    for (uint32_t y = y0; y < y1; ++y) {
        float* drow = dst + (size_t)y * stride;
        const float* srow_c = src + (size_t)y * stride;
        for (uint32_t x = 0; x < w; ++x) {
            float32x4_t acc = zero;
            for (int i = 0; i < n; ++i) {
                int32_t sy = clamp_i32((int32_t)y + i - radius, 0, hi - 1);
                const float* p = src + (size_t)sy * stride + (size_t)x * 4U;
                acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(p), vdupq_n_f32(k[i])));
            }
            acc = vminq_f32(vmaxq_f32(acc, zero), one);
            if (preserve_alpha) acc = vsetq_lane_f32(srow_c[(size_t)x * 4U + 3], acc, 3);
            vst1q_f32(drow + (size_t)x * 4U, acc);
        }
    }
#elif defined(RM_USE_WASM_SIMD)
    const v128_t zero = wasm_f32x4_splat(0.0f);
    const v128_t one  = wasm_f32x4_splat(1.0f);
    for (uint32_t y = y0; y < y1; ++y) {
        float* drow = dst + (size_t)y * stride;
        const float* srow_c = src + (size_t)y * stride;
        for (uint32_t x = 0; x < w; ++x) {
            v128_t acc = zero;
            for (int i = 0; i < n; ++i) {
                int32_t sy = clamp_i32((int32_t)y + i - radius, 0, hi - 1);
                const float* p = src + (size_t)sy * stride + (size_t)x * 4U;
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(p), wasm_f32x4_splat(k[i])));
            }
            acc = wasm_f32x4_min(wasm_f32x4_max(acc, zero), one);
            if (preserve_alpha) acc = wasm_f32x4_replace_lane(acc, 3, srow_c[(size_t)x * 4U + 3]);
            wasm_v128_store(drow + (size_t)x * 4U, acc);
        }
    }
#else
    for (uint32_t y = y0; y < y1; ++y) {
        float* drow = dst + (size_t)y * stride;
        const float* srow_c = src + (size_t)y * stride;
        for (uint32_t x = 0; x < w; ++x) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < n; ++i) {
                int32_t sy = clamp_i32((int32_t)y + i - radius, 0, hi - 1);
                const float* p = src + (size_t)sy * stride + (size_t)x * 4U;
                float kv = k[i];
                acc[0] += p[0] * kv;
                acc[1] += p[1] * kv;
                acc[2] += p[2] * kv;
                acc[3] += p[3] * kv;
            }
            float* dp = drow + (size_t)x * 4U;
            dp[0] = clamp01(acc[0]);
            dp[1] = clamp01(acc[1]);
            dp[2] = clamp01(acc[2]);
            dp[3] = preserve_alpha ? srow_c[(size_t)x * 4U + 3] : clamp01(acc[3]);
        }
    }
#endif
}

void rm_simd_resample_h_row(float* dst_row, const float* src_row,
                            uint32_t dst_w, int32_t src_w,
                            const int32_t* starts, const int32_t* counts,
                            const float* weights, size_t max_taps) {
    (void)src_w;
#if defined(RM_USE_NEON)
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    for (uint32_t x = 0; x < dst_w; ++x) {
        const int32_t st = starts[x];
        const int32_t nt = counts[x];
        const float* wg  = weights + (size_t)x * max_taps;
        float32x4_t acc  = zero;
        const float* sp  = src_row + (size_t)st * 4U;
        for (int32_t i = 0; i < nt; ++i) {
            acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(sp + (size_t)i * 4U), vdupq_n_f32(wg[i])));
        }
        vst1q_f32(dst_row + (size_t)x * 4U, vminq_f32(vmaxq_f32(acc, zero), one));
    }
#elif defined(RM_USE_WASM_SIMD)
    const v128_t zero = wasm_f32x4_splat(0.0f);
    const v128_t one  = wasm_f32x4_splat(1.0f);
    for (uint32_t x = 0; x < dst_w; ++x) {
        const int32_t st = starts[x];
        const int32_t nt = counts[x];
        const float* wg  = weights + (size_t)x * max_taps;
        v128_t acc       = zero;
        const float* sp  = src_row + (size_t)st * 4U;
        for (int32_t i = 0; i < nt; ++i) {
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(sp + (size_t)i * 4U),
                                                     wasm_f32x4_splat(wg[i])));
        }
        wasm_v128_store(dst_row + (size_t)x * 4U, wasm_f32x4_min(wasm_f32x4_max(acc, zero), one));
    }
#else
    for (uint32_t x = 0; x < dst_w; ++x) {
        const int32_t st = starts[x];
        const int32_t nt = counts[x];
        const float* wg  = weights + (size_t)x * max_taps;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float* sp = src_row + (size_t)st * 4U;
        for (int32_t i = 0; i < nt; ++i) {
            float wv = wg[i];
            acc[0] += sp[(size_t)i * 4U + 0] * wv;
            acc[1] += sp[(size_t)i * 4U + 1] * wv;
            acc[2] += sp[(size_t)i * 4U + 2] * wv;
            acc[3] += sp[(size_t)i * 4U + 3] * wv;
        }
        float* dp = dst_row + (size_t)x * 4U;
        dp[0] = clamp01(acc[0]);
        dp[1] = clamp01(acc[1]);
        dp[2] = clamp01(acc[2]);
        dp[3] = clamp01(acc[3]);
    }
#endif
}

void rm_simd_resample_v_row(float* dst_row, const float* src,
                            uint32_t w, uint32_t src_h,
                            int32_t start, int32_t count,
                            const float* weights) {
    (void)src_h;
    const size_t stride = (size_t)w * 4U;
#if defined(RM_USE_NEON)
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    for (uint32_t x = 0; x < w; ++x) {
        float32x4_t acc = zero;
        const size_t xo = (size_t)x * 4U;
        for (int32_t i = 0; i < count; ++i) {
            const float* sp = src + (size_t)(start + i) * stride + xo;
            acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(sp), vdupq_n_f32(weights[i])));
        }
        vst1q_f32(dst_row + xo, vminq_f32(vmaxq_f32(acc, zero), one));
    }
#elif defined(RM_USE_WASM_SIMD)
    const v128_t zero = wasm_f32x4_splat(0.0f);
    const v128_t one  = wasm_f32x4_splat(1.0f);
    for (uint32_t x = 0; x < w; ++x) {
        v128_t acc = zero;
        const size_t xo = (size_t)x * 4U;
        for (int32_t i = 0; i < count; ++i) {
            const float* sp = src + (size_t)(start + i) * stride + xo;
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(sp), wasm_f32x4_splat(weights[i])));
        }
        wasm_v128_store(dst_row + xo, wasm_f32x4_min(wasm_f32x4_max(acc, zero), one));
    }
#else
    for (uint32_t x = 0; x < w; ++x) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const size_t xo = (size_t)x * 4U;
        for (int32_t i = 0; i < count; ++i) {
            const float* sp = src + (size_t)(start + i) * stride + xo;
            float wv = weights[i];
            acc[0] += sp[0] * wv;
            acc[1] += sp[1] * wv;
            acc[2] += sp[2] * wv;
            acc[3] += sp[3] * wv;
        }
        float* dp = dst_row + xo;
        dp[0] = clamp01(acc[0]);
        dp[1] = clamp01(acc[1]);
        dp[2] = clamp01(acc[2]);
        dp[3] = clamp01(acc[3]);
    }
#endif
}
