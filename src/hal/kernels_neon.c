/**
 * @file kernels_neon.c
 * @brief ARM NEON 128-bit Vector Micro-Kernels
 * 
 * Satisfies HAL-REQ-03.
 * Targets Apple Silicon (M-series) and ARMv8-A / Cortex processors.
 */

#include "hal_internal.h"
#include "gemm_blis.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#include <string.h>

float rcre_neon_dot_f32(const float* x, const float* y, size_t n) {
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);

    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        float32x4_t x0 = vld1q_f32(&x[i + 0]);
        float32x4_t y0 = vld1q_f32(&y[i + 0]);
        sum0 = vfmaq_f32(sum0, x0, y0);

        float32x4_t x1 = vld1q_f32(&x[i + 4]);
        float32x4_t y1 = vld1q_f32(&y[i + 4]);
        sum1 = vfmaq_f32(sum1, x1, y1);

        float32x4_t x2 = vld1q_f32(&x[i + 8]);
        float32x4_t y2 = vld1q_f32(&y[i + 8]);
        sum2 = vfmaq_f32(sum2, x2, y2);

        float32x4_t x3 = vld1q_f32(&x[i + 12]);
        float32x4_t y3 = vld1q_f32(&y[i + 12]);
        sum3 = vfmaq_f32(sum3, x3, y3);
    }

    /* Accumulate 4 vector sums */
    float32x4_t sum01 = vaddq_f32(sum0, sum1);
    float32x4_t sum23 = vaddq_f32(sum2, sum3);
    float32x4_t sum_all = vaddq_f32(sum01, sum23);

#if defined(__aarch64__)
    float total = vaddvq_f32(sum_all);
#else
    float32x2_t sum_half = vadd_f32(vget_low_f32(sum_all), vget_high_f32(sum_all));
    float total = vget_lane_f32(vpadd_f32(sum_half, sum_half), 0);
#endif

    /* Scalar remainder */
    for (; i < n; ++i) {
        total += x[i] * y[i];
    }

    return total;
}

void rcre_neon_axpy_f32(size_t n, float alpha, const float* x, float* y) {
    float32x4_t a_vec = vdupq_n_f32(alpha);

    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        float32x4_t x0 = vld1q_f32(&x[i + 0]);
        float32x4_t y0 = vld1q_f32(&y[i + 0]);
        vst1q_f32(&y[i + 0], vfmaq_f32(y0, a_vec, x0));

        float32x4_t x1 = vld1q_f32(&x[i + 4]);
        float32x4_t y1 = vld1q_f32(&y[i + 4]);
        vst1q_f32(&y[i + 4], vfmaq_f32(y1, a_vec, x1));

        float32x4_t x2 = vld1q_f32(&x[i + 8]);
        float32x4_t y2 = vld1q_f32(&y[i + 8]);
        vst1q_f32(&y[i + 8], vfmaq_f32(y2, a_vec, x2));

        float32x4_t x3 = vld1q_f32(&x[i + 12]);
        float32x4_t y3 = vld1q_f32(&y[i + 12]);
        vst1q_f32(&y[i + 12], vfmaq_f32(y3, a_vec, x3));
    }

    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

/* ========================================================================= */
/* BLIS-Style Packed F32 GEMM Micro-Kernel                                   */
/*   aarch64: 8x12 (24 accumulators + 2 A + 3 B = 29 NEON regs, zero spills) */
/*   armv7:   4x8  (8 accumulators)                                          */
/* ========================================================================= */
#if defined(__aarch64__)
static void neon_gemm_f32_ukernel_8x12(size_t kc, float alpha,
                                       const float* restrict packA,
                                       const float* restrict packB,
                                       float beta, float* restrict C, size_t ldc) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f);
    float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f), c42 = vdupq_n_f32(0.0f);
    float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f), c52 = vdupq_n_f32(0.0f);
    float32x4_t c60 = vdupq_n_f32(0.0f), c61 = vdupq_n_f32(0.0f), c62 = vdupq_n_f32(0.0f);
    float32x4_t c70 = vdupq_n_f32(0.0f), c71 = vdupq_n_f32(0.0f), c72 = vdupq_n_f32(0.0f);

    const float* pa = packA;
    const float* pb = packB;

    #define RCRE_NEON_F32_STEP() do { \
        float32x4_t b0 = vld1q_f32(pb + 0); \
        float32x4_t b1 = vld1q_f32(pb + 4); \
        float32x4_t b2 = vld1q_f32(pb + 8); \
        float32x4_t a0 = vld1q_f32(pa + 0); \
        float32x4_t a1 = vld1q_f32(pa + 4); \
        c00 = vfmaq_laneq_f32(c00, b0, a0, 0); c01 = vfmaq_laneq_f32(c01, b1, a0, 0); c02 = vfmaq_laneq_f32(c02, b2, a0, 0); \
        c10 = vfmaq_laneq_f32(c10, b0, a0, 1); c11 = vfmaq_laneq_f32(c11, b1, a0, 1); c12 = vfmaq_laneq_f32(c12, b2, a0, 1); \
        c20 = vfmaq_laneq_f32(c20, b0, a0, 2); c21 = vfmaq_laneq_f32(c21, b1, a0, 2); c22 = vfmaq_laneq_f32(c22, b2, a0, 2); \
        c30 = vfmaq_laneq_f32(c30, b0, a0, 3); c31 = vfmaq_laneq_f32(c31, b1, a0, 3); c32 = vfmaq_laneq_f32(c32, b2, a0, 3); \
        c40 = vfmaq_laneq_f32(c40, b0, a1, 0); c41 = vfmaq_laneq_f32(c41, b1, a1, 0); c42 = vfmaq_laneq_f32(c42, b2, a1, 0); \
        c50 = vfmaq_laneq_f32(c50, b0, a1, 1); c51 = vfmaq_laneq_f32(c51, b1, a1, 1); c52 = vfmaq_laneq_f32(c52, b2, a1, 1); \
        c60 = vfmaq_laneq_f32(c60, b0, a1, 2); c61 = vfmaq_laneq_f32(c61, b1, a1, 2); c62 = vfmaq_laneq_f32(c62, b2, a1, 2); \
        c70 = vfmaq_laneq_f32(c70, b0, a1, 3); c71 = vfmaq_laneq_f32(c71, b1, a1, 3); c72 = vfmaq_laneq_f32(c72, b2, a1, 3); \
        pa += 8; \
        pb += 12; \
    } while (0)

    size_t k = 0;
    for (; k + 4 <= kc; k += 4) {
        __builtin_prefetch(pa + 64, 0, 0);
        __builtin_prefetch(pb + 96, 0, 0);
        RCRE_NEON_F32_STEP();
        RCRE_NEON_F32_STEP();
        RCRE_NEON_F32_STEP();
        RCRE_NEON_F32_STEP();
    }
    for (; k < kc; ++k) {
        RCRE_NEON_F32_STEP();
    }
    #undef RCRE_NEON_F32_STEP

    float32x4_t valpha = vdupq_n_f32(alpha);
    if (beta == 0.0f) {
        #define RCRE_NEON_F32_ST0(r, v0, v1, v2) do { \
            vst1q_f32(C + (r) * ldc + 0, vmulq_f32((v0), valpha)); \
            vst1q_f32(C + (r) * ldc + 4, vmulq_f32((v1), valpha)); \
            vst1q_f32(C + (r) * ldc + 8, vmulq_f32((v2), valpha)); \
        } while (0)
        RCRE_NEON_F32_ST0(0, c00, c01, c02);
        RCRE_NEON_F32_ST0(1, c10, c11, c12);
        RCRE_NEON_F32_ST0(2, c20, c21, c22);
        RCRE_NEON_F32_ST0(3, c30, c31, c32);
        RCRE_NEON_F32_ST0(4, c40, c41, c42);
        RCRE_NEON_F32_ST0(5, c50, c51, c52);
        RCRE_NEON_F32_ST0(6, c60, c61, c62);
        RCRE_NEON_F32_ST0(7, c70, c71, c72);
        #undef RCRE_NEON_F32_ST0
    } else if (beta == 1.0f) {
        #define RCRE_NEON_F32_ST1(r, v0, v1, v2) do { \
            float* row = C + (r) * ldc; \
            vst1q_f32(row + 0, vfmaq_f32(vld1q_f32(row + 0), (v0), valpha)); \
            vst1q_f32(row + 4, vfmaq_f32(vld1q_f32(row + 4), (v1), valpha)); \
            vst1q_f32(row + 8, vfmaq_f32(vld1q_f32(row + 8), (v2), valpha)); \
        } while (0)
        RCRE_NEON_F32_ST1(0, c00, c01, c02);
        RCRE_NEON_F32_ST1(1, c10, c11, c12);
        RCRE_NEON_F32_ST1(2, c20, c21, c22);
        RCRE_NEON_F32_ST1(3, c30, c31, c32);
        RCRE_NEON_F32_ST1(4, c40, c41, c42);
        RCRE_NEON_F32_ST1(5, c50, c51, c52);
        RCRE_NEON_F32_ST1(6, c60, c61, c62);
        RCRE_NEON_F32_ST1(7, c70, c71, c72);
        #undef RCRE_NEON_F32_ST1
    } else {
        float32x4_t vbeta = vdupq_n_f32(beta);
        #define RCRE_NEON_F32_STB(r, v0, v1, v2) do { \
            float* row = C + (r) * ldc; \
            vst1q_f32(row + 0, vfmaq_f32(vmulq_f32(vld1q_f32(row + 0), vbeta), (v0), valpha)); \
            vst1q_f32(row + 4, vfmaq_f32(vmulq_f32(vld1q_f32(row + 4), vbeta), (v1), valpha)); \
            vst1q_f32(row + 8, vfmaq_f32(vmulq_f32(vld1q_f32(row + 8), vbeta), (v2), valpha)); \
        } while (0)
        RCRE_NEON_F32_STB(0, c00, c01, c02);
        RCRE_NEON_F32_STB(1, c10, c11, c12);
        RCRE_NEON_F32_STB(2, c20, c21, c22);
        RCRE_NEON_F32_STB(3, c30, c31, c32);
        RCRE_NEON_F32_STB(4, c40, c41, c42);
        RCRE_NEON_F32_STB(5, c50, c51, c52);
        RCRE_NEON_F32_STB(6, c60, c61, c62);
        RCRE_NEON_F32_STB(7, c70, c71, c72);
        #undef RCRE_NEON_F32_STB
    }
}

void rcre_neon_gemm_f32_ex(bool transA, bool transB,
                           size_t M, size_t N, size_t K, float alpha,
                           const float* A, size_t lda,
                           const float* B, size_t ldb,
                           float beta, float* C, size_t ldc,
                           RCRE_Arena* scratch) {
    rcre_blis_gemm_f32_driver(transA, transB, M, N, K, alpha, A, lda, B, ldb,
                              beta, C, ldc, scratch,
                              neon_gemm_f32_ukernel_8x12, 8, 12);
}
#else
static void neon_gemm_f32_ukernel_4x8(size_t kc, float alpha,
                                      const float* restrict packA,
                                      const float* restrict packB,
                                      float beta, float* restrict C, size_t ldc) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);

    for (size_t k = 0; k < kc; ++k) {
        float32x4_t b0 = vld1q_f32(packB + k * 8 + 0);
        float32x4_t b1 = vld1q_f32(packB + k * 8 + 4);
        float32x4_t a0 = vdupq_n_f32(packA[k * 4 + 0]);
        float32x4_t a1 = vdupq_n_f32(packA[k * 4 + 1]);
        float32x4_t a2 = vdupq_n_f32(packA[k * 4 + 2]);
        float32x4_t a3 = vdupq_n_f32(packA[k * 4 + 3]);
        c00 = vfmaq_f32(c00, b0, a0); c01 = vfmaq_f32(c01, b1, a0);
        c10 = vfmaq_f32(c10, b0, a1); c11 = vfmaq_f32(c11, b1, a1);
        c20 = vfmaq_f32(c20, b0, a2); c21 = vfmaq_f32(c21, b1, a2);
        c30 = vfmaq_f32(c30, b0, a3); c31 = vfmaq_f32(c31, b1, a3);
    }

    float32x4_t valpha = vdupq_n_f32(alpha);
    #define RCRE_NEON32_ST(r, v0, v1) do { \
        float* row = C + (r) * ldc; \
        if (beta == 0.0f) { \
            vst1q_f32(row + 0, vmulq_f32((v0), valpha)); \
            vst1q_f32(row + 4, vmulq_f32((v1), valpha)); \
        } else if (beta == 1.0f) { \
            vst1q_f32(row + 0, vfmaq_f32(vld1q_f32(row + 0), (v0), valpha)); \
            vst1q_f32(row + 4, vfmaq_f32(vld1q_f32(row + 4), (v1), valpha)); \
        } else { \
            float32x4_t vbeta = vdupq_n_f32(beta); \
            vst1q_f32(row + 0, vfmaq_f32(vmulq_f32(vld1q_f32(row + 0), vbeta), (v0), valpha)); \
            vst1q_f32(row + 4, vfmaq_f32(vmulq_f32(vld1q_f32(row + 4), vbeta), (v1), valpha)); \
        } \
    } while (0)
    RCRE_NEON32_ST(0, c00, c01);
    RCRE_NEON32_ST(1, c10, c11);
    RCRE_NEON32_ST(2, c20, c21);
    RCRE_NEON32_ST(3, c30, c31);
    #undef RCRE_NEON32_ST
}

void rcre_neon_gemm_f32_ex(bool transA, bool transB,
                           size_t M, size_t N, size_t K, float alpha,
                           const float* A, size_t lda,
                           const float* B, size_t ldb,
                           float beta, float* C, size_t ldc,
                           RCRE_Arena* scratch) {
    rcre_blis_gemm_f32_driver(transA, transB, M, N, K, alpha, A, lda, B, ldb,
                              beta, C, ldc, scratch,
                              neon_gemm_f32_ukernel_4x8, 4, 8);
}
#endif

void rcre_neon_gemm_f32(size_t M, size_t N, size_t K, float alpha,
                        const float* A, size_t lda,
                        const float* B, size_t ldb,
                        float beta, float* C, size_t ldc) {
    rcre_neon_gemm_f32_ex(false, false, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, nullptr);
}

void rcre_neon_rgb_to_gray_u8(const uint8_t* rgb, uint8_t* gray, size_t num_pixels) {
    const uint16x4_t r_coeff = vdup_n_u16(9798);
    const uint16x4_t g_coeff = vdup_n_u16(19235);
    const uint16x4_t b_coeff = vdup_n_u16(3735);
    const uint32x4_t bias    = vdupq_n_u32(16384);

    size_t i = 0;
    for (; i + 7 < num_pixels; i += 8) {
        /* De-interleave 8 RGB pixels (24 bytes) into 3 8-byte registers */
        uint8x8x3_t rgb_vec = vld3_u8(&rgb[i * 3]);

        uint16x8_t r16 = vmovl_u8(rgb_vec.val[0]);
        uint16x8_t g16 = vmovl_u8(rgb_vec.val[1]);
        uint16x8_t b16 = vmovl_u8(rgb_vec.val[2]);

        /* Lower 4 pixels */
        uint32x4_t acc_l = vmull_u16(vget_low_u16(r16), r_coeff);
        acc_l = vmlal_u16(acc_l, vget_low_u16(g16), g_coeff);
        acc_l = vmlal_u16(acc_l, vget_low_u16(b16), b_coeff);
        acc_l = vaddq_u32(acc_l, bias);
        uint16x4_t res_l16 = vshrn_n_u32(acc_l, 15);

        /* Upper 4 pixels */
        uint32x4_t acc_h = vmull_u16(vget_high_u16(r16), r_coeff);
        acc_h = vmlal_u16(acc_h, vget_high_u16(g16), g_coeff);
        acc_h = vmlal_u16(acc_h, vget_high_u16(b16), b_coeff);
        acc_h = vaddq_u32(acc_h, bias);
        uint16x4_t res_h16 = vshrn_n_u32(acc_h, 15);

        uint16x8_t res16 = vcombine_u16(res_l16, res_h16);
        uint8x8_t res8 = vmovn_u16(res16);
        vst1_u8(&gray[i], res8);
    }

    /* Scalar remainder */
    for (; i < num_pixels; ++i) {
        uint32_t r = rgb[i * 3 + 0];
        uint32_t g = rgb[i * 3 + 1];
        uint32_t b = rgb[i * 3 + 2];
        gray[i] = (uint8_t)((9798 * r + 19235 * g + 3735 * b + 16384) >> 15);
    }
}

static inline size_t neon_first_match_16(uint8x16_t cmp) {
    /* Pack 16 0xFF/0x00 bytes into 16 4-bit nibbles in a single 64-bit word */
    uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(cmp), 4);
    uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
    return (size_t)(__builtin_ctzll(mask) >> 2);
}

size_t rcre_neon_find_byte(const uint8_t* hay, size_t len, uint8_t needle) {
    if (!hay || len == 0) {
        return RCRE_NPOS;
    }

    const uint8x16_t vn = vdupq_n_u8(needle);
    size_t i = 0;

    /* 64-byte unrolled fast scan across 4 NEON registers */
    for (; i + 63 < len; i += 64) {
        uint8x16_t c0 = vceqq_u8(vld1q_u8(&hay[i +  0]), vn);
        uint8x16_t c1 = vceqq_u8(vld1q_u8(&hay[i + 16]), vn);
        uint8x16_t c2 = vceqq_u8(vld1q_u8(&hay[i + 32]), vn);
        uint8x16_t c3 = vceqq_u8(vld1q_u8(&hay[i + 48]), vn);

        uint8x16_t any = vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3));
#if defined(__aarch64__)
        if (vmaxvq_u8(any) != 0) {
            if (vmaxvq_u8(c0) != 0) return i +  0 + neon_first_match_16(c0);
            if (vmaxvq_u8(c1) != 0) return i + 16 + neon_first_match_16(c1);
            if (vmaxvq_u8(c2) != 0) return i + 32 + neon_first_match_16(c2);
            return i + 48 + neon_first_match_16(c3);
        }
#else
        uint64x2_t any64 = vreinterpretq_u64_u8(any);
        if ((vgetq_lane_u64(any64, 0) | vgetq_lane_u64(any64, 1)) != 0) {
            for (size_t k = 0; k < 64; ++k) {
                if (hay[i + k] == needle) return i + k;
            }
        }
#endif
    }

    for (; i + 15 < len; i += 16) {
        uint8x16_t c0 = vceqq_u8(vld1q_u8(&hay[i]), vn);
#if defined(__aarch64__)
        if (vmaxvq_u8(c0) != 0) {
            return i + neon_first_match_16(c0);
        }
#else
        uint64x2_t c64 = vreinterpretq_u64_u8(c0);
        if ((vgetq_lane_u64(c64, 0) | vgetq_lane_u64(c64, 1)) != 0) {
            for (size_t k = 0; k < 16; ++k) {
                if (hay[i + k] == needle) return i + k;
            }
        }
#endif
    }

    for (; i < len; ++i) {
        if (hay[i] == needle) {
            return i;
        }
    }
    return RCRE_NPOS;
}

size_t rcre_neon_count_byte(const uint8_t* hay, size_t len, uint8_t needle) {
    if (!hay || len == 0) {
        return 0;
    }

    const uint8x16_t vn = vdupq_n_u8(needle);
    size_t total = 0;
    size_t i = 0;

    /* Accumulate up to 255 iterations in uint8 lanes before widening reduction */
    while (i + 63 < len) {
        uint8x16_t acc0 = vdupq_n_u8(0);
        uint8x16_t acc1 = vdupq_n_u8(0);
        uint8x16_t acc2 = vdupq_n_u8(0);
        uint8x16_t acc3 = vdupq_n_u8(0);

        size_t block_iters = (len - i) / 64;
        if (block_iters > 255) {
            block_iters = 255;
        }
        for (size_t b = 0; b < block_iters; ++b, i += 64) {
            /* vceqq_u8 yields 0xFF (-1 in mod 256) on match; subtracting adds +1 */
            acc0 = vsubq_u8(acc0, vceqq_u8(vld1q_u8(&hay[i +  0]), vn));
            acc1 = vsubq_u8(acc1, vceqq_u8(vld1q_u8(&hay[i + 16]), vn));
            acc2 = vsubq_u8(acc2, vceqq_u8(vld1q_u8(&hay[i + 32]), vn));
            acc3 = vsubq_u8(acc3, vceqq_u8(vld1q_u8(&hay[i + 48]), vn));
        }

        uint16x8_t s16 = vpaddlq_u8(acc0);
        s16 = vpadalq_u8(s16, acc1);
        s16 = vpadalq_u8(s16, acc2);
        s16 = vpadalq_u8(s16, acc3);

        uint32x4_t s32 = vpaddlq_u16(s16);
        uint64x2_t s64 = vpaddlq_u32(s32);
#if defined(__aarch64__)
        total += (size_t)vaddvq_u64(s64);
#else
        total += (size_t)(vgetq_lane_u64(s64, 0) + vgetq_lane_u64(s64, 1));
#endif
    }

    for (; i < len; ++i) {
        total += (size_t)(hay[i] == needle);
    }
    return total;
}

void rcre_neon_gemv_f32(size_t M, size_t K, float alpha,
                        const float* A, size_t lda,
                        const float* x, float beta, float* y) {
    size_t i = 0;
    for (; i + 3 < M; i += 4) {
        const float* r0 = &A[(i + 0) * lda];
        const float* r1 = &A[(i + 1) * lda];
        const float* r2 = &A[(i + 2) * lda];
        const float* r3 = &A[(i + 3) * lda];
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        size_t k = 0;
        for (; k + 3 < K; k += 4) {
            float32x4_t xv = vld1q_f32(&x[k]);
            acc0 = vfmaq_f32(acc0, vld1q_f32(&r0[k]), xv);
            acc1 = vfmaq_f32(acc1, vld1q_f32(&r1[k]), xv);
            acc2 = vfmaq_f32(acc2, vld1q_f32(&r2[k]), xv);
            acc3 = vfmaq_f32(acc3, vld1q_f32(&r3[k]), xv);
        }
        float s0 = vaddvq_f32(acc0), s1 = vaddvq_f32(acc1), s2 = vaddvq_f32(acc2), s3 = vaddvq_f32(acc3);
        for (; k < K; ++k) {
            float xv = x[k];
            s0 += r0[k] * xv;
            s1 += r1[k] * xv;
            s2 += r2[k] * xv;
            s3 += r3[k] * xv;
        }
        y[i + 0] = (beta == 0.0f ? 0.0f : y[i + 0] * beta) + alpha * s0;
        y[i + 1] = (beta == 0.0f ? 0.0f : y[i + 1] * beta) + alpha * s1;
        y[i + 2] = (beta == 0.0f ? 0.0f : y[i + 2] * beta) + alpha * s2;
        y[i + 3] = (beta == 0.0f ? 0.0f : y[i + 3] * beta) + alpha * s3;
    }
    for (; i < M; ++i) {
        float acc = rcre_neon_dot_f32(&A[i * lda], x, K);
        y[i] = (beta == 0.0f ? 0.0f : y[i] * beta) + alpha * acc;
    }
}

int32_t rcre_neon_dot_i8(const int8_t* x, const int8_t* y, size_t n) {
    int32x4_t acc = vdupq_n_s32(0);
    size_t i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; i + 15 < n; i += 16) {
        acc = vdotq_s32(acc, vld1q_s8(&x[i]), vld1q_s8(&y[i]));
    }
#else
    for (; i + 15 < n; i += 16) {
        int8x16_t vx = vld1q_s8(&x[i]);
        int8x16_t vy = vld1q_s8(&y[i]);
        int16x8_t p_lo = vmull_s8(vget_low_s8(vx), vget_low_s8(vy));
        int16x8_t p_hi = vmull_s8(vget_high_s8(vx), vget_high_s8(vy));
        acc = vpadalq_s16(acc, p_lo);
        acc = vpadalq_s16(acc, p_hi);
    }
#endif
    int32_t sum = vaddvq_s32(acc);
    for (; i < n; ++i) {
        sum += (int32_t)x[i] * (int32_t)y[i];
    }
    return sum;
}

/* ========================================================================= */
/* Blocked Register-Tiled INT8 GEMM (Base NEON + SDOT + I8MM)                */
/* ========================================================================= */

static void neon_gemm_i8_ukernel_4x8(size_t kc,
                                     const int8_t* restrict packA,
                                     const int8_t* restrict packB,
                                     bool overwrite, int32_t* restrict C, size_t ldc) {
    int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
    int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0);
    int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0);
    int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0);

    for (size_t k = 0; k < kc; ++k) {
        int16x8_t b = vmovl_s8(vld1_s8(packB + k * 8));
        int16x4_t b0 = vget_low_s16(b);
        int16x4_t b1 = vget_high_s16(b);
        int16_t a0 = (int16_t)packA[k * 4 + 0];
        int16_t a1 = (int16_t)packA[k * 4 + 1];
        int16_t a2 = (int16_t)packA[k * 4 + 2];
        int16_t a3 = (int16_t)packA[k * 4 + 3];
        c00 = vmlal_n_s16(c00, b0, a0); c01 = vmlal_n_s16(c01, b1, a0);
        c10 = vmlal_n_s16(c10, b0, a1); c11 = vmlal_n_s16(c11, b1, a1);
        c20 = vmlal_n_s16(c20, b0, a2); c21 = vmlal_n_s16(c21, b1, a2);
        c30 = vmlal_n_s16(c30, b0, a3); c31 = vmlal_n_s16(c31, b1, a3);
    }

    #define RCRE_NEON_I8_ST(r, v0, v1) do { \
        int32_t* row = C + (r) * ldc; \
        if (overwrite) { \
            vst1q_s32(row + 0, (v0)); \
            vst1q_s32(row + 4, (v1)); \
        } else { \
            vst1q_s32(row + 0, vaddq_s32(vld1q_s32(row + 0), (v0))); \
            vst1q_s32(row + 4, vaddq_s32(vld1q_s32(row + 4), (v1))); \
        } \
    } while (0)
    RCRE_NEON_I8_ST(0, c00, c01);
    RCRE_NEON_I8_ST(1, c10, c11);
    RCRE_NEON_I8_ST(2, c20, c21);
    RCRE_NEON_I8_ST(3, c30, c31);
    #undef RCRE_NEON_I8_ST
}

void rcre_neon_gemm_i8(size_t M, size_t N, size_t K,
                       const int8_t* A, size_t lda,
                       const int8_t* B, size_t ldb,
                       int32_t* C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (K == 0) {
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
                C[i * ldc + j] = 0;
        return;
    }

#ifdef RCRE_FREESTANDING
    enum { MC = 32, NC = 32, KC = 128 };
#else
    enum { MC = 64, NC = 64, KC = 256 };
#endif
    _Alignas(64) int8_t packA[MC * KC];
    _Alignas(64) int8_t packB[KC * NC];
    _Alignas(64) int32_t c_tmp[4 * 8];

    for (size_t jc = 0; jc < N; jc += NC) {
        size_t nc = (jc + NC < N) ? NC : N - jc;
        for (size_t pc = 0; pc < K; pc += KC) {
            size_t kc = (pc + KC < K) ? KC : K - pc;
            bool overwrite = (pc == 0);

            for (size_t jr = 0; jr < nc; jr += 8) {
                size_t nr = (jr + 8 < nc) ? 8 : nc - jr;
                int8_t* dst = packB + jr * kc;
                for (size_t k = 0; k < kc; ++k) {
                    const int8_t* src = B + (pc + k) * ldb + (jc + jr);
                    size_t c = 0;
                    for (; c < nr; ++c) dst[k * 8 + c] = src[c];
                    for (; c < 8; ++c) dst[k * 8 + c] = 0;
                }
            }

            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = (ic + MC < M) ? MC : M - ic;
                for (size_t ir = 0; ir < mc; ir += 4) {
                    size_t mr = (ir + 4 < mc) ? 4 : mc - ir;
                    int8_t* dst = packA + ir * kc;
                    for (size_t k = 0; k < kc; ++k) {
                        size_t r = 0;
                        for (; r < mr; ++r) dst[k * 4 + r] = A[(ic + ir + r) * lda + (pc + k)];
                        for (; r < 4; ++r) dst[k * 4 + r] = 0;
                    }
                }

                for (size_t jr = 0; jr < nc; jr += 8) {
                    size_t nr = (jr + 8 < nc) ? 8 : nc - jr;
                    for (size_t ir = 0; ir < mc; ir += 4) {
                        size_t mr = (ir + 4 < mc) ? 4 : mc - ir;
                        int32_t* ct = C + (ic + ir) * ldc + (jc + jr);
                        if (mr == 4 && nr == 8) {
                            neon_gemm_i8_ukernel_4x8(kc, packA + ir * kc, packB + jr * kc, overwrite, ct, ldc);
                        } else {
                            neon_gemm_i8_ukernel_4x8(kc, packA + ir * kc, packB + jr * kc, true, c_tmp, 8);
                            if (overwrite) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = c_tmp[r * 8 + c];
                            } else {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] += c_tmp[r * 8 + c];
                            }
                        }
                    }
                }
            }
        }
    }
}

#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9))
#if !defined(__ARM_FEATURE_DOTPROD)
#define RCRE_TARGET_DOTPROD __attribute__((target("+dotprod")))
#else
#define RCRE_TARGET_DOTPROD
#endif

RCRE_TARGET_DOTPROD
static void neon_gemm_i8_sdot_ukernel_8x8(size_t kc4,
                                          const int8_t* restrict packA,
                                          const int8_t* restrict packB,
                                          bool overwrite, int32_t* restrict C, size_t ldc) {
    int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
    int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0);
    int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0);
    int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0);
    int32x4_t c40 = vdupq_n_s32(0), c41 = vdupq_n_s32(0);
    int32x4_t c50 = vdupq_n_s32(0), c51 = vdupq_n_s32(0);
    int32x4_t c60 = vdupq_n_s32(0), c61 = vdupq_n_s32(0);
    int32x4_t c70 = vdupq_n_s32(0), c71 = vdupq_n_s32(0);

    const int8_t* pa = packA;
    const int8_t* pb = packB;
    for (size_t k = 0; k < kc4; k += 4) {
        int8x16_t a0 = vld1q_s8(pa + 0);
        int8x16_t a1 = vld1q_s8(pa + 16);
        int8x16_t b0 = vld1q_s8(pb + 0);
        int8x16_t b1 = vld1q_s8(pb + 16);
        c00 = vdotq_laneq_s32(c00, b0, a0, 0); c01 = vdotq_laneq_s32(c01, b1, a0, 0);
        c10 = vdotq_laneq_s32(c10, b0, a0, 1); c11 = vdotq_laneq_s32(c11, b1, a0, 1);
        c20 = vdotq_laneq_s32(c20, b0, a0, 2); c21 = vdotq_laneq_s32(c21, b1, a0, 2);
        c30 = vdotq_laneq_s32(c30, b0, a0, 3); c31 = vdotq_laneq_s32(c31, b1, a0, 3);
        c40 = vdotq_laneq_s32(c40, b0, a1, 0); c41 = vdotq_laneq_s32(c41, b1, a1, 0);
        c50 = vdotq_laneq_s32(c50, b0, a1, 1); c51 = vdotq_laneq_s32(c51, b1, a1, 1);
        c60 = vdotq_laneq_s32(c60, b0, a1, 2); c61 = vdotq_laneq_s32(c61, b1, a1, 2);
        c70 = vdotq_laneq_s32(c70, b0, a1, 3); c71 = vdotq_laneq_s32(c71, b1, a1, 3);
        pa += 32;
        pb += 32;
    }

    #define RCRE_NEON_SDOT_ST(r, v0, v1) do { \
        int32_t* row = C + (r) * ldc; \
        if (overwrite) { \
            vst1q_s32(row + 0, (v0)); vst1q_s32(row + 4, (v1)); \
        } else { \
            vst1q_s32(row + 0, vaddq_s32(vld1q_s32(row + 0), (v0))); \
            vst1q_s32(row + 4, vaddq_s32(vld1q_s32(row + 4), (v1))); \
        } \
    } while (0)
    RCRE_NEON_SDOT_ST(0, c00, c01);
    RCRE_NEON_SDOT_ST(1, c10, c11);
    RCRE_NEON_SDOT_ST(2, c20, c21);
    RCRE_NEON_SDOT_ST(3, c30, c31);
    RCRE_NEON_SDOT_ST(4, c40, c41);
    RCRE_NEON_SDOT_ST(5, c50, c51);
    RCRE_NEON_SDOT_ST(6, c60, c61);
    RCRE_NEON_SDOT_ST(7, c70, c71);
    #undef RCRE_NEON_SDOT_ST
}

RCRE_TARGET_DOTPROD
void rcre_neon_gemm_i8_sdot(size_t M, size_t N, size_t K,
                            const int8_t* A, size_t lda,
                            const int8_t* B, size_t ldb,
                            int32_t* C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (K == 0) {
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
                C[i * ldc + j] = 0;
        return;
    }

#ifdef RCRE_FREESTANDING
    enum { MC = 32, NC = 32, KC = 128 };
#else
    enum { MC = 64, NC = 64, KC = 256 };
#endif
    _Alignas(64) int8_t packA[MC * KC];
    _Alignas(64) int8_t packB[KC * NC];
    _Alignas(64) int32_t c_tmp[8 * 8];

    for (size_t jc = 0; jc < N; jc += NC) {
        size_t nc = (jc + NC < N) ? NC : N - jc;
        for (size_t pc = 0; pc < K; pc += KC) {
            size_t kc = (pc + KC < K) ? KC : K - pc;
            size_t kc4 = (kc + 3U) & ~(size_t)3U;
            bool overwrite = (pc == 0);

            /* Pack B: 8-col strips, each k4 group = two 4-col x 4-k blocks (col-major per 4-k) */
            for (size_t jr = 0; jr < nc; jr += 8) {
                size_t nr = (jr + 8 < nc) ? 8 : nc - jr;
                int8_t* dst = packB + jr * kc4;
                for (size_t k = 0; k < kc4; k += 4) {
                    int8_t* blk = dst + k * 8;
                    for (size_t c = 0; c < 8; ++c) {
                        size_t j_idx = jc + jr + c;
                        for (size_t kk = 0; kk < 4; ++kk) {
                            blk[c * 4 + kk] = (c < nr && (k + kk) < kc)
                                ? B[(pc + k + kk) * ldb + j_idx] : 0;
                        }
                    }
                }
            }

            /* Pack A: 8-row strips, each k4 group = two 4-row x 4-k blocks (row-major per 4-k) */
            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = (ic + MC < M) ? MC : M - ic;
                for (size_t ir = 0; ir < mc; ir += 8) {
                    size_t mr = (ir + 8 < mc) ? 8 : mc - ir;
                    int8_t* dst = packA + ir * kc4;
                    for (size_t k = 0; k < kc4; k += 4) {
                        int8_t* blk = dst + k * 8;
                        for (size_t r = 0; r < 8; ++r) {
                            size_t i_idx = ic + ir + r;
                            for (size_t kk = 0; kk < 4; ++kk) {
                                blk[r * 4 + kk] = (r < mr && (k + kk) < kc)
                                    ? A[i_idx * lda + (pc + k + kk)] : 0;
                            }
                        }
                    }
                }

                for (size_t jr = 0; jr < nc; jr += 8) {
                    size_t nr = (jr + 8 < nc) ? 8 : nc - jr;
                    for (size_t ir = 0; ir < mc; ir += 8) {
                        size_t mr = (ir + 8 < mc) ? 8 : mc - ir;
                        int32_t* ct = C + (ic + ir) * ldc + (jc + jr);
                        if (mr == 8 && nr == 8) {
                            neon_gemm_i8_sdot_ukernel_8x8(kc4, packA + ir * kc4, packB + jr * kc4, overwrite, ct, ldc);
                        } else {
                            neon_gemm_i8_sdot_ukernel_8x8(kc4, packA + ir * kc4, packB + jr * kc4, true, c_tmp, 8);
                            if (overwrite) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = c_tmp[r * 8 + c];
                            } else {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] += c_tmp[r * 8 + c];
                            }
                        }
                    }
                }
            }
        }
    }
}
#undef RCRE_TARGET_DOTPROD
#endif

#if defined(__aarch64__) && (defined(__ARM_FEATURE_MATMUL_INT8) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 10))
#if !defined(__ARM_FEATURE_MATMUL_INT8)
#define RCRE_TARGET_I8MM __attribute__((target("+i8mm")))
#else
#define RCRE_TARGET_I8MM
#endif

RCRE_TARGET_I8MM
static void neon_gemm_i8_i8mm_ukernel_8x8(size_t kc8,
                                          const int8_t* restrict packA,
                                          const int8_t* restrict packB,
                                          bool overwrite, int32_t* restrict C, size_t ldc) {
    /* 4 row-pairs x 4 col-pairs of 2x2 int32x4_t blocks = 16 accumulators */
    int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
    int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
    int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
    int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);

    const int8_t* pa = packA;
    const int8_t* pb = packB;
    for (size_t k = 0; k < kc8; k += 8) {
        int8x16_t a0 = vld1q_s8(pa + 0);
        int8x16_t a1 = vld1q_s8(pa + 16);
        int8x16_t a2 = vld1q_s8(pa + 32);
        int8x16_t a3 = vld1q_s8(pa + 48);
        int8x16_t b0 = vld1q_s8(pb + 0);
        int8x16_t b1 = vld1q_s8(pb + 16);
        int8x16_t b2 = vld1q_s8(pb + 32);
        int8x16_t b3 = vld1q_s8(pb + 48);
        c00 = vmmlaq_s32(c00, a0, b0); c01 = vmmlaq_s32(c01, a0, b1); c02 = vmmlaq_s32(c02, a0, b2); c03 = vmmlaq_s32(c03, a0, b3);
        c10 = vmmlaq_s32(c10, a1, b0); c11 = vmmlaq_s32(c11, a1, b1); c12 = vmmlaq_s32(c12, a1, b2); c13 = vmmlaq_s32(c13, a1, b3);
        c20 = vmmlaq_s32(c20, a2, b0); c21 = vmmlaq_s32(c21, a2, b1); c22 = vmmlaq_s32(c22, a2, b2); c23 = vmmlaq_s32(c23, a2, b3);
        c30 = vmmlaq_s32(c30, a3, b0); c31 = vmmlaq_s32(c31, a3, b1); c32 = vmmlaq_s32(c32, a3, b2); c33 = vmmlaq_s32(c33, a3, b3);
        pa += 64;
        pb += 64;
    }

    #define RCRE_NEON_I8MM_ST_PAIR(rp, d0, d1, d2, d3) do { \
        int32_t* r0 = C + ((rp) * 2 + 0) * ldc; \
        int32_t* r1 = C + ((rp) * 2 + 1) * ldc; \
        int32x4_t lo0 = vcombine_s32(vget_low_s32(d0), vget_low_s32(d1)); \
        int32x4_t lo1 = vcombine_s32(vget_low_s32(d2), vget_low_s32(d3)); \
        int32x4_t hi0 = vcombine_s32(vget_high_s32(d0), vget_high_s32(d1)); \
        int32x4_t hi1 = vcombine_s32(vget_high_s32(d2), vget_high_s32(d3)); \
        if (overwrite) { \
            vst1q_s32(r0 + 0, lo0); vst1q_s32(r0 + 4, lo1); \
            vst1q_s32(r1 + 0, hi0); vst1q_s32(r1 + 4, hi1); \
        } else { \
            vst1q_s32(r0 + 0, vaddq_s32(vld1q_s32(r0 + 0), lo0)); \
            vst1q_s32(r0 + 4, vaddq_s32(vld1q_s32(r0 + 4), lo1)); \
            vst1q_s32(r1 + 0, vaddq_s32(vld1q_s32(r1 + 0), hi0)); \
            vst1q_s32(r1 + 4, vaddq_s32(vld1q_s32(r1 + 4), hi1)); \
        } \
    } while (0)
    RCRE_NEON_I8MM_ST_PAIR(0, c00, c01, c02, c03);
    RCRE_NEON_I8MM_ST_PAIR(1, c10, c11, c12, c13);
    RCRE_NEON_I8MM_ST_PAIR(2, c20, c21, c22, c23);
    RCRE_NEON_I8MM_ST_PAIR(3, c30, c31, c32, c33);
    #undef RCRE_NEON_I8MM_ST_PAIR
}

RCRE_TARGET_I8MM
void rcre_neon_gemm_i8_i8mm(size_t M, size_t N, size_t K,
                            const int8_t* A, size_t lda,
                            const int8_t* B, size_t ldb,
                            int32_t* C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (K == 0) {
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
                C[i * ldc + j] = 0;
        return;
    }

#ifdef RCRE_FREESTANDING
    enum { MC = 32, NC = 32, KC = 128 };
#else
    enum { MC = 64, NC = 64, KC = 256 };
#endif
    _Alignas(64) int8_t packA[MC * KC];
    _Alignas(64) int8_t packB[KC * NC];
    _Alignas(64) int32_t c_tmp[8 * 8];

    for (size_t jc = 0; jc < N; jc += NC) {
        size_t nc = (jc + NC < N) ? NC : N - jc;
        for (size_t pc = 0; pc < K; pc += KC) {
            size_t kc = (pc + KC < K) ? KC : K - pc;
            size_t kc8 = (kc + 7U) & ~(size_t)7U;
            bool overwrite = (pc == 0);

            /* Pack B: 8-col strips, each k8 group = 4 col-pairs x (2 cols x 8 k) */
            for (size_t jr = 0; jr < nc; jr += 8) {
                size_t nr = (jr + 8 < nc) ? 8 : nc - jr;
                int8_t* dst = packB + jr * kc8;
                for (size_t k = 0; k < kc8; k += 8) {
                    int8_t* blk = dst + k * 8;
                    for (size_t c = 0; c < 8; ++c) {
                        size_t j_idx = jc + jr + c;
                        for (size_t kk = 0; kk < 8; ++kk) {
                            blk[c * 8 + kk] = (c < nr && (k + kk) < kc)
                                ? B[(pc + k + kk) * ldb + j_idx] : 0;
                        }
                    }
                }
            }

            /* Pack A: 8-row strips, each k8 group = 4 row-pairs x (2 rows x 8 k) */
            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = (ic + MC < M) ? MC : M - ic;
                for (size_t ir = 0; ir < mc; ir += 8) {
                    size_t mr = (ir + 8 < mc) ? 8 : mc - ir;
                    int8_t* dst = packA + ir * kc8;
                    for (size_t k = 0; k < kc8; k += 8) {
                        int8_t* blk = dst + k * 8;
                        for (size_t r = 0; r < 8; ++r) {
                            size_t i_idx = ic + ir + r;
                            for (size_t kk = 0; kk < 8; ++kk) {
                                blk[r * 8 + kk] = (r < mr && (k + kk) < kc)
                                    ? A[i_idx * lda + (pc + k + kk)] : 0;
                            }
                        }
                    }
                }

                for (size_t jr = 0; jr < nc; jr += 8) {
                    size_t nr = (jr + 8 < nc) ? 8 : nc - jr;
                    for (size_t ir = 0; ir < mc; ir += 8) {
                        size_t mr = (ir + 8 < mc) ? 8 : mc - ir;
                        int32_t* ct = C + (ic + ir) * ldc + (jc + jr);
                        if (mr == 8 && nr == 8) {
                            neon_gemm_i8_i8mm_ukernel_8x8(kc8, packA + ir * kc8, packB + jr * kc8, overwrite, ct, ldc);
                        } else {
                            neon_gemm_i8_i8mm_ukernel_8x8(kc8, packA + ir * kc8, packB + jr * kc8, true, c_tmp, 8);
                            if (overwrite) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = c_tmp[r * 8 + c];
                            } else {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] += c_tmp[r * 8 + c];
                            }
                        }
                    }
                }
            }
        }
    }
}
#undef RCRE_TARGET_I8MM
#endif

/* ========================================================================= */
/* BF16 GEMM on NEON (FP32-widening BLIS fallback + hardware BFMMLA 8x8)     */
/* ========================================================================= */

static inline float neon_bf16_u16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

void rcre_neon_gemm_bf16(size_t M, size_t N, size_t K, float alpha,
                         const uint16_t* A, size_t lda,
                         const uint16_t* B, size_t ldb,
                         float beta, float* C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (K == 0 || alpha == 0.0f) {
        rcre_blis_scale_c_f32(M, N, beta, C, ldc);
        return;
    }

#if defined(__aarch64__)
    enum { MR = 8, NR = 12 };
#else
    enum { MR = 4, NR = 8 };
#endif
    _Alignas(64) float stack_buf[RCRE_BLIS_STACK_F32_CAP];
    _Alignas(64) float c_tmp[MR * NR];
    const size_t MC = (RCRE_BLIS_STACK_F32_MC / MR) * MR;
    const size_t NC = (RCRE_BLIS_STACK_F32_NC / NR) * NR;
    const size_t KC = RCRE_BLIS_STACK_F32_KC;
    float* packA = stack_buf;
    float* packB = stack_buf + MC * KC;

    for (size_t jc = 0; jc < N; jc += NC) {
        size_t nc = rcre_blis_min_sz(NC, N - jc);
        for (size_t pc = 0; pc < K; pc += KC) {
            size_t kc = rcre_blis_min_sz(KC, K - pc);
            float beta_cur = (pc == 0) ? beta : 1.0f;

            /* Pack B (BF16 -> F32 via NEON shift-left-16 on full 4-wide chunks) */
            for (size_t jr = 0; jr < nc; jr += NR) {
                size_t nr = rcre_blis_min_sz(NR, nc - jr);
                float* dst = packB + jr * kc;
                for (size_t k = 0; k < kc; ++k) {
                    const uint16_t* src = B + (pc + k) * ldb + (jc + jr);
                    float* d = dst + k * NR;
                    size_t c = 0;
                    if (nr == NR) {
                        for (; c + 4 <= NR; c += 4) {
                            uint32x4_t u32 = vshll_n_u16(vld1_u16(src + c), 16);
                            vst1q_f32(d + c, vreinterpretq_f32_u32(u32));
                        }
                    }
                    for (; c < nr; ++c) d[c] = neon_bf16_u16_to_f32(src[c]);
                    for (; c < NR; ++c) d[c] = 0.0f;
                }
            }

            /* Pack A (BF16 -> F32) */
            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = rcre_blis_min_sz(MC, M - ic);
                for (size_t ir = 0; ir < mc; ir += MR) {
                    size_t mr = rcre_blis_min_sz(MR, mc - ir);
                    float* dst = packA + ir * kc;
                    for (size_t k = 0; k < kc; ++k) {
                        float* d = dst + k * MR;
                        size_t r = 0;
                        for (; r < mr; ++r) {
                            d[r] = neon_bf16_u16_to_f32(A[(ic + ir + r) * lda + (pc + k)]);
                        }
                        for (; r < MR; ++r) d[r] = 0.0f;
                    }
                }

                for (size_t jr = 0; jr < nc; jr += NR) {
                    size_t nr = rcre_blis_min_sz(NR, nc - jr);
                    const float* b_strip = packB + jr * kc;
                    for (size_t ir = 0; ir < mc; ir += MR) {
                        size_t mr = rcre_blis_min_sz(MR, mc - ir);
                        const float* a_strip = packA + ir * kc;
                        float* ct = C + (ic + ir) * ldc + (jc + jr);
                        if (mr == MR && nr == NR) {
#if defined(__aarch64__)
                            neon_gemm_f32_ukernel_8x12(kc, alpha, a_strip, b_strip, beta_cur, ct, ldc);
#else
                            neon_gemm_f32_ukernel_4x8(kc, alpha, a_strip, b_strip, beta_cur, ct, ldc);
#endif
                        } else {
#if defined(__aarch64__)
                            neon_gemm_f32_ukernel_8x12(kc, alpha, a_strip, b_strip, 0.0f, c_tmp, NR);
#else
                            neon_gemm_f32_ukernel_4x8(kc, alpha, a_strip, b_strip, 0.0f, c_tmp, NR);
#endif
                            if (beta_cur == 0.0f) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = c_tmp[r * NR + c];
                            } else if (beta_cur == 1.0f) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] += c_tmp[r * NR + c];
                            } else {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = beta_cur * ct[r * ldc + c] + c_tmp[r * NR + c];
                            }
                        }
                    }
                }
            }
        }
    }
}

#if defined(__aarch64__) && (defined(__ARM_FEATURE_BF16) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 10))
#if !defined(__ARM_FEATURE_BF16)
#define RCRE_TARGET_BF16 __attribute__((target("+bf16")))
#else
#define RCRE_TARGET_BF16
#endif

RCRE_TARGET_BF16
static void neon_gemm_bf16_bfmmla_ukernel_8x8(size_t kc4, float alpha,
                                              const uint16_t* restrict packA,
                                              const uint16_t* restrict packB,
                                              float beta, float* restrict C, size_t ldc) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    const uint16_t* pa = packA;
    const uint16_t* pb = packB;
    for (size_t k = 0; k < kc4; k += 4) {
        bfloat16x8_t a0 = vreinterpretq_bf16_u16(vld1q_u16(pa + 0));
        bfloat16x8_t a1 = vreinterpretq_bf16_u16(vld1q_u16(pa + 8));
        bfloat16x8_t a2 = vreinterpretq_bf16_u16(vld1q_u16(pa + 16));
        bfloat16x8_t a3 = vreinterpretq_bf16_u16(vld1q_u16(pa + 24));
        bfloat16x8_t b0 = vreinterpretq_bf16_u16(vld1q_u16(pb + 0));
        bfloat16x8_t b1 = vreinterpretq_bf16_u16(vld1q_u16(pb + 8));
        bfloat16x8_t b2 = vreinterpretq_bf16_u16(vld1q_u16(pb + 16));
        bfloat16x8_t b3 = vreinterpretq_bf16_u16(vld1q_u16(pb + 24));
        c00 = vbfmmlaq_f32(c00, a0, b0); c01 = vbfmmlaq_f32(c01, a0, b1); c02 = vbfmmlaq_f32(c02, a0, b2); c03 = vbfmmlaq_f32(c03, a0, b3);
        c10 = vbfmmlaq_f32(c10, a1, b0); c11 = vbfmmlaq_f32(c11, a1, b1); c12 = vbfmmlaq_f32(c12, a1, b2); c13 = vbfmmlaq_f32(c13, a1, b3);
        c20 = vbfmmlaq_f32(c20, a2, b0); c21 = vbfmmlaq_f32(c21, a2, b1); c22 = vbfmmlaq_f32(c22, a2, b2); c23 = vbfmmlaq_f32(c23, a2, b3);
        c30 = vbfmmlaq_f32(c30, a3, b0); c31 = vbfmmlaq_f32(c31, a3, b1); c32 = vbfmmlaq_f32(c32, a3, b2); c33 = vbfmmlaq_f32(c33, a3, b3);
        pa += 32;
        pb += 32;
    }

    float32x4_t valpha = vdupq_n_f32(alpha);
    #define RCRE_NEON_BFMMLA_ST_PAIR(rp, d0, d1, d2, d3) do { \
        float* r0 = C + ((rp) * 2 + 0) * ldc; \
        float* r1 = C + ((rp) * 2 + 1) * ldc; \
        float32x4_t lo0 = vcombine_f32(vget_low_f32(d0), vget_low_f32(d1)); \
        float32x4_t lo1 = vcombine_f32(vget_low_f32(d2), vget_low_f32(d3)); \
        float32x4_t hi0 = vcombine_f32(vget_high_f32(d0), vget_high_f32(d1)); \
        float32x4_t hi1 = vcombine_f32(vget_high_f32(d2), vget_high_f32(d3)); \
        if (beta == 0.0f) { \
            vst1q_f32(r0 + 0, vmulq_f32(lo0, valpha)); vst1q_f32(r0 + 4, vmulq_f32(lo1, valpha)); \
            vst1q_f32(r1 + 0, vmulq_f32(hi0, valpha)); vst1q_f32(r1 + 4, vmulq_f32(hi1, valpha)); \
        } else if (beta == 1.0f) { \
            vst1q_f32(r0 + 0, vfmaq_f32(vld1q_f32(r0 + 0), lo0, valpha)); \
            vst1q_f32(r0 + 4, vfmaq_f32(vld1q_f32(r0 + 4), lo1, valpha)); \
            vst1q_f32(r1 + 0, vfmaq_f32(vld1q_f32(r1 + 0), hi0, valpha)); \
            vst1q_f32(r1 + 4, vfmaq_f32(vld1q_f32(r1 + 4), hi1, valpha)); \
        } else { \
            float32x4_t vbeta = vdupq_n_f32(beta); \
            vst1q_f32(r0 + 0, vfmaq_f32(vmulq_f32(vld1q_f32(r0 + 0), vbeta), lo0, valpha)); \
            vst1q_f32(r0 + 4, vfmaq_f32(vmulq_f32(vld1q_f32(r0 + 4), vbeta), lo1, valpha)); \
            vst1q_f32(r1 + 0, vfmaq_f32(vmulq_f32(vld1q_f32(r1 + 0), vbeta), hi0, valpha)); \
            vst1q_f32(r1 + 4, vfmaq_f32(vmulq_f32(vld1q_f32(r1 + 4), vbeta), hi1, valpha)); \
        } \
    } while (0)
    RCRE_NEON_BFMMLA_ST_PAIR(0, c00, c01, c02, c03);
    RCRE_NEON_BFMMLA_ST_PAIR(1, c10, c11, c12, c13);
    RCRE_NEON_BFMMLA_ST_PAIR(2, c20, c21, c22, c23);
    RCRE_NEON_BFMMLA_ST_PAIR(3, c30, c31, c32, c33);
    #undef RCRE_NEON_BFMMLA_ST_PAIR
}

RCRE_TARGET_BF16
void rcre_neon_gemm_bf16_bfmmla(size_t M, size_t N, size_t K, float alpha,
                                const uint16_t* A, size_t lda,
                                const uint16_t* B, size_t ldb,
                                float beta, float* C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (K == 0 || alpha == 0.0f) {
        rcre_blis_scale_c_f32(M, N, beta, C, ldc);
        return;
    }

#ifdef RCRE_FREESTANDING
    enum { MC = 32, NC = 32, KC = 64 };
#else
    enum { MC = 64, NC = 64, KC = 128 };
#endif
    _Alignas(64) uint16_t packA[MC * KC];
    _Alignas(64) uint16_t packB[KC * NC];
    _Alignas(64) float c_tmp[8 * 8];

    for (size_t jc = 0; jc < N; jc += NC) {
        size_t nc = rcre_blis_min_sz(NC, N - jc);
        for (size_t pc = 0; pc < K; pc += KC) {
            size_t kc = rcre_blis_min_sz(KC, K - pc);
            size_t kc4 = (kc + 3U) & ~(size_t)3U;
            float beta_cur = (pc == 0) ? beta : 1.0f;

            /* Pack B: 8-col strips, each k4 group = 4 col-pairs x (2 cols x 4 k) */
            for (size_t jr = 0; jr < nc; jr += 8) {
                size_t nr = rcre_blis_min_sz(8, nc - jr);
                uint16_t* dst = packB + jr * kc4;
                for (size_t k = 0; k < kc4; k += 4) {
                    uint16_t* blk = dst + k * 8;
                    for (size_t c = 0; c < 8; ++c) {
                        size_t j_idx = jc + jr + c;
                        for (size_t kk = 0; kk < 4; ++kk) {
                            blk[c * 4 + kk] = (c < nr && (k + kk) < kc)
                                ? B[(pc + k + kk) * ldb + j_idx] : 0U;
                        }
                    }
                }
            }

            /* Pack A: 8-row strips, each k4 group = 4 row-pairs x (2 rows x 4 k) */
            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = rcre_blis_min_sz(MC, M - ic);
                for (size_t ir = 0; ir < mc; ir += 8) {
                    size_t mr = rcre_blis_min_sz(8, mc - ir);
                    uint16_t* dst = packA + ir * kc4;
                    for (size_t k = 0; k < kc4; k += 4) {
                        uint16_t* blk = dst + k * 8;
                        for (size_t r = 0; r < 8; ++r) {
                            size_t i_idx = ic + ir + r;
                            for (size_t kk = 0; kk < 4; ++kk) {
                                blk[r * 4 + kk] = (r < mr && (k + kk) < kc)
                                    ? A[i_idx * lda + (pc + k + kk)] : 0U;
                            }
                        }
                    }
                }

                for (size_t jr = 0; jr < nc; jr += 8) {
                    size_t nr = rcre_blis_min_sz(8, nc - jr);
                    for (size_t ir = 0; ir < mc; ir += 8) {
                        size_t mr = rcre_blis_min_sz(8, mc - ir);
                        float* ct = C + (ic + ir) * ldc + (jc + jr);
                        if (mr == 8 && nr == 8) {
                            neon_gemm_bf16_bfmmla_ukernel_8x8(kc4, alpha, packA + ir * kc4, packB + jr * kc4, beta_cur, ct, ldc);
                        } else {
                            neon_gemm_bf16_bfmmla_ukernel_8x8(kc4, alpha, packA + ir * kc4, packB + jr * kc4, 0.0f, c_tmp, 8);
                            if (beta_cur == 0.0f) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = c_tmp[r * 8 + c];
                            } else if (beta_cur == 1.0f) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] += c_tmp[r * 8 + c];
                            } else {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = beta_cur * ct[r * ldc + c] + c_tmp[r * 8 + c];
                            }
                        }
                    }
                }
            }
        }
    }
}
#undef RCRE_TARGET_BF16
#endif

/* H0 (2.1.0) + BLIS Packed Upgrade: F64 GEMM — NEON 128-bit (2-wide)      */
/* =========================================================================
 * aarch64: 6x8 packed micro-kernel (24 accumulators + 3 A + 4 B = 31 regs,
 *          alpha hoisted out of the k-loop, indexed vfmaq_laneq_f64).
 *          Measured ~111 GF/s peak on M5 Max (vs ~58 GF/s for 4x8).
 * armv7:   scalar _ex fallback.
 * ========================================================================= */
#if defined(__aarch64__)
static void neon_gemm_f64_ukernel_6x8(size_t kc, double alpha,
                                      const double* restrict packA,
                                      const double* restrict packB,
                                      double beta, double* restrict C, size_t ldc) {
    float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0), c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
    float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
    float64x2_t c20 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0), c22 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
    float64x2_t c30 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0), c32 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);
    float64x2_t c40 = vdupq_n_f64(0.0), c41 = vdupq_n_f64(0.0), c42 = vdupq_n_f64(0.0), c43 = vdupq_n_f64(0.0);
    float64x2_t c50 = vdupq_n_f64(0.0), c51 = vdupq_n_f64(0.0), c52 = vdupq_n_f64(0.0), c53 = vdupq_n_f64(0.0);

    const double* pa = packA;
    const double* pb = packB;

    #define RCRE_NEON_F64_STEP() do { \
        float64x2_t b0 = vld1q_f64(pb + 0); \
        float64x2_t b1 = vld1q_f64(pb + 2); \
        float64x2_t b2 = vld1q_f64(pb + 4); \
        float64x2_t b3 = vld1q_f64(pb + 6); \
        float64x2_t a0 = vld1q_f64(pa + 0); \
        float64x2_t a1 = vld1q_f64(pa + 2); \
        float64x2_t a2 = vld1q_f64(pa + 4); \
        c00 = vfmaq_laneq_f64(c00, b0, a0, 0); c01 = vfmaq_laneq_f64(c01, b1, a0, 0); \
        c02 = vfmaq_laneq_f64(c02, b2, a0, 0); c03 = vfmaq_laneq_f64(c03, b3, a0, 0); \
        c10 = vfmaq_laneq_f64(c10, b0, a0, 1); c11 = vfmaq_laneq_f64(c11, b1, a0, 1); \
        c12 = vfmaq_laneq_f64(c12, b2, a0, 1); c13 = vfmaq_laneq_f64(c13, b3, a0, 1); \
        c20 = vfmaq_laneq_f64(c20, b0, a1, 0); c21 = vfmaq_laneq_f64(c21, b1, a1, 0); \
        c22 = vfmaq_laneq_f64(c22, b2, a1, 0); c23 = vfmaq_laneq_f64(c23, b3, a1, 0); \
        c30 = vfmaq_laneq_f64(c30, b0, a1, 1); c31 = vfmaq_laneq_f64(c31, b1, a1, 1); \
        c32 = vfmaq_laneq_f64(c32, b2, a1, 1); c33 = vfmaq_laneq_f64(c33, b3, a1, 1); \
        c40 = vfmaq_laneq_f64(c40, b0, a2, 0); c41 = vfmaq_laneq_f64(c41, b1, a2, 0); \
        c42 = vfmaq_laneq_f64(c42, b2, a2, 0); c43 = vfmaq_laneq_f64(c43, b3, a2, 0); \
        c50 = vfmaq_laneq_f64(c50, b0, a2, 1); c51 = vfmaq_laneq_f64(c51, b1, a2, 1); \
        c52 = vfmaq_laneq_f64(c52, b2, a2, 1); c53 = vfmaq_laneq_f64(c53, b3, a2, 1); \
        pa += 6; \
        pb += 8; \
    } while (0)

    size_t k = 0;
    for (; k + 4 <= kc; k += 4) {
        __builtin_prefetch(pa + 48, 0, 0);
        __builtin_prefetch(pb + 64, 0, 0);
        RCRE_NEON_F64_STEP();
        RCRE_NEON_F64_STEP();
        RCRE_NEON_F64_STEP();
        RCRE_NEON_F64_STEP();
    }
    for (; k < kc; ++k) {
        RCRE_NEON_F64_STEP();
    }
    #undef RCRE_NEON_F64_STEP

    float64x2_t valpha = vdupq_n_f64(alpha);
    if (beta == 0.0) {
        #define RCRE_NEON_F64_ST0(r, v0, v1, v2, v3) do { \
            double* row = C + (r) * ldc; \
            vst1q_f64(row + 0, vmulq_f64((v0), valpha)); \
            vst1q_f64(row + 2, vmulq_f64((v1), valpha)); \
            vst1q_f64(row + 4, vmulq_f64((v2), valpha)); \
            vst1q_f64(row + 6, vmulq_f64((v3), valpha)); \
        } while (0)
        RCRE_NEON_F64_ST0(0, c00, c01, c02, c03);
        RCRE_NEON_F64_ST0(1, c10, c11, c12, c13);
        RCRE_NEON_F64_ST0(2, c20, c21, c22, c23);
        RCRE_NEON_F64_ST0(3, c30, c31, c32, c33);
        RCRE_NEON_F64_ST0(4, c40, c41, c42, c43);
        RCRE_NEON_F64_ST0(5, c50, c51, c52, c53);
        #undef RCRE_NEON_F64_ST0
    } else if (beta == 1.0) {
        #define RCRE_NEON_F64_ST1(r, v0, v1, v2, v3) do { \
            double* row = C + (r) * ldc; \
            vst1q_f64(row + 0, vfmaq_f64(vld1q_f64(row + 0), (v0), valpha)); \
            vst1q_f64(row + 2, vfmaq_f64(vld1q_f64(row + 2), (v1), valpha)); \
            vst1q_f64(row + 4, vfmaq_f64(vld1q_f64(row + 4), (v2), valpha)); \
            vst1q_f64(row + 6, vfmaq_f64(vld1q_f64(row + 6), (v3), valpha)); \
        } while (0)
        RCRE_NEON_F64_ST1(0, c00, c01, c02, c03);
        RCRE_NEON_F64_ST1(1, c10, c11, c12, c13);
        RCRE_NEON_F64_ST1(2, c20, c21, c22, c23);
        RCRE_NEON_F64_ST1(3, c30, c31, c32, c33);
        RCRE_NEON_F64_ST1(4, c40, c41, c42, c43);
        RCRE_NEON_F64_ST1(5, c50, c51, c52, c53);
        #undef RCRE_NEON_F64_ST1
    } else {
        float64x2_t vbeta = vdupq_n_f64(beta);
        #define RCRE_NEON_F64_STB(r, v0, v1, v2, v3) do { \
            double* row = C + (r) * ldc; \
            vst1q_f64(row + 0, vfmaq_f64(vmulq_f64(vld1q_f64(row + 0), vbeta), (v0), valpha)); \
            vst1q_f64(row + 2, vfmaq_f64(vmulq_f64(vld1q_f64(row + 2), vbeta), (v1), valpha)); \
            vst1q_f64(row + 4, vfmaq_f64(vmulq_f64(vld1q_f64(row + 4), vbeta), (v2), valpha)); \
            vst1q_f64(row + 6, vfmaq_f64(vmulq_f64(vld1q_f64(row + 6), vbeta), (v3), valpha)); \
        } while (0)
        RCRE_NEON_F64_STB(0, c00, c01, c02, c03);
        RCRE_NEON_F64_STB(1, c10, c11, c12, c13);
        RCRE_NEON_F64_STB(2, c20, c21, c22, c23);
        RCRE_NEON_F64_STB(3, c30, c31, c32, c33);
        RCRE_NEON_F64_STB(4, c40, c41, c42, c43);
        RCRE_NEON_F64_STB(5, c50, c51, c52, c53);
        #undef RCRE_NEON_F64_STB
    }
}

void rcre_neon_gemm_f64_ex(bool transA, bool transB,
                           size_t M, size_t N, size_t K, double alpha,
                           const double* A, size_t lda,
                           const double* B, size_t ldb,
                           double beta, double* C, size_t ldc,
                           RCRE_Arena* scratch) {
    rcre_blis_gemm_f64_driver(transA, transB, M, N, K, alpha, A, lda, B, ldb,
                              beta, C, ldc, scratch,
                              neon_gemm_f64_ukernel_6x8, 6, 8);
}
#else
void rcre_neon_gemm_f64_ex(bool transA, bool transB,
                           size_t M, size_t N, size_t K, double alpha,
                           const double* A, size_t lda,
                           const double* B, size_t ldb,
                           double beta, double* C, size_t ldc,
                           RCRE_Arena* scratch) {
    rcre_scalar_gemm_f64_ex(transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, scratch);
}
#endif

void rcre_neon_gemm_f64(size_t M, size_t N, size_t K, double alpha,
                        const double* A, size_t lda, const double* B, size_t ldb,
                        double beta, double* C, size_t ldc) {
    rcre_neon_gemm_f64_ex(false, false, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, nullptr);
}

double rcre_neon_dot_f64(const double* x, const double* y, size_t n) {
    float64x2_t acc = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 2 <= n; i += 2)
        acc = vfmaq_f64(acc, vld1q_f64(&x[i]), vld1q_f64(&y[i]));
    double s = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
    for (; i < n; ++i) s += x[i] * y[i];
    return s;
}

void rcre_neon_axpy_f64(size_t n, double alpha, const double* x, double* y) {
    float64x2_t va = vdupq_n_f64(alpha);
    size_t i = 0;
    for (; i + 2 <= n; i += 2)
        vst1q_f64(&y[i], vmlaq_f64(vld1q_f64(&y[i]), va, vld1q_f64(&x[i])));
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void rcre_neon_gemv_f64(size_t M, size_t N, double alpha,
                        const double* A, size_t lda, const double* x,
                        double beta, double* y) {
    for (size_t i = 0; i < M; ++i) {
        float64x2_t acc = vdupq_n_f64(0.0);
        const double* row = A + i * lda;
        size_t j = 0;
        for (; j + 2 <= N; j += 2)
            acc = vfmaq_f64(acc, vld1q_f64(&row[j]), vld1q_f64(&x[j]));
        double s = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
        for (; j < N; ++j) s += row[j] * x[j];
        y[i] = (beta == 0.0) ? alpha * s : beta * y[i] + alpha * s;
    }
}

void rcre_neon_scale_f64(size_t n, double alpha, double* x) {
    float64x2_t va = vdupq_n_f64(alpha);
    size_t i = 0;
    for (; i + 2 <= n; i += 2)
        vst1q_f64(&x[i], vmulq_f64(vld1q_f64(&x[i]), va));
    for (; i < n; ++i) x[i] *= alpha;
}

double rcre_neon_sum_f64(const double* x, size_t n) {
    float64x2_t acc = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 2 <= n; i += 2)
        acc = vaddq_f64(acc, vld1q_f64(&x[i]));
    double s = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
    for (; i < n; ++i) s += x[i];
    return s;
}

/* ========================================================================= */
/* STR-REQ-05: ARM NEON 128-bit String & UTF-8 Micro-Kernels                 */
/* ========================================================================= */

bool rcre_neon_utf8_validate(const uint8_t* data, size_t len) {
    if (!data || len == 0) {
        return true;
    }
#if defined(__aarch64__)
    static const uint8_t b1_hi_tbl[16] = {
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x80, 0x80, 0x80, 0x80, 0x11, 0x01, 0x25, 0x49
    };
    static const uint8_t b1_lo_tbl[16] = {
        0xD7, 0x93, 0x83, 0x83, 0x8B, 0xCB, 0xCB, 0xCB,
        0xCB, 0xCB, 0xCB, 0xCB, 0xCB, 0xEB, 0xCB, 0xCB
    };
    static const uint8_t b2_hi_tbl[16] = {
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0xD6, 0x9E, 0xBA, 0xBA, 0x01, 0x01, 0x01, 0x01
    };

    const uint8x16_t t_b1_hi = vld1q_u8(b1_hi_tbl);
    const uint8x16_t t_b1_lo = vld1q_u8(b1_lo_tbl);
    const uint8x16_t t_b2_hi = vld1q_u8(b2_hi_tbl);
    const uint8x16_t v_0f    = vdupq_n_u8(0x0F);
    const uint8x16_t v_df    = vdupq_n_u8(0xDF);
    const uint8x16_t v_ef    = vdupq_n_u8(0xEF);
    const uint8x16_t v_80    = vdupq_n_u8(0x80);

    uint8x16_t prev  = vdupq_n_u8(0);
    uint8x16_t error = vdupq_n_u8(0);
    bool prev_ascii  = true;

    size_t i = 0;
    while (i + 16U <= len) {
        /* 64-byte ASCII fast path when previous chunk ended cleanly on ASCII */
        if (prev_ascii && i + 64U <= len) {
            uint8x16_t v0 = vld1q_u8(&data[i +  0]);
            uint8x16_t v1 = vld1q_u8(&data[i + 16]);
            uint8x16_t v2 = vld1q_u8(&data[i + 32]);
            uint8x16_t v3 = vld1q_u8(&data[i + 48]);
            uint8x16_t any = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
            if (vmaxvq_u8(any) < 0x80U) {
                prev = vdupq_n_u8(0);
                i += 64U;
                continue;
            }
        }

        uint8x16_t curr = vld1q_u8(&data[i]);
        if (prev_ascii && vmaxvq_u8(curr) < 0x80U) {
            prev = vdupq_n_u8(0);
            i += 16U;
            continue;
        }

        /* Keiser-Lemire vectorized 3-table UTF-8 validation */
        uint8x16_t prev1 = vextq_u8(prev, curr, 15);
        uint8x16_t prev2 = vextq_u8(prev, curr, 14);
        uint8x16_t prev3 = vextq_u8(prev, curr, 13);

        uint8x16_t e1 = vqtbl1q_u8(t_b1_hi, vshrq_n_u8(prev1, 4));
        uint8x16_t e2 = vqtbl1q_u8(t_b1_lo, vandq_u8(prev1, v_0f));
        uint8x16_t e3 = vqtbl1q_u8(t_b2_hi, vshrq_n_u8(curr, 4));
        uint8x16_t err = vandq_u8(vandq_u8(e1, e2), e3);

        uint8x16_t is_23 = vorrq_u8(vqsubq_u8(prev2, v_df), vqsubq_u8(prev3, v_ef));
        uint8x16_t must23 = vandq_u8(vtstq_u8(is_23, is_23), v_80);
        err = veorq_u8(err, must23);
        error = vorrq_u8(error, err);

        prev = curr;
        uint8_t last1 = data[i + 15U];
        uint8_t last2 = data[i + 14U];
        uint8_t last3 = data[i + 13U];
        prev_ascii = (last1 < 0xC0U) && (last2 < 0xE0U) && (last3 < 0xF0U);
        i += 16U;
    }

    if (vmaxvq_u8(error) != 0) {
        return false;
    }

    /* Rewind over any incomplete 1..3-byte prefix at the last SIMD boundary */
    if (!prev_ascii && i >= 16U) {
        if (data[i - 1U] >= 0xC0U)      i -= 1U;
        else if (data[i - 2U] >= 0xE0U) i -= 2U;
        else if (data[i - 3U] >= 0xF0U) i -= 3U;
    }
    return rcre_scalar_utf8_validate(data + i, len - i);
#else
    return rcre_scalar_utf8_validate(data, len);
#endif
}

size_t rcre_neon_find_substr(const uint8_t* hay, size_t hay_len,
                             const uint8_t* needle, size_t needle_len) {
    if (needle_len == 0) return 0;
    if (!hay || !needle || needle_len > hay_len) return RCRE_NPOS;
    if (needle_len == 1U) {
        return rcre_neon_find_byte(hay, hay_len, needle[0]);
    }

#if defined(__aarch64__)
    const uint8x16_t vfirst = vdupq_n_u8(needle[0]);
    const uint8x16_t vlast  = vdupq_n_u8(needle[needle_len - 1U]);
    size_t i = 0;

    for (; i + 16U + needle_len - 1U <= hay_len; i += 16U) {
        uint8x16_t h0 = vld1q_u8(&hay[i]);
        uint8x16_t h1 = vld1q_u8(&hay[i + needle_len - 1U]);
        uint8x16_t cmp = vandq_u8(vceqq_u8(h0, vfirst), vceqq_u8(h1, vlast));
        if (vmaxvq_u8(cmp) != 0) {
            uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(cmp), 4);
            uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
            while (mask != 0) {
                size_t lane = (size_t)(__builtin_ctzll(mask) >> 2);
                if (needle_len == 2U || memcmp(hay + i + lane + 1U, needle + 1U, needle_len - 2U) == 0) {
                    return i + lane;
                }
                mask &= ~(0xFULL << (lane * 4U));
            }
        }
    }

    size_t tail = rcre_scalar_find_substr(hay + i, hay_len - i, needle, needle_len);
    return (tail == RCRE_NPOS) ? RCRE_NPOS : (i + tail);
#else
    return rcre_scalar_find_substr(hay, hay_len, needle, needle_len);
#endif
}

void rcre_neon_ascii_to_lower(const uint8_t* src, uint8_t* dst, size_t len) {
    if (!src || !dst || len == 0) return;
    const uint8x16_t vA   = vdupq_n_u8((uint8_t)'A');
    const uint8x16_t v25  = vdupq_n_u8(25);
    const uint8x16_t v20  = vdupq_n_u8(0x20);
    size_t i = 0;

    for (; i + 64U <= len; i += 64U) {
        uint8x16_t s0 = vld1q_u8(&src[i +  0]);
        uint8x16_t s1 = vld1q_u8(&src[i + 16]);
        uint8x16_t s2 = vld1q_u8(&src[i + 32]);
        uint8x16_t s3 = vld1q_u8(&src[i + 48]);

        uint8x16_t m0 = vcleq_u8(vsubq_u8(s0, vA), v25);
        uint8x16_t m1 = vcleq_u8(vsubq_u8(s1, vA), v25);
        uint8x16_t m2 = vcleq_u8(vsubq_u8(s2, vA), v25);
        uint8x16_t m3 = vcleq_u8(vsubq_u8(s3, vA), v25);

        vst1q_u8(&dst[i +  0], vorrq_u8(s0, vandq_u8(m0, v20)));
        vst1q_u8(&dst[i + 16], vorrq_u8(s1, vandq_u8(m1, v20)));
        vst1q_u8(&dst[i + 32], vorrq_u8(s2, vandq_u8(m2, v20)));
        vst1q_u8(&dst[i + 48], vorrq_u8(s3, vandq_u8(m3, v20)));
    }
    for (; i + 16U <= len; i += 16U) {
        uint8x16_t s0 = vld1q_u8(&src[i]);
        uint8x16_t m0 = vcleq_u8(vsubq_u8(s0, vA), v25);
        vst1q_u8(&dst[i], vorrq_u8(s0, vandq_u8(m0, v20)));
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        dst[i] = ((uint8_t)(c - (uint8_t)'A') <= 25U) ? (uint8_t)(c | 0x20U) : c;
    }
}

void rcre_neon_ascii_to_upper(const uint8_t* src, uint8_t* dst, size_t len) {
    if (!src || !dst || len == 0) return;
    const uint8x16_t va   = vdupq_n_u8((uint8_t)'a');
    const uint8x16_t v25  = vdupq_n_u8(25);
    const uint8x16_t v20  = vdupq_n_u8(0x20);
    size_t i = 0;

    for (; i + 64U <= len; i += 64U) {
        uint8x16_t s0 = vld1q_u8(&src[i +  0]);
        uint8x16_t s1 = vld1q_u8(&src[i + 16]);
        uint8x16_t s2 = vld1q_u8(&src[i + 32]);
        uint8x16_t s3 = vld1q_u8(&src[i + 48]);

        uint8x16_t m0 = vcleq_u8(vsubq_u8(s0, va), v25);
        uint8x16_t m1 = vcleq_u8(vsubq_u8(s1, va), v25);
        uint8x16_t m2 = vcleq_u8(vsubq_u8(s2, va), v25);
        uint8x16_t m3 = vcleq_u8(vsubq_u8(s3, va), v25);

        vst1q_u8(&dst[i +  0], veorq_u8(s0, vandq_u8(m0, v20)));
        vst1q_u8(&dst[i + 16], veorq_u8(s1, vandq_u8(m1, v20)));
        vst1q_u8(&dst[i + 32], veorq_u8(s2, vandq_u8(m2, v20)));
        vst1q_u8(&dst[i + 48], veorq_u8(s3, vandq_u8(m3, v20)));
    }
    for (; i + 16U <= len; i += 16U) {
        uint8x16_t s0 = vld1q_u8(&src[i]);
        uint8x16_t m0 = vcleq_u8(vsubq_u8(s0, va), v25);
        vst1q_u8(&dst[i], veorq_u8(s0, vandq_u8(m0, v20)));
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        dst[i] = ((uint8_t)(c - (uint8_t)'a') <= 25U) ? (uint8_t)(c & (uint8_t)~0x20U) : c;
    }
}

/* ========================================================================= */
/* BitNet 1.58-bit Ternary I2_S & Multiply-Free TL1 LUT Kernels (ARM NEON)   */
/* ========================================================================= */

static inline int32_t neon_i2_s_tail(const uint8_t* wp, const int8_t* xp, size_t rem) {
    static const int8_t k_trit[4] = { -1, 0, 1, 0 };
    int32_t acc = 0;
    for (size_t j = 0; j < 32U; ++j) {
        uint8_t b = wp[j];
        if (j +  0U < rem) acc += (int32_t)k_trit[(b >> 6) & 3U] * (int32_t)xp[j +  0U];
        if (j + 32U < rem) acc += (int32_t)k_trit[(b >> 4) & 3U] * (int32_t)xp[j + 32U];
        if (j + 64U < rem) acc += (int32_t)k_trit[(b >> 2) & 3U] * (int32_t)xp[j + 64U];
        if (j + 96U < rem) acc += (int32_t)k_trit[ b       & 3U] * (int32_t)xp[j + 96U];
    }
    return acc;
}

static inline int8x16_t neon_i2_decode(uint8x16_t c, uint8x16_t v3, int8x16_t v1) {
    uint8x16_t m3 = vceqq_u8(c, v3);
    return vreinterpretq_s8_u8(vbicq_u8(vreinterpretq_u8_s8(vsubq_s8(vreinterpretq_s8_u8(c), v1)), m3));
}

int32_t rcre_neon_dot_i2_i8(const uint8_t* w_i2_s, const int8_t* x_q,
                            size_t n, int32_t sum_x) {
    (void)sum_x;
    if (!w_i2_s || !x_q || n == 0) return 0;
    const uint8x16_t v3 = vdupq_n_u8(3);
    const int8x16_t  v1 = vdupq_n_s8(1);
    int32x4_t acc = vdupq_n_s32(0);
    size_t i = 0;
    const uint8_t* wp = w_i2_s;
    for (; i + 128U <= n; i += 128U, wp += 32U) {
        const int8_t* xp = x_q + i;
        for (size_t half = 0; half < 2U; ++half) {
            uint8x16_t b = vld1q_u8(wp + half * 16U);
            int8x16_t w0 = neon_i2_decode(vshrq_n_u8(b, 6), v3, v1);
            int8x16_t w1 = neon_i2_decode(vandq_u8(vshrq_n_u8(b, 4), v3), v3, v1);
            int8x16_t w2 = neon_i2_decode(vandq_u8(vshrq_n_u8(b, 2), v3), v3, v1);
            int8x16_t w3 = neon_i2_decode(vandq_u8(b, v3), v3, v1);
            int8x16_t x0 = vld1q_s8(xp +  0U + half * 16U);
            int8x16_t x1 = vld1q_s8(xp + 32U + half * 16U);
            int8x16_t x2 = vld1q_s8(xp + 64U + half * 16U);
            int8x16_t x3 = vld1q_s8(xp + 96U + half * 16U);
            int16x8_t p = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
            p = vmlal_s8(p, vget_high_s8(w0), vget_high_s8(x0));
            p = vmlal_s8(p, vget_low_s8(w1), vget_low_s8(x1));
            p = vmlal_s8(p, vget_high_s8(w1), vget_high_s8(x1));
            p = vmlal_s8(p, vget_low_s8(w2), vget_low_s8(x2));
            p = vmlal_s8(p, vget_high_s8(w2), vget_high_s8(x2));
            p = vmlal_s8(p, vget_low_s8(w3), vget_low_s8(x3));
            p = vmlal_s8(p, vget_high_s8(w3), vget_high_s8(x3));
            acc = vpadalq_s16(acc, p);
        }
    }
    int32_t sum = vaddvq_s32(acc);
    if (i < n) sum += neon_i2_s_tail(wp, x_q + i, n - i);
    return sum;
}

#if RCRE_BUILD_ARM_DOTPROD
#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("+dotprod")))
#endif
int32_t rcre_neon_dot_i2_i8_sdot(const uint8_t* w_i2_s, const int8_t* x_q,
                                 size_t n, int32_t sum_x) {
    (void)sum_x;
    if (!w_i2_s || !x_q || n == 0) return 0;
    const uint8x16_t v3 = vdupq_n_u8(3);
    const int8x16_t  v1 = vdupq_n_s8(1);
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    size_t i = 0;
    const uint8_t* wp = w_i2_s;
    for (; i + 128U <= n; i += 128U, wp += 32U) {
        const int8_t* xp = x_q + i;
        uint8x16_t b0 = vld1q_u8(wp);
        uint8x16_t b1 = vld1q_u8(wp + 16U);
        acc0 = vdotq_s32(acc0, neon_i2_decode(vshrq_n_u8(b0, 6), v3, v1), vld1q_s8(xp +  0U));
        acc1 = vdotq_s32(acc1, neon_i2_decode(vshrq_n_u8(b1, 6), v3, v1), vld1q_s8(xp + 16U));
        acc0 = vdotq_s32(acc0, neon_i2_decode(vandq_u8(vshrq_n_u8(b0, 4), v3), v3, v1), vld1q_s8(xp + 32U));
        acc1 = vdotq_s32(acc1, neon_i2_decode(vandq_u8(vshrq_n_u8(b1, 4), v3), v3, v1), vld1q_s8(xp + 48U));
        acc0 = vdotq_s32(acc0, neon_i2_decode(vandq_u8(vshrq_n_u8(b0, 2), v3), v3, v1), vld1q_s8(xp + 64U));
        acc1 = vdotq_s32(acc1, neon_i2_decode(vandq_u8(vshrq_n_u8(b1, 2), v3), v3, v1), vld1q_s8(xp + 80U));
        acc0 = vdotq_s32(acc0, neon_i2_decode(vandq_u8(b0, v3), v3, v1), vld1q_s8(xp +  96U));
        acc1 = vdotq_s32(acc1, neon_i2_decode(vandq_u8(b1, v3), v3, v1), vld1q_s8(xp + 112U));
    }
    int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
    if (i < n) sum += neon_i2_s_tail(wp, x_q + i, n - i);
    return sum;
}
#endif

void rcre_neon_gemv_tl1_i8(size_t rows, size_t k_pairs_pad,
                           const uint8_t* w_tl1,
                           const uint8_t* lut_lo, const uint8_t* lut_hi,
                           float scale, float* y) {
    if (!w_tl1 || !lut_lo || !lut_hi || !y || rows == 0) return;
    const uint8x16_t mask0f = vdupq_n_u8(0x0FU);
    size_t num_pp = k_pairs_pad >> 1U;
    size_t num_rb = (rows + 15U) >> 4U;

    for (size_t rb = 0; rb < num_rb; ++rb) {
        int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
        int32x4_t acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
        const uint8_t* wp = w_tl1 + rb * num_pp * 16U;
        const uint8_t* lp = lut_lo;
        const uint8_t* hp = lut_hi;

        size_t pp = 0;
        while (pp < num_pp) {
            size_t chunk = (num_pp - pp < 32U) ? (num_pp - pp) : 32U;
            int16x8_t s_lo = vdupq_n_s16(0);
            int16x8_t s_hi = vdupq_n_s16(0);
            for (size_t c = 0; c < chunk; ++c, wp += 16U, lp += 32U, hp += 32U) {
                uint8x16_t w = vld1q_u8(wp);
                uint8x16_t i0 = vandq_u8(w, mask0f);
                uint8x16_t i1 = vshrq_n_u8(w, 4);
#if defined(__aarch64__)
                uint8x16_t lo0 = vqtbl1q_u8(vld1q_u8(lp), i0);
                uint8x16_t hi0 = vqtbl1q_u8(vld1q_u8(hp), i0);
                uint8x16_t lo1 = vqtbl1q_u8(vld1q_u8(lp + 16U), i1);
                uint8x16_t hi1 = vqtbl1q_u8(vld1q_u8(hp + 16U), i1);
                s_lo = vaddq_s16(s_lo, vreinterpretq_s16_u8(vzip1q_u8(lo0, hi0)));
                s_hi = vaddq_s16(s_hi, vreinterpretq_s16_u8(vzip2q_u8(lo0, hi0)));
                s_lo = vaddq_s16(s_lo, vreinterpretq_s16_u8(vzip1q_u8(lo1, hi1)));
                s_hi = vaddq_s16(s_hi, vreinterpretq_s16_u8(vzip2q_u8(lo1, hi1)));
#else
                uint8x8x2_t tl0 = { { vld1_u8(lp), vld1_u8(lp + 8) } };
                uint8x8x2_t th0 = { { vld1_u8(hp), vld1_u8(hp + 8) } };
                uint8x8x2_t tl1 = { { vld1_u8(lp + 16), vld1_u8(lp + 24) } };
                uint8x8x2_t th1 = { { vld1_u8(hp + 16), vld1_u8(hp + 24) } };
                uint8x16_t lo0 = vcombine_u8(vtbl2_u8(tl0, vget_low_u8(i0)), vtbl2_u8(tl0, vget_high_u8(i0)));
                uint8x16_t hi0 = vcombine_u8(vtbl2_u8(th0, vget_low_u8(i0)), vtbl2_u8(th0, vget_high_u8(i0)));
                uint8x16_t lo1 = vcombine_u8(vtbl2_u8(tl1, vget_low_u8(i1)), vtbl2_u8(tl1, vget_high_u8(i1)));
                uint8x16_t hi1 = vcombine_u8(vtbl2_u8(th1, vget_low_u8(i1)), vtbl2_u8(th1, vget_high_u8(i1)));
                s_lo = vaddq_s16(s_lo, vreinterpretq_s16_u8(vzip1q_u8(lo0, hi0)));
                s_hi = vaddq_s16(s_hi, vreinterpretq_s16_u8(vzip2q_u8(lo0, hi0)));
                s_lo = vaddq_s16(s_lo, vreinterpretq_s16_u8(vzip1q_u8(lo1, hi1)));
                s_hi = vaddq_s16(s_hi, vreinterpretq_s16_u8(vzip2q_u8(lo1, hi1)));
#endif
            }
            acc0 = vaddw_s16(acc0, vget_low_s16(s_lo));
            acc1 = vaddw_s16(acc1, vget_high_s16(s_lo));
            acc2 = vaddw_s16(acc2, vget_low_s16(s_hi));
            acc3 = vaddw_s16(acc3, vget_high_s16(s_hi));
            pp += chunk;
        }

        size_t r0 = rb << 4U;
        if (r0 + 16U <= rows) {
            float32x4_t vs = vdupq_n_f32(scale);
            vst1q_f32(y + r0 +  0U, vmulq_f32(vcvtq_f32_s32(acc0), vs));
            vst1q_f32(y + r0 +  4U, vmulq_f32(vcvtq_f32_s32(acc1), vs));
            vst1q_f32(y + r0 +  8U, vmulq_f32(vcvtq_f32_s32(acc2), vs));
            vst1q_f32(y + r0 + 12U, vmulq_f32(vcvtq_f32_s32(acc3), vs));
        } else {
            int32_t tmp[16];
            vst1q_s32(tmp +  0, acc0);
            vst1q_s32(tmp +  4, acc1);
            vst1q_s32(tmp +  8, acc2);
            vst1q_s32(tmp + 12, acc3);
            size_t lim = rows - r0;
            for (size_t r = 0; r < lim; ++r) y[r0 + r] = (float)tmp[r] * scale;
        }
    }
}

#endif /* __ARM_NEON || __aarch64__ */
