/**
 * @file kernels_wasm.c
 * @brief WebAssembly 128-bit SIMD Micro-Kernels
 * 
 * Satisfies HAL-REQ-03.
 * Targets modern browsers with WASM SIMD enabled.
 */

#include "hal_internal.h"

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#include <string.h>

float rcre_wasm_dot_f32(const float* x, const float* y, size_t n) {
    v128_t sum0 = wasm_f32x4_splat(0.0f);
    v128_t sum1 = wasm_f32x4_splat(0.0f);

    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        v128_t x0 = wasm_v128_load(&x[i + 0]);
        v128_t y0 = wasm_v128_load(&y[i + 0]);
        sum0 = wasm_f32x4_add(sum0, wasm_f32x4_mul(x0, y0));

        v128_t x1 = wasm_v128_load(&x[i + 4]);
        v128_t y1 = wasm_v128_load(&y[i + 4]);
        sum1 = wasm_f32x4_add(sum1, wasm_f32x4_mul(x1, y1));
    }

    v128_t sum = wasm_f32x4_add(sum0, sum1);
    float total = wasm_f32x4_extract_lane(sum, 0) +
                  wasm_f32x4_extract_lane(sum, 1) +
                  wasm_f32x4_extract_lane(sum, 2) +
                  wasm_f32x4_extract_lane(sum, 3);

    for (; i < n; ++i) {
        total += x[i] * y[i];
    }
    return total;
}

void rcre_wasm_axpy_f32(size_t n, float alpha, const float* x, float* y) {
    v128_t a_vec = wasm_f32x4_splat(alpha);

    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        v128_t x0 = wasm_v128_load(&x[i + 0]);
        v128_t y0 = wasm_v128_load(&y[i + 0]);
        wasm_v128_store(&y[i + 0], wasm_f32x4_add(y0, wasm_f32x4_mul(a_vec, x0)));

        v128_t x1 = wasm_v128_load(&x[i + 4]);
        v128_t y1 = wasm_v128_load(&y[i + 4]);
        wasm_v128_store(&y[i + 4], wasm_f32x4_add(y1, wasm_f32x4_mul(a_vec, x1)));
    }

    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

/* 4x8 register-blocked GEMM micro-kernel on WebAssembly 128-bit SIMD */
static void wasm_gemm_microkernel_4x8(size_t K, float alpha,
                                      const float* A, size_t lda,
                                      const float* B, size_t ldb,
                                      float beta, float* C, size_t ldc) {
    v128_t c00 = wasm_f32x4_splat(0.0f);
    v128_t c01 = wasm_f32x4_splat(0.0f);
    v128_t c10 = wasm_f32x4_splat(0.0f);
    v128_t c11 = wasm_f32x4_splat(0.0f);
    v128_t c20 = wasm_f32x4_splat(0.0f);
    v128_t c21 = wasm_f32x4_splat(0.0f);
    v128_t c30 = wasm_f32x4_splat(0.0f);
    v128_t c31 = wasm_f32x4_splat(0.0f);

    for (size_t k = 0; k < K; ++k) {
        v128_t b0 = wasm_v128_load(&B[k * ldb + 0]);
        v128_t b1 = wasm_v128_load(&B[k * ldb + 4]);

        v128_t a0 = wasm_f32x4_splat(A[0 * lda + k]);
        c00 = wasm_f32x4_add(c00, wasm_f32x4_mul(b0, a0));
        c01 = wasm_f32x4_add(c01, wasm_f32x4_mul(b1, a0));

        v128_t a1 = wasm_f32x4_splat(A[1 * lda + k]);
        c10 = wasm_f32x4_add(c10, wasm_f32x4_mul(b0, a1));
        c11 = wasm_f32x4_add(c11, wasm_f32x4_mul(b1, a1));

        v128_t a2 = wasm_f32x4_splat(A[2 * lda + k]);
        c20 = wasm_f32x4_add(c20, wasm_f32x4_mul(b0, a2));
        c21 = wasm_f32x4_add(c21, wasm_f32x4_mul(b1, a2));

        v128_t a3 = wasm_f32x4_splat(A[3 * lda + k]);
        c30 = wasm_f32x4_add(c30, wasm_f32x4_mul(b0, a3));
        c31 = wasm_f32x4_add(c31, wasm_f32x4_mul(b1, a3));
    }

    v128_t a_vec = wasm_f32x4_splat(alpha);
    v128_t b_vec = wasm_f32x4_splat(beta);

    #define STORE_ROW_WASM(row, acc0, acc1) do { \
        v128_t old0 = (beta == 0.0f) ? wasm_f32x4_splat(0.0f) : wasm_v128_load(&C[(row) * ldc + 0]); \
        v128_t old1 = (beta == 0.0f) ? wasm_f32x4_splat(0.0f) : wasm_v128_load(&C[(row) * ldc + 4]); \
        v128_t out0 = wasm_f32x4_add(wasm_f32x4_mul(old0, b_vec), wasm_f32x4_mul(acc0, a_vec)); \
        v128_t out1 = wasm_f32x4_add(wasm_f32x4_mul(old1, b_vec), wasm_f32x4_mul(acc1, a_vec)); \
        wasm_v128_store(&C[(row) * ldc + 0], out0); \
        wasm_v128_store(&C[(row) * ldc + 4], out1); \
    } while(0)

    STORE_ROW_WASM(0, c00, c01);
    STORE_ROW_WASM(1, c10, c11);
    STORE_ROW_WASM(2, c20, c21);
    STORE_ROW_WASM(3, c30, c31);
    #undef STORE_ROW_WASM
}

void rcre_wasm_gemm_f32(size_t M, size_t N, size_t K, float alpha, 
                        const float* A, size_t lda, 
                        const float* B, size_t ldb, 
                        float beta, float* C, size_t ldc) {
    /* Cache-blocked driver for 4x8 micro-kernel */
    const size_t MB = 64;
    const size_t NB = 64;
    const size_t KB = 64;

    /* Initialize C with beta scaling if needed */
    if (beta != 1.0f) {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                C[i * ldc + j] = (beta == 0.0f) ? 0.0f : C[i * ldc + j] * beta;
            }
        }
    }

    if (alpha == 0.0f) return;

    for (size_t ii = 0; ii < M; ii += MB) {
        size_t i_end = (ii + MB < M) ? ii + MB : M;

        for (size_t jj = 0; jj < N; jj += NB) {
            size_t j_end = (jj + NB < N) ? jj + NB : N;

            for (size_t kk = 0; kk < K; kk += KB) {
                size_t k_end = (kk + KB < K) ? kk + KB : K;
                size_t sub_K = k_end - kk;

                /* 4x8 tiled blocks */
                size_t i = ii;
                for (; i + 3 < i_end; i += 4) {
                    size_t j = jj;
                    for (; j + 7 < j_end; j += 8) {
                        wasm_gemm_microkernel_4x8(sub_K, alpha,
                                                  &A[i * lda + kk], lda,
                                                  &B[kk * ldb + j], ldb,
                                                  1.0f, /* C already pre-scaled by beta */
                                                  &C[i * ldc + j], ldc);
                    }
                    /* Remainder columns in 4-row block */
                    for (; j < j_end; ++j) {
                        for (size_t r = 0; r < 4; ++r) {
                            float acc = 0.0f;
                            for (size_t k = kk; k < k_end; ++k) {
                                acc += A[(i + r) * lda + k] * B[k * ldb + j];
                            }
                            C[(i + r) * ldc + j] += alpha * acc;
                        }
                    }
                }

                /* Remainder rows */
                for (; i < i_end; ++i) {
                    for (size_t j = jj; j < j_end; ++j) {
                        float acc = 0.0f;
                        for (size_t k = kk; k < k_end; ++k) {
                            acc += A[i * lda + k] * B[k * ldb + j];
                        }
                        C[i * ldc + j] += alpha * acc;
                    }
                }
            }
        }
    }
}

void rcre_wasm_gemm_f32_ex(bool transA, bool transB,
                           size_t M, size_t N, size_t K, float alpha,
                           const float* A, size_t lda,
                           const float* B, size_t ldb,
                           float beta, float* C, size_t ldc,
                           RCRE_Arena* scratch) {
    if (!transA && !transB) {
        rcre_wasm_gemm_f32(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    rcre_scalar_gemm_f32_ex(transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, scratch);
}

void rcre_wasm_rgb_to_gray_u8(const uint8_t* rgb, uint8_t* gray, size_t num_pixels) {
    const v128_t r_coeff = wasm_i32x4_splat(9798);
    const v128_t g_coeff = wasm_i32x4_splat(19235);
    const v128_t b_coeff = wasm_i32x4_splat(3735);
    const v128_t bias    = wasm_i32x4_splat(16384);

    size_t i = 0;
    for (; i + 7 < num_pixels; i += 8) {
        v128_t r32_0 = wasm_i32x4_make(rgb[(i + 0) * 3 + 0], rgb[(i + 1) * 3 + 0], rgb[(i + 2) * 3 + 0], rgb[(i + 3) * 3 + 0]);
        v128_t g32_0 = wasm_i32x4_make(rgb[(i + 0) * 3 + 1], rgb[(i + 1) * 3 + 1], rgb[(i + 2) * 3 + 1], rgb[(i + 3) * 3 + 1]);
        v128_t b32_0 = wasm_i32x4_make(rgb[(i + 0) * 3 + 2], rgb[(i + 1) * 3 + 2], rgb[(i + 2) * 3 + 2], rgb[(i + 3) * 3 + 2]);

        v128_t r32_1 = wasm_i32x4_make(rgb[(i + 4) * 3 + 0], rgb[(i + 5) * 3 + 0], rgb[(i + 6) * 3 + 0], rgb[(i + 7) * 3 + 0]);
        v128_t g32_1 = wasm_i32x4_make(rgb[(i + 4) * 3 + 1], rgb[(i + 5) * 3 + 1], rgb[(i + 6) * 3 + 1], rgb[(i + 7) * 3 + 1]);
        v128_t b32_1 = wasm_i32x4_make(rgb[(i + 4) * 3 + 2], rgb[(i + 5) * 3 + 2], rgb[(i + 6) * 3 + 2], rgb[(i + 7) * 3 + 2]);

        v128_t acc0 = bias;
        acc0 = wasm_i32x4_add(acc0, wasm_i32x4_mul(r32_0, r_coeff));
        acc0 = wasm_i32x4_add(acc0, wasm_i32x4_mul(g32_0, g_coeff));
        acc0 = wasm_i32x4_add(acc0, wasm_i32x4_mul(b32_0, b_coeff));
        v128_t gray32_0 = wasm_u32x4_shr(acc0, 15);

        v128_t acc1 = bias;
        acc1 = wasm_i32x4_add(acc1, wasm_i32x4_mul(r32_1, r_coeff));
        acc1 = wasm_i32x4_add(acc1, wasm_i32x4_mul(g32_1, g_coeff));
        acc1 = wasm_i32x4_add(acc1, wasm_i32x4_mul(b32_1, b_coeff));
        v128_t gray32_1 = wasm_u32x4_shr(acc1, 15);

        v128_t gray16 = wasm_i16x8_narrow_i32x4(gray32_0, gray32_1);
        v128_t gray8  = wasm_u8x16_narrow_i16x8(gray16, gray16);

        uint64_t res8 = (uint64_t)(uint32_t)wasm_i32x4_extract_lane(gray8, 0) |
                        ((uint64_t)(uint32_t)wasm_i32x4_extract_lane(gray8, 1) << 32);
        __builtin_memcpy(&gray[i], &res8, 8);
    }

    /* Scalar remainder */
    for (; i < num_pixels; ++i) {
        uint32_t r = rgb[i * 3 + 0];
        uint32_t g = rgb[i * 3 + 1];
        uint32_t b = rgb[i * 3 + 2];
        gray[i] = (uint8_t)((9798 * r + 19235 * g + 3735 * b + 16384) >> 15);
    }
}

size_t rcre_wasm_find_byte(const uint8_t* hay, size_t len, uint8_t needle) {
    if (!hay || len == 0) {
        return RCRE_NPOS;
    }

    const v128_t vn = wasm_i8x16_splat((int8_t)needle);
    size_t i = 0;

    for (; i + 15 < len; i += 16) {
        uint32_t m = (uint32_t)wasm_i8x16_bitmask(wasm_i8x16_eq(wasm_v128_load(&hay[i]), vn));
        if (m != 0) {
            return i + (size_t)__builtin_ctz(m);
        }
    }

    for (; i < len; ++i) {
        if (hay[i] == needle) return i;
    }
    return RCRE_NPOS;
}

size_t rcre_wasm_count_byte(const uint8_t* hay, size_t len, uint8_t needle) {
    if (!hay || len == 0) {
        return 0;
    }

    const v128_t vn = wasm_i8x16_splat((int8_t)needle);
    size_t total = 0;
    size_t i = 0;

    while (i + 15 < len) {
        v128_t acc = wasm_i8x16_splat(0);
        size_t block_iters = (len - i) / 16;
        if (block_iters > 255) {
            block_iters = 255;
        }
        for (size_t b = 0; b < block_iters; ++b, i += 16) {
            acc = wasm_i8x16_sub(acc, wasm_i8x16_eq(wasm_v128_load(&hay[i]), vn));
        }
        v128_t s16 = wasm_u16x8_extadd_pairwise_u8x16(acc);
        v128_t s32 = wasm_u32x4_extadd_pairwise_u16x8(s16);
        total += (size_t)wasm_u32x4_extract_lane(s32, 0) +
                 (size_t)wasm_u32x4_extract_lane(s32, 1) +
                 (size_t)wasm_u32x4_extract_lane(s32, 2) +
                 (size_t)wasm_u32x4_extract_lane(s32, 3);
    }

    for (; i < len; ++i) {
        total += (size_t)(hay[i] == needle);
    }
    return total;
}

void rcre_wasm_gemv_f32(size_t M, size_t K, float alpha,
                        const float* A, size_t lda,
                        const float* x, float beta, float* y) {
    for (size_t i = 0; i < M; ++i) {
        float acc = rcre_wasm_dot_f32(&A[i * lda], x, K);
        float prev = (beta == 0.0f) ? 0.0f : (y[i] * beta);
        y[i] = prev + alpha * acc;
    }
}

/* ========================================================================= */
/* STR-REQ-05: WebAssembly 128-bit SIMD String & UTF-8 Micro-Kernels         */
/* ========================================================================= */

bool rcre_wasm_utf8_validate(const uint8_t* data, size_t len) {
    if (!data || len == 0) {
        return true;
    }

    const v128_t t_b1_hi = wasm_u8x16_const(
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x80, 0x80, 0x80, 0x80, 0x11, 0x01, 0x25, 0x49
    );
    const v128_t t_b1_lo = wasm_u8x16_const(
        0xD7, 0x93, 0x83, 0x83, 0x8B, 0xCB, 0xCB, 0xCB,
        0xCB, 0xCB, 0xCB, 0xCB, 0xCB, 0xEB, 0xCB, 0xCB
    );
    const v128_t t_b2_hi = wasm_u8x16_const(
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0xD6, 0x9E, 0xBA, 0xBA, 0x01, 0x01, 0x01, 0x01
    );
    const v128_t v_0f = wasm_u8x16_splat(0x0F);
    const v128_t v_df = wasm_u8x16_splat(0xDF);
    const v128_t v_ef = wasm_u8x16_splat(0xEF);
    const v128_t v_80 = wasm_u8x16_splat(0x80);
    const v128_t zero = wasm_i8x16_splat(0);

    v128_t prev = zero;
    v128_t error = zero;
    bool prev_ascii = true;

    size_t i = 0;
    while (i + 16U <= len) {
        v128_t curr = wasm_v128_load(&data[i]);
        if (prev_ascii && wasm_i8x16_bitmask(curr) == 0) {
            prev = zero;
            i += 16U;
            continue;
        }
        v128_t prev1 = wasm_i8x16_shuffle(prev, curr, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30);
        v128_t prev2 = wasm_i8x16_shuffle(prev, curr, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29);
        v128_t prev3 = wasm_i8x16_shuffle(prev, curr, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28);

        v128_t e1 = wasm_i8x16_swizzle(t_b1_hi, wasm_u8x16_shr(prev1, 4));
        v128_t e2 = wasm_i8x16_swizzle(t_b1_lo, wasm_v128_and(prev1, v_0f));
        v128_t e3 = wasm_i8x16_swizzle(t_b2_hi, wasm_u8x16_shr(curr, 4));
        v128_t err = wasm_v128_and(wasm_v128_and(e1, e2), e3);

        v128_t is_23 = wasm_v128_or(wasm_u8x16_sub_sat(prev2, v_df), wasm_u8x16_sub_sat(prev3, v_ef));
        v128_t must23 = wasm_v128_and(wasm_i8x16_ne(is_23, zero), v_80);
        err = wasm_v128_xor(err, must23);
        error = wasm_v128_or(error, err);

        prev = curr;
        prev_ascii = (data[i + 15U] < 0xC0U) && (data[i + 14U] < 0xE0U) && (data[i + 13U] < 0xF0U);
        i += 16U;
    }

    if (wasm_v128_any_true(error)) {
        return false;
    }
    if (!prev_ascii && i >= 16U) {
        if (data[i - 1U] >= 0xC0U)      i -= 1U;
        else if (data[i - 2U] >= 0xE0U) i -= 2U;
        else if (data[i - 3U] >= 0xF0U) i -= 3U;
    }
    return rcre_scalar_utf8_validate(data + i, len - i);
}

size_t rcre_wasm_find_substr(const uint8_t* hay, size_t hay_len,
                             const uint8_t* needle, size_t needle_len) {
    if (needle_len == 0) return 0;
    if (!hay || !needle || needle_len > hay_len) return RCRE_NPOS;
    if (needle_len == 1U) {
        return rcre_wasm_find_byte(hay, hay_len, needle[0]);
    }
    const v128_t vfirst = wasm_u8x16_splat(needle[0]);
    const v128_t vlast  = wasm_u8x16_splat(needle[needle_len - 1U]);
    size_t i = 0;

    for (; i + 16U + needle_len - 1U <= hay_len; i += 16U) {
        v128_t h0 = wasm_v128_load(&hay[i]);
        v128_t h1 = wasm_v128_load(&hay[i + needle_len - 1U]);
        v128_t cmp = wasm_v128_and(wasm_i8x16_eq(h0, vfirst), wasm_i8x16_eq(h1, vlast));
        uint32_t mask = (uint32_t)wasm_i8x16_bitmask(cmp);
        while (mask != 0) {
            size_t lane = (size_t)__builtin_ctz(mask);
            if (needle_len == 2U || memcmp(hay + i + lane + 1U, needle + 1U, needle_len - 2U) == 0) {
                return i + lane;
            }
            mask &= mask - 1U;
        }
    }

    size_t tail = rcre_scalar_find_substr(hay + i, hay_len - i, needle, needle_len);
    return (tail == RCRE_NPOS) ? RCRE_NPOS : (i + tail);
}

void rcre_wasm_ascii_to_lower(const uint8_t* src, uint8_t* dst, size_t len) {
    if (!src || !dst || len == 0) return;
    const v128_t vA  = wasm_u8x16_splat((uint8_t)'A');
    const v128_t v25 = wasm_u8x16_splat(25);
    const v128_t v20 = wasm_u8x16_splat(0x20);
    size_t i = 0;

    for (; i + 16U <= len; i += 16U) {
        v128_t s = wasm_v128_load(&src[i]);
        v128_t m = wasm_u8x16_le(wasm_i8x16_sub(s, vA), v25);
        wasm_v128_store(&dst[i], wasm_v128_or(s, wasm_v128_and(m, v20)));
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        dst[i] = ((uint8_t)(c - (uint8_t)'A') <= 25U) ? (uint8_t)(c | 0x20U) : c;
    }
}

void rcre_wasm_ascii_to_upper(const uint8_t* src, uint8_t* dst, size_t len) {
    if (!src || !dst || len == 0) return;
    const v128_t va  = wasm_u8x16_splat((uint8_t)'a');
    const v128_t v25 = wasm_u8x16_splat(25);
    const v128_t v20 = wasm_u8x16_splat(0x20);
    size_t i = 0;

    for (; i + 16U <= len; i += 16U) {
        v128_t s = wasm_v128_load(&src[i]);
        v128_t m = wasm_u8x16_le(wasm_i8x16_sub(s, va), v25);
        wasm_v128_store(&dst[i], wasm_v128_xor(s, wasm_v128_and(m, v20)));
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        dst[i] = ((uint8_t)(c - (uint8_t)'a') <= 25U) ? (uint8_t)(c & (uint8_t)~0x20U) : c;
    }
}

int32_t rcre_wasm_dot_i2_i8(const uint8_t* w_i2_s, const int8_t* x_q,
                            size_t n, int32_t sum_x) {
    return rcre_scalar_dot_i2_i8(w_i2_s, x_q, n, sum_x);
}

void rcre_wasm_gemv_tl1_i8(size_t rows, size_t k_pairs_pad,
                           const uint8_t* w_tl1,
                           const uint8_t* lut_lo, const uint8_t* lut_hi,
                           float scale, float* y) {
    if (!w_tl1 || !lut_lo || !lut_hi || !y || rows == 0) return;
    const v128_t mask0f = wasm_u8x16_splat(0x0FU);
    size_t num_pp = k_pairs_pad >> 1U;
    size_t num_rb = (rows + 15U) >> 4U;

    for (size_t rb = 0; rb < num_rb; ++rb) {
        v128_t acc0 = wasm_i32x4_splat(0), acc1 = wasm_i32x4_splat(0);
        v128_t acc2 = wasm_i32x4_splat(0), acc3 = wasm_i32x4_splat(0);
        const uint8_t* wp = w_tl1 + rb * num_pp * 16U;
        const uint8_t* lp = lut_lo;
        const uint8_t* hp = lut_hi;
        size_t pp = 0;
        while (pp < num_pp) {
            size_t chunk = (num_pp - pp < 32U) ? (num_pp - pp) : 32U;
            v128_t s_lo = wasm_i16x8_splat(0), s_hi = wasm_i16x8_splat(0);
            for (size_t c = 0; c < chunk; ++c, wp += 16U, lp += 32U, hp += 32U) {
                v128_t w = wasm_v128_load(wp);
                v128_t i0 = wasm_v128_and(w, mask0f);
                v128_t i1 = wasm_u8x16_shr(w, 4);
                v128_t lo0 = wasm_i8x16_swizzle(wasm_v128_load(lp), i0);
                v128_t hi0 = wasm_i8x16_swizzle(wasm_v128_load(hp), i0);
                v128_t lo1 = wasm_i8x16_swizzle(wasm_v128_load(lp + 16U), i1);
                v128_t hi1 = wasm_i8x16_swizzle(wasm_v128_load(hp + 16U), i1);
                s_lo = wasm_i16x8_add(s_lo, wasm_i8x16_shuffle(lo0, hi0, 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23));
                s_hi = wasm_i16x8_add(s_hi, wasm_i8x16_shuffle(lo0, hi0, 8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31));
                s_lo = wasm_i16x8_add(s_lo, wasm_i8x16_shuffle(lo1, hi1, 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23));
                s_hi = wasm_i16x8_add(s_hi, wasm_i8x16_shuffle(lo1, hi1, 8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31));
            }
            acc0 = wasm_i32x4_add(acc0, wasm_i32x4_extend_low_i16x8(s_lo));
            acc1 = wasm_i32x4_add(acc1, wasm_i32x4_extend_high_i16x8(s_lo));
            acc2 = wasm_i32x4_add(acc2, wasm_i32x4_extend_low_i16x8(s_hi));
            acc3 = wasm_i32x4_add(acc3, wasm_i32x4_extend_high_i16x8(s_hi));
            pp += chunk;
        }
        int32_t tmp[16];
        wasm_v128_store(tmp +  0, acc0);
        wasm_v128_store(tmp +  4, acc1);
        wasm_v128_store(tmp +  8, acc2);
        wasm_v128_store(tmp + 12, acc3);
        size_t r0 = rb << 4U;
        size_t lim = (rows - r0 < 16U) ? (rows - r0) : 16U;
        for (size_t r = 0; r < lim; ++r) y[r0 + r] = (float)tmp[r] * scale;
    }
}

#endif /* __wasm_simd128__ */
