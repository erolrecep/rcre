/**
 * @file kernels_avx2.c
 * @brief x86 AVX2 + FMA 256-bit Vector Micro-Kernels
 * 
 * Satisfies HAL-REQ-03.
 * Targets AMD Zen and Intel Haswell+ processors.
 */

#include "hal_internal.h"
#include "gemm_blis.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__AVX2__) || defined(__clang__) || defined(__GNUC__))
#include <immintrin.h>
#include <string.h>

#if !defined(__AVX2__)
  #if defined(__clang__)
    #pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
    #define RCRE_NEED_POP_AVX2 2
  #elif defined(__GNUC__)
    #pragma GCC push_options
    #pragma GCC target("avx2,fma")
    #define RCRE_NEED_POP_AVX2 1
  #endif
#endif

float rcre_avx2_dot_f32(const float* x, const float* y, size_t n) {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(&x[i + 0]);
        __m256 y0 = _mm256_loadu_ps(&y[i + 0]);
        sum0 = _mm256_fmadd_ps(x0, y0, sum0);

        __m256 x1 = _mm256_loadu_ps(&x[i + 8]);
        __m256 y1 = _mm256_loadu_ps(&y[i + 8]);
        sum1 = _mm256_fmadd_ps(x1, y1, sum1);
    }

    __m256 sum_all = _mm256_add_ps(sum0, sum1);

    /* Horizontal reduction of 8 floats in __m256 */
    __m128 vlow = _mm256_castps256_ps128(sum_all);
    __m128 vhigh = _mm256_extractf128_ps(sum_all, 1);
    __m128 v128 = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehl_ps(v128, v128);
    __m128 sums = _mm_add_ps(v128, shuf);
    shuf = _mm_shuffle_ps(sums, sums, 1);
    sums = _mm_add_ss(sums, shuf);
    float total = _mm_cvtss_f32(sums);

    for (; i < n; ++i) {
        total += x[i] * y[i];
    }

    return total;
}

void rcre_avx2_axpy_f32(size_t n, float alpha, const float* x, float* y) {
    __m256 a_vec = _mm256_set1_ps(alpha);

    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(&x[i + 0]);
        __m256 y0 = _mm256_loadu_ps(&y[i + 0]);
        _mm256_storeu_ps(&y[i + 0], _mm256_fmadd_ps(a_vec, x0, y0));

        __m256 x1 = _mm256_loadu_ps(&x[i + 8]);
        __m256 y1 = _mm256_loadu_ps(&y[i + 8]);
        _mm256_storeu_ps(&y[i + 8], _mm256_fmadd_ps(a_vec, x1, y1));
    }

    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

/* 6x16 register-blocked packed GEMM micro-kernel on AVX2 + FMA (12 YMM accs) */
static void avx2_gemm_f32_ukernel_6x16(size_t kc, float alpha,
                                       const float* restrict packA,
                                       const float* restrict packB,
                                       float beta, float* restrict C, size_t ldc) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

    const float* pa = packA;
    const float* pb = packB;
    #define RCRE_AVX2_F32_STEP() do { \
        __m256 b0 = _mm256_loadu_ps(pb + 0); \
        __m256 b1 = _mm256_loadu_ps(pb + 8); \
        __m256 a; \
        a = _mm256_set1_ps(pa[0]); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01); \
        a = _mm256_set1_ps(pa[1]); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11); \
        a = _mm256_set1_ps(pa[2]); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21); \
        a = _mm256_set1_ps(pa[3]); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31); \
        a = _mm256_set1_ps(pa[4]); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41); \
        a = _mm256_set1_ps(pa[5]); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51); \
        pa += 6; \
        pb += 16; \
    } while (0)

    size_t k = 0;
    for (; k + 2 <= kc; k += 2) {
        RCRE_AVX2_F32_STEP();
        RCRE_AVX2_F32_STEP();
    }
    if (k < kc) {
        RCRE_AVX2_F32_STEP();
    }
    #undef RCRE_AVX2_F32_STEP

    __m256 valpha = _mm256_set1_ps(alpha);
    if (beta == 0.0f) {
        #define RCRE_AVX2_F32_ST0(r, v0, v1) do { \
            float* row = C + (r) * ldc; \
            _mm256_storeu_ps(row + 0, _mm256_mul_ps((v0), valpha)); \
            _mm256_storeu_ps(row + 8, _mm256_mul_ps((v1), valpha)); \
        } while (0)
        RCRE_AVX2_F32_ST0(0, c00, c01);
        RCRE_AVX2_F32_ST0(1, c10, c11);
        RCRE_AVX2_F32_ST0(2, c20, c21);
        RCRE_AVX2_F32_ST0(3, c30, c31);
        RCRE_AVX2_F32_ST0(4, c40, c41);
        RCRE_AVX2_F32_ST0(5, c50, c51);
        #undef RCRE_AVX2_F32_ST0
    } else if (beta == 1.0f) {
        #define RCRE_AVX2_F32_ST1(r, v0, v1) do { \
            float* row = C + (r) * ldc; \
            _mm256_storeu_ps(row + 0, _mm256_fmadd_ps((v0), valpha, _mm256_loadu_ps(row + 0))); \
            _mm256_storeu_ps(row + 8, _mm256_fmadd_ps((v1), valpha, _mm256_loadu_ps(row + 8))); \
        } while (0)
        RCRE_AVX2_F32_ST1(0, c00, c01);
        RCRE_AVX2_F32_ST1(1, c10, c11);
        RCRE_AVX2_F32_ST1(2, c20, c21);
        RCRE_AVX2_F32_ST1(3, c30, c31);
        RCRE_AVX2_F32_ST1(4, c40, c41);
        RCRE_AVX2_F32_ST1(5, c50, c51);
        #undef RCRE_AVX2_F32_ST1
    } else {
        __m256 vbeta = _mm256_set1_ps(beta);
        #define RCRE_AVX2_F32_STB(r, v0, v1) do { \
            float* row = C + (r) * ldc; \
            _mm256_storeu_ps(row + 0, _mm256_fmadd_ps((v0), valpha, _mm256_mul_ps(_mm256_loadu_ps(row + 0), vbeta))); \
            _mm256_storeu_ps(row + 8, _mm256_fmadd_ps((v1), valpha, _mm256_mul_ps(_mm256_loadu_ps(row + 8), vbeta))); \
        } while (0)
        RCRE_AVX2_F32_STB(0, c00, c01);
        RCRE_AVX2_F32_STB(1, c10, c11);
        RCRE_AVX2_F32_STB(2, c20, c21);
        RCRE_AVX2_F32_STB(3, c30, c31);
        RCRE_AVX2_F32_STB(4, c40, c41);
        RCRE_AVX2_F32_STB(5, c50, c51);
        #undef RCRE_AVX2_F32_STB
    }
}

void rcre_avx2_gemm_f32_ex(bool transA, bool transB,
                           size_t M, size_t N, size_t K, float alpha,
                           const float* A, size_t lda,
                           const float* B, size_t ldb,
                           float beta, float* C, size_t ldc,
                           RCRE_Arena* scratch) {
    rcre_blis_gemm_f32_driver(transA, transB, M, N, K, alpha, A, lda, B, ldb,
                              beta, C, ldc, scratch,
                              avx2_gemm_f32_ukernel_6x16, 6, 16);
}

void rcre_avx2_gemm_f32(size_t M, size_t N, size_t K, float alpha,
                        const float* A, size_t lda,
                        const float* B, size_t ldb,
                        float beta, float* C, size_t ldc) {
    rcre_avx2_gemm_f32_ex(false, false, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, nullptr);
}

static inline float avx2_bf16_u16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

void rcre_avx2_gemm_bf16(size_t M, size_t N, size_t K, float alpha,
                         const uint16_t* A, size_t lda,
                         const uint16_t* B, size_t ldb,
                         float beta, float* C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (K == 0 || alpha == 0.0f) {
        rcre_blis_scale_c_f32(M, N, beta, C, ldc);
        return;
    }

    enum { MR = 6, NR = 16 };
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

            for (size_t jr = 0; jr < nc; jr += NR) {
                size_t nr = rcre_blis_min_sz(NR, nc - jr);
                float* dst = packB + jr * kc;
                for (size_t k = 0; k < kc; ++k) {
                    const uint16_t* src = B + (pc + k) * ldb + (jc + jr);
                    float* d = dst + k * NR;
                    size_t c = 0;
                    if (nr == NR) {
                        for (; c + 8 <= NR; c += 8) {
                            __m128i u16 = _mm_loadu_si128((const __m128i*)(src + c));
                            __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
                            _mm256_storeu_ps(d + c, _mm256_castsi256_ps(u32));
                        }
                    }
                    for (; c < nr; ++c) d[c] = avx2_bf16_u16_to_f32(src[c]);
                    for (; c < NR; ++c) d[c] = 0.0f;
                }
            }

            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = rcre_blis_min_sz(MC, M - ic);
                for (size_t ir = 0; ir < mc; ir += MR) {
                    size_t mr = rcre_blis_min_sz(MR, mc - ir);
                    float* dst = packA + ir * kc;
                    for (size_t k = 0; k < kc; ++k) {
                        float* d = dst + k * MR;
                        size_t r = 0;
                        for (; r < mr; ++r) d[r] = avx2_bf16_u16_to_f32(A[(ic + ir + r) * lda + (pc + k)]);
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
                            avx2_gemm_f32_ukernel_6x16(kc, alpha, a_strip, b_strip, beta_cur, ct, ldc);
                        } else {
                            avx2_gemm_f32_ukernel_6x16(kc, alpha, a_strip, b_strip, 0.0f, c_tmp, NR);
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

void rcre_avx2_rgb_to_gray_u8(const uint8_t* rgb, uint8_t* gray, size_t num_pixels) {
    const __m128i shuf_r = _mm_setr_epi8(0, 3, 6, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i shuf_g = _mm_setr_epi8(1, 4, 7, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i shuf_b = _mm_setr_epi8(2, 5, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);

    const __m256i coeff_r = _mm256_set1_epi32(9798);
    const __m256i coeff_g = _mm256_set1_epi32(19235);
    const __m256i coeff_b = _mm256_set1_epi32(3735);
    const __m256i bias    = _mm256_set1_epi32(16384);

    size_t i = 0;
    for (; i + 7 < num_pixels; i += 8) {
        /* Read exactly 24 bytes (8 pixels) safely without buffer over-read */
        uint64_t lo0 = *(const uint64_t*)&rgb[i * 3 + 0];
        uint32_t hi0 = *(const uint32_t*)&rgb[i * 3 + 8];
        __m128i v0 = _mm_cvtsi64_si128((int64_t)lo0);
        v0 = _mm_insert_epi32(v0, (int32_t)hi0, 2);

        uint64_t lo1 = *(const uint64_t*)&rgb[i * 3 + 12];
        uint32_t hi1 = *(const uint32_t*)&rgb[i * 3 + 20];
        __m128i v1 = _mm_cvtsi64_si128((int64_t)lo1);
        v1 = _mm_insert_epi32(v1, (int32_t)hi1, 2);

        /* De-interleave R, G, B channels */
        __m128i r0 = _mm_shuffle_epi8(v0, shuf_r);
        __m128i r1 = _mm_shuffle_epi8(v1, shuf_r);
        __m128i r8 = _mm_unpacklo_epi32(r0, r1);

        __m128i g0 = _mm_shuffle_epi8(v0, shuf_g);
        __m128i g1 = _mm_shuffle_epi8(v1, shuf_g);
        __m128i g_chan8 = _mm_unpacklo_epi32(g0, g1);

        __m128i b0 = _mm_shuffle_epi8(v0, shuf_b);
        __m128i b1 = _mm_shuffle_epi8(v1, shuf_b);
        __m128i b8 = _mm_unpacklo_epi32(b0, b1);

        /* Zero-extend 8 uint8s into 8 uint32s in 256-bit registers */
        __m256i r32 = _mm256_cvtepu8_epi32(r8);
        __m256i g32 = _mm256_cvtepu8_epi32(g_chan8);
        __m256i b32 = _mm256_cvtepu8_epi32(b8);

        /* Fixed-point Rec.601 integer calculation */
        __m256i acc = bias;
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(r32, coeff_r));
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(g32, coeff_g));
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(b32, coeff_b));
        __m256i gray32 = _mm256_srli_epi32(acc, 15);

        /* Pack 8 32-bit integers down to 8 uint8 bytes */
        __m128i g_lo = _mm256_castsi256_si128(gray32);
        __m128i g_hi = _mm256_extracti128_si256(gray32, 1);
        __m128i g16  = _mm_packus_epi32(g_lo, g_hi);
        __m128i gray8 = _mm_packus_epi16(g16, g16);

        uint64_t res8 = (uint64_t)_mm_cvtsi128_si64(gray8);
        memcpy(&gray[i], &res8, 8);
    }

    /* Scalar remainder */
    for (; i < num_pixels; ++i) {
        uint32_t r = rgb[i * 3 + 0];
        uint32_t g = rgb[i * 3 + 1];
        uint32_t b = rgb[i * 3 + 2];
        gray[i] = (uint8_t)((9798 * r + 19235 * g + 3735 * b + 16384) >> 15);
    }
}

size_t rcre_avx2_find_byte(const uint8_t* hay, size_t len, uint8_t needle) {
    if (!hay || len == 0) {
        return RCRE_NPOS;
    }

    const __m256i vn = _mm256_set1_epi8((char)needle);
    size_t i = 0;

    for (; i + 63 < len; i += 64) {
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)&hay[i +  0]), vn));
        uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)&hay[i + 32]), vn));
        if ((m0 | m1) != 0) {
            if (m0 != 0) return i + (size_t)__builtin_ctz(m0);
            return i + 32 + (size_t)__builtin_ctz(m1);
        }
    }

    for (; i + 31 < len; i += 32) {
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)&hay[i]), vn));
        if (m0 != 0) {
            return i + (size_t)__builtin_ctz(m0);
        }
    }

    for (; i < len; ++i) {
        if (hay[i] == needle) return i;
    }
    return RCRE_NPOS;
}

size_t rcre_avx2_count_byte(const uint8_t* hay, size_t len, uint8_t needle) {
    if (!hay || len == 0) {
        return 0;
    }

    const __m256i vn   = _mm256_set1_epi8((char)needle);
    const __m256i zero = _mm256_setzero_si256();
    size_t total = 0;
    size_t i = 0;

    while (i + 63 < len) {
        __m256i acc0 = zero;
        __m256i acc1 = zero;

        size_t block_iters = (len - i) / 64;
        if (block_iters > 255) {
            block_iters = 255;
        }
        for (size_t b = 0; b < block_iters; ++b, i += 64) {
            acc0 = _mm256_sub_epi8(acc0, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)&hay[i +  0]), vn));
            acc1 = _mm256_sub_epi8(acc1, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)&hay[i + 32]), vn));
        }

        __m256i sad = _mm256_add_epi64(_mm256_sad_epu8(acc0, zero), _mm256_sad_epu8(acc1, zero));
        __m128i lo  = _mm256_castsi256_si128(sad);
        __m128i hi  = _mm256_extracti128_si256(sad, 1);
        __m128i sum = _mm_add_epi64(lo, hi);
        total += (size_t)_mm_cvtsi128_si64(sum) + (size_t)_mm_extract_epi64(sum, 1);
    }

    for (; i < len; ++i) {
        total += (size_t)(hay[i] == needle);
    }
    return total;
}

void rcre_avx2_gemv_f32(size_t M, size_t K, float alpha,
                        const float* A, size_t lda,
                        const float* x, float beta, float* y) {
    for (size_t i = 0; i < M; ++i) {
        float acc = rcre_avx2_dot_f32(&A[i * lda], x, K);
        float prev = (beta == 0.0f) ? 0.0f : (y[i] * beta);
        y[i] = prev + alpha * acc;
    }
}

int32_t rcre_avx2_dot_i8(const int8_t* x, const int8_t* y, size_t n) {
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m128i x8 = _mm_loadu_si128((const __m128i*)&x[i]);
        __m128i y8 = _mm_loadu_si128((const __m128i*)&y[i]);
        __m256i x16 = _mm256_cvtepi8_epi16(x8);
        __m256i y16 = _mm256_cvtepi8_epi16(y8);
        __m256i prod32 = _mm256_madd_epi16(x16, y16);
        acc = _mm256_add_epi32(acc, prod32);
    }
    int32_t tmp[8];
    _mm256_storeu_si256((__m256i*)tmp, acc);
    int32_t sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i) {
        sum += (int32_t)x[i] * (int32_t)y[i];
    }
    return sum;
}

static void avx2_gemm_i8_ukernel_4x16(size_t kc2,
                                      const int16_t* restrict packA,
                                      const int16_t* restrict packB,
                                      bool overwrite, int32_t* restrict C, size_t ldc) {
    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();

    const int32_t* pa = (const int32_t*)packA;
    const __m256i* pb = (const __m256i*)packB;
    for (size_t k = 0; k < kc2; k += 2) {
        __m256i b0 = _mm256_loadu_si256(pb + 0);
        __m256i b1 = _mm256_loadu_si256(pb + 1);
        __m256i a;
        a = _mm256_set1_epi32(pa[0]); c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(a, b0)); c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(a, b1));
        a = _mm256_set1_epi32(pa[1]); c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(a, b0)); c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(a, b1));
        a = _mm256_set1_epi32(pa[2]); c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(a, b0)); c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(a, b1));
        a = _mm256_set1_epi32(pa[3]); c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(a, b0)); c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(a, b1));
        pa += 4;
        pb += 2;
    }

    #define RCRE_AVX2_I8_ST(r, v0, v1) do { \
        int32_t* row = C + (r) * ldc; \
        if (overwrite) { \
            _mm256_storeu_si256((__m256i*)(row + 0), (v0)); \
            _mm256_storeu_si256((__m256i*)(row + 8), (v1)); \
        } else { \
            _mm256_storeu_si256((__m256i*)(row + 0), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(row + 0)), (v0))); \
            _mm256_storeu_si256((__m256i*)(row + 8), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(row + 8)), (v1))); \
        } \
    } while (0)
    RCRE_AVX2_I8_ST(0, c00, c01);
    RCRE_AVX2_I8_ST(1, c10, c11);
    RCRE_AVX2_I8_ST(2, c20, c21);
    RCRE_AVX2_I8_ST(3, c30, c31);
    #undef RCRE_AVX2_I8_ST
}

void rcre_avx2_gemm_i8(size_t M, size_t N, size_t K,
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

    enum { MC = 48, NC = 64, KC = 128 };
    _Alignas(64) int16_t packA[MC * KC];
    _Alignas(64) int16_t packB[KC * NC];
    _Alignas(64) int32_t c_tmp[4 * 16];

    for (size_t jc = 0; jc < N; jc += NC) {
        size_t nc = (jc + NC < N) ? NC : N - jc;
        for (size_t pc = 0; pc < K; pc += KC) {
            size_t kc = (pc + KC < K) ? KC : K - pc;
            size_t kc2 = (kc + 1U) & ~(size_t)1U;
            bool overwrite = (pc == 0);

            for (size_t jr = 0; jr < nc; jr += 16) {
                size_t nr = (jr + 16 < nc) ? 16 : nc - jr;
                int16_t* dst = packB + jr * kc2;
                for (size_t k = 0; k < kc2; k += 2) {
                    int16_t* blk = dst + k * 16;
                    for (size_t c = 0; c < 16; ++c) {
                        size_t j_idx = jc + jr + c;
                        blk[c * 2 + 0] = (c < nr && k < kc) ? (int16_t)B[(pc + k) * ldb + j_idx] : 0;
                        blk[c * 2 + 1] = (c < nr && (k + 1) < kc) ? (int16_t)B[(pc + k + 1) * ldb + j_idx] : 0;
                    }
                }
            }

            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = (ic + MC < M) ? MC : M - ic;
                for (size_t ir = 0; ir < mc; ir += 4) {
                    size_t mr = (ir + 4 < mc) ? 4 : mc - ir;
                    int16_t* dst = packA + ir * kc2;
                    for (size_t k = 0; k < kc2; k += 2) {
                        int16_t* blk = dst + k * 4;
                        for (size_t r = 0; r < 4; ++r) {
                            size_t i_idx = ic + ir + r;
                            blk[r * 2 + 0] = (r < mr && k < kc) ? (int16_t)A[i_idx * lda + (pc + k)] : 0;
                            blk[r * 2 + 1] = (r < mr && (k + 1) < kc) ? (int16_t)A[i_idx * lda + (pc + k + 1)] : 0;
                        }
                    }
                }

                for (size_t jr = 0; jr < nc; jr += 16) {
                    size_t nr = (jr + 16 < nc) ? 16 : nc - jr;
                    for (size_t ir = 0; ir < mc; ir += 4) {
                        size_t mr = (ir + 4 < mc) ? 4 : mc - ir;
                        int32_t* ct = C + (ic + ir) * ldc + (jc + jr);
                        if (mr == 4 && nr == 16) {
                            avx2_gemm_i8_ukernel_4x16(kc2, packA + ir * kc2, packB + jr * kc2, overwrite, ct, ldc);
                        } else {
                            avx2_gemm_i8_ukernel_4x16(kc2, packA + ir * kc2, packB + jr * kc2, true, c_tmp, 16);
                            if (overwrite) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = c_tmp[r * 16 + c];
                            } else {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] += c_tmp[r * 16 + c];
                            }
                        }
                    }
                }
            }
        }
    }
}

/* H0 (2.1.0) + BLIS Packed Upgrade: F64 GEMM — AVX2 256-bit (4-wide, 6x8)   */
static void avx2_gemm_f64_ukernel_6x8(size_t kc, double alpha,
                                      const double* restrict packA,
                                      const double* restrict packB,
                                      double beta, double* restrict C, size_t ldc) {
    __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
    __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
    __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
    __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
    __m256d c40 = _mm256_setzero_pd(), c41 = _mm256_setzero_pd();
    __m256d c50 = _mm256_setzero_pd(), c51 = _mm256_setzero_pd();

    const double* pa = packA;
    const double* pb = packB;
    #define RCRE_AVX2_F64_STEP() do { \
        __m256d b0 = _mm256_loadu_pd(pb + 0); \
        __m256d b1 = _mm256_loadu_pd(pb + 4); \
        __m256d a; \
        a = _mm256_set1_pd(pa[0]); c00 = _mm256_fmadd_pd(a, b0, c00); c01 = _mm256_fmadd_pd(a, b1, c01); \
        a = _mm256_set1_pd(pa[1]); c10 = _mm256_fmadd_pd(a, b0, c10); c11 = _mm256_fmadd_pd(a, b1, c11); \
        a = _mm256_set1_pd(pa[2]); c20 = _mm256_fmadd_pd(a, b0, c20); c21 = _mm256_fmadd_pd(a, b1, c21); \
        a = _mm256_set1_pd(pa[3]); c30 = _mm256_fmadd_pd(a, b0, c30); c31 = _mm256_fmadd_pd(a, b1, c31); \
        a = _mm256_set1_pd(pa[4]); c40 = _mm256_fmadd_pd(a, b0, c40); c41 = _mm256_fmadd_pd(a, b1, c41); \
        a = _mm256_set1_pd(pa[5]); c50 = _mm256_fmadd_pd(a, b0, c50); c51 = _mm256_fmadd_pd(a, b1, c51); \
        pa += 6; \
        pb += 8; \
    } while (0)

    size_t k = 0;
    for (; k + 2 <= kc; k += 2) {
        RCRE_AVX2_F64_STEP();
        RCRE_AVX2_F64_STEP();
    }
    if (k < kc) {
        RCRE_AVX2_F64_STEP();
    }
    #undef RCRE_AVX2_F64_STEP

    __m256d valpha = _mm256_set1_pd(alpha);
    if (beta == 0.0) {
        #define RCRE_AVX2_F64_ST0(r, v0, v1) do { \
            double* row = C + (r) * ldc; \
            _mm256_storeu_pd(row + 0, _mm256_mul_pd((v0), valpha)); \
            _mm256_storeu_pd(row + 4, _mm256_mul_pd((v1), valpha)); \
        } while (0)
        RCRE_AVX2_F64_ST0(0, c00, c01);
        RCRE_AVX2_F64_ST0(1, c10, c11);
        RCRE_AVX2_F64_ST0(2, c20, c21);
        RCRE_AVX2_F64_ST0(3, c30, c31);
        RCRE_AVX2_F64_ST0(4, c40, c41);
        RCRE_AVX2_F64_ST0(5, c50, c51);
        #undef RCRE_AVX2_F64_ST0
    } else if (beta == 1.0) {
        #define RCRE_AVX2_F64_ST1(r, v0, v1) do { \
            double* row = C + (r) * ldc; \
            _mm256_storeu_pd(row + 0, _mm256_fmadd_pd((v0), valpha, _mm256_loadu_pd(row + 0))); \
            _mm256_storeu_pd(row + 4, _mm256_fmadd_pd((v1), valpha, _mm256_loadu_pd(row + 4))); \
        } while (0)
        RCRE_AVX2_F64_ST1(0, c00, c01);
        RCRE_AVX2_F64_ST1(1, c10, c11);
        RCRE_AVX2_F64_ST1(2, c20, c21);
        RCRE_AVX2_F64_ST1(3, c30, c31);
        RCRE_AVX2_F64_ST1(4, c40, c41);
        RCRE_AVX2_F64_ST1(5, c50, c51);
        #undef RCRE_AVX2_F64_ST1
    } else {
        __m256d vbeta = _mm256_set1_pd(beta);
        #define RCRE_AVX2_F64_STB(r, v0, v1) do { \
            double* row = C + (r) * ldc; \
            _mm256_storeu_pd(row + 0, _mm256_fmadd_pd((v0), valpha, _mm256_mul_pd(_mm256_loadu_pd(row + 0), vbeta))); \
            _mm256_storeu_pd(row + 4, _mm256_fmadd_pd((v1), valpha, _mm256_mul_pd(_mm256_loadu_pd(row + 4), vbeta))); \
        } while (0)
        RCRE_AVX2_F64_STB(0, c00, c01);
        RCRE_AVX2_F64_STB(1, c10, c11);
        RCRE_AVX2_F64_STB(2, c20, c21);
        RCRE_AVX2_F64_STB(3, c30, c31);
        RCRE_AVX2_F64_STB(4, c40, c41);
        RCRE_AVX2_F64_STB(5, c50, c51);
        #undef RCRE_AVX2_F64_STB
    }
}

void rcre_avx2_gemm_f64_ex(bool transA, bool transB,
                           size_t M, size_t N, size_t K, double alpha,
                           const double* A, size_t lda,
                           const double* B, size_t ldb,
                           double beta, double* C, size_t ldc,
                           RCRE_Arena* scratch) {
    rcre_blis_gemm_f64_driver(transA, transB, M, N, K, alpha, A, lda, B, ldb,
                              beta, C, ldc, scratch,
                              avx2_gemm_f64_ukernel_6x8, 6, 8);
}

void rcre_avx2_gemm_f64(size_t M, size_t N, size_t K, double alpha,
                        const double* A, size_t lda, const double* B, size_t ldb,
                        double beta, double* C, size_t ldc) {
    rcre_avx2_gemm_f64_ex(false, false, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, nullptr);
}

double rcre_avx2_dot_f64(const double* x, const double* y, size_t n) {
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(&x[i]), _mm256_loadu_pd(&y[i]), acc);
    double t[4];
    _mm256_storeu_pd(t, acc);
    double s = t[0] + t[1] + t[2] + t[3];
    for (; i < n; ++i) s += x[i] * y[i];
    return s;
}

void rcre_avx2_axpy_f64(size_t n, double alpha, const double* x, double* y) {
    __m256d va = _mm256_set1_pd(alpha);
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        _mm256_storeu_pd(&y[i], _mm256_fmadd_pd(va, _mm256_loadu_pd(&x[i]),
                                                _mm256_loadu_pd(&y[i])));
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void rcre_avx2_gemv_f64(size_t M, size_t N, double alpha,
                        const double* A, size_t lda, const double* x,
                        double beta, double* y) {
    for (size_t i = 0; i < M; ++i) {
        __m256d acc = _mm256_setzero_pd();
        const double* row = A + i * lda;
        size_t j = 0;
        for (; j + 4 <= N; j += 4)
            acc = _mm256_fmadd_pd(_mm256_loadu_pd(&row[j]), _mm256_loadu_pd(&x[j]), acc);
        double t[4];
        _mm256_storeu_pd(t, acc);
        double s = t[0] + t[1] + t[2] + t[3];
        for (; j < N; ++j) s += row[j] * x[j];
        y[i] = (beta == 0.0) ? alpha * s : beta * y[i] + alpha * s;
    }
}

void rcre_avx2_scale_f64(size_t n, double alpha, double* x) {
    __m256d va = _mm256_set1_pd(alpha);
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        _mm256_storeu_pd(&x[i], _mm256_mul_pd(_mm256_loadu_pd(&x[i]), va));
    for (; i < n; ++i) x[i] *= alpha;
}

double rcre_avx2_sum_f64(const double* x, size_t n) {
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        acc = _mm256_add_pd(acc, _mm256_loadu_pd(&x[i]));
    double t[4];
    _mm256_storeu_pd(t, acc);
    double s = t[0] + t[1] + t[2] + t[3];
    for (; i < n; ++i) s += x[i];
    return s;
}

/* ========================================================================= */
/* STR-REQ-05: x86 AVX2 256-bit String & UTF-8 Micro-Kernels                 */
/* ========================================================================= */

bool rcre_avx2_utf8_validate(const uint8_t* data, size_t len) {
    if (!data || len == 0) {
        return true;
    }

    const __m256i t_b1_hi = _mm256_setr_epi8(
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80, 0x11, 0x01, 0x25, 0x49,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80, 0x11, 0x01, 0x25, 0x49
    );
    const __m256i t_b1_lo = _mm256_setr_epi8(
        (char)0xD7, (char)0x93, (char)0x83, (char)0x83,
        (char)0x8B, (char)0xCB, (char)0xCB, (char)0xCB,
        (char)0xCB, (char)0xCB, (char)0xCB, (char)0xCB,
        (char)0xCB, (char)0xEB, (char)0xCB, (char)0xCB,
        (char)0xD7, (char)0x93, (char)0x83, (char)0x83,
        (char)0x8B, (char)0xCB, (char)0xCB, (char)0xCB,
        (char)0xCB, (char)0xCB, (char)0xCB, (char)0xCB,
        (char)0xCB, (char)0xEB, (char)0xCB, (char)0xCB
    );
    const __m256i t_b2_hi = _mm256_setr_epi8(
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        (char)0xD6, (char)0x9E, (char)0xBA, (char)0xBA, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        (char)0xD6, (char)0x9E, (char)0xBA, (char)0xBA, 0x01, 0x01, 0x01, 0x01
    );

    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    const __m256i v_df = _mm256_set1_epi8((char)0xDF);
    const __m256i v_ef = _mm256_set1_epi8((char)0xEF);
    const __m256i v_80 = _mm256_set1_epi8((char)0x80);
    const __m256i zero = _mm256_setzero_si256();

    __m256i prev  = zero;
    __m256i error = zero;
    bool prev_ascii = true;

    size_t i = 0;
    while (i + 32U <= len) {
        if (prev_ascii && i + 64U <= len) {
            __m256i v0 = _mm256_loadu_si256((const __m256i*)&data[i +  0]);
            __m256i v1 = _mm256_loadu_si256((const __m256i*)&data[i + 32]);
            if (_mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0) {
                prev = zero;
                i += 64U;
                continue;
            }
        }

        __m256i curr = _mm256_loadu_si256((const __m256i*)&data[i]);
        if (prev_ascii && _mm256_movemask_epi8(curr) == 0) {
            prev = zero;
            i += 32U;
            continue;
        }

        __m256i prev_hi = _mm256_permute2x128_si256(prev, curr, 0x21);
        __m256i prev1 = _mm256_alignr_epi8(curr, prev_hi, 15);
        __m256i prev2 = _mm256_alignr_epi8(curr, prev_hi, 14);
        __m256i prev3 = _mm256_alignr_epi8(curr, prev_hi, 13);

        __m256i p1_hi = _mm256_and_si256(_mm256_srli_epi16(prev1, 4), v_0f);
        __m256i p1_lo = _mm256_and_si256(prev1, v_0f);
        __m256i c_hi  = _mm256_and_si256(_mm256_srli_epi16(curr, 4), v_0f);

        __m256i e1 = _mm256_shuffle_epi8(t_b1_hi, p1_hi);
        __m256i e2 = _mm256_shuffle_epi8(t_b1_lo, p1_lo);
        __m256i e3 = _mm256_shuffle_epi8(t_b2_hi, c_hi);
        __m256i err = _mm256_and_si256(_mm256_and_si256(e1, e2), e3);

        __m256i is_23 = _mm256_or_si256(_mm256_subs_epu8(prev2, v_df),
                                        _mm256_subs_epu8(prev3, v_ef));
        __m256i must23 = _mm256_andnot_si256(_mm256_cmpeq_epi8(is_23, zero), v_80);
        err = _mm256_xor_si256(err, must23);
        error = _mm256_or_si256(error, err);

        prev = curr;
        prev_ascii = (data[i + 31U] < 0xC0U) && (data[i + 30U] < 0xE0U) && (data[i + 29U] < 0xF0U);
        i += 32U;
    }

    if (!_mm256_testz_si256(error, error)) {
        return false;
    }

    if (!prev_ascii && i >= 32U) {
        if (data[i - 1U] >= 0xC0U)      i -= 1U;
        else if (data[i - 2U] >= 0xE0U) i -= 2U;
        else if (data[i - 3U] >= 0xF0U) i -= 3U;
    }
    return rcre_scalar_utf8_validate(data + i, len - i);
}

size_t rcre_avx2_find_substr(const uint8_t* hay, size_t hay_len,
                             const uint8_t* needle, size_t needle_len) {
    if (needle_len == 0) return 0;
    if (!hay || !needle || needle_len > hay_len) return RCRE_NPOS;
    if (needle_len == 1U) {
        return rcre_avx2_find_byte(hay, hay_len, needle[0]);
    }

    const __m256i vfirst = _mm256_set1_epi8((char)needle[0]);
    const __m256i vlast  = _mm256_set1_epi8((char)needle[needle_len - 1U]);
    size_t i = 0;

    for (; i + 32U + needle_len - 1U <= hay_len; i += 32U) {
        __m256i h0 = _mm256_loadu_si256((const __m256i*)&hay[i]);
        __m256i h1 = _mm256_loadu_si256((const __m256i*)&hay[i + needle_len - 1U]);
        __m256i cmp = _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst),
                                       _mm256_cmpeq_epi8(h1, vlast));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(cmp);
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

void rcre_avx2_ascii_to_lower(const uint8_t* src, uint8_t* dst, size_t len) {
    if (!src || !dst || len == 0) return;
    const __m256i vA   = _mm256_set1_epi8('A');
    const __m256i v25  = _mm256_set1_epi8(25);
    const __m256i v20  = _mm256_set1_epi8(0x20);
    const __m256i zero = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 32U <= len; i += 32U) {
        __m256i s = _mm256_loadu_si256((const __m256i*)&src[i]);
        __m256i gt = _mm256_subs_epu8(_mm256_sub_epi8(s, vA), v25);
        __m256i m = _mm256_cmpeq_epi8(gt, zero);
        _mm256_storeu_si256((__m256i*)&dst[i], _mm256_or_si256(s, _mm256_and_si256(m, v20)));
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        dst[i] = ((uint8_t)(c - (uint8_t)'A') <= 25U) ? (uint8_t)(c | 0x20U) : c;
    }
}

void rcre_avx2_ascii_to_upper(const uint8_t* src, uint8_t* dst, size_t len) {
    if (!src || !dst || len == 0) return;
    const __m256i va   = _mm256_set1_epi8('a');
    const __m256i v25  = _mm256_set1_epi8(25);
    const __m256i v20  = _mm256_set1_epi8(0x20);
    const __m256i zero = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 32U <= len; i += 32U) {
        __m256i s = _mm256_loadu_si256((const __m256i*)&src[i]);
        __m256i gt = _mm256_subs_epu8(_mm256_sub_epi8(s, va), v25);
        __m256i m = _mm256_cmpeq_epi8(gt, zero);
        _mm256_storeu_si256((__m256i*)&dst[i], _mm256_xor_si256(s, _mm256_and_si256(m, v20)));
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        dst[i] = ((uint8_t)(c - (uint8_t)'a') <= 25U) ? (uint8_t)(c & (uint8_t)~0x20U) : c;
    }
}

/* ========================================================================= */
/* BitNet 1.58-bit Ternary I2_S & Multiply-Free TL1 LUT Kernels (x86 AVX2)   */
/* ========================================================================= */

static inline __m256i avx2_i2_u8_fix(__m256i c, __m256i v3, __m256i v2) {
    return _mm256_xor_si256(c, _mm256_and_si256(_mm256_cmpeq_epi8(c, v3), v2));
}

int32_t rcre_avx2_dot_i2_i8(const uint8_t* w_i2_s, const int8_t* x_q,
                            size_t n, int32_t sum_x) {
    if (!w_i2_s || !x_q || n == 0) return 0;
    const __m256i v3 = _mm256_set1_epi8(3);
    const __m256i v2 = _mm256_set1_epi8(2);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    const uint8_t* wp = w_i2_s;
    for (; i + 128U <= n; i += 128U, wp += 32U) {
        const int8_t* xp = x_q + i;
        __m256i b = _mm256_loadu_si256((const __m256i*)wp);
        __m256i u0 = avx2_i2_u8_fix(_mm256_and_si256(_mm256_srli_epi16(b, 6), v3), v3, v2);
        __m256i u1 = avx2_i2_u8_fix(_mm256_and_si256(_mm256_srli_epi16(b, 4), v3), v3, v2);
        __m256i u2 = avx2_i2_u8_fix(_mm256_and_si256(_mm256_srli_epi16(b, 2), v3), v3, v2);
        __m256i u3 = avx2_i2_u8_fix(_mm256_and_si256(b, v3), v3, v2);
        __m256i p0 = _mm256_maddubs_epi16(u0, _mm256_loadu_si256((const __m256i*)(xp +  0U)));
        __m256i p1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i*)(xp + 32U)));
        __m256i p2 = _mm256_maddubs_epi16(u2, _mm256_loadu_si256((const __m256i*)(xp + 64U)));
        __m256i p3 = _mm256_maddubs_epi16(u3, _mm256_loadu_si256((const __m256i*)(xp + 96U)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p0, ones16));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p1, ones16));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p2, ones16));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p3, ones16));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    int32_t total = _mm_cvtsi128_si32(s);
    if (i < n) {
        size_t rem = n - i;
        const int8_t* xp = x_q + i;
        int32_t rem_x = 0;
        static const int8_t k_trit[4] = { -1, 0, 1, 0 };
        for (size_t k = 0; k < rem; ++k) rem_x += (int32_t)xp[k];
        total -= (sum_x - rem_x);
        for (size_t j = 0; j < 32U; ++j) {
            uint8_t b = wp[j];
            if (j +  0U < rem) total += (int32_t)k_trit[(b >> 6) & 3U] * (int32_t)xp[j +  0U];
            if (j + 32U < rem) total += (int32_t)k_trit[(b >> 4) & 3U] * (int32_t)xp[j + 32U];
            if (j + 64U < rem) total += (int32_t)k_trit[(b >> 2) & 3U] * (int32_t)xp[j + 64U];
            if (j + 96U < rem) total += (int32_t)k_trit[ b       & 3U] * (int32_t)xp[j + 96U];
        }
    } else {
        total -= sum_x;
    }
    return total;
}

void rcre_avx2_gemv_tl1_i8(size_t rows, size_t k_pairs_pad,
                           const uint8_t* w_tl1,
                           const uint8_t* lut_lo, const uint8_t* lut_hi,
                           float scale, float* y) {
    if (!w_tl1 || !lut_lo || !lut_hi || !y || rows == 0) return;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    size_t num_pp = k_pairs_pad >> 1U;
    size_t num_rb = (rows + 15U) >> 4U;

    for (size_t rb = 0; rb < num_rb; ++rb) {
        __m128i acc0 = _mm_setzero_si128(), acc1 = _mm_setzero_si128();
        __m128i acc2 = _mm_setzero_si128(), acc3 = _mm_setzero_si128();
        const uint8_t* wp = w_tl1 + rb * num_pp * 16U;
        const uint8_t* lp = lut_lo;
        const uint8_t* hp = lut_hi;
        size_t pp = 0;
        while (pp < num_pp) {
            size_t chunk = (num_pp - pp < 32U) ? (num_pp - pp) : 32U;
            __m128i s_lo = _mm_setzero_si128(), s_hi = _mm_setzero_si128();
            for (size_t c = 0; c < chunk; ++c, wp += 16U, lp += 32U, hp += 32U) {
                __m128i w = _mm_loadu_si128((const __m128i*)wp);
                __m128i i0 = _mm_and_si128(w, mask0f);
                __m128i i1 = _mm_and_si128(_mm_srli_epi16(w, 4), mask0f);
                __m128i lo0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)lp), i0);
                __m128i hi0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)hp), i0);
                __m128i lo1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(lp + 16U)), i1);
                __m128i hi1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(hp + 16U)), i1);
                s_lo = _mm_add_epi16(s_lo, _mm_unpacklo_epi8(lo0, hi0));
                s_hi = _mm_add_epi16(s_hi, _mm_unpackhi_epi8(lo0, hi0));
                s_lo = _mm_add_epi16(s_lo, _mm_unpacklo_epi8(lo1, hi1));
                s_hi = _mm_add_epi16(s_hi, _mm_unpackhi_epi8(lo1, hi1));
            }
            acc0 = _mm_add_epi32(acc0, _mm_cvtepi16_epi32(s_lo));
            acc1 = _mm_add_epi32(acc1, _mm_cvtepi16_epi32(_mm_srli_si128(s_lo, 8)));
            acc2 = _mm_add_epi32(acc2, _mm_cvtepi16_epi32(s_hi));
            acc3 = _mm_add_epi32(acc3, _mm_cvtepi16_epi32(_mm_srli_si128(s_hi, 8)));
            pp += chunk;
        }
        int32_t tmp[16];
        _mm_storeu_si128((__m128i*)(tmp +  0), acc0);
        _mm_storeu_si128((__m128i*)(tmp +  4), acc1);
        _mm_storeu_si128((__m128i*)(tmp +  8), acc2);
        _mm_storeu_si128((__m128i*)(tmp + 12), acc3);
        size_t r0 = rb << 4U;
        size_t lim = (rows - r0 < 16U) ? (rows - r0) : 16U;
        for (size_t r = 0; r < lim; ++r) y[r0 + r] = (float)tmp[r] * scale;
    }
}

#if defined(RCRE_NEED_POP_AVX2)
  #if RCRE_NEED_POP_AVX2 == 2
    #pragma clang attribute pop
  #elif RCRE_NEED_POP_AVX2 == 1
    #pragma GCC pop_options
  #endif
  #undef RCRE_NEED_POP_AVX2
#endif

#endif /* (__x86_64__ || _M_X64) && AVX2-capable compiler */
