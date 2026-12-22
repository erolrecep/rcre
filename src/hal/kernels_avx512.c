/**
 * @file kernels_avx512.c
 * @brief x86 AVX-512 512-bit Vector Micro-Kernels
 *
 * Targets Intel Skylake-X/Sapphire Rapids and AMD Zen 4/5 servers.
 * Compiled safely with runtime CPUID gating in hal_dispatch.c.
 */

#include "hal_internal.h"
#include "gemm_blis.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__AVX512F__) || defined(__clang__) || defined(__GNUC__))
#include <immintrin.h>

#if !defined(__AVX512F__)
  #if defined(__clang__)
    #pragma clang attribute push(__attribute__((target("avx512f,fma"))), apply_to = function)
    #define RCRE_NEED_POP_AVX512 2
  #elif defined(__GNUC__)
    #pragma GCC push_options
    #pragma GCC target("avx512f,fma")
    #define RCRE_NEED_POP_AVX512 1
  #endif
#endif

float rcre_avx512_dot_f32(const float* x, const float* y, size_t n) {
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 31 < n; i += 32) {
        sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(&x[i]),      _mm512_loadu_ps(&y[i]),      sum0);
        sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(&x[i + 16]), _mm512_loadu_ps(&y[i + 16]), sum1);
    }
    __m512 sum = _mm512_add_ps(sum0, sum1);
    for (; i + 15 < n; i += 16) {
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&x[i]), _mm512_loadu_ps(&y[i]), sum);
    }
    float total = _mm512_reduce_add_ps(sum);
    for (; i < n; ++i) {
        total += x[i] * y[i];
    }
    return total;
}

void rcre_avx512_axpy_f32(size_t n, float alpha, const float* x, float* y) {
    __m512 va = _mm512_set1_ps(alpha);
    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 vx = _mm512_loadu_ps(&x[i]);
        __m512 vy = _mm512_loadu_ps(&y[i]);
        _mm512_storeu_ps(&y[i], _mm512_fmadd_ps(va, vx, vy));
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

void rcre_avx512_gemv_f32(size_t M, size_t K, float alpha,
                            const float* A, size_t lda,
                            const float* x, float beta, float* y) {
    for (size_t i = 0; i < M; ++i) {
        float acc = rcre_avx512_dot_f32(&A[i * lda], x, K);
        float prev = (beta == 0.0f) ? 0.0f : (y[i] * beta);
        y[i] = prev + alpha * acc;
    }
}

/* 12x32 packed GEMM micro-kernel on AVX-512F (24 ZMM accumulators) */
static void avx512_gemm_f32_ukernel_12x32(size_t kc, float alpha,
                                          const float* restrict packA,
                                          const float* restrict packB,
                                          float beta, float* restrict C, size_t ldc) {
    __m512 c00  = _mm512_setzero_ps(), c01  = _mm512_setzero_ps();
    __m512 c10  = _mm512_setzero_ps(), c11  = _mm512_setzero_ps();
    __m512 c20  = _mm512_setzero_ps(), c21  = _mm512_setzero_ps();
    __m512 c30  = _mm512_setzero_ps(), c31  = _mm512_setzero_ps();
    __m512 c40  = _mm512_setzero_ps(), c41  = _mm512_setzero_ps();
    __m512 c50  = _mm512_setzero_ps(), c51  = _mm512_setzero_ps();
    __m512 c60  = _mm512_setzero_ps(), c61  = _mm512_setzero_ps();
    __m512 c70  = _mm512_setzero_ps(), c71  = _mm512_setzero_ps();
    __m512 c80  = _mm512_setzero_ps(), c81  = _mm512_setzero_ps();
    __m512 c90  = _mm512_setzero_ps(), c91  = _mm512_setzero_ps();
    __m512 c100 = _mm512_setzero_ps(), c101 = _mm512_setzero_ps();
    __m512 c110 = _mm512_setzero_ps(), c111 = _mm512_setzero_ps();

    const float* pa = packA;
    const float* pb = packB;
    for (size_t k = 0; k < kc; ++k) {
        __m512 b0 = _mm512_loadu_ps(pb + 0);
        __m512 b1 = _mm512_loadu_ps(pb + 16);
        __m512 a;
        a = _mm512_set1_ps(pa[0]);  c00  = _mm512_fmadd_ps(a, b0, c00);  c01  = _mm512_fmadd_ps(a, b1, c01);
        a = _mm512_set1_ps(pa[1]);  c10  = _mm512_fmadd_ps(a, b0, c10);  c11  = _mm512_fmadd_ps(a, b1, c11);
        a = _mm512_set1_ps(pa[2]);  c20  = _mm512_fmadd_ps(a, b0, c20);  c21  = _mm512_fmadd_ps(a, b1, c21);
        a = _mm512_set1_ps(pa[3]);  c30  = _mm512_fmadd_ps(a, b0, c30);  c31  = _mm512_fmadd_ps(a, b1, c31);
        a = _mm512_set1_ps(pa[4]);  c40  = _mm512_fmadd_ps(a, b0, c40);  c41  = _mm512_fmadd_ps(a, b1, c41);
        a = _mm512_set1_ps(pa[5]);  c50  = _mm512_fmadd_ps(a, b0, c50);  c51  = _mm512_fmadd_ps(a, b1, c51);
        a = _mm512_set1_ps(pa[6]);  c60  = _mm512_fmadd_ps(a, b0, c60);  c61  = _mm512_fmadd_ps(a, b1, c61);
        a = _mm512_set1_ps(pa[7]);  c70  = _mm512_fmadd_ps(a, b0, c70);  c71  = _mm512_fmadd_ps(a, b1, c71);
        a = _mm512_set1_ps(pa[8]);  c80  = _mm512_fmadd_ps(a, b0, c80);  c81  = _mm512_fmadd_ps(a, b1, c81);
        a = _mm512_set1_ps(pa[9]);  c90  = _mm512_fmadd_ps(a, b0, c90);  c91  = _mm512_fmadd_ps(a, b1, c91);
        a = _mm512_set1_ps(pa[10]); c100 = _mm512_fmadd_ps(a, b0, c100); c101 = _mm512_fmadd_ps(a, b1, c101);
        a = _mm512_set1_ps(pa[11]); c110 = _mm512_fmadd_ps(a, b0, c110); c111 = _mm512_fmadd_ps(a, b1, c111);
        pa += 12;
        pb += 32;
    }

    __m512 valpha = _mm512_set1_ps(alpha);
    if (beta == 0.0f) {
        #define RCRE_AVX512_F32_ST0(r, v0, v1) do { \
            float* row = C + (r) * ldc; \
            _mm512_storeu_ps(row + 0,  _mm512_mul_ps((v0), valpha)); \
            _mm512_storeu_ps(row + 16, _mm512_mul_ps((v1), valpha)); \
        } while (0)
        RCRE_AVX512_F32_ST0(0, c00, c01);   RCRE_AVX512_F32_ST0(1, c10, c11);
        RCRE_AVX512_F32_ST0(2, c20, c21);   RCRE_AVX512_F32_ST0(3, c30, c31);
        RCRE_AVX512_F32_ST0(4, c40, c41);   RCRE_AVX512_F32_ST0(5, c50, c51);
        RCRE_AVX512_F32_ST0(6, c60, c61);   RCRE_AVX512_F32_ST0(7, c70, c71);
        RCRE_AVX512_F32_ST0(8, c80, c81);   RCRE_AVX512_F32_ST0(9, c90, c91);
        RCRE_AVX512_F32_ST0(10, c100, c101); RCRE_AVX512_F32_ST0(11, c110, c111);
        #undef RCRE_AVX512_F32_ST0
    } else if (beta == 1.0f) {
        #define RCRE_AVX512_F32_ST1(r, v0, v1) do { \
            float* row = C + (r) * ldc; \
            _mm512_storeu_ps(row + 0,  _mm512_fmadd_ps((v0), valpha, _mm512_loadu_ps(row + 0))); \
            _mm512_storeu_ps(row + 16, _mm512_fmadd_ps((v1), valpha, _mm512_loadu_ps(row + 16))); \
        } while (0)
        RCRE_AVX512_F32_ST1(0, c00, c01);   RCRE_AVX512_F32_ST1(1, c10, c11);
        RCRE_AVX512_F32_ST1(2, c20, c21);   RCRE_AVX512_F32_ST1(3, c30, c31);
        RCRE_AVX512_F32_ST1(4, c40, c41);   RCRE_AVX512_F32_ST1(5, c50, c51);
        RCRE_AVX512_F32_ST1(6, c60, c61);   RCRE_AVX512_F32_ST1(7, c70, c71);
        RCRE_AVX512_F32_ST1(8, c80, c81);   RCRE_AVX512_F32_ST1(9, c90, c91);
        RCRE_AVX512_F32_ST1(10, c100, c101); RCRE_AVX512_F32_ST1(11, c110, c111);
        #undef RCRE_AVX512_F32_ST1
    } else {
        __m512 vbeta = _mm512_set1_ps(beta);
        #define RCRE_AVX512_F32_STB(r, v0, v1) do { \
            float* row = C + (r) * ldc; \
            _mm512_storeu_ps(row + 0,  _mm512_fmadd_ps((v0), valpha, _mm512_mul_ps(_mm512_loadu_ps(row + 0), vbeta))); \
            _mm512_storeu_ps(row + 16, _mm512_fmadd_ps((v1), valpha, _mm512_mul_ps(_mm512_loadu_ps(row + 16), vbeta))); \
        } while (0)
        RCRE_AVX512_F32_STB(0, c00, c01);   RCRE_AVX512_F32_STB(1, c10, c11);
        RCRE_AVX512_F32_STB(2, c20, c21);   RCRE_AVX512_F32_STB(3, c30, c31);
        RCRE_AVX512_F32_STB(4, c40, c41);   RCRE_AVX512_F32_STB(5, c50, c51);
        RCRE_AVX512_F32_STB(6, c60, c61);   RCRE_AVX512_F32_STB(7, c70, c71);
        RCRE_AVX512_F32_STB(8, c80, c81);   RCRE_AVX512_F32_STB(9, c90, c91);
        RCRE_AVX512_F32_STB(10, c100, c101); RCRE_AVX512_F32_STB(11, c110, c111);
        #undef RCRE_AVX512_F32_STB
    }
}

void rcre_avx512_gemm_f32_ex(bool transA, bool transB,
                             size_t M, size_t N, size_t K, float alpha,
                             const float* A, size_t lda,
                             const float* B, size_t ldb,
                             float beta, float* C, size_t ldc,
                             RCRE_Arena* scratch) {
    rcre_blis_gemm_f32_driver(transA, transB, M, N, K, alpha, A, lda, B, ldb,
                              beta, C, ldc, scratch,
                              avx512_gemm_f32_ukernel_12x32, 12, 32);
}

void rcre_avx512_gemm_f32(size_t M, size_t N, size_t K, float alpha,
                          const float* A, size_t lda,
                          const float* B, size_t ldb,
                          float beta, float* C, size_t ldc) {
    rcre_avx512_gemm_f32_ex(false, false, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, nullptr);
}

static inline float avx512_bf16_u16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

void rcre_avx512_gemm_bf16(size_t M, size_t N, size_t K, float alpha,
                           const uint16_t* A, size_t lda,
                           const uint16_t* B, size_t ldb,
                           float beta, float* C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (K == 0 || alpha == 0.0f) {
        rcre_blis_scale_c_f32(M, N, beta, C, ldc);
        return;
    }

    enum { MR = 12, NR = 32 };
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
                        for (; c + 16 <= NR; c += 16) {
                            __m256i u16 = _mm256_loadu_si256((const __m256i*)(src + c));
                            __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
                            _mm512_storeu_ps(d + c, _mm512_castsi512_ps(u32));
                        }
                    }
                    for (; c < nr; ++c) d[c] = avx512_bf16_u16_to_f32(src[c]);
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
                        for (; r < mr; ++r) d[r] = avx512_bf16_u16_to_f32(A[(ic + ir + r) * lda + (pc + k)]);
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
                            avx512_gemm_f32_ukernel_12x32(kc, alpha, a_strip, b_strip, beta_cur, ct, ldc);
                        } else {
                            avx512_gemm_f32_ukernel_12x32(kc, alpha, a_strip, b_strip, 0.0f, c_tmp, NR);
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

/* 8x16 packed GEMM micro-kernel on AVX-512F (16 ZMM accumulators, alpha in epilogue) */
static void avx512_gemm_f64_ukernel_8x16(size_t kc, double alpha,
                                         const double* restrict packA,
                                         const double* restrict packB,
                                         double beta, double* restrict C, size_t ldc) {
    __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
    __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
    __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
    __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
    __m512d c40 = _mm512_setzero_pd(), c41 = _mm512_setzero_pd();
    __m512d c50 = _mm512_setzero_pd(), c51 = _mm512_setzero_pd();
    __m512d c60 = _mm512_setzero_pd(), c61 = _mm512_setzero_pd();
    __m512d c70 = _mm512_setzero_pd(), c71 = _mm512_setzero_pd();

    const double* pa = packA;
    const double* pb = packB;
    for (size_t k = 0; k < kc; ++k) {
        __m512d b0 = _mm512_loadu_pd(pb + 0);
        __m512d b1 = _mm512_loadu_pd(pb + 8);
        __m512d a;
        a = _mm512_set1_pd(pa[0]); c00 = _mm512_fmadd_pd(a, b0, c00); c01 = _mm512_fmadd_pd(a, b1, c01);
        a = _mm512_set1_pd(pa[1]); c10 = _mm512_fmadd_pd(a, b0, c10); c11 = _mm512_fmadd_pd(a, b1, c11);
        a = _mm512_set1_pd(pa[2]); c20 = _mm512_fmadd_pd(a, b0, c20); c21 = _mm512_fmadd_pd(a, b1, c21);
        a = _mm512_set1_pd(pa[3]); c30 = _mm512_fmadd_pd(a, b0, c30); c31 = _mm512_fmadd_pd(a, b1, c31);
        a = _mm512_set1_pd(pa[4]); c40 = _mm512_fmadd_pd(a, b0, c40); c41 = _mm512_fmadd_pd(a, b1, c41);
        a = _mm512_set1_pd(pa[5]); c50 = _mm512_fmadd_pd(a, b0, c50); c51 = _mm512_fmadd_pd(a, b1, c51);
        a = _mm512_set1_pd(pa[6]); c60 = _mm512_fmadd_pd(a, b0, c60); c61 = _mm512_fmadd_pd(a, b1, c61);
        a = _mm512_set1_pd(pa[7]); c70 = _mm512_fmadd_pd(a, b0, c70); c71 = _mm512_fmadd_pd(a, b1, c71);
        pa += 8;
        pb += 16;
    }

    __m512d valpha = _mm512_set1_pd(alpha);
    if (beta == 0.0) {
        #define RCRE_AVX512_F64_ST0(r, v0, v1) do { \
            double* row = C + (r) * ldc; \
            _mm512_storeu_pd(row + 0, _mm512_mul_pd((v0), valpha)); \
            _mm512_storeu_pd(row + 8, _mm512_mul_pd((v1), valpha)); \
        } while (0)
        RCRE_AVX512_F64_ST0(0, c00, c01); RCRE_AVX512_F64_ST0(1, c10, c11);
        RCRE_AVX512_F64_ST0(2, c20, c21); RCRE_AVX512_F64_ST0(3, c30, c31);
        RCRE_AVX512_F64_ST0(4, c40, c41); RCRE_AVX512_F64_ST0(5, c50, c51);
        RCRE_AVX512_F64_ST0(6, c60, c61); RCRE_AVX512_F64_ST0(7, c70, c71);
        #undef RCRE_AVX512_F64_ST0
    } else if (beta == 1.0) {
        #define RCRE_AVX512_F64_ST1(r, v0, v1) do { \
            double* row = C + (r) * ldc; \
            _mm512_storeu_pd(row + 0, _mm512_fmadd_pd((v0), valpha, _mm512_loadu_pd(row + 0))); \
            _mm512_storeu_pd(row + 8, _mm512_fmadd_pd((v1), valpha, _mm512_loadu_pd(row + 8))); \
        } while (0)
        RCRE_AVX512_F64_ST1(0, c00, c01); RCRE_AVX512_F64_ST1(1, c10, c11);
        RCRE_AVX512_F64_ST1(2, c20, c21); RCRE_AVX512_F64_ST1(3, c30, c31);
        RCRE_AVX512_F64_ST1(4, c40, c41); RCRE_AVX512_F64_ST1(5, c50, c51);
        RCRE_AVX512_F64_ST1(6, c60, c61); RCRE_AVX512_F64_ST1(7, c70, c71);
        #undef RCRE_AVX512_F64_ST1
    } else {
        __m512d vbeta = _mm512_set1_pd(beta);
        #define RCRE_AVX512_F64_STB(r, v0, v1) do { \
            double* row = C + (r) * ldc; \
            _mm512_storeu_pd(row + 0, _mm512_fmadd_pd((v0), valpha, _mm512_mul_pd(_mm512_loadu_pd(row + 0), vbeta))); \
            _mm512_storeu_pd(row + 8, _mm512_fmadd_pd((v1), valpha, _mm512_mul_pd(_mm512_loadu_pd(row + 8), vbeta))); \
        } while (0)
        RCRE_AVX512_F64_STB(0, c00, c01); RCRE_AVX512_F64_STB(1, c10, c11);
        RCRE_AVX512_F64_STB(2, c20, c21); RCRE_AVX512_F64_STB(3, c30, c31);
        RCRE_AVX512_F64_STB(4, c40, c41); RCRE_AVX512_F64_STB(5, c50, c51);
        RCRE_AVX512_F64_STB(6, c60, c61); RCRE_AVX512_F64_STB(7, c70, c71);
        #undef RCRE_AVX512_F64_STB
    }
}

void rcre_avx512_gemm_f64_ex(bool transA, bool transB,
                             size_t M, size_t N, size_t K, double alpha,
                             const double* A, size_t lda,
                             const double* B, size_t ldb,
                             double beta, double* C, size_t ldc,
                             RCRE_Arena* scratch) {
    rcre_blis_gemm_f64_driver(transA, transB, M, N, K, alpha, A, lda, B, ldb,
                              beta, C, ldc, scratch,
                              avx512_gemm_f64_ukernel_8x16, 8, 16);
}

void rcre_avx512_gemm_f64(size_t M, size_t N, size_t K, double alpha,
                          const double* A, size_t lda, const double* B, size_t ldb,
                          double beta, double* C, size_t ldc) {
    rcre_avx512_gemm_f64_ex(false, false, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, nullptr);
}

double rcre_avx512_dot_f64(const double* x, const double* y, size_t n) {
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(&x[i]), _mm512_loadu_pd(&y[i]), acc);
    double t[8];
    _mm512_storeu_pd(t, acc);
    double s = t[0];
    for (int k = 1; k < 8; ++k) s += t[k];
    for (; i < n; ++i) s += x[i] * y[i];
    return s;
}

void rcre_avx512_axpy_f64(size_t n, double alpha, const double* x, double* y) {
    __m512d va = _mm512_set1_pd(alpha);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm512_storeu_pd(&y[i], _mm512_fmadd_pd(va, _mm512_loadu_pd(&x[i]),
                                                _mm512_loadu_pd(&y[i])));
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void rcre_avx512_gemv_f64(size_t M, size_t N, double alpha,
                     const double* A, size_t lda, const double* x,
                     double beta, double* y) {
    for (size_t i = 0; i < M; ++i) {
        __m512d acc = _mm512_setzero_pd();
        const double* row = A + i * lda;
        size_t j = 0;
        for (; j + 8 <= N; j += 8)
            acc = _mm512_fmadd_pd(_mm512_loadu_pd(&row[j]),
                                  _mm512_loadu_pd(&x[j]), acc);
        double t[8];
        _mm512_storeu_pd(t, acc);
        double s = t[0];
        for (int k = 1; k < 8; ++k) s += t[k];
        for (; j < N; ++j) s += row[j] * x[j];
        y[i] = (beta == 0.0) ? alpha * s : beta * y[i] + alpha * s;
    }
}

void rcre_avx512_scale_f64(size_t n, double alpha, double* x) {
    __m512d va = _mm512_set1_pd(alpha);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm512_storeu_pd(&x[i], _mm512_mul_pd(_mm512_loadu_pd(&x[i]), va));
    for (; i < n; ++i) x[i] *= alpha;
}

double rcre_avx512_sum_f64(const double* x, size_t n) {
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm512_add_pd(acc, _mm512_loadu_pd(&x[i]));
    double t[8];
    _mm512_storeu_pd(t, acc);
    double s = t[0];
    for (int k = 1; k < 8; ++k) s += t[k];
    for (; i < n; ++i) s += x[i];
    return s;
}

#if defined(RCRE_NEED_POP_AVX512)
  #if RCRE_NEED_POP_AVX512 == 2
    #pragma clang attribute pop
  #elif RCRE_NEED_POP_AVX512 == 1
    #pragma GCC pop_options
  #endif
  #undef RCRE_NEED_POP_AVX512
#endif

/* Optional hardware AVX512-BF16 dot-product kernel (Sapphire Rapids / Zen 4+) */
#if defined(__AVX512BF16__) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 10)
#if !defined(__AVX512BF16__)
#define RCRE_TARGET_AVX512_BF16 __attribute__((target("avx512f,avx512bf16")))
#else
#define RCRE_TARGET_AVX512_BF16
#endif

RCRE_TARGET_AVX512_BF16
static void avx512_gemm_bf16_hw_ukernel_8x32(size_t kc2, float alpha,
                                             const uint16_t* restrict packA,
                                             const uint16_t* restrict packB,
                                             float beta, float* restrict C, size_t ldc) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();

    const uint32_t* pa = (const uint32_t*)packA;
    const uint16_t* pb = packB;
    for (size_t k = 0; k < kc2; k += 2) {
        __m512bh b0 = (__m512bh)_mm512_loadu_si512((const __m512i*)(pb + 0));
        __m512bh b1 = (__m512bh)_mm512_loadu_si512((const __m512i*)(pb + 32));
        __m512bh a;
        a = (__m512bh)_mm512_set1_epi32((int)pa[0]); c00 = _mm512_dpbf16_ps(c00, a, b0); c01 = _mm512_dpbf16_ps(c01, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[1]); c10 = _mm512_dpbf16_ps(c10, a, b0); c11 = _mm512_dpbf16_ps(c11, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[2]); c20 = _mm512_dpbf16_ps(c20, a, b0); c21 = _mm512_dpbf16_ps(c21, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[3]); c30 = _mm512_dpbf16_ps(c30, a, b0); c31 = _mm512_dpbf16_ps(c31, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[4]); c40 = _mm512_dpbf16_ps(c40, a, b0); c41 = _mm512_dpbf16_ps(c41, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[5]); c50 = _mm512_dpbf16_ps(c50, a, b0); c51 = _mm512_dpbf16_ps(c51, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[6]); c60 = _mm512_dpbf16_ps(c60, a, b0); c61 = _mm512_dpbf16_ps(c61, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[7]); c70 = _mm512_dpbf16_ps(c70, a, b0); c71 = _mm512_dpbf16_ps(c71, a, b1);
        pa += 8;
        pb += 64;
    }

    __m512 valpha = _mm512_set1_ps(alpha);
    #define RCRE_AVX512_BF16_ST(r, v0, v1) do { \
        float* row = C + (r) * ldc; \
        if (beta == 0.0f) { \
            _mm512_storeu_ps(row + 0,  _mm512_mul_ps((v0), valpha)); \
            _mm512_storeu_ps(row + 16, _mm512_mul_ps((v1), valpha)); \
        } else if (beta == 1.0f) { \
            _mm512_storeu_ps(row + 0,  _mm512_fmadd_ps((v0), valpha, _mm512_loadu_ps(row + 0))); \
            _mm512_storeu_ps(row + 16, _mm512_fmadd_ps((v1), valpha, _mm512_loadu_ps(row + 16))); \
        } else { \
            __m512 vbeta = _mm512_set1_ps(beta); \
            _mm512_storeu_ps(row + 0,  _mm512_fmadd_ps((v0), valpha, _mm512_mul_ps(_mm512_loadu_ps(row + 0), vbeta))); \
            _mm512_storeu_ps(row + 16, _mm512_fmadd_ps((v1), valpha, _mm512_mul_ps(_mm512_loadu_ps(row + 16), vbeta))); \
        } \
    } while (0)
    RCRE_AVX512_BF16_ST(0, c00, c01); RCRE_AVX512_BF16_ST(1, c10, c11);
    RCRE_AVX512_BF16_ST(2, c20, c21); RCRE_AVX512_BF16_ST(3, c30, c31);
    RCRE_AVX512_BF16_ST(4, c40, c41); RCRE_AVX512_BF16_ST(5, c50, c51);
    RCRE_AVX512_BF16_ST(6, c60, c61); RCRE_AVX512_BF16_ST(7, c70, c71);
    #undef RCRE_AVX512_BF16_ST
}

RCRE_TARGET_AVX512_BF16
void rcre_avx512_gemm_bf16_hw(size_t M, size_t N, size_t K, float alpha,
                              const uint16_t* A, size_t lda,
                              const uint16_t* B, size_t ldb,
                              float beta, float* C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (K == 0 || alpha == 0.0f) {
        rcre_blis_scale_c_f32(M, N, beta, C, ldc);
        return;
    }

    enum { MC = 64, NC = 64, KC = 128 };
    _Alignas(64) uint16_t packA[MC * KC];
    _Alignas(64) uint16_t packB[KC * NC];
    _Alignas(64) float c_tmp[8 * 32];

    for (size_t jc = 0; jc < N; jc += NC) {
        size_t nc = rcre_blis_min_sz(NC, N - jc);
        for (size_t pc = 0; pc < K; pc += KC) {
            size_t kc = rcre_blis_min_sz(KC, K - pc);
            size_t kc2 = (kc + 1U) & ~(size_t)1U;
            float beta_cur = (pc == 0) ? beta : 1.0f;

            for (size_t jr = 0; jr < nc; jr += 32) {
                size_t nr = rcre_blis_min_sz(32, nc - jr);
                uint16_t* dst = packB + jr * kc2;
                for (size_t k = 0; k < kc2; k += 2) {
                    uint16_t* blk = dst + k * 32;
                    for (size_t c = 0; c < 32; ++c) {
                        size_t j_idx = jc + jr + c;
                        blk[c * 2 + 0] = (c < nr && k < kc) ? B[(pc + k) * ldb + j_idx] : 0U;
                        blk[c * 2 + 1] = (c < nr && (k + 1) < kc) ? B[(pc + k + 1) * ldb + j_idx] : 0U;
                    }
                }
            }

            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = rcre_blis_min_sz(MC, M - ic);
                for (size_t ir = 0; ir < mc; ir += 8) {
                    size_t mr = rcre_blis_min_sz(8, mc - ir);
                    uint16_t* dst = packA + ir * kc2;
                    for (size_t k = 0; k < kc2; k += 2) {
                        uint16_t* blk = dst + k * 8;
                        for (size_t r = 0; r < 8; ++r) {
                            size_t i_idx = ic + ir + r;
                            blk[r * 2 + 0] = (r < mr && k < kc) ? A[i_idx * lda + (pc + k)] : 0U;
                            blk[r * 2 + 1] = (r < mr && (k + 1) < kc) ? A[i_idx * lda + (pc + k + 1)] : 0U;
                        }
                    }
                }

                for (size_t jr = 0; jr < nc; jr += 32) {
                    size_t nr = rcre_blis_min_sz(32, nc - jr);
                    for (size_t ir = 0; ir < mc; ir += 8) {
                        size_t mr = rcre_blis_min_sz(8, mc - ir);
                        float* ct = C + (ic + ir) * ldc + (jc + jr);
                        if (mr == 8 && nr == 32) {
                            avx512_gemm_bf16_hw_ukernel_8x32(kc2, alpha, packA + ir * kc2, packB + jr * kc2, beta_cur, ct, ldc);
                        } else {
                            avx512_gemm_bf16_hw_ukernel_8x32(kc2, alpha, packA + ir * kc2, packB + jr * kc2, 0.0f, c_tmp, 32);
                            if (beta_cur == 0.0f) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = c_tmp[r * 32 + c];
                            } else if (beta_cur == 1.0f) {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] += c_tmp[r * 32 + c];
                            } else {
                                for (size_t r = 0; r < mr; ++r)
                                    for (size_t c = 0; c < nr; ++c)
                                        ct[r * ldc + c] = beta_cur * ct[r * ldc + c] + c_tmp[r * 32 + c];
                            }
                        }
                    }
                }
            }
        }
    }
}
#undef RCRE_TARGET_AVX512_BF16
#else
void rcre_avx512_gemm_bf16_hw(size_t M, size_t N, size_t K, float alpha,
                              const uint16_t* A, size_t lda,
                              const uint16_t* B, size_t ldb,
                              float beta, float* C, size_t ldc) {
    rcre_avx512_gemm_bf16(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}
#endif

#endif /* (__x86_64__ || _M_X64) && AVX512F-capable compiler */
