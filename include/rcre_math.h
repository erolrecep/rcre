/**
 * @file rcre_math.h
 * @brief RCRE HPC Numerical Substrate (F32/F64 BLAS, 1D/2D FFT, Neumaier Reductions & Special Functions)
 *
 * Public FFI-clean header (C99 / C11 / C23 / C++17 compatible).
 * Part of Recep's Code Run Everywhere (RCRE).
 */

#ifndef RCRE_MATH_H
#define RCRE_MATH_H

#include "rcre_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Fast Fourier Transform & Spectral Image Processing (FFT-REQ-01 to 04)     */
/* ========================================================================= */

typedef struct RCRE_Complex {
    float re;
    float im;
} RCRE_Complex;

/**
 * @brief 1D In-Place Radix-2 Cooley-Tukey Fast Fourier Transform (Forward).
 * @param data Array of complex numbers of length N (N must be a power of 2).
 * @param n Length of the transform (must satisfy (n & (n - 1)) == 0).
 * @param arena Optional scratchpad arena.
 */
RCRE_API RCRE_NODISCARD int rcre_fft_1d(RCRE_Complex* data, size_t n, RCRE_Arena* arena);

/**
 * @brief 1D In-Place Radix-2 Inverse Fast Fourier Transform with 1/N normalization.
 */
RCRE_API RCRE_NODISCARD int rcre_ifft_1d(RCRE_Complex* data, size_t n, RCRE_Arena* arena);

/**
 * @brief 2D Fast Fourier Transform on an image or matrix (Forward).
 * @param input Real input tensor of shape [H, W] (F32).
 * @param output_re Real part output tensor of shape [H, W] (F32).
 * @param output_im Imaginary part output tensor of shape [H, W] (F32).
 * @param arena Scratchpad arena for intermediate row/column buffers.
 */
RCRE_API RCRE_NODISCARD int rcre_fft_2d(const RCRE_Tensor* input,
                               RCRE_Tensor* output_re,
                               RCRE_Tensor* output_im,
                               RCRE_Arena* arena);

/**
 * @brief 2D Inverse Fast Fourier Transform (Complex frequency domain -> Real spatial domain).
 * @param input_re Real frequency tensor of shape [H, W] (F32).
 * @param input_im Imaginary frequency tensor of shape [H, W] (F32).
 * @param output Reconstructed real spatial tensor of shape [H, W] (F32).
 * @param arena Scratchpad arena for intermediate row/column buffers.
 */
RCRE_API RCRE_NODISCARD int rcre_ifft_2d(const RCRE_Tensor* input_re,
                                const RCRE_Tensor* input_im,
                                RCRE_Tensor* output,
                                RCRE_Arena* arena);

/**
 * @brief Shifts zero-frequency component to center of 2D spectrum [H/2, W/2].
 */
RCRE_API RCRE_NODISCARD int rcre_fftshift_2d(RCRE_Tensor* tensor_re, RCRE_Tensor* tensor_im);

/**
 * @brief Inverse shift: moves centered DC component back to top-left corner [0, 0].
 */
RCRE_API RCRE_NODISCARD int rcre_ifftshift_2d(RCRE_Tensor* tensor_re, RCRE_Tensor* tensor_im);

/**
 * @brief Frequency-domain 2D filtering (Ideal or Gaussian, Low-pass or High-pass).
 * @param spectrum_re Real part of centered 2D spectrum.
 * @param spectrum_im Imaginary part of centered 2D spectrum.
 * @param cutoff_radius Cutoff frequency radius D_0 in pixels.
 * @param is_highpass If true, creates high-pass filter; if false, low-pass filter.
 * @param is_gaussian If true, applies smooth Gaussian attenuation; if false, sharp brickwall.
 */
RCRE_API RCRE_NODISCARD int rcre_fft_filter_2d(RCRE_Tensor* spectrum_re,
                                      RCRE_Tensor* spectrum_im,
                                      float cutoff_radius,
                                      bool is_highpass,
                                      bool is_gaussian);

/* ========================================================================= */
/* HPC Numerical Layer (H0, 2.1.0)                                          */
/* ========================================================================= */

/**
 * @file section HPC Numerical Layer
 * @brief Double-precision substrate, compensated reductions, and the special
 *        function library that HPC scientific code is built on.
 *
 * Design (docs/hpc.md):
 *  - F64 is the scientific substrate: every op below exists for f32 AND f64,
 *    dispatched through `rcre_hal` (scalar / NEON / AVX2 / AVX-512).
 *  - Determinism: the dispatched reductions are single-threaded and therefore
 *    bitwise reproducible; the threadpool slab-reduction helpers below carry
 *    the library-wide determinism policy (fixed-order combine, e-means slab
 *    contract) with an explicit opt-in fast mode.
 *  - Exactness: `rcre_sum_neumaier_*` is the high-accuracy reference
 *    (<= 2 ULP error, order-dependent but deterministic); plain reductions
 *    are the performance path. Both are always available.
 */

/* ------------------------------- dispatched linalg ----------------------- */

/** C = alpha*A*B + beta*C (row-major, leading dims in elements), f32. */
RCRE_API void rcre_linalg_gemm_f32(size_t M, size_t N, size_t K, float alpha,
                          const float* A, size_t lda, const float* B, size_t ldb,
                          float beta, float* C, size_t ldc);
/** C = alpha*A*B + beta*C, f64 — the scientific workhorse. */
RCRE_API void rcre_linalg_gemm_f64(size_t M, size_t N, size_t K, double alpha,
                          const double* A, size_t lda, const double* B, size_t ldb,
                          double beta, double* C, size_t ldc);
/**
 * @brief BLIS-style blocked GEMM, f64 (H2, 2.2.0).
 *
 * C = alpha*A*B + beta*C, all row-major. One-sided (A-panel) blocking:
 * the loop order is (i-block, kk-block, j-block) so the A micropanel
 * A(i0:i0+BM, kk0:kk0+BK) stays hot while sweeping j; B and C blocks
 * are BM×BN tiles. The micro-panel calls go through the HAL gemm_f64
 * (ISA-dispatched), so the blocked structure composes with the vector
 * kernels. Deterministic (fixed loop order) — but the K accumulation
 * order differs from the unblocked rcre_linalg_gemm_f64, so results
 * may differ in a few ulps: both are in the float determinism class.
 */
RCRE_API void rcre_linalg_gemm_blocked_f64(size_t M, size_t N, size_t K, double alpha,
                                  const double* A, size_t lda, const double* B, size_t ldb,
                                  double beta, double* C, size_t ldc);
/** y = alpha*A*x + beta*y, f32 (A is MxN row-major). */
RCRE_API void rcre_linalg_gemv_f32(size_t M, size_t N, float alpha,
                          const float* A, size_t lda, const float* x,
                          float beta, float* y);
/** y = alpha*A*x + beta*y, f64. */
RCRE_API void rcre_linalg_gemv_f64(size_t M, size_t N, double alpha,
                          const double* A, size_t lda, const double* x,
                          double beta, double* y);
/** x = alpha*x + y (in-place on x), f32. */
RCRE_API void rcre_linalg_axpy_f32(size_t n, float alpha, const float* x, float* y);
/** x = alpha*x + y (in-place on x), f64. */
RCRE_API void rcre_linalg_axpy_f64(size_t n, double alpha, const double* x, double* y);
/** x *= alpha, f32. */
RCRE_API void rcre_linalg_scale_f32(size_t n, float alpha, float* x);
/** x *= alpha, f64. */
RCRE_API void rcre_linalg_scale_f64(size_t n, double alpha, double* x);
/** dot product x.y, f32. */
RCRE_API float  rcre_linalg_dot_f32(const float* x, const float* y, size_t n);
/** dot product x.y, f64. */
RCRE_API double rcre_linalg_dot_f64(const double* x, const double* y, size_t n);
/** sum(x), f32. */
RCRE_API float  rcre_linalg_sum_f32(const float* x, size_t n);
/** sum(x), f64. */
RCRE_API double rcre_linalg_sum_f64(const double* x, size_t n);

/**
 * @brief Triangular solve, f64 (H2, 2.2.0). Solve A*X = alpha*X in
 * place. A is n×n row-major triangular; uplo selects the triangle,
 * trans solves with A^T, diag may be unit (skips the division). X is
 * n×nrhs ROW-MAJOR (ldx = row stride; the RCRE convention — note
 * BLAS trsm is column-major). The H3 LU/QR machinery builds on this
 * primitive. Returns 0 on success, -1 on a zero diagonal (non-invertible).
 */
RCRE_API int rcre_linalg_trsm_f64(int uplo, int trans, int diag, double alpha,
                         const double* A, size_t lda,
                         double* X, size_t ldx, size_t n, size_t nrhs);
/** Single-vector triangular solve: A*x = alpha*x in place. */
RCRE_API int rcre_linalg_trsv_f64(int uplo, int trans, int diag, double alpha,
                         const double* A, size_t lda, double* x, size_t n);

/**
 * @brief General-size 1-D FFT, F64 (H2, 2.2.0).
 *
 * Any n >= 1: mixed-radix Cooley-Tukey for n with a small prime
 * factor (2,3,5,7), Bluestein chirp-z otherwise (primes, products of
 * large primes). Convention: forward X_k = sum_j x_j exp(-2*pi*i*j*k/n);
 * invert uses + and divides by n (numpy convention).
 * in/out may alias (copies are made). in_re/in_im may be NULL (= zero
 * half — the real-input case). 0 on success, -1 on n == 0.
 */
RCRE_API RCRE_NODISCARD int rcre_fft_1d_f64(const double* in_re, const double* in_im,
                                   double* out_re, double* out_im,
                                   size_t n, int invert);

/**
 * @brief Power-of-two 1-D FFT, F64, IN-PLACE (H9, 2.6.0).
 *
 * Iterative radix-2 DIT with a per-call twiddle table (n-1 cos/sin
 * pairs instead of the generic path's ~n log n). Same convention as
 * rcre_fft_1d_f64 (forward exp(-2*pi*i*...), inverse + and 1/n scale,
 * numpy). The summation order differs from the generic path, so the
 * gate is a precision bar (relative <= 1e-13, tests/test_fft_f64.c),
 * not bit-identity; results ARE bit-identical across repeated calls
 * and pool sizes. 0 on success, -1 if n is not a power of two >= 2
 * or inputs are NULL.
 */
RCRE_API RCRE_NODISCARD int rcre_fft_pow2_f64(double* re, double* im, size_t n,
                                     int invert);

/* --------------------------- compensated reductions ---------------------- */

/**
 * @brief Neumaier-compensated sum (high-accuracy, deterministic).
 *
 * Two-accumulator Kahan-Neumaier scheme: error bound ~2*eps*|sum| +
 * O(eps^2) independent of n, in contrast to the naive O(n*eps) of plain
 * sequential accumulation. This is the library's reference reduction —
 * the e-means FP64 objective sums, solver residual checks, and the H4
 * convergence gates are all built on it. Order-dependent (like any
 * deterministic reduction) but bitwise reproducible run-to-run.
 */
RCRE_API double rcre_sum_neumaier_f64(const double* x, size_t n);
RCRE_API float  rcre_sum_neumaier_f32(const float* x, size_t n);

/**
 * @brief Neumaier-compensated dot product (high-accuracy, deterministic).
 */
RCRE_API double rcre_dot_neumaier_f64(const double* x, const double* y, size_t n);
RCRE_API float  rcre_dot_neumaier_f32(const float* x, const float* y, size_t n);

/**
 * @brief Two-way (recursive) split sum — the fast error-floor reference.
 *
 * Splits the array in halves recursively (depth ~log2(n)) so each FP add
 * combines two equal-magnitude partials; error ~log2(n) ulps for
 * well-scaled data (measured: bit-exact on 10^6 * (1e-6)), and exactly
 * -1 ulp on the adversarial 1e20 + 2^20*1 layout (vs ~-64 ulps naive,
 * 0 for Neumaier). Deterministic — also the slab-combine model for the
 * threadpool reductions (each slab sums Neumaier-ly, partials combine
 * in fixed slab order).
 */
RCRE_API double rcre_sum_pairwise_f64(const double* x, size_t n);

/* ------------------------------ special functions ------------------------ */

/**
 * @file section Special Functions (H0)
 * @brief C99-style special functions for statistics and physics.
 *
 * Accuracy gates (tests/test_linalg.c, against published values):
 *   - erf/erfc:  <= 1.2e-15 absolute (Cody rational + Chebyshev tails)
 *   - lgamma:    <= 1 ULP for x > 0.5 (Lanczos g=7, 9 coefficients),
 *                reflection below
 *   - digamma:   <= 2 ULP for x > 4 (asymptotic + recurrence),
 *                reflection-based below
 *   - logsumexp / expit: algebraically stable (no overflow in exp)
 */

/** Error function erf(x). |erf| <= 1 for all x; erf(-x) = -erf(x). */
RCRE_API double rcre_sf_erf_f64(double x);
RCRE_API float  rcre_sf_erf_f32(float x);
/** Complementary error function erfc(x) = 1 - erf(x) (tail-accurate). */
RCRE_API double rcre_sf_erfc_f64(double x);
/** Natural log of the absolute Gamma function: lgamma(x) = ln|Gamma(x)|. */
RCRE_API double rcre_sf_lgamma_f64(double x);
/** Digamma psi(x) = d/dx ln Gamma(x). Pole at 0, -1, -2, ... */
RCRE_API double rcre_sf_digamma_f64(double x);
/**
 * @brief Numerically stable log-sum-exp: log(sum(exp(x_i))).
 * Shifts by the max, so no overflow for large |x|.
 */
RCRE_API double rcre_sf_logsumexp_f64(const double* x, size_t n);
RCRE_API float  rcre_sf_logsumexp_f32(const float* x, size_t n);
/** Sigmoid expit(x) = 1/(1+exp(-x)), branch-free stable form. */
RCRE_API double rcre_sf_expit_f64(double x);
RCRE_API float  rcre_sf_expit_f32(float x);

/**
 * @brief Standard normal CDF Phi(x) = 0.5*erfc(-x/sqrt(2)).
 * The single most-used special function in statistics; provided as a
 * named op so tests can gate it directly.
 */
RCRE_API double rcre_sf_norm_cdf_f64(double x);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_MATH_H */
