/**
 * @file hal_dispatch.c
 * @brief Dynamic Function Pointer Table & Hardware Acceleration Dispatcher
 *
 * Satisfies HAL-REQ-04.
 */

#include "hal_internal.h"
#include <stdatomic.h>

/* Default static initialization with pure ISO C23 scalar routines */
RCRE_HalDispatch rcre_hal = {
    .backend_name    = "ISO C23 Scalar Reference",
    .cpu_features    = RCRE_CPU_FEAT_SCALAR,
    .gemm_f32        = rcre_scalar_gemm_f32,
    .gemv_f32        = rcre_scalar_gemv_f32,
    .dot_f32         = rcre_scalar_dot_f32,
    .dot_i8          = rcre_scalar_dot_i8,
    .gemm_i8         = rcre_scalar_gemm_i8,
    .gemm_bf16       = rcre_scalar_gemm_bf16,
    .axpy_f32        = rcre_scalar_axpy_f32,
    .rgb_to_gray_u8  = rcre_scalar_rgb_to_gray_u8,
    .find_byte       = rcre_scalar_find_byte,
    .count_byte      = rcre_scalar_count_byte,
    /* H0 (2.1.0): F64 substrate — every cell has a scalar default, so
     * no algorithm ever branches on ISA; backends override below. */
    .gemm_f64        = rcre_scalar_gemm_f64,
    .dot_f64         = rcre_scalar_dot_f64,
    .axpy_f64        = rcre_scalar_axpy_f64,
    .gemv_f64        = rcre_scalar_gemv_f64,
    .scale_f32       = rcre_scalar_scale_f32,
    .scale_f64       = rcre_scalar_scale_f64,
    .sum_f32         = rcre_scalar_sum_f32,
    .sum_f64         = rcre_scalar_sum_f64,
    /* STR-REQ-05: SIMD string & UTF-8 kernels */
    .utf8_validate   = rcre_scalar_utf8_validate,
    .find_substr     = rcre_scalar_find_substr,
    .ascii_to_lower  = rcre_scalar_ascii_to_lower,
    .ascii_to_upper  = rcre_scalar_ascii_to_upper,
    /* BLIS-style packed & transposed GEMM extensions */
    .gemm_f32_ex     = rcre_scalar_gemm_f32_ex,
    .gemm_f64_ex     = rcre_scalar_gemm_f64_ex,
    /* BitNet 1.58-bit ternary I2_S & TL1 LUT kernels */
    .dot_i2_i8       = rcre_scalar_dot_i2_i8,
    .gemv_tl1_i8     = rcre_scalar_gemv_tl1_i8
};

/*
 * Thread-safe, freestanding initialization state machine:
 *   0 = uninitialized, 1 = initializing, 2 = initialized & published.
 * Uses pure ISO C23 <stdatomic.h> (no <pthread.h> dependency) so it remains
 * 100% compatible with -DRCRE_FREESTANDING and WebAssembly builds while being
 * race-free under ThreadSanitizer (TSan).
 */
static atomic_int s_hal_state = 0;

static void rcre_hal_select_backend(void) {
    uint32_t feats = rcre_cpu_get_features();

#if RCRE_BUILD_ARM_NEON
    if (feats & RCRE_CPU_FEAT_NEON) {
        rcre_hal.backend_name   = "ARM NEON 128-bit";
        rcre_hal.cpu_features   = feats;
        rcre_hal.gemm_f32       = rcre_neon_gemm_f32;
        rcre_hal.gemv_f32       = rcre_neon_gemv_f32;
        rcre_hal.dot_f32        = rcre_neon_dot_f32;
        rcre_hal.dot_i8         = rcre_neon_dot_i8;
#if RCRE_BUILD_ARM_I8MM
        if (feats & RCRE_CPU_FEAT_ARM_I8MM) {
            rcre_hal.gemm_i8    = rcre_neon_gemm_i8_i8mm;
        } else
#endif
#if RCRE_BUILD_ARM_DOTPROD
        if (feats & RCRE_CPU_FEAT_ARM_DOTPROD) {
            rcre_hal.gemm_i8    = rcre_neon_gemm_i8_sdot;
        } else
#endif
        {
            rcre_hal.gemm_i8    = rcre_neon_gemm_i8;
        }
/* On Apple Silicon (M-series), NEON vbfmmlaq_f32 tops out at ~63 GF/s
 * while NEON BF16->F32 widening into the 8x12 FMLA micro-kernel sustains
 * >104 GF/s. Non-Apple ARMv8.6+ servers (e.g. Graviton 3/4) use BFMMLA. */
#if !defined(__APPLE__) && RCRE_BUILD_ARM_BF16
        if (feats & RCRE_CPU_FEAT_ARM_BF16) {
            rcre_hal.gemm_bf16  = rcre_neon_gemm_bf16_bfmmla;
        } else
#endif
        {
            rcre_hal.gemm_bf16  = rcre_neon_gemm_bf16;
        }
        rcre_hal.gemm_f32_ex    = rcre_neon_gemm_f32_ex;
        rcre_hal.gemm_f64_ex    = rcre_neon_gemm_f64_ex;
        rcre_hal.axpy_f32       = rcre_neon_axpy_f32;
        rcre_hal.rgb_to_gray_u8 = rcre_neon_rgb_to_gray_u8;
        rcre_hal.find_byte      = rcre_neon_find_byte;
        rcre_hal.count_byte     = rcre_neon_count_byte;
        /* H0: F64 cells (aarch64 NEON has the 64-bit datapath unconditionally) */
        rcre_hal.gemm_f64       = rcre_neon_gemm_f64;
        rcre_hal.dot_f64        = rcre_neon_dot_f64;
        rcre_hal.axpy_f64       = rcre_neon_axpy_f64;
        rcre_hal.gemv_f64       = rcre_neon_gemv_f64;
        rcre_hal.scale_f64      = rcre_neon_scale_f64;
        rcre_hal.sum_f64        = rcre_neon_sum_f64;
        /* STR-REQ-05: NEON string kernels */
        rcre_hal.utf8_validate  = rcre_neon_utf8_validate;
        rcre_hal.find_substr    = rcre_neon_find_substr;
        rcre_hal.ascii_to_lower = rcre_neon_ascii_to_lower;
        rcre_hal.ascii_to_upper = rcre_neon_ascii_to_upper;
#if RCRE_BUILD_ARM_DOTPROD
        rcre_hal.dot_i2_i8      = (feats & RCRE_CPU_FEAT_ARM_DOTPROD)
                                    ? rcre_neon_dot_i2_i8_sdot
                                    : rcre_neon_dot_i2_i8;
#else
        rcre_hal.dot_i2_i8      = rcre_neon_dot_i2_i8;
#endif
        rcre_hal.gemv_tl1_i8    = rcre_neon_gemv_tl1_i8;
        return;
    }
#endif

/* H0: AVX-512 is checked BEFORE AVX2 — an AVX-512 host gets 8-wide f64,
 * keeping the 512-bit F32 cells. */
#if RCRE_BUILD_X86_AVX512
    if (feats & RCRE_CPU_FEAT_AVX512F) {
        rcre_hal.backend_name   = "x86 AVX-512 512-bit";
        rcre_hal.cpu_features   = feats;
        rcre_hal.gemm_f32       = rcre_avx512_gemm_f32;
        rcre_hal.gemv_f32       = rcre_avx512_gemv_f32;
        rcre_hal.dot_f32        = rcre_avx512_dot_f32;
        rcre_hal.dot_i8         = rcre_avx2_dot_i8;
        rcre_hal.gemm_i8        = rcre_avx2_gemm_i8;
        rcre_hal.gemm_bf16      = (feats & RCRE_CPU_FEAT_AVX512_BF16)
                                    ? rcre_avx512_gemm_bf16_hw
                                    : rcre_avx512_gemm_bf16;
        rcre_hal.gemm_f32_ex    = rcre_avx512_gemm_f32_ex;
        rcre_hal.gemm_f64_ex    = rcre_avx512_gemm_f64_ex;
        rcre_hal.axpy_f32       = rcre_avx512_axpy_f32;
        rcre_hal.rgb_to_gray_u8 = rcre_avx2_rgb_to_gray_u8;
        rcre_hal.find_byte      = rcre_avx2_find_byte;
        rcre_hal.count_byte     = rcre_avx2_count_byte;
        /* H0: F64 cells */
        rcre_hal.gemm_f64       = rcre_avx512_gemm_f64;
        rcre_hal.dot_f64        = rcre_avx512_dot_f64;
        rcre_hal.axpy_f64       = rcre_avx512_axpy_f64;
        rcre_hal.gemv_f64       = rcre_avx512_gemv_f64;
        rcre_hal.scale_f64      = rcre_avx512_scale_f64;
        rcre_hal.sum_f64        = rcre_avx512_sum_f64;
        /* STR-REQ-05: AVX2 string kernels */
        rcre_hal.utf8_validate  = rcre_avx2_utf8_validate;
        rcre_hal.find_substr    = rcre_avx2_find_substr;
        rcre_hal.ascii_to_lower = rcre_avx2_ascii_to_lower;
        rcre_hal.ascii_to_upper = rcre_avx2_ascii_to_upper;
        rcre_hal.dot_i2_i8      = rcre_avx2_dot_i2_i8;
        rcre_hal.gemv_tl1_i8    = rcre_avx2_gemv_tl1_i8;
        return;
    }
#endif

#if RCRE_BUILD_X86_AVX2
    if (feats & RCRE_CPU_FEAT_AVX2) {
        rcre_hal.backend_name   = "x86 AVX2 256-bit";
        rcre_hal.cpu_features   = feats;
        rcre_hal.gemm_f32       = rcre_avx2_gemm_f32;
        rcre_hal.gemv_f32       = rcre_avx2_gemv_f32;
        rcre_hal.dot_f32        = rcre_avx2_dot_f32;
        rcre_hal.dot_i8         = rcre_avx2_dot_i8;
        rcre_hal.gemm_i8        = rcre_avx2_gemm_i8;
        rcre_hal.gemm_bf16      = rcre_avx2_gemm_bf16;
        rcre_hal.gemm_f32_ex    = rcre_avx2_gemm_f32_ex;
        rcre_hal.gemm_f64_ex    = rcre_avx2_gemm_f64_ex;
        rcre_hal.axpy_f32       = rcre_avx2_axpy_f32;
        rcre_hal.rgb_to_gray_u8 = rcre_avx2_rgb_to_gray_u8;
        rcre_hal.find_byte      = rcre_avx2_find_byte;
        rcre_hal.count_byte     = rcre_avx2_count_byte;
        /* H0: F64 cells */
        rcre_hal.gemm_f64       = rcre_avx2_gemm_f64;
        rcre_hal.dot_f64        = rcre_avx2_dot_f64;
        rcre_hal.axpy_f64       = rcre_avx2_axpy_f64;
        rcre_hal.gemv_f64       = rcre_avx2_gemv_f64;
        rcre_hal.scale_f64      = rcre_avx2_scale_f64;
        rcre_hal.sum_f64        = rcre_avx2_sum_f64;
        /* STR-REQ-05: AVX2 string kernels */
        rcre_hal.utf8_validate  = rcre_avx2_utf8_validate;
        rcre_hal.find_substr    = rcre_avx2_find_substr;
        rcre_hal.ascii_to_lower = rcre_avx2_ascii_to_lower;
        rcre_hal.ascii_to_upper = rcre_avx2_ascii_to_upper;
        rcre_hal.dot_i2_i8      = rcre_avx2_dot_i2_i8;
        rcre_hal.gemv_tl1_i8    = rcre_avx2_gemv_tl1_i8;
        return;
    }
#endif

#if RCRE_BUILD_WASM_SIMD
    if (feats & RCRE_CPU_FEAT_WASM_SIMD) {
        rcre_hal.backend_name   = "WebAssembly SIMD 128-bit";
        rcre_hal.cpu_features   = feats;
        rcre_hal.gemm_f32       = rcre_wasm_gemm_f32;
        rcre_hal.gemv_f32       = rcre_wasm_gemv_f32;
        rcre_hal.dot_f32        = rcre_wasm_dot_f32;
        rcre_hal.dot_i8         = rcre_scalar_dot_i8;
        rcre_hal.gemm_i8        = rcre_scalar_gemm_i8;
        rcre_hal.gemm_bf16      = rcre_scalar_gemm_bf16;
        rcre_hal.gemm_f32_ex    = rcre_wasm_gemm_f32_ex;
        rcre_hal.gemm_f64_ex    = rcre_scalar_gemm_f64_ex;
        rcre_hal.axpy_f32       = rcre_wasm_axpy_f32;
        rcre_hal.rgb_to_gray_u8 = rcre_wasm_rgb_to_gray_u8;
        rcre_hal.find_byte      = rcre_wasm_find_byte;
        rcre_hal.count_byte     = rcre_wasm_count_byte;
        rcre_hal.utf8_validate  = rcre_wasm_utf8_validate;
        rcre_hal.find_substr    = rcre_wasm_find_substr;
        rcre_hal.ascii_to_lower = rcre_wasm_ascii_to_lower;
        rcre_hal.ascii_to_upper = rcre_wasm_ascii_to_upper;
        rcre_hal.dot_i2_i8      = rcre_wasm_dot_i2_i8;
        rcre_hal.gemv_tl1_i8    = rcre_wasm_gemv_tl1_i8;
        return;
    }
#endif

    rcre_hal.backend_name   = "ISO C23 Scalar Reference";
    rcre_hal.cpu_features   = feats;
    rcre_hal.gemm_f32       = rcre_scalar_gemm_f32;
    rcre_hal.gemv_f32       = rcre_scalar_gemv_f32;
    rcre_hal.dot_f32        = rcre_scalar_dot_f32;
    rcre_hal.dot_i8         = rcre_scalar_dot_i8;
    rcre_hal.gemm_i8        = rcre_scalar_gemm_i8;
    rcre_hal.gemm_bf16      = rcre_scalar_gemm_bf16;
    rcre_hal.axpy_f32       = rcre_scalar_axpy_f32;
    rcre_hal.rgb_to_gray_u8 = rcre_scalar_rgb_to_gray_u8;
    rcre_hal.find_byte      = rcre_scalar_find_byte;
    rcre_hal.count_byte     = rcre_scalar_count_byte;
    rcre_hal.utf8_validate  = rcre_scalar_utf8_validate;
    rcre_hal.find_substr    = rcre_scalar_find_substr;
    rcre_hal.ascii_to_lower = rcre_scalar_ascii_to_lower;
    rcre_hal.ascii_to_upper = rcre_scalar_ascii_to_upper;
    rcre_hal.gemm_f32_ex    = rcre_scalar_gemm_f32_ex;
    rcre_hal.gemm_f64_ex    = rcre_scalar_gemm_f64_ex;
    rcre_hal.dot_i2_i8      = rcre_scalar_dot_i2_i8;
    rcre_hal.gemv_tl1_i8    = rcre_scalar_gemv_tl1_i8;
}

void rcre_hal_init(void) {
    if (atomic_load_explicit(&s_hal_state, memory_order_acquire) == 2) {
        return;
    }

    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &s_hal_state, &expected, 1,
            memory_order_acq_rel, memory_order_acquire)) {
        rcre_hal_select_backend();
        atomic_store_explicit(&s_hal_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&s_hal_state, memory_order_acquire) != 2) {
            /* Brief one-time startup spin while winning thread populates rcre_hal */
        }
    }
}

typedef struct {
    size_t M, N, K;
    float alpha, beta;
    const float* A; size_t lda;
    const float* B; size_t ldb;
    float* C;       size_t ldc;
    size_t tile_align;
    size_t base_blocks;
    size_t rem_blocks;
    bool   split_m;
} RCRE_GemmMTCtx;

static void rcre_hal_gemm_mt_worker(void* arg, size_t task_id) {
    RCRE_GemmMTCtx* ctx = (RCRE_GemmMTCtx*)arg;
    size_t b0 = task_id * ctx->base_blocks + (task_id < ctx->rem_blocks ? task_id : ctx->rem_blocks);
    size_t nb = ctx->base_blocks + (task_id < ctx->rem_blocks ? 1U : 0U);
    size_t s0 = b0 * ctx->tile_align;
    size_t s1 = s0 + nb * ctx->tile_align;

    if (ctx->split_m) {
        if (s0 >= ctx->M) return;
        if (s1 > ctx->M) s1 = ctx->M;
        rcre_hal.gemm_f32(s1 - s0, ctx->N, ctx->K,
                          ctx->alpha,
                          ctx->A + s0 * ctx->lda, ctx->lda,
                          ctx->B, ctx->ldb,
                          ctx->beta,
                          ctx->C + s0 * ctx->ldc, ctx->ldc);
    } else {
        if (s0 >= ctx->N) return;
        if (s1 > ctx->N) s1 = ctx->N;
        rcre_hal.gemm_f32(ctx->M, s1 - s0, ctx->K,
                          ctx->alpha,
                          ctx->A, ctx->lda,
                          ctx->B + s0, ctx->ldb,
                          ctx->beta,
                          ctx->C + s0, ctx->ldc);
    }
}

void rcre_hal_gemm_f32_mt(RCRE_ThreadPool* pool,
                          size_t M, size_t N, size_t K, float alpha,
                          const float* A, size_t lda,
                          const float* B, size_t ldb,
                          float beta, float* C, size_t ldc) {
    size_t workers = rcre_threadpool_worker_count(pool);
    bool is_small = (M < 16384U && N < 16384U && K < 16384U &&
                     (uint64_t)M * (uint64_t)N < 16384ULL &&
                     ((uint64_t)M * (uint64_t)N) * (uint64_t)K < 16384ULL);
    if (!pool || workers <= 1U || M == 0 || N == 0 || K == 0 || is_small) {
        rcre_hal.gemm_f32(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    bool split_m = (M >= N);
#if RCRE_BUILD_ARM_NEON
    const size_t nr_align = 12U;
#else
    const size_t nr_align = 16U;
#endif
    size_t tile_align = split_m ? 8U : nr_align;
    size_t axis_len = split_m ? M : N;
    size_t total_blocks = (axis_len + tile_align - 1U) / tile_align;
    size_t num_tasks = (workers < total_blocks) ? workers : total_blocks;
    if (num_tasks < 2U) {
        rcre_hal.gemm_f32(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    RCRE_GemmMTCtx ctx = {
        .M = M, .N = N, .K = K, .alpha = alpha, .beta = beta,
        .A = A, .lda = lda, .B = B, .ldb = ldb, .C = C, .ldc = ldc,
        .tile_align = tile_align,
        .base_blocks = total_blocks / num_tasks,
        .rem_blocks = total_blocks % num_tasks,
        .split_m = split_m
    };
    rcre_threadpool_parallel_for(pool, num_tasks, rcre_hal_gemm_mt_worker, &ctx);
}

/* Run dynamic probe and dispatch selection at program startup */
__attribute__((constructor)) static void rcre_hal_auto_init(void) {
    rcre_hal_init();
}
