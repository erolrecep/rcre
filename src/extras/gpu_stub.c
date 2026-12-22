/**
 * @file gpu_stub.c
 * @brief Non-macOS GPU Compute Fallback Bridge (Extras Layer, ISO C23)
 */

#include "extras/rcre_gpu.h"
#include "rcre_llm.h"
#include <stdlib.h>
#include <string.h>

RCRE_NODISCARD bool rcre_gpu_is_available(void) {
    return false;
}

RCRE_NODISCARD const char* rcre_gpu_device_name(void) {
    return "CPU HAL Fallback";
}

RCRE_NODISCARD int rcre_gpu_gemm_f32(
    size_t M, size_t N, size_t K,
    float alpha,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float beta,
    float* C, size_t ldc
) {
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    rcre_hal_init();
    rcre_hal.gemm_f32(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_gpu_linear_quant(
    size_t M, size_t N, size_t K,
    const float* X,
    const void* W_raw,
    uint32_t ggml_wtype,
    const float* bias,
    float* Y
) {
    if (!X || !W_raw || !Y || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    size_t numel = N * K;
    float* w_f32 = (float*)malloc(numel * sizeof(float));
    if (!w_f32) return RCRE_ERR_OUT_OF_MEMORY;

    if (ggml_wtype == RCRE_GGML_TYPE_F32)       memcpy(w_f32, W_raw, numel * sizeof(float));
    else if (ggml_wtype == RCRE_GGML_TYPE_F16)  rcre_f16_to_f32(W_raw, w_f32, numel);
    else if (ggml_wtype == RCRE_GGML_TYPE_BF16) rcre_bf16_to_f32(W_raw, w_f32, numel);
    else if (ggml_wtype == RCRE_GGML_TYPE_Q4_0) rcre_dequantize_q4_0(W_raw, w_f32, numel);
    else if (ggml_wtype == RCRE_GGML_TYPE_Q8_0) rcre_dequantize_q8_0(W_raw, w_f32, numel);
    else { free(w_f32); return RCRE_ERR_INVALID_ARG; }

    rcre_hal_init();
    rcre_linalg_gemm_f32_ex(false, true, M, N, K, 1.0f, X, K, w_f32, K, 0.0f, Y, N, nullptr);
    if (bias) {
        for (size_t m = 0; m < M; ++m) {
            float* ym = Y + m * N;
            for (size_t n = 0; n < N; ++n) ym[n] += bias[n];
        }
    }
    free(w_f32);
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_gpu_gemm_nt_f32(
    size_t M, size_t N, size_t K,
    const float* A,
    const float* B,
    const float* bias,
    float* C
) {
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    rcre_hal_init();
    rcre_linalg_gemm_f32_ex(false, true, M, N, K, 1.0f, A, K, B, K, 0.0f, C, N, nullptr);
    if (bias) {
        for (size_t m = 0; m < M; ++m) {
            float* cm = C + m * N;
            for (size_t n = 0; n < N; ++n) cm[n] += bias[n];
        }
    }
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_gpu_flash_attention(
    float* out,
    const float* Q, const float* K, const float* V,
    size_t L, size_t n_heads, size_t head_dim,
    float scale, bool causal)
{
    (void)out; (void)Q; (void)K; (void)V; (void)L; (void)n_heads; (void)head_dim; (void)scale; (void)causal;
    return RCRE_ERR_UNSUPPORTED_OP;
}

void rcre_gpu_register_mmap_region(const void* base, size_t length) {
    (void)base; (void)length;
}

void rcre_gpu_unregister_mmap_region(const void* base) {
    (void)base;
}

RCRE_NODISCARD int rcre_gpu_linear_quant_backward_x(
    size_t M, size_t N, size_t K,
    const float* dY,
    const void* W_raw,
    uint32_t ggml_wtype,
    float* dX)
{
    if (!dY || !W_raw || !dX || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    size_t w_numel = N * K;
    float* w_f32 = (float*)malloc(w_numel * sizeof(float));
    if (!w_f32) return RCRE_ERR_OUT_OF_MEMORY;
    if (ggml_wtype == RCRE_GGML_TYPE_F32)       memcpy(w_f32, W_raw, w_numel * sizeof(float));
    else if (ggml_wtype == RCRE_GGML_TYPE_F16)  rcre_f16_to_f32(W_raw, w_f32, w_numel);
    else if (ggml_wtype == RCRE_GGML_TYPE_BF16) rcre_bf16_to_f32(W_raw, w_f32, w_numel);
    else if (ggml_wtype == RCRE_GGML_TYPE_Q4_0) rcre_dequantize_q4_0(W_raw, w_f32, w_numel);
    else if (ggml_wtype == RCRE_GGML_TYPE_Q8_0) rcre_dequantize_q8_0(W_raw, w_f32, w_numel);
    else { free(w_f32); return RCRE_ERR_INVALID_ARG; }
    rcre_hal_init();
    rcre_hal.gemm_f32(M, K, N, 1.0f, dY, N, w_f32, K, 0.0f, dX, K);
    free(w_f32);
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_gpu_gemm_tn_f32(
    size_t M, size_t N, size_t K,
    float alpha, const float* A, const float* B, float beta, float* C)
{
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    rcre_hal_init();
    rcre_linalg_gemm_f32_ex(true, false, M, N, K, alpha, A, M, B, N, beta, C, N, nullptr);
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_gpu_gemm_nn_f32(
    size_t M, size_t N, size_t K,
    float alpha, const float* A, const float* B, float beta, float* C)
{
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    rcre_hal_init();
    rcre_hal.gemm_f32(M, N, K, alpha, A, K, B, N, beta, C, N);
    return RCRE_OK;
}
