/**
 * @file test_flux_lora.c
 * @brief ASan/UBSan Verification Suite for RCRE FLUX.1-schnell Commercial QLoRA Engine:
 *        - FIPS 180-4 SHA-256 Known-Answer Tests
 *        - Dual-Format (.rlora GGUF v3 & .safetensors) Save/Load Round-Trip + Provenance
 *        - Multi-LoRA Additive vs Dense-Merge Parity
 *        - Central Finite-Difference Numerical Gradient Checks on ALL Backward Kernels
 *          (Linear+LoRA F32/Q4_0 on Metal MPS, AdaLN, GELU-tanh, QK-RMSNorm, 3D RoPE, Attention).
 */

#include "rcre.h"
#include "rcre_flux.h"
#include "flux_ops.h"
#include "extras/rcre_gpu.h"
#include "test_framework.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASSERT_EQ(a, b) ASSERT_TRUE((a) == (b))

static double dot_f64(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += (double)a[i] * (double)b[i];
    return s;
}

static void test_sha256_kat(void) {
    char hex[65];
    rcre_flux_sha256_bytes("", 0, hex);
    ASSERT_TRUE(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);

    rcre_flux_sha256_bytes("abc", 3, hex);
    ASSERT_TRUE(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
}

static void test_lora_dual_format_io_and_composition(void) {
    const size_t M = 16, K = 64, N = 48, R1 = 4, R2 = 6;
    RCRE_FluxLoRA l1 = {0}, l2 = {0};
    l1.meta.rank = (uint32_t)R1; l1.meta.alpha = 8.0f; l1.meta.train_steps = 42;
    snprintf(l1.meta.base_model, sizeof(l1.meta.base_model), "FLUX.1-schnell");
    snprintf(l1.meta.base_sha256, sizeof(l1.meta.base_sha256), "aaaa1111bbbb2222");
    snprintf(l1.meta.dataset_sha256, sizeof(l1.meta.dataset_sha256), "cccc3333dddd4444");
    snprintf(l1.meta.trigger_word, sizeof(l1.meta.trigger_word), "sks dog");
    snprintf(l1.meta.license, sizeof(l1.meta.license), "Apache-2.0");

    l1.layers = (RCRE_FluxLoRALayer*)calloc(1, sizeof(RCRE_FluxLoRALayer));
    l1.n_layers = l1.cap_layers = 1;
    snprintf(l1.layers[0].target, sizeof(l1.layers[0].target), "double_blocks.0.img_attn.qkv");
    l1.layers[0].in_dim = K; l1.layers[0].out_dim = N; l1.layers[0].rank = R1; l1.layers[0].alpha = 8.0f;
    l1.layers[0].A = (float*)malloc(R1 * K * sizeof(float));
    l1.layers[0].B = (float*)malloc(N * R1 * sizeof(float));
    for (size_t i = 0; i < R1 * K; ++i) l1.layers[0].A[i] = sinf((float)i * 0.17f) * 0.2f;
    for (size_t i = 0; i < N * R1; ++i) l1.layers[0].B[i] = cosf((float)i * 0.23f) * 0.15f;

    l2.meta.rank = (uint32_t)R2; l2.meta.alpha = 6.0f;
    l2.layers = (RCRE_FluxLoRALayer*)calloc(1, sizeof(RCRE_FluxLoRALayer));
    l2.n_layers = l2.cap_layers = 1;
    snprintf(l2.layers[0].target, sizeof(l2.layers[0].target), "double_blocks.0.img_attn.qkv");
    l2.layers[0].in_dim = K; l2.layers[0].out_dim = N; l2.layers[0].rank = R2; l2.layers[0].alpha = 6.0f;
    l2.layers[0].A = (float*)malloc(R2 * K * sizeof(float));
    l2.layers[0].B = (float*)malloc(N * R2 * sizeof(float));
    for (size_t i = 0; i < R2 * K; ++i) l2.layers[0].A[i] = cosf((float)i * 0.13f) * 0.25f;
    for (size_t i = 0; i < N * R2; ++i) l2.layers[0].B[i] = sinf((float)i * 0.19f) * 0.1f;

    /* 1. Round-trip .rlora (GGUF v3, F32) */
    const char* rlora_path = "/tmp/rcre_test_adapter.rlora";
    const char* st_path    = "/tmp/rcre_test_adapter.safetensors";
    ASSERT_EQ(rcre_flux_lora_save_rlora(&l1, rlora_path, false), RCRE_OK);
    RCRE_FluxLoRA loaded_rlora = {0};
    ASSERT_EQ(rcre_flux_lora_load(rlora_path, &loaded_rlora), RCRE_OK);
    ASSERT_EQ(loaded_rlora.n_layers, 1U);
    ASSERT_EQ(loaded_rlora.meta.train_steps, 42U);
    ASSERT_TRUE(strcmp(loaded_rlora.meta.trigger_word, "sks dog") == 0);
    ASSERT_TRUE(strcmp(loaded_rlora.meta.dataset_sha256, "cccc3333dddd4444") == 0);
    for (size_t i = 0; i < R1 * K; ++i) ASSERT_DOUBLE_NEAR(l1.layers[0].A[i], loaded_rlora.layers[0].A[i], 1e-6);
    for (size_t i = 0; i < N * R1; ++i) ASSERT_DOUBLE_NEAR(l1.layers[0].B[i], loaded_rlora.layers[0].B[i], 1e-6);
    rcre_flux_lora_free(&loaded_rlora);

    /* 2. Round-trip .safetensors (F16) */
    ASSERT_EQ(rcre_flux_lora_save_safetensors(&l1, st_path, true), RCRE_OK);
    RCRE_FluxLoRA loaded_st = {0};
    ASSERT_EQ(rcre_flux_lora_load(st_path, &loaded_st), RCRE_OK);
    ASSERT_EQ(loaded_st.n_layers, 1U);
    ASSERT_TRUE(strcmp(loaded_st.meta.trigger_word, "sks dog") == 0);
    ASSERT_TRUE(strcmp(loaded_st.meta.base_sha256, "aaaa1111bbbb2222") == 0);
    for (size_t i = 0; i < R1 * K; ++i) ASSERT_DOUBLE_NEAR(l1.layers[0].A[i], loaded_st.layers[0].A[i], 1e-3);
    for (size_t i = 0; i < N * R1; ++i) ASSERT_DOUBLE_NEAR(l1.layers[0].B[i], loaded_st.layers[0].B[i], 1e-3);
    rcre_flux_lora_free(&loaded_st);

    /* 3. Multi-LoRA Additive Composition vs Dense Merged Weight Parity */
    float* X = (float*)malloc(M * K * sizeof(float));
    float* W = (float*)malloc(N * K * sizeof(float));
    float* W_merged = (float*)malloc(N * K * sizeof(float));
    float* Y_add = (float*)malloc(M * N * sizeof(float));
    float* Y_ref = (float*)malloc(M * N * sizeof(float));
    for (size_t i = 0; i < M * K; ++i) X[i] = sinf((float)i * 0.09f);
    for (size_t i = 0; i < N * K; ++i) W[i] = cosf((float)i * 0.05f) * 0.3f;
    memcpy(W_merged, W, N * K * sizeof(float));

    const float sc1 = 0.85f, sc2 = -0.40f;
    float f1 = sc1 * (l1.layers[0].alpha / (float)R1);
    float f2 = sc2 * (l2.layers[0].alpha / (float)R2);
    for (size_t n = 0; n < N; ++n) {
        for (size_t k = 0; k < K; ++k) {
            double d = 0.0;
            for (size_t r = 0; r < R1; ++r) d += (double)f1 * l1.layers[0].B[n * R1 + r] * l1.layers[0].A[r * K + k];
            for (size_t r = 0; r < R2; ++r) d += (double)f2 * l2.layers[0].B[n * R2 + r] * l2.layers[0].A[r * K + k];
            W_merged[n * K + k] += (float)d;
        }
    }

    ASSERT_EQ(rcre_gpu_gemm_nt_f32(M, N, K, X, W, nullptr, Y_add), RCRE_OK);
    RCRE_FluxLoRASet lset = { .adapters = { &l1, &l2 }, .scales = { sc1, sc2 }, .count = 2 };
    ASSERT_EQ(rcre_flux_lora_apply_linear(&lset, "double_blocks.0.img_attn.qkv.weight", X, M, K, N, Y_add), RCRE_OK);
    ASSERT_EQ(rcre_gpu_gemm_nt_f32(M, N, K, X, W_merged, nullptr, Y_ref), RCRE_OK);

    double max_err = 0.0;
    for (size_t i = 0; i < M * N; ++i) {
        double e = fabs((double)Y_add[i] - (double)Y_ref[i]);
        if (e > max_err) max_err = e;
    }
    ASSERT_TRUE(max_err < 1e-4);

    remove(rlora_path);
    remove(st_path);
    free(X); free(W); free(W_merged); free(Y_add); free(Y_ref);
    rcre_flux_lora_free(&l1);
    rcre_flux_lora_free(&l2);
}

static void test_grad_linear_lora_metal_and_q4_0(void) {
    /* M=64, K=128, N=96 -> M*N*K = 786,432 > 65536 to exercise Apple Metal MPS! */
    const size_t M = 64, K = 128, N = 96, R = 4;
    float* X   = (float*)malloc(M * K * sizeof(float));
    float* W   = (float*)malloc(N * K * sizeof(float));
    float* dY  = (float*)malloc(M * N * sizeof(float));
    float* dX  = (float*)malloc(M * K * sizeof(float));
    float* Yp  = (float*)malloc(M * N * sizeof(float));
    float* Ym  = (float*)malloc(M * N * sizeof(float));
    float* gA  = (float*)calloc(R * K, sizeof(float));
    float* gB  = (float*)calloc(N * R, sizeof(float));
    RCRE_FluxLoRALayer lay = { .in_dim = K, .out_dim = N, .rank = R, .alpha = 8.0f };
    snprintf(lay.target, sizeof(lay.target), "test.proj");
    lay.A = (float*)malloc(R * K * sizeof(float));
    lay.B = (float*)malloc(N * R * sizeof(float));

    for (size_t i = 0; i < M * K; ++i) X[i] = sinf((float)i * 0.031f) * 0.5f;
    for (size_t i = 0; i < N * K; ++i) W[i] = cosf((float)i * 0.017f) * 0.25f;
    for (size_t i = 0; i < M * N; ++i) dY[i] = sinf((float)i * 0.043f) * 0.3f;
    for (size_t i = 0; i < R * K; ++i) lay.A[i] = cosf((float)i * 0.07f) * 0.2f;
    for (size_t i = 0; i < N * R; ++i) lay.B[i] = sinf((float)i * 0.11f) * 0.2f;

    /* Quantize W to Q4_0 so we test QLoRA quantized base backward on Metal MPS too! */
    size_t n_blocks = (N * K) / 32U;
    RCRE_BlockQ4_0* W_q4 = (RCRE_BlockQ4_0*)malloc(n_blocks * sizeof(RCRE_BlockQ4_0));
    rcre_quantize_q4_0(W, W_q4, N * K);

    ASSERT_EQ(flux_linear_lora_backward(W_q4, RCRE_GGML_TYPE_Q4_0, &lay, gA, gB, X, dY, M, K, N, dX), RCRE_OK);

    RCRE_FluxLoRA tmp_lora = { .layers = &lay, .n_layers = 1, .cap_layers = 1 };
    RCRE_FluxLoRASet lset = { .adapters = { &tmp_lora }, .scales = { 1.0f }, .count = 1 };

    const float eps = 1e-2f;
    for (size_t t = 0; t < 8; ++t) {
        size_t ix = (t * 997U) % (M * K);
        float orig = X[ix];
        X[ix] = orig + eps;
        ASSERT_EQ(rcre_gpu_linear_quant(M, N, K, X, W_q4, RCRE_GGML_TYPE_Q4_0, nullptr, Yp), RCRE_OK);
        ASSERT_EQ(rcre_flux_lora_apply_linear(&lset, "test.proj.weight", X, M, K, N, Yp), RCRE_OK);
        X[ix] = orig - eps;
        ASSERT_EQ(rcre_gpu_linear_quant(M, N, K, X, W_q4, RCRE_GGML_TYPE_Q4_0, nullptr, Ym), RCRE_OK);
        ASSERT_EQ(rcre_flux_lora_apply_linear(&lset, "test.proj.weight", X, M, K, N, Ym), RCRE_OK);
        X[ix] = orig;
        double num = (dot_f64(Yp, dY, M * N) - dot_f64(Ym, dY, M * N)) / (2.0 * eps);
        ASSERT_DOUBLE_NEAR(num, (double)dX[ix], 2e-2);

        size_t ia = (t * 67U) % (R * K);
        orig = lay.A[ia];
        lay.A[ia] = orig + eps;
        ASSERT_EQ(rcre_gpu_linear_quant(M, N, K, X, W_q4, RCRE_GGML_TYPE_Q4_0, nullptr, Yp), RCRE_OK);
        ASSERT_EQ(rcre_flux_lora_apply_linear(&lset, "test.proj.weight", X, M, K, N, Yp), RCRE_OK);
        lay.A[ia] = orig - eps;
        ASSERT_EQ(rcre_gpu_linear_quant(M, N, K, X, W_q4, RCRE_GGML_TYPE_Q4_0, nullptr, Ym), RCRE_OK);
        ASSERT_EQ(rcre_flux_lora_apply_linear(&lset, "test.proj.weight", X, M, K, N, Ym), RCRE_OK);
        lay.A[ia] = orig;
        num = (dot_f64(Yp, dY, M * N) - dot_f64(Ym, dY, M * N)) / (2.0 * eps);
        ASSERT_DOUBLE_NEAR(num, (double)gA[ia], 1e-3);

        size_t ib = (t * 53U) % (N * R);
        orig = lay.B[ib];
        lay.B[ib] = orig + eps;
        ASSERT_EQ(rcre_gpu_linear_quant(M, N, K, X, W_q4, RCRE_GGML_TYPE_Q4_0, nullptr, Yp), RCRE_OK);
        ASSERT_EQ(rcre_flux_lora_apply_linear(&lset, "test.proj.weight", X, M, K, N, Yp), RCRE_OK);
        lay.B[ib] = orig - eps;
        ASSERT_EQ(rcre_gpu_linear_quant(M, N, K, X, W_q4, RCRE_GGML_TYPE_Q4_0, nullptr, Ym), RCRE_OK);
        ASSERT_EQ(rcre_flux_lora_apply_linear(&lset, "test.proj.weight", X, M, K, N, Ym), RCRE_OK);
        lay.B[ib] = orig;
        num = (dot_f64(Yp, dY, M * N) - dot_f64(Ym, dY, M * N)) / (2.0 * eps);
        ASSERT_DOUBLE_NEAR(num, (double)gB[ib], 1e-3);
    }

    free(X); free(W); free(W_q4); free(dY); free(dX); free(Yp); free(Ym);
    free(gA); free(gB); free(lay.A); free(lay.B);
}

static void test_grad_adaln_gelu_rmsnorm(void) {
    const size_t L = 4, C = 16, N = L * C;
    float x[64], scale[16], shift[16], dY[64], dX[64], yp[64], ym[64];
    for (size_t i = 0; i < N; ++i) { x[i] = sinf((float)i * 0.21f) * 1.1f; dY[i] = cosf((float)i * 0.17f); }
    for (size_t c = 0; c < C; ++c) { scale[c] = 0.25f * sinf((float)c); shift[c] = 0.1f * cosf((float)c); }

    /* 1. AdaLN backward */
    flux_adaln_backward(dX, dY, x, scale, L, C, 1e-6f);
    const float eps = 1e-3f;
    for (size_t i = 0; i < N; i += 5) {
        float orig = x[i];
        x[i] = orig + eps;
        flux_layernorm(yp, x, nullptr, nullptr, L, C, 1e-6f);
        for (size_t r = 0; r < L; ++r) for (size_t c = 0; c < C; ++c) yp[r*C+c] = yp[r*C+c]*(1.0f+scale[c]) + shift[c];
        x[i] = orig - eps;
        flux_layernorm(ym, x, nullptr, nullptr, L, C, 1e-6f);
        for (size_t r = 0; r < L; ++r) for (size_t c = 0; c < C; ++c) ym[r*C+c] = ym[r*C+c]*(1.0f+scale[c]) + shift[c];
        x[i] = orig;
        double num = (dot_f64(yp, dY, N) - dot_f64(ym, dY, N)) / (2.0 * eps);
        ASSERT_DOUBLE_NEAR(num, (double)dX[i], 2e-3);
    }

    /* 2. GELU-tanh backward */
    flux_gelu_tanh_backward(dX, dY, x, N);
    for (size_t i = 0; i < N; i += 5) {
        float orig = x[i];
        memcpy(yp, x, sizeof(x)); yp[i] = orig + eps; flux_gelu_tanh_inplace(yp, N);
        memcpy(ym, x, sizeof(x)); ym[i] = orig - eps; flux_gelu_tanh_inplace(ym, N);
        double num = (dot_f64(yp, dY, N) - dot_f64(ym, dY, N)) / (2.0 * eps);
        ASSERT_DOUBLE_NEAR(num, (double)dX[i], 1e-3);
    }

    /* 3. QK-RMSNorm backward */
    flux_qk_rmsnorm_backward(dX, dY, x, scale, L, C, 1e-6f);
    for (size_t i = 0; i < N; i += 5) {
        float orig = x[i];
        x[i] = orig + eps; flux_rmsnorm(yp, x, scale, L, C, 1e-6f);
        x[i] = orig - eps; flux_rmsnorm(ym, x, scale, L, C, 1e-6f);
        x[i] = orig;
        double num = (dot_f64(yp, dY, N) - dot_f64(ym, dY, N)) / (2.0 * eps);
        ASSERT_DOUBLE_NEAR(num, (double)dX[i], 2e-3);
    }
}

static void test_grad_rope_and_attention(void) {
    /* 1. 3D RoPE backward: inverse rotation must be exact transpose */
    const size_t L_txt = 3, ph = 2, pw = 2, L_tot = 7, H = 2, D = 128, C = H * D;
    float* cos_t = (float*)malloc(L_tot * 64 * sizeof(float));
    float* sin_t = (float*)malloc(L_tot * 64 * sizeof(float));
    flux_precompute_rope_3d(L_txt, ph, pw, 10000.0f, cos_t, sin_t);

    float* x  = (float*)malloc(L_tot * C * sizeof(float));
    float* y  = (float*)malloc(L_tot * C * sizeof(float));
    float* dy = (float*)malloc(L_tot * C * sizeof(float));
    float* dx = (float*)malloc(L_tot * C * sizeof(float));
    for (size_t i = 0; i < L_tot * C; ++i) { x[i] = sinf((float)i * 0.05f); dy[i] = cosf((float)i * 0.09f); }
    memcpy(y, x, L_tot * C * sizeof(float));
    flux_apply_rope_inplace(y, L_tot, H, D, cos_t, sin_t);
    memcpy(dx, dy, L_tot * C * sizeof(float));
    flux_apply_rope_backward_inplace(dx, L_tot, H, D, cos_t, sin_t);
    ASSERT_DOUBLE_NEAR(dot_f64(y, dy, L_tot * C), dot_f64(x, dx, L_tot * C), 1e-3);
    free(cos_t); free(sin_t); free(x); free(y); free(dy); free(dx);

    /* 2. Multi-head Attention backward (dQ, dK, dV) vs central finite differences */
    const size_t LA = 8, HA = 3, DA = 16, CA = HA * DA, NA = LA * CA;
    float sc = 1.0f / sqrtf((float)DA);
    float* Q  = (float*)malloc(NA * sizeof(float));
    float* K  = (float*)malloc(NA * sizeof(float));
    float* V  = (float*)malloc(NA * sizeof(float));
    float* O  = (float*)malloc(NA * sizeof(float));
    float* dO = (float*)malloc(NA * sizeof(float));
    float* dQ = (float*)malloc(NA * sizeof(float));
    float* dK = (float*)malloc(NA * sizeof(float));
    float* dV = (float*)malloc(NA * sizeof(float));
    float* Op = (float*)malloc(NA * sizeof(float));
    float* Om = (float*)malloc(NA * sizeof(float));

    for (size_t i = 0; i < NA; ++i) {
        Q[i]  = sinf((float)i * 0.13f) * 0.5f;
        K[i]  = cosf((float)i * 0.17f) * 0.5f;
        V[i]  = sinf((float)i * 0.07f + 0.3f) * 0.5f;
        dO[i] = cosf((float)i * 0.11f - 0.2f);
    }

    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    flux_flash_attention(O, Q, K, V, LA, HA, DA, sc, false, nullptr, pool);
    ASSERT_EQ(flux_attention_backward(dQ, dK, dV, dO, O, Q, K, V, LA, HA, DA, sc, pool), RCRE_OK);

    const float eps = 1e-3f;
    for (size_t t = 0; t < 12; ++t) {
        size_t idx = (t * 29U) % NA;

        float orig = Q[idx];
        Q[idx] = orig + eps; flux_flash_attention(Op, Q, K, V, LA, HA, DA, sc, false, nullptr, pool);
        Q[idx] = orig - eps; flux_flash_attention(Om, Q, K, V, LA, HA, DA, sc, false, nullptr, pool);
        Q[idx] = orig;
        ASSERT_DOUBLE_NEAR((dot_f64(Op, dO, NA) - dot_f64(Om, dO, NA)) / (2.0 * eps), (double)dQ[idx], 2e-3);

        orig = K[idx];
        K[idx] = orig + eps; flux_flash_attention(Op, Q, K, V, LA, HA, DA, sc, false, nullptr, pool);
        K[idx] = orig - eps; flux_flash_attention(Om, Q, K, V, LA, HA, DA, sc, false, nullptr, pool);
        K[idx] = orig;
        ASSERT_DOUBLE_NEAR((dot_f64(Op, dO, NA) - dot_f64(Om, dO, NA)) / (2.0 * eps), (double)dK[idx], 2e-3);

        orig = V[idx];
        V[idx] = orig + eps; flux_flash_attention(Op, Q, K, V, LA, HA, DA, sc, false, nullptr, pool);
        V[idx] = orig - eps; flux_flash_attention(Om, Q, K, V, LA, HA, DA, sc, false, nullptr, pool);
        V[idx] = orig;
        ASSERT_DOUBLE_NEAR((dot_f64(Op, dO, NA) - dot_f64(Om, dO, NA)) / (2.0 * eps), (double)dV[idx], 2e-3);
    }

    rcre_threadpool_destroy(pool);
    free(Q); free(K); free(V); free(O); free(dO); free(dQ); free(dK); free(dV); free(Op); free(Om);
}

int main(void) {
    rcre_hal_init();
    test_suite_begin("RCRE FLUX.1-schnell Commercial QLoRA, Dual-Format I/O & Gradient Checks");
    TEST_RUN(test_sha256_kat);
    TEST_RUN(test_lora_dual_format_io_and_composition);
    TEST_RUN(test_grad_linear_lora_metal_and_q4_0);
    TEST_RUN(test_grad_adaln_gelu_rmsnorm);
    TEST_RUN(test_grad_rope_and_attention);
    return test_suite_report();
}
