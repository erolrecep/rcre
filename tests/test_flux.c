/**
 * @file test_flux.c
 * @brief ASan/UBSan Unit Tests for RCRE FLUX.1-schnell Ops, 3D RoPE, Flash-Attention & Tokenizers.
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

static void test_timestep_and_rope_3d(void) {
    float emb[256];
    flux_timestep_embedding(1.0f, emb, 256);
    /* BFL FLUX puts cos first, sin second: at k=0, freq=1.0, arg=1000.0 */
    ASSERT_DOUBLE_NEAR(cos(1000.0), (double)emb[0], 1e-5);
    ASSERT_DOUBLE_NEAR(sin(1000.0), (double)emb[128], 1e-5);

    /* 3D RoPE: text tokens must be identity (cos=1, sin=0); image tokens must preserve norm */
    const size_t L_txt = 4, ph = 2, pw = 2, L_tot = 8, H = 2, D = 128;
    float cos_t[8 * 64], sin_t[8 * 64];
    flux_precompute_rope_3d(L_txt, ph, pw, 10000.0f, cos_t, sin_t);

    for (size_t i = 0; i < L_txt * 64; ++i) {
        ASSERT_DOUBLE_NEAR(1.0, (double)cos_t[i], 1e-6);
        ASSERT_DOUBLE_NEAR(0.0, (double)sin_t[i], 1e-6);
    }

    float x[8 * 2 * 128];
    for (size_t i = 0; i < sizeof(x) / sizeof(float); ++i) x[i] = sinf((float)i * 0.13f);
    double norm_before = 0.0;
    for (size_t i = 0; i < sizeof(x) / sizeof(float); ++i) norm_before += (double)x[i] * x[i];

    flux_apply_rope_inplace(x, L_tot, H, D, cos_t, sin_t);

    double norm_after = 0.0;
    for (size_t i = 0; i < sizeof(x) / sizeof(float); ++i) norm_after += (double)x[i] * x[i];
    ASSERT_DOUBLE_NEAR(norm_before, norm_after, 1e-3);
}

static void test_flash_attention_cpu_vs_gpu_parity(void) {
    const size_t L = 64, H = 4, D = 64, C = H * D;
    float* Q = (float*)malloc(L * C * sizeof(float));
    float* K = (float*)malloc(L * C * sizeof(float));
    float* V = (float*)malloc(L * C * sizeof(float));
    float* O_cpu = (float*)malloc(L * C * sizeof(float));
    float* O_gpu = (float*)malloc(L * C * sizeof(float));
    ASSERT_NOT_NULL(Q); ASSERT_NOT_NULL(K); ASSERT_NOT_NULL(V);

    for (size_t i = 0; i < L * C; ++i) {
        Q[i] = sinf((float)i * 0.07f) * 0.5f;
        K[i] = cosf((float)i * 0.11f) * 0.5f;
        V[i] = sinf((float)i * 0.03f + 0.4f);
    }

    float scale = 1.0f / sqrtf((float)D);
    /* CPU reference via non-null zero rel_bias forces CPU path */
    float* zero_rb = (float*)calloc(H * L * L, sizeof(float));
    flux_flash_attention(O_cpu, Q, K, V, L, H, D, scale, false, zero_rb, nullptr);
    flux_flash_attention(O_gpu, Q, K, V, L, H, D, scale, false, nullptr, nullptr);

    float max_diff = 0.0f;
    for (size_t i = 0; i < L * C; ++i) {
        float d = fabsf(O_cpu[i] - O_gpu[i]);
        if (d > max_diff) max_diff = d;
    }
    ASSERT_TRUE(max_diff < 1e-4f);

    free(zero_rb); free(Q); free(K); free(V); free(O_cpu); free(O_gpu);
}

static void test_groupnorm_silu_and_rmsnorm(void) {
    float x[32 * 4 * 4], y[32 * 4 * 4], w[32], b[32];
    for (size_t i = 0; i < 32 * 16; ++i) x[i] = (float)(i % 13) - 6.0f;
    for (size_t c = 0; c < 32; ++c) { w[c] = 1.0f; b[c] = 0.0f; }

    flux_groupnorm_silu(y, x, w, b, 32, 4, 4, 32, 1e-6f, true);
    for (size_t i = 0; i < 32 * 16; ++i) ASSERT_TRUE(isfinite(y[i]));

    float r_in[8] = { 1, 2, 3, 4, -1, -2, -3, -4 };
    float r_w[8]  = { 1, 1, 1, 1,  1,  1,  1,  1 };
    float r_out[8];
    flux_rmsnorm(r_out, r_in, r_w, 1, 8, 1e-6f);
    double ss = 0.0;
    for (int i = 0; i < 8; ++i) ss += (double)r_out[i] * r_out[i];
    ASSERT_DOUBLE_NEAR(8.0, ss, 1e-4);
}

static void test_tokenizers_if_cached(void) {
    const char* home = getenv("HOME");
    if (!home) return;
    char vpath[512], mpath[512], t5path[512];
    snprintf(vpath, sizeof(vpath), "%s/.cache/rcre/models/flux1-schnell/clip_vocab.json", home);
    snprintf(mpath, sizeof(mpath), "%s/.cache/rcre/models/flux1-schnell/clip_merges.txt", home);
    snprintf(t5path, sizeof(t5path), "%s/.cache/rcre/models/flux1-schnell/t5_tokenizer.json", home);

    FILE* fp = fopen(vpath, "rb");
    if (!fp) return; /* Skip cleanly in CI environments without cached models */
    fclose(fp);

    RCRE_ClipTokenizer* ctok = rcre_clip_tok_load(vpath, mpath);
    ASSERT_NOT_NULL(ctok);
    uint32_t cids[77];
    size_t eos = rcre_clip_tok_encode(ctok, "a photo of a cat", cids);
    ASSERT_UINT_EQ(49406, cids[0]);
    ASSERT_UINT_EQ(49407, cids[eos]);
    ASSERT_TRUE(eos >= 5 && eos <= 10);
    rcre_clip_tok_free(ctok);

    RCRE_T5Tokenizer* t5tok = rcre_t5_tok_load(t5path);
    ASSERT_NOT_NULL(t5tok);
    uint32_t tids[64];
    size_t tn = rcre_t5_tok_encode(t5tok, "a photo of a cat", tids, 64);
    ASSERT_TRUE(tn >= 5 && tn <= 10);
    ASSERT_UINT_EQ(1, tids[tn - 1]); /* EOS = 1 */
    ASSERT_UINT_EQ(0, tids[tn]);     /* PAD = 0 */
    rcre_t5_tok_free(t5tok);
}

int main(void) {
    rcre_hal_init();
    test_suite_begin("RCRE FLUX.1-schnell Ops, RoPE, Flash-Attention & Tokenizers");
    TEST_RUN(test_timestep_and_rope_3d);
    TEST_RUN(test_flash_attention_cpu_vs_gpu_parity);
    TEST_RUN(test_groupnorm_silu_and_rmsnorm);
    TEST_RUN(test_tokenizers_if_cached);
    return test_suite_report();
}
