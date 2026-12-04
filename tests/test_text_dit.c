/**
 * @file test_text_dit.c
 * @brief ASan/UBSan Unit Tests for RCRE_TextDiT, RCRE_SpatialVAE, and in-memory RGQ1 loader.
 */

#include "rcre.h"
#include "rcre_gen.h"
#include "test_framework.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_textdit_forward_backward_and_cfg_ddim(void) {
    RCRE_Arena* arena = rcre_arena_create(16 * 1024 * 1024);
    RCRE_Arena* scratch = rcre_arena_create(16 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);
    ASSERT_NOT_NULL(scratch);

    uint64_t rng = 0x123456789ABCDEF0ULL;
    RCRE_TextDiTConfig cfg = {
        .in_channels = 3,
        .height      = 16,
        .width       = 16,
        .patch_size  = 4,
        .embed_dim   = 32,
        .num_heads   = 4,
        .num_layers  = 2,
        .mlp_dim     = 64,
        .vocab_size  = 32,
        .max_tokens  = 8,
    };

    RCRE_TextDiT* m = rcre_textdit_create(arena, cfg, &rng);
    ASSERT_NOT_NULL(m);
    size_t nparams = rcre_textdit_param_count(m);
    ASSERT_UINT_EQ(35U + 2U * 14U, nparams);

    RCRE_Tensor* params[128];
    ASSERT_UINT_EQ(nparams, rcre_textdit_params(m, params, 128));

    /* Forward + backward check */
    RCRE_TensorTape* tape = rcre_tensor_tape_create(scratch, 2048);
    ASSERT_NOT_NULL(tape);
    RCRE_Tensor* x = rcre_tensor_alloc_4d(scratch, 2, 3, 16, 16);
    rcre_tensor_fill_normal(x, 0.0f, 1.0f, &rng);
    float ts[2] = { 10.0f, 40.0f };
    size_t toks[16] = { 1, 2, 3, 0, 0, 0, 0, 0,  4, 5, 0, 0, 0, 0, 0, 0 };

    RCRE_Tensor* out = rcre_textdit_forward(m, tape, x, ts, toks);
    ASSERT_NOT_NULL(out);
    ASSERT_UINT_EQ(2, out->shape[0]);
    ASSERT_UINT_EQ(3, out->shape[1]);
    ASSERT_UINT_EQ(16, out->shape[2]);
    ASSERT_UINT_EQ(16, out->shape[3]);

    RCRE_Tensor* target = rcre_tensor_alloc_4d(scratch, 2, 3, 16, 16);
    rcre_tensor_fill_normal(target, 0.0f, 1.0f, &rng);
    float loss = rcre_loss_mse(out, target, out);
    ASSERT_TRUE(isfinite(loss) && loss > 0.0f);
    rcre_tensor_tape_backward(tape);

    /* Ensure final_w received non-zero gradients */
    float grad_sum = 0.0f;
    for (size_t i = 0; i < m->final_w->numel; ++i) grad_sum += fabsf(m->final_w->grad[i]);
    ASSERT_TRUE(grad_sum > 0.0f);
    rcre_tensor_tape_destroy(tape);

    /* Streaming DDIM with CFG */
    RCRE_DiffSchedule* sched = rcre_diff_schedule_create(arena, 50, RCRE_DIFF_SCHED_COSINE, 1e-4f, 0.02f);
    ASSERT_NOT_NULL(sched);

    RCRE_TextDiTDdimState st;
    size_t prompt[8] = { 1, 5, 9, 0, 0, 0, 0, 0 };
    ASSERT_INT_EQ(RCRE_OK, rcre_textdit_ddim_init(&st, m, sched, arena, scratch, prompt, 5, 3.0f, 0.0f, 1.0f, 42));
    int rem = 1;
    size_t steps = 0;
    while (rem > 0) {
        rem = rcre_textdit_ddim_step(&st, scratch);
        ASSERT_TRUE(rem >= 0);
        steps++;
    }
    ASSERT_UINT_EQ(5, steps);

    const float* xd = rcre_tensor_f32_data(st.x);
    for (size_t i = 0; i < st.x->numel; ++i) {
        ASSERT_TRUE(isfinite(xd[i]));
        ASSERT_TRUE(xd[i] >= -1.001f && xd[i] <= 1.001f);
    }

    rcre_arena_destroy(scratch);
    rcre_arena_destroy(arena);
}

static void test_spatialvae_and_mem_rgq1_roundtrip(void) {
    RCRE_Arena* arena = rcre_arena_create(16 * 1024 * 1024);
    RCRE_Arena* scratch = rcre_arena_create(16 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);
    ASSERT_NOT_NULL(scratch);

    uint64_t rng = 0xCAFEBABE11223344ULL;
    RCRE_SpatialVAEConfig cfg = {
        .in_channels     = 3,
        .height          = 32,
        .width           = 32,
        .base_channels   = 8,
        .latent_channels = 4,
        .latent_scale    = 0.5f,
    };

    RCRE_SpatialVAE* vae1 = rcre_spatialvae_create(arena, cfg, &rng);
    ASSERT_NOT_NULL(vae1);
    RCRE_Tensor* p1[RCRE_SPATIALVAE_NUM_PARAMS];
    ASSERT_UINT_EQ(RCRE_SPATIALVAE_NUM_PARAMS, rcre_spatialvae_params(vae1, p1, RCRE_SPATIALVAE_NUM_PARAMS));

    /* Encode + decode check */
    RCRE_TensorTape* tape = rcre_tensor_tape_create(scratch, 1024);
    RCRE_Tensor* img = rcre_tensor_alloc_4d(scratch, 1, 3, 32, 32);
    rcre_tensor_fill_normal(img, 0.0f, 0.5f, &rng);
    RCRE_Tensor *mu = nullptr, *lv = nullptr;
    ASSERT_INT_EQ(RCRE_OK, rcre_spatialvae_encode(vae1, tape, img, &mu, &lv));
    ASSERT_NOT_NULL(mu);
    ASSERT_UINT_EQ(4, mu->shape[1]);
    ASSERT_UINT_EQ(8, mu->shape[2]);
    ASSERT_UINT_EQ(8, mu->shape[3]);

    RCRE_Tensor* recon = rcre_spatialvae_decode(vae1, tape, mu);
    ASSERT_NOT_NULL(recon);
    ASSERT_UINT_EQ(3, recon->shape[1]);
    ASSERT_UINT_EQ(32, recon->shape[2]);
    ASSERT_UINT_EQ(32, recon->shape[3]);
    rcre_tensor_tape_destroy(tape);

    /* Save RGQ1 Q8_0 to temp file, read bytes into memory, load via rcre_gen_load_quantized_mem */
    const char* tmp_path = "/tmp/test_svae_q8.rgq1";
    RCRE_GenModelStats stats = {0};
    ASSERT_INT_EQ(RCRE_OK, rcre_gen_save_quantized(p1, RCRE_SPATIALVAE_NUM_PARAMS,
                                                   RCRE_GEN_QUANT_Q8_0, tmp_path, scratch, &stats));
    ASSERT_TRUE(stats.sqnr_db > 30.0f);

    FILE* fp = fopen(tmp_path, "rb");
    ASSERT_NOT_NULL(fp);
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t* raw = (uint8_t*)malloc((size_t)fsz);
    ASSERT_NOT_NULL(raw);
    ASSERT_UINT_EQ((size_t)fsz, fread(raw, 1, (size_t)fsz, fp));
    fclose(fp);
    remove(tmp_path);

    RCRE_SpatialVAE* vae2 = rcre_spatialvae_create(arena, cfg, &rng);
    ASSERT_NOT_NULL(vae2);
    RCRE_Tensor* p2[RCRE_SPATIALVAE_NUM_PARAMS];
    ASSERT_UINT_EQ(RCRE_SPATIALVAE_NUM_PARAMS, rcre_spatialvae_params(vae2, p2, RCRE_SPATIALVAE_NUM_PARAMS));

    RCRE_GenQuantType loaded_qt = RCRE_GEN_QUANT_F16;
    ASSERT_INT_EQ(RCRE_OK, rcre_gen_load_quantized_mem(p2, RCRE_SPATIALVAE_NUM_PARAMS, raw, (size_t)fsz, &loaded_qt));
    ASSERT_INT_EQ(RCRE_GEN_QUANT_Q8_0, loaded_qt);
    free(raw);

    /* Verify decoded weights match within Q8_0 error bound */
    float max_diff = 0.0f;
    for (size_t k = 0; k < RCRE_SPATIALVAE_NUM_PARAMS; ++k) {
        const float* d1 = rcre_tensor_f32_data(p1[k]);
        const float* d2 = rcre_tensor_f32_data(p2[k]);
        for (size_t i = 0; i < p1[k]->numel; ++i) {
            float diff = fabsf(d1[i] - d2[i]);
            if (diff > max_diff) max_diff = diff;
        }
    }
    ASSERT_TRUE(max_diff < 0.05f);

    rcre_arena_destroy(scratch);
    rcre_arena_destroy(arena);
}

int main(void) {
    rcre_hal_init();
    test_suite_begin("RCRE TextDiT, SpatialVAE & Mem-RGQ1 Unit Tests");
    TEST_RUN(test_textdit_forward_backward_and_cfg_ddim);
    TEST_RUN(test_spatialvae_and_mem_rgq1_roundtrip);
    return test_suite_report();
}
