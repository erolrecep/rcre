/**
 * @file test_transformer_kv_cache.c
 * @brief Numerical Equivalence Verification for KV-Cache (F32/F16/Q8,
 *        SIMD Decode & Batched Prefill) vs Full Sequence Attention (ISO C23)
 */

#include "rcre.h"
#include "test_framework.h"

static RCRE_GPTConfig make_test_cfg(void) {
    RCRE_GPTConfig cfg = {
        .vocab_size = 65,
        .seq_len = 32,
        .embed_dim = 64,
        .num_heads = 4,
        .head_dim = 16,
        .num_layers = 2,
        .mlp_dim = 256
    };
    return cfg;
}

static void test_kv_cache_equivalence(void) {
    RCRE_GPTConfig cfg = make_test_cfg();
    uint64_t seed = 42ULL;
    RCRE_GPTModel *model = rcre_gpt_create(cfg, nullptr);
    ASSERT_NOT_NULL(model);
    rcre_gpt_init_weights(model, &seed);

    int T_test = 8;
    int test_tokens[8] = {10, 25, 4, 32, 18, 55, 62, 1};

    RCRE_GPTActs *acts = rcre_gpt_acts_create(cfg, 1, T_test, nullptr);
    ASSERT_NOT_NULL(acts);
    rcre_gpt_forward(model, acts, test_tokens, nullptr, 1, T_test);

    RCRE_KVCache *cache = rcre_kv_cache_create(cfg, nullptr);
    ASSERT_NOT_NULL(cache);
    ASSERT_INT_EQ((int)RCRE_KV_F32, (int)cache->dtype);

    float *kv_logits = (float*)malloc(sizeof(float) * (size_t)cfg.vocab_size);
    ASSERT_NOT_NULL(kv_logits);

    float max_diff = 0.0f;
    for (int t = 0; t < T_test; t++) {
        ASSERT_TRUE(rcre_gpt_forward_token(model, cache, test_tokens[t], t, kv_logits));
        const float *full_logits = acts->logits + t * cfg.vocab_size;
        for (int v = 0; v < cfg.vocab_size; v++) {
            float diff = fabsf(kv_logits[v] - full_logits[v]);
            if (diff > max_diff) max_diff = diff;
            ASSERT_FLOAT_NEAR(full_logits[v], kv_logits[v], 1e-4f);
        }
    }
    ASSERT_TRUE(max_diff < 1e-4f);

    rcre_kv_cache_reset(cache);
    ASSERT_INT_EQ(0, cache->current_pos);

    free(kv_logits);
    rcre_kv_cache_free(cache);
    rcre_gpt_acts_free(acts);
    rcre_gpt_free(model);
}

static void test_kv_cache_arena_resident(void) {
    RCRE_Arena *arena = rcre_arena_create(8 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    RCRE_GPTConfig cfg = {
        .vocab_size = 32,
        .seq_len = 16,
        .embed_dim = 32,
        .num_heads = 2,
        .head_dim = 16,
        .num_layers = 1,
        .mlp_dim = 64
    };

    uint64_t seed = 999ULL;
    RCRE_GPTModel *model = rcre_gpt_create(cfg, arena);
    ASSERT_NOT_NULL(model);
    rcre_gpt_init_weights(model, &seed);

    RCRE_KVCache *cache = rcre_kv_cache_create(cfg, arena);
    ASSERT_NOT_NULL(cache);

    float logits[32];
    ASSERT_TRUE(rcre_gpt_forward_token(model, cache, 5, 0, logits));

    rcre_arena_destroy(arena);
}

static void test_kv_cache_f16_and_q8_accuracy(void) {
    RCRE_GPTConfig cfg = make_test_cfg();
    uint64_t seed = 1337ULL;
    RCRE_GPTModel *model = rcre_gpt_create(cfg, nullptr);
    ASSERT_NOT_NULL(model);
    rcre_gpt_init_weights(model, &seed);

    RCRE_KVCache *c_f32 = rcre_kv_cache_create_ex(cfg, RCRE_KV_F32, nullptr);
    RCRE_KVCache *c_f16 = rcre_kv_cache_create_ex(cfg, RCRE_KV_F16, nullptr);
    RCRE_KVCache *c_q8  = rcre_kv_cache_create_ex(cfg, RCRE_KV_Q8,  nullptr);
    ASSERT_NOT_NULL(c_f32);
    ASSERT_NOT_NULL(c_f16);
    ASSERT_NOT_NULL(c_q8);

    /* Reject invalid dtype */
    ASSERT_NULL(rcre_kv_cache_create_ex(cfg, (RCRE_KVDType)99, nullptr));

    /* Storage compression checks */
    ASSERT_TRUE(c_f16->storage_bytes * 2 == c_f32->storage_bytes);
    ASSERT_TRUE(c_q8->storage_bytes * 3 < c_f32->storage_bytes);
    ASSERT_NULL(c_f16->k);
    ASSERT_NULL(c_q8->v);
    ASSERT_NOT_NULL(c_q8->k_scales);
    ASSERT_NOT_NULL(c_q8->v_scales);

    /* Mismatched model/cache geometry rejected */
    RCRE_GPTConfig other_cfg = cfg;
    other_cfg.num_layers = 1;
    RCRE_KVCache *c_bad = rcre_kv_cache_create_ex(other_cfg, RCRE_KV_F16, nullptr);
    ASSERT_NOT_NULL(c_bad);

    int tokens[12] = {3, 17, 42, 9, 51, 22, 6, 33, 60, 14, 28, 7};
    float *l_f32 = (float*)malloc(sizeof(float) * (size_t)cfg.vocab_size);
    float *l_f16 = (float*)malloc(sizeof(float) * (size_t)cfg.vocab_size);
    float *l_q8  = (float*)malloc(sizeof(float) * (size_t)cfg.vocab_size);
    ASSERT_NOT_NULL(l_f32);
    ASSERT_NOT_NULL(l_f16);
    ASSERT_NOT_NULL(l_q8);

    ASSERT_FALSE(rcre_gpt_forward_token(model, c_bad, 3, 0, l_f16));

    float max_f16 = 0.0f, max_q8 = 0.0f;
    for (int t = 0; t < 12; t++) {
        ASSERT_TRUE(rcre_gpt_forward_token(model, c_f32, tokens[t], t, l_f32));
        ASSERT_TRUE(rcre_gpt_forward_token(model, c_f16, tokens[t], t, l_f16));
        ASSERT_TRUE(rcre_gpt_forward_token(model, c_q8,  tokens[t], t, l_q8));
        for (int v = 0; v < cfg.vocab_size; v++) {
            float df16 = fabsf(l_f16[v] - l_f32[v]);
            float dq8  = fabsf(l_q8[v]  - l_f32[v]);
            if (df16 > max_f16) max_f16 = df16;
            if (dq8  > max_q8)  max_q8  = dq8;
        }
    }
    ASSERT_TRUE(max_f16 < 1e-2f);
    ASSERT_TRUE(max_q8  < 5e-2f);

    /* Arena-resident Q8 check */
    RCRE_Arena *arena = rcre_arena_create(4 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);
    RCRE_KVCache *ca_q8 = rcre_kv_cache_create_ex(cfg, RCRE_KV_Q8, arena);
    ASSERT_NOT_NULL(ca_q8);
    ASSERT_TRUE(rcre_gpt_forward_token(model, ca_q8, 5, 0, l_q8));
    rcre_arena_destroy(arena);

    free(l_f32);
    free(l_f16);
    free(l_q8);
    rcre_kv_cache_free(c_bad);
    rcre_kv_cache_free(c_f32);
    rcre_kv_cache_free(c_f16);
    rcre_kv_cache_free(c_q8);
    rcre_gpt_free(model);
}

static void test_kv_cache_batched_prefill_and_decode(void) {
    RCRE_GPTConfig cfg = make_test_cfg();
    uint64_t seed = 2026ULL;
    RCRE_GPTModel *model = rcre_gpt_create(cfg, nullptr);
    ASSERT_NOT_NULL(model);
    rcre_gpt_init_weights(model, &seed);

    enum { T_TOTAL = 20, T_CHUNK1 = 7, T_PREFILL = 14 };
    int tokens[T_TOTAL];
    for (int i = 0; i < T_TOTAL; i++) tokens[i] = (i * 11 + 5) % cfg.vocab_size;

    RCRE_GPTActs *acts = rcre_gpt_acts_create(cfg, 1, T_TOTAL, nullptr);
    ASSERT_NOT_NULL(acts);
    rcre_gpt_forward(model, acts, tokens, nullptr, 1, T_TOTAL);

    const RCRE_KVDType dtypes[3] = { RCRE_KV_F32, RCRE_KV_F16, RCRE_KV_Q8 };
    const float tols[3] = { 1e-4f, 1e-2f, 5e-2f };
    float *logits = (float*)malloc(sizeof(float) * (size_t)cfg.vocab_size);
    ASSERT_NOT_NULL(logits);

    for (int di = 0; di < 3; di++) {
        /* 1. Full prefill [0..T_PREFILL) + decode [T_PREFILL..T_TOTAL) */
        RCRE_KVCache *cache = rcre_kv_cache_create_ex(cfg, dtypes[di], nullptr);
        ASSERT_NOT_NULL(cache);
        ASSERT_TRUE(rcre_gpt_forward_tokens(model, cache, tokens, T_PREFILL, 0, logits));
        ASSERT_INT_EQ(T_PREFILL, cache->current_pos);

        const float *ref_last = acts->logits + (T_PREFILL - 1) * cfg.vocab_size;
        for (int v = 0; v < cfg.vocab_size; v++) {
            ASSERT_FLOAT_NEAR(ref_last[v], logits[v], tols[di]);
        }
        for (int t = T_PREFILL; t < T_TOTAL; t++) {
            ASSERT_TRUE(rcre_gpt_forward_token(model, cache, tokens[t], t, logits));
            const float *ref = acts->logits + t * cfg.vocab_size;
            for (int v = 0; v < cfg.vocab_size; v++) {
                ASSERT_FLOAT_NEAR(ref[v], logits[v], tols[di]);
            }
        }

        /* 2. Chunked prefill (NULL logits on first chunk) + decode */
        rcre_kv_cache_reset(cache);
        ASSERT_TRUE(rcre_gpt_forward_tokens(model, cache, tokens, T_CHUNK1, 0, nullptr));
        ASSERT_INT_EQ(T_CHUNK1, cache->current_pos);
        ASSERT_TRUE(rcre_gpt_forward_tokens(model, cache, tokens + T_CHUNK1,
                                            T_PREFILL - T_CHUNK1, T_CHUNK1, logits));
        for (int v = 0; v < cfg.vocab_size; v++) {
            ASSERT_FLOAT_NEAR(ref_last[v], logits[v], tols[di]);
        }
        ASSERT_TRUE(rcre_gpt_forward_token(model, cache, tokens[T_PREFILL], T_PREFILL, logits));
        const float *ref_next = acts->logits + T_PREFILL * cfg.vocab_size;
        for (int v = 0; v < cfg.vocab_size; v++) {
            ASSERT_FLOAT_NEAR(ref_next[v], logits[v], tols[di]);
        }

        /* 3. Bounds / error rejection */
        ASSERT_FALSE(rcre_gpt_forward_tokens(model, cache, tokens, 0, 0, logits));
        ASSERT_FALSE(rcre_gpt_forward_tokens(model, cache, tokens, 8, cfg.seq_len - 4, logits));

        rcre_kv_cache_free(cache);
    }

    free(logits);
    rcre_gpt_acts_free(acts);
    rcre_gpt_free(model);
}

int main(void) {
    test_suite_begin("RCRE Key-Value (KV) Cache (F32/F16/Q8, SIMD Decode & Batched Prefill)");
    TEST_RUN(test_kv_cache_equivalence);
    TEST_RUN(test_kv_cache_arena_resident);
    TEST_RUN(test_kv_cache_f16_and_q8_accuracy);
    TEST_RUN(test_kv_cache_batched_prefill_and_decode);
    return test_suite_report();
}
