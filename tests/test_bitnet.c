/**
 * @file test_bitnet.c
 * @brief Unit & Conformance Tests for RCRE BitNet 1.58-bit Engine
 *
 * Covers:
 *  1. I2_S pack / dequant round-trip & absmean scale across non-128 widths
 *  2. HAL bit-exact integer parity: Scalar vs active SIMD (I2_S & TL1 LUT)
 *  3. BitLinear float parity vs reference & zero-leak RCRE_Arena rewind
 *  4. Multi-threaded bit-identical determinism (NULL / 1 / 2 / 4 / 8 threads)
 *  5. HF uint8 4-row packed ternary repacker parity
 *  6. Full BitNet b1.58 Transformer (SubLN + ReLU^2 + GQA + RoPE) GGUF v3 round-trip
 *  7. Native 1.58-bit STE QAT training loss decrease & finiteness
 */

#include "test_framework.h"
#include "rcre.h"
#include "rcre_llm.h"
#include "hal_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t tbn_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float tbn_rand_f32(uint64_t* s, float lo, float hi) {
    double u = (double)(tbn_rng(s) >> 11) / 9007199254740992.0;
    return lo + (float)u * (hi - lo);
}

static void test_bitnet_i2_s_roundtrip(void) {
    static const size_t widths[] = { 1, 7, 127, 128, 129, 256, 513 };
    uint64_t rng = 0x123456789ABCDEF0ULL;
    const size_t rows = 5;

    for (size_t wi = 0; wi < RCRE_ARRAY_LEN(widths); ++wi) {
        size_t cols = widths[wi];
        size_t numel = rows * cols;
        float* src = (float*)malloc(numel * sizeof(float));
        float* dec = (float*)malloc(numel * sizeof(float));
        size_t ib = rcre_bitnet_i2_s_nbytes(rows, cols);
        uint8_t* packed = (uint8_t*)calloc(1, ib);
        ASSERT_NOT_NULL(src);
        ASSERT_NOT_NULL(dec);
        ASSERT_NOT_NULL(packed);

        double abs_sum = 0.0;
        for (size_t i = 0; i < numel; ++i) {
            src[i] = tbn_rand_f32(&rng, -2.0f, 2.0f);
            abs_sum += (double)fabsf(src[i]);
        }
        float expected_gamma = (float)(abs_sum / (double)numel);

        ASSERT_INT_EQ(RCRE_OK, rcre_quantize_i2_s(src, packed, rows, cols));
        ASSERT_INT_EQ(RCRE_OK, rcre_dequantize_i2_s(packed, dec, rows, cols));

        float got_gamma = 0.0f;
        size_t row_bytes = ((cols + 127U) / 128U) * 32U;
        memcpy(&got_gamma, packed + rows * row_bytes, sizeof(float));
        ASSERT_FLOAT_NEAR(expected_gamma, got_gamma, 1e-6f);

        float inv_g = 1.0f / expected_gamma;
        for (size_t i = 0; i < numel; ++i) {
            int q = (int)lrintf(src[i] * inv_g);
            if (q < -1) q = -1;
            if (q > 1) q = 1;
            float exp_v = (float)q * expected_gamma;
            ASSERT_FLOAT_NEAR(exp_v, dec[i], 1e-6f);
        }

        free(src);
        free(dec);
        free(packed);
    }
}

static void test_bitnet_hal_bit_exact_parity(void) {
    static const size_t shapes[][2] = {
        { 1, 1 }, { 15, 17 }, { 16, 128 }, { 17, 257 }, { 64, 2560 }
    };
    uint64_t rng = 0xCAFEBABE00112233ULL;
    RCRE_Arena* arena = rcre_arena_create(8U * 1024U * 1024U);
    ASSERT_NOT_NULL(arena);

    for (size_t si = 0; si < RCRE_ARRAY_LEN(shapes); ++si) {
        size_t rows = shapes[si][0];
        size_t cols = shapes[si][1];
        rcre_arena_reset(arena);

        float* w_f32 = (float*)malloc(rows * cols * sizeof(float));
        int8_t* x_q  = (int8_t*)malloc(cols);
        float* y_ref = (float*)malloc(rows * sizeof(float));
        float* y_hal = (float*)malloc(rows * sizeof(float));
        size_t ib = rcre_bitnet_i2_s_nbytes(rows, cols);
        uint8_t* w_i2 = (uint8_t*)calloc(1, ib);
        ASSERT_NOT_NULL(w_f32); ASSERT_NOT_NULL(x_q);
        ASSERT_NOT_NULL(y_ref); ASSERT_NOT_NULL(y_hal);
        ASSERT_NOT_NULL(w_i2);

        for (size_t i = 0; i < rows * cols; ++i) {
            w_f32[i] = tbn_rand_f32(&rng, -1.5f, 1.5f);
        }
        /* Include extreme +/-127 activations on last shape to prove 0 int16 overflow */
        int32_t sum_x = 0;
        for (size_t k = 0; k < cols; ++k) {
            if (si + 1 == RCRE_ARRAY_LEN(shapes)) {
                x_q[k] = (tbn_rng(&rng) & 1U) ? 127 : -127;
            } else {
                x_q[k] = (int8_t)((int)(tbn_rng(&rng) % 255U) - 127);
            }
            sum_x += (int32_t)x_q[k];
        }

        ASSERT_INT_EQ(RCRE_OK, rcre_quantize_i2_s(w_f32, w_i2, rows, cols));
        size_t row_bytes = ((cols + 127U) / 128U) * 32U;
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* wp = w_i2 + r * row_bytes;
            int32_t d_sc = rcre_scalar_dot_i2_i8(wp, x_q, cols, sum_x);
            int32_t d_hl = rcre_hal.dot_i2_i8(wp, x_q, cols, sum_x);
            ASSERT_INT_EQ(d_sc, d_hl);
        }

        RCRE_BitNetTL1Weight tl1 = {0};
        ASSERT_INT_EQ(RCRE_OK, rcre_bitnet_pack_tl1_from_i2_s(w_i2, rows, cols, arena, &tl1));
        size_t lut_bytes = tl1.k_pairs_pad * 16U;
        uint8_t* lut_lo = (uint8_t*)rcre_arena_alloc(arena, lut_bytes, 64);
        uint8_t* lut_hi = (uint8_t*)rcre_arena_alloc(arena, lut_bytes, 64);
        ASSERT_NOT_NULL(lut_lo);
        ASSERT_NOT_NULL(lut_hi);
        rcre_bitnet_build_tl1_lut(x_q, cols, tl1.k_pairs_pad, lut_lo, lut_hi);

        rcre_scalar_gemv_tl1_i8(rows, tl1.k_pairs_pad, tl1.data, lut_lo, lut_hi, 1.0f, y_ref);
        rcre_hal.gemv_tl1_i8(rows, tl1.k_pairs_pad, tl1.data, lut_lo, lut_hi, 1.0f, y_hal);
        /* Scale=1.0f makes float outputs exact integers -> memcmp == 0! */
        ASSERT_MEM_EQ(y_ref, y_hal, rows * sizeof(float));

        /* Also cross-check TL1 integer dot against I2_S integer dot row-by-row */
        for (size_t r = 0; r < rows; ++r) {
            int32_t d_i2 = rcre_scalar_dot_i2_i8(w_i2 + r * row_bytes, x_q, cols, sum_x);
            ASSERT_INT_EQ(d_i2, (int32_t)y_hal[r]);
        }

        free(w_f32); free(x_q); free(y_ref); free(y_hal); free(w_i2);
    }
    rcre_arena_destroy(arena);
}

static void test_bitnet_float_parity_and_arena(void) {
    const size_t rows = 47, cols = 319;
    uint64_t rng = 0x55AA112233447788ULL;
    RCRE_Arena* arena = rcre_arena_create(2U * 1024U * 1024U);
    ASSERT_NOT_NULL(arena);

    float* w_f32  = (float*)malloc(rows * cols * sizeof(float));
    float* w_deq  = (float*)malloc(rows * cols * sizeof(float));
    float* x      = (float*)malloc(cols * sizeof(float));
    int8_t* x_q   = (int8_t*)malloc(cols);
    float* y_ref  = (float*)malloc(rows * sizeof(float));
    float* y_i2   = (float*)malloc(rows * sizeof(float));
    float* y_tl1  = (float*)malloc(rows * sizeof(float));
    uint8_t* w_i2 = (uint8_t*)calloc(1, rcre_bitnet_i2_s_nbytes(rows, cols));
    ASSERT_NOT_NULL(w_f32); ASSERT_NOT_NULL(w_deq); ASSERT_NOT_NULL(x);
    ASSERT_NOT_NULL(x_q); ASSERT_NOT_NULL(y_ref); ASSERT_NOT_NULL(y_i2);
    ASSERT_NOT_NULL(y_tl1); ASSERT_NOT_NULL(w_i2);

    for (size_t i = 0; i < rows * cols; ++i) w_f32[i] = tbn_rand_f32(&rng, -1.0f, 1.0f);
    for (size_t k = 0; k < cols; ++k) x[k] = tbn_rand_f32(&rng, -3.0f, 3.0f);

    ASSERT_INT_EQ(RCRE_OK, rcre_quantize_i2_s(w_f32, w_i2, rows, cols));
    ASSERT_INT_EQ(RCRE_OK, rcre_dequantize_i2_s(w_i2, w_deq, rows, cols));

    RCRE_BitNetTL1Weight tl1 = {0};
    ASSERT_INT_EQ(RCRE_OK, rcre_bitnet_pack_tl1_from_f32(w_f32, rows, cols, arena, &tl1));

    float x_scale = 0.0f;
    rcre_quantize_act_i8(x, x_q, cols, &x_scale, nullptr);
    for (size_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (size_t k = 0; k < cols; ++k) {
            acc += (double)w_deq[r * cols + k] * ((double)x_q[k] * (double)x_scale);
        }
        y_ref[r] = (float)acc;
    }

    size_t saved_off = arena->offset;
    rcre_bitnet_gemv_i2_s(w_i2, x, y_i2, rows, cols, arena, nullptr);
    ASSERT_UINT_EQ(saved_off, arena->offset);

    rcre_bitnet_gemv_tl1(&tl1, x, y_tl1, arena, nullptr);
    ASSERT_UINT_EQ(saved_off, arena->offset);

    ASSERT_FLOAT_ARRAY_NEAR(y_ref, y_i2, rows, 1e-4f);
    ASSERT_FLOAT_ARRAY_NEAR(y_ref, y_tl1, rows, 1e-4f);
    ASSERT_MEM_EQ(y_i2, y_tl1, rows * sizeof(float));

    free(w_f32); free(w_deq); free(x); free(x_q);
    free(y_ref); free(y_i2); free(y_tl1); free(w_i2);
    rcre_arena_destroy(arena);
}

static void test_bitnet_mt_determinism(void) {
    const size_t rows = 256, cols = 640;
    uint64_t rng = 0xDEADBEEF11223344ULL;
    RCRE_Arena* arena = rcre_arena_create(2U * 1024U * 1024U);
    ASSERT_NOT_NULL(arena);

    float* w_f32  = (float*)malloc(rows * cols * sizeof(float));
    float* x      = (float*)malloc(cols * sizeof(float));
    uint8_t* w_i2 = (uint8_t*)calloc(1, rcre_bitnet_i2_s_nbytes(rows, cols));
    float* y_i2_0 = (float*)malloc(rows * sizeof(float));
    float* y_i2_p = (float*)malloc(rows * sizeof(float));
    float* y_t1_0 = (float*)malloc(rows * sizeof(float));
    float* y_t1_p = (float*)malloc(rows * sizeof(float));
    ASSERT_NOT_NULL(w_f32); ASSERT_NOT_NULL(x); ASSERT_NOT_NULL(w_i2);
    ASSERT_NOT_NULL(y_i2_0); ASSERT_NOT_NULL(y_i2_p);
    ASSERT_NOT_NULL(y_t1_0); ASSERT_NOT_NULL(y_t1_p);

    for (size_t i = 0; i < rows * cols; ++i) w_f32[i] = tbn_rand_f32(&rng, -1.0f, 1.0f);
    for (size_t k = 0; k < cols; ++k) x[k] = tbn_rand_f32(&rng, -2.0f, 2.0f);
    ASSERT_INT_EQ(RCRE_OK, rcre_quantize_i2_s(w_f32, w_i2, rows, cols));
    RCRE_BitNetTL1Weight tl1 = {0};
    ASSERT_INT_EQ(RCRE_OK, rcre_bitnet_pack_tl1_from_i2_s(w_i2, rows, cols, arena, &tl1));

    rcre_bitnet_gemv_i2_s(w_i2, x, y_i2_0, rows, cols, arena, nullptr);
    rcre_bitnet_gemv_tl1(&tl1, x, y_t1_0, arena, nullptr);

    static const size_t tcounts[] = { 1, 2, 4, 8 };
    for (size_t i = 0; i < RCRE_ARRAY_LEN(tcounts); ++i) {
        RCRE_ThreadPool* pool = rcre_threadpool_create(tcounts[i]);
        ASSERT_NOT_NULL(pool);
        rcre_bitnet_gemv_i2_s(w_i2, x, y_i2_p, rows, cols, arena, pool);
        rcre_bitnet_gemv_tl1(&tl1, x, y_t1_p, arena, pool);
        ASSERT_MEM_EQ(y_i2_0, y_i2_p, rows * sizeof(float));
        ASSERT_MEM_EQ(y_t1_0, y_t1_p, rows * sizeof(float));
        rcre_threadpool_destroy(pool);
    }

    free(w_f32); free(x); free(w_i2);
    free(y_i2_0); free(y_i2_p); free(y_t1_0); free(y_t1_p);
    rcre_arena_destroy(arena);
}

static void test_bitnet_hf_u8_unpack(void) {
    const size_t packed_rows = 8; /* out_features = 32 */
    const size_t rows = packed_rows * 4U;
    const size_t cols = 130;
    const float w_scale = 0.25f;
    uint64_t rng = 0x0F1E2D3C4B5A6978ULL;
    RCRE_Arena* arena = rcre_arena_create(1024U * 1024U);
    ASSERT_NOT_NULL(arena);

    uint8_t* hf_u8 = (uint8_t*)calloc(packed_rows * cols, 1);
    int8_t*  w_ref = (int8_t*)calloc(rows * cols, 1);
    float*   x     = (float*)malloc(cols * sizeof(float));
    int8_t*  x_q   = (int8_t*)malloc(cols);
    float*   y_ref = (float*)malloc(rows * sizeof(float));
    float*   y_got = (float*)malloc(rows * sizeof(float));
    ASSERT_NOT_NULL(hf_u8); ASSERT_NOT_NULL(w_ref); ASSERT_NOT_NULL(x);
    ASSERT_NOT_NULL(x_q); ASSERT_NOT_NULL(y_ref); ASSERT_NOT_NULL(y_got);

    for (size_t pr = 0; pr < packed_rows; ++pr) {
        for (size_t c = 0; c < cols; ++c) {
            uint8_t byte = 0;
            for (size_t g = 0; g < 4U; ++g) {
                uint8_t code = (uint8_t)(tbn_rng(&rng) % 3U); /* 0,1,2 -> -1,0,+1 */
                byte |= (uint8_t)(code << (g * 2U));
                size_t r = pr + g * packed_rows;
                w_ref[r * cols + c] = (int8_t)((int)code - 1);
            }
            hf_u8[pr * cols + c] = byte;
        }
    }
    for (size_t c = 0; c < cols; ++c) x[c] = tbn_rand_f32(&rng, -1.0f, 1.0f);

    float xs = 0.0f;
    rcre_quantize_act_i8(x, x_q, cols, &xs, nullptr);
    for (size_t r = 0; r < rows; ++r) {
        int32_t acc = 0;
        for (size_t c = 0; c < cols; ++c) acc += (int32_t)w_ref[r * cols + c] * (int32_t)x_q[c];
        y_ref[r] = (float)acc * (w_scale * xs);
    }

    RCRE_BitNetTL1Weight tl1 = {0};
    ASSERT_INT_EQ(RCRE_OK, rcre_bitnet_pack_tl1_from_hf_u8(hf_u8, packed_rows, cols, w_scale, arena, &tl1));
    rcre_bitnet_gemv_tl1(&tl1, x, y_got, arena, nullptr);
    ASSERT_FLOAT_ARRAY_NEAR(y_ref, y_got, rows, 1e-5f);

    free(hf_u8); free(w_ref); free(x); free(x_q); free(y_ref); free(y_got);
    rcre_arena_destroy(arena);
}

static void test_bitnet_gguf_roundtrip(void) {
    RCRE_LlamaConfig cfg = {
        .vocab_size  = 64,
        .dim         = 32,
        .hidden_dim  = 64,
        .n_layers    = 2,
        .n_heads     = 4,
        .n_kv_heads  = 2,
        .max_seq_len = 32,
        .rms_eps     = 1e-5f,
        .rope_theta  = 500000.0f,
        .use_subln   = true,
        .use_relu2   = true
    };
    RCRE_LlamaModel* m1 = rcre_llama_create(cfg, RCRE_LLM_W_I2_S, 42ULL);
    ASSERT_NOT_NULL(m1);
    RCRE_LlamaState* s1 = rcre_llama_state_create(&cfg);
    ASSERT_NOT_NULL(s1);

    int32_t prompt[4] = { 1, 5, 9, 13 };
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_INT_EQ(RCRE_OK, rcre_llama_forward_token(m1, s1, prompt[i], i));
    }

    const char* path = "/tmp/rcre_test_bitnet.gguf";
    RCRE_GGUFWriteKV kvs[8] = {
        { .key = "general.architecture", .str_val = "bitnet-b1.58", .is_str = true },
        { .key = "bitnet-b1.58.embedding_length", .u32_val = (uint32_t)cfg.dim },
        { .key = "bitnet-b1.58.feed_forward_length", .u32_val = (uint32_t)cfg.hidden_dim },
        { .key = "bitnet-b1.58.block_count", .u32_val = (uint32_t)cfg.n_layers },
        { .key = "bitnet-b1.58.attention.head_count", .u32_val = (uint32_t)cfg.n_heads },
        { .key = "bitnet-b1.58.attention.head_count_kv", .u32_val = (uint32_t)cfg.n_kv_heads },
        { .key = "bitnet-b1.58.vocab_size", .u32_val = (uint32_t)cfg.vocab_size },
        { .key = "bitnet-b1.58.context_length", .u32_val = (uint32_t)cfg.max_seq_len }
    };

    /* 3 global tensors + 11 per layer = 25 tensors */
    RCRE_GGUFWriteTensor ts[25];
    char names[25][64];
    size_t idx = 0;
    size_t kv_dim = (cfg.dim / cfg.n_heads) * cfg.n_kv_heads;
    size_t head_bytes = cfg.vocab_size * ((cfg.dim + 31U) / 32U) * sizeof(RCRE_BlockQ8_0);

    ts[idx] = (RCRE_GGUFWriteTensor){ "token_embd.weight", RCRE_QTYPE_F32, 2, { cfg.dim, cfg.vocab_size, 0, 0 },
                                      m1->tok_emb, cfg.vocab_size * cfg.dim * sizeof(float) };
    idx++;
    ts[idx] = (RCRE_GGUFWriteTensor){ "output_norm.weight", RCRE_QTYPE_F32, 1, { cfg.dim, 0, 0, 0 },
                                      m1->rms_final, cfg.dim * sizeof(float) };
    idx++;
    ts[idx] = (RCRE_GGUFWriteTensor){ "output.weight", RCRE_QTYPE_Q8_0, 2, { cfg.dim, cfg.vocab_size, 0, 0 },
                                      m1->lm_head, head_bytes };
    idx++;

    for (size_t l = 0; l < cfg.n_layers; ++l) {
        const RCRE_LlamaLayerWeights* lw = &m1->layers[l];
        snprintf(names[idx], 64, "blk.%zu.attn_norm.weight", l);
        ts[idx] = (RCRE_GGUFWriteTensor){ names[idx], RCRE_QTYPE_F32, 1, { cfg.dim }, lw->rms_att, cfg.dim * sizeof(float) }; idx++;
        snprintf(names[idx], 64, "blk.%zu.ffn_norm.weight", l);
        ts[idx] = (RCRE_GGUFWriteTensor){ names[idx], RCRE_QTYPE_F32, 1, { cfg.dim }, lw->rms_ffn, cfg.dim * sizeof(float) }; idx++;
        snprintf(names[idx], 64, "blk.%zu.attn_sub_norm.weight", l);
        ts[idx] = (RCRE_GGUFWriteTensor){ names[idx], RCRE_QTYPE_F32, 1, { cfg.dim }, lw->rms_attn_sub, cfg.dim * sizeof(float) }; idx++;
        snprintf(names[idx], 64, "blk.%zu.ffn_sub_norm.weight", l);
        ts[idx] = (RCRE_GGUFWriteTensor){ names[idx], RCRE_QTYPE_F32, 1, { cfg.hidden_dim }, lw->rms_ffn_sub, cfg.hidden_dim * sizeof(float) }; idx++;

        const char* suf[7] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                               "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" };
        const void* ptr[7] = { lw->wq, lw->wk, lw->wv, lw->wo, lw->w_gate, lw->w_up, lw->w_down };
        size_t dims_r[7] = { cfg.dim, kv_dim, kv_dim, cfg.dim, cfg.hidden_dim, cfg.hidden_dim, cfg.dim };
        size_t dims_c[7] = { cfg.dim, cfg.dim, cfg.dim, cfg.dim, cfg.dim, cfg.dim, cfg.hidden_dim };
        for (int p = 0; p < 7; ++p) {
            snprintf(names[idx], 64, "blk.%zu.%s", l, suf[p]);
            ts[idx] = (RCRE_GGUFWriteTensor){ names[idx], RCRE_QTYPE_I2_S, 2,
                                              { dims_c[p], dims_r[p], 0, 0 },
                                              ptr[p], rcre_bitnet_i2_s_nbytes(dims_r[p], dims_c[p]) };
            idx++;
        }
    }

    ASSERT_INT_EQ(RCRE_OK, rcre_gguf_save_v3(path, kvs, 8, ts, idx));

    int err = 0;
    RCRE_LlamaModel* m2 = rcre_llama_load_gguf(path, &err);
    ASSERT_INT_EQ(RCRE_OK, err);
    ASSERT_NOT_NULL(m2);
    ASSERT_TRUE(m2->cfg.use_subln);
    ASSERT_TRUE(m2->cfg.use_relu2);

    RCRE_LlamaState* s2 = rcre_llama_state_create(&m2->cfg);
    ASSERT_NOT_NULL(s2);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_INT_EQ(RCRE_OK, rcre_llama_forward_token(m2, s2, prompt[i], i));
    }
    ASSERT_FLOAT_ARRAY_NEAR(s1->logits, s2->logits, cfg.vocab_size, 1e-5f);

    RCRE_Sampler* smp = rcre_sampler_create(cfg.vocab_size, (RCRE_SamplerConfig){ .temperature = 0.0f });
    ASSERT_NOT_NULL(smp);
    int32_t out_toks[4] = {0};
    size_t gen_n = 0;
    ASSERT_INT_EQ(RCRE_OK, rcre_llama_generate(m2, s2, smp, prompt, 4, out_toks, 4, &gen_n));
    ASSERT_UINT_EQ(4U, gen_n);

    rcre_sampler_free(smp);
    rcre_llama_state_free(s1);
    rcre_llama_state_free(s2);
    rcre_llama_free(m1);
    rcre_llama_free(m2);
    remove(path);
}

static void test_bitnet_qat_convergence(void) {
    RCRE_LlamaConfig cfg = {
        .vocab_size  = 32,
        .dim         = 24,
        .hidden_dim  = 48,
        .n_layers    = 2,
        .n_heads     = 4,
        .n_kv_heads  = 2,
        .max_seq_len = 16,
        .rms_eps     = 1e-5f,
        .rope_theta  = 10000.0f,
        .use_subln   = true,
        .use_relu2   = true
    };
    RCRE_LlamaModel* m = rcre_llama_create(cfg, RCRE_LLM_W_F32, 7ULL);
    ASSERT_NOT_NULL(m);

    int32_t seq[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    float first_loss = rcre_bitnet_qat_step_f32(m, seq, 8, 0.05f);
    ASSERT_TRUE(isfinite(first_loss) && first_loss > 0.0f);
    float last_loss = first_loss;
    for (int step = 0; step < 39; ++step) {
        last_loss = rcre_bitnet_qat_step_f32(m, seq, 8, 0.05f);
        ASSERT_TRUE(isfinite(last_loss));
    }
    ASSERT_TRUE(last_loss < first_loss * 0.7f);
    rcre_llama_free(m);
}

static void test_bitnet_rope_neox_and_q8_fast(void) {
    /* 1. Verify rcre_llm_rope_neox preserves vector norm and applies half-split rotation */
    float q[8] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
    float k[8] = { 0.5f, -1.0f, 1.5f, -2.0f, 2.5f, -3.0f, 3.5f, -4.0f };
    float norm_q0 = 0.0f, norm_k0 = 0.0f;
    for (int i = 0; i < 8; ++i) { norm_q0 += q[i] * q[i]; norm_k0 += k[i] * k[i]; }
    rcre_llm_rope_neox(q, k, 1, 1, 8, 7, 500000.0f);
    float norm_q1 = 0.0f, norm_k1 = 0.0f;
    for (int i = 0; i < 8; ++i) { norm_q1 += q[i] * q[i]; norm_k1 += k[i] * k[i]; }
    ASSERT_FLOAT_NEAR(norm_q0, norm_q1, 1e-4f);
    ASSERT_FLOAT_NEAR(norm_k0, norm_k1, 1e-4f);
    /* Verify half-split index (0, 4) rotates together at freq=1 */
    float c = cosf(7.0f), s = sinf(7.0f);
    ASSERT_FLOAT_NEAR(1.0f * c - 5.0f * s, q[0], 1e-5f);
    ASSERT_FLOAT_NEAR(1.0f * s + 5.0f * c, q[4], 1e-5f);

    /* 2. Verify rcre_llm_gemv_q8_0_fast matches rcre_llm_gemv_quant(Q8_0) closely */
    const size_t R = 512, C = 256;
    uint64_t rng = 0x1122334455667788ULL;
    float* w_f32 = (float*)malloc(R * C * sizeof(float));
    float* x     = (float*)malloc(C * sizeof(float));
    float* y_ref = (float*)malloc(R * sizeof(float));
    float* y_fst = (float*)malloc(R * sizeof(float));
    size_t rb = (C / 32U) * sizeof(RCRE_BlockQ8_0);
    uint8_t* w_q8 = (uint8_t*)malloc(R * rb);
    RCRE_Arena* scratch = rcre_arena_create(64U * 1024U);
    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    ASSERT_NOT_NULL(w_f32); ASSERT_NOT_NULL(x); ASSERT_NOT_NULL(y_ref);
    ASSERT_NOT_NULL(y_fst); ASSERT_NOT_NULL(w_q8); ASSERT_NOT_NULL(scratch);
    for (size_t i = 0; i < R * C; ++i) w_f32[i] = tbn_rand_f32(&rng, -1.0f, 1.0f);
    for (size_t i = 0; i < C; ++i) x[i] = tbn_rand_f32(&rng, -1.0f, 1.0f);
    for (size_t r = 0; r < R; ++r) rcre_quantize_q8_0(w_f32 + r * C, w_q8 + r * rb, C);

    rcre_llm_gemv_quant(RCRE_LLM_W_Q8_0, w_q8, x, y_ref, R, C, nullptr);
    size_t off0 = scratch->offset;
    rcre_llm_gemv_q8_0_fast(w_q8, x, y_fst, R, C, scratch, pool);
    ASSERT_UINT_EQ(off0, scratch->offset);
    /* Q8 activation quantization introduces small bounded error (~<0.05 relative) */
    for (size_t r = 0; r < R; ++r) {
        ASSERT_FLOAT_NEAR(y_ref[r], y_fst[r], 0.15f);
    }

    rcre_threadpool_destroy(pool);
    rcre_arena_destroy(scratch);
    free(w_f32); free(x); free(y_ref); free(y_fst); free(w_q8);
}

int main(void) {
    rcre_hal_init();
    test_suite_begin("RCRE BitNet 1.58-bit Engine Suite");
    TEST_RUN(test_bitnet_i2_s_roundtrip);
    TEST_RUN(test_bitnet_hal_bit_exact_parity);
    TEST_RUN(test_bitnet_float_parity_and_arena);
    TEST_RUN(test_bitnet_mt_determinism);
    TEST_RUN(test_bitnet_hf_u8_unpack);
    TEST_RUN(test_bitnet_gguf_roundtrip);
    TEST_RUN(test_bitnet_qat_convergence);
    TEST_RUN(test_bitnet_rope_neox_and_q8_fast);
    return test_suite_report();
}
