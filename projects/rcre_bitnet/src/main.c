/**
 * @file main.c
 * @brief Turnkey RCRE BitNet 1.58-bit CLI (Demo, QAT, Bench, CPU/Metal Inference & E2E Bench)
 */

#include "rcre.h"
#include "rcre_llm.h"
#include "bitnet_loader.h"
#include "bitnet_tokenizer.h"
#include "bitnet_metal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double main_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void print_usage(const char* prog) {
    printf("Usage: %s [mode]\n"
           "  --demo                 Synthetic BitNet b1.58 parity + decode demo\n"
           "  --train-qat            Train tiny native 1.58-bit BitNet model with STE QAT in C23\n"
           "  --bench                Benchmark 30-layer BitNet-b1.58-2B-4T projections (I2_S vs TL1)\n"
           "  --bench-e2e            Head-to-head CPU (TL1+F16 KV) vs Metal GPU benchmark + logit parity\n"
           "  --model-dir <dir>      Load HF BitNet SafeTensors dir (config.json + model.safetensors + tokenizer.json)\n"
           "  --gguf <file.gguf>     Load I2_S BitNet GGUF model and repack to TL1 (CPU)\n"
           "  --gpu                  Use Apple Metal single-CommandBuffer GPU backend (default on macOS)\n"
           "  --cpu                  Force CPU backend (ARM NEON TL1 + Q8_0 SDOT head + F16 KV)\n"
           "  --chat                 Apply BitNet chat template (User: ...<|eot_id|>Assistant: )\n"
           "  --cli                  Interactive multi-turn chat REPL\n"
           "  --system <text>        Optional system prompt for --chat / --cli\n"
           "  --prompt <text>        Prompt text (default: \"The capital of France is\")\n"
           "  --verify-logits        Print Top-5 next-token IDs, pieces, and logits after prefill\n"
           "  --temp <float>         Sampling temperature (0 = greedy, default: 0.0)\n"
           "  --top-p <float>        Nucleus sampling cutoff (default: 0.9)\n"
           "  --max-tokens <n>       Tokens to generate (default: 32)\n"
           "  --threads <n>          CPU worker thread count (default: auto P-cores)\n",
           prog);
}

static void print_top5_logits(const BitNetTokenizer* tok, const float* logits, size_t vocab) {
    int32_t top_id[5] = {0, 0, 0, 0, 0};
    float   top_val[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    for (size_t i = 0; i < vocab; ++i) {
        float v = logits[i];
        if (v > top_val[4]) {
            int p = 4;
            while (p > 0 && v > top_val[p - 1]) {
                top_val[p] = top_val[p - 1];
                top_id[p]  = top_id[p - 1];
                p--;
            }
            top_val[p] = v;
            top_id[p]  = (int32_t)i;
        }
    }
    printf("Top-5 next-token logits:\n");
    for (int k = 0; k < 5; ++k) {
        char piece[128] = {0};
        if (tok) (void)bitnet_tok_decode_piece(tok, top_id[k], piece, sizeof(piece));
        printf("  #%d id=%6d logit=%8.4f piece=\"", k + 1, top_id[k], top_val[k]);
        for (size_t i = 0; piece[i] != '\0'; ++i) {
            if (piece[i] == '\n') printf("\\n");
            else if (piece[i] == '\r') printf("\\r");
            else if (piece[i] == '\t') printf("\\t");
            else putchar(piece[i]);
        }
        printf("\"\n");
    }
}

static int run_demo(void) {
    printf("============================================================\n");
    printf(" RCRE BitNet 1.58-bit Demo (%s)\n", rcre_hal.backend_name);
    printf("============================================================\n");

    RCRE_LlamaConfig cfg = {
        .vocab_size = 128, .dim = 64, .hidden_dim = 128, .n_layers = 2,
        .n_heads = 4, .n_kv_heads = 2, .max_seq_len = 64,
        .rms_eps = 1e-5f, .rope_theta = 500000.0f, .use_subln = true, .use_relu2 = true
    };
    RCRE_LlamaModel* m = rcre_llama_create(cfg, RCRE_LLM_W_I2_S, 2026ULL);
    RCRE_LlamaState* s = rcre_llama_state_create(&cfg);
    if (!m || !s) return 1;

    RCRE_Arena* arena = rcre_arena_create(4U * 1024U * 1024U);
    RCRE_BitNetTL1Weight tl1 = {0};
    if (rcre_bitnet_pack_tl1_from_i2_s(m->layers[0].w_gate, cfg.hidden_dim, cfg.dim, arena, &tl1) != RCRE_OK) return 1;
    float x[64], y_i2[128], y_t1[128];
    for (size_t i = 0; i < 64; ++i) x[i] = sinf((float)i * 0.3f);
    rcre_bitnet_gemv_i2_s(m->layers[0].w_gate, x, y_i2, cfg.hidden_dim, cfg.dim, arena, nullptr);
    rcre_bitnet_gemv_tl1(&tl1, x, y_t1, arena, nullptr);
    float max_diff = 0.0f;
    for (size_t i = 0; i < 128; ++i) {
        float d = fabsf(y_i2[i] - y_t1[i]);
        if (d > max_diff) max_diff = d;
    }
    printf("  [Parity] I2_S vs TL1 max abs diff : %.3e (0.000e+00 = bit-exact)\n", max_diff);

    RCRE_Sampler* smp = rcre_sampler_create(cfg.vocab_size, (RCRE_SamplerConfig){ .temperature = 0.0f });
    int32_t prompt[4] = { 1, 7, 42, 19 };
    int32_t out_toks[8] = {0};
    size_t gen_n = 0;
    double t0 = main_now_ms();
    int rc = rcre_llama_generate(m, s, smp, prompt, 4, out_toks, 8, &gen_n);
    double ms = main_now_ms() - t0;
    if (rc != RCRE_OK || gen_n != 8) return 1;
    printf("  [Decode] Generated %zu tokens in %.3f ms:", gen_n, ms);
    for (size_t i = 0; i < gen_n; ++i) printf(" %d", out_toks[i]);
    printf("\n  [Arena ] Scratch high-watermark : %zu bytes (0 heap allocs in loop)\n",
           s->scratch->high_watermark);
    printf("============================================================\n");
    rcre_sampler_free(smp);
    rcre_arena_destroy(arena);
    rcre_llama_state_free(s);
    rcre_llama_free(m);
    return (max_diff == 0.0f) ? 0 : 1;
}

static int run_qat(void) {
    printf("============================================================\n");
    printf(" RCRE Native 1.58-bit STE QAT Training Demo\n");
    printf("============================================================\n");
    RCRE_LlamaConfig cfg = {
        .vocab_size = 32, .dim = 32, .hidden_dim = 64, .n_layers = 2,
        .n_heads = 4, .n_kv_heads = 2, .max_seq_len = 16,
        .rms_eps = 1e-5f, .rope_theta = 10000.0f, .use_subln = true, .use_relu2 = true
    };
    RCRE_LlamaModel* m = rcre_llama_create(cfg, RCRE_LLM_W_F32, 1337ULL);
    if (!m) return 1;
    int32_t seq[10] = { 1, 4, 2, 7, 3, 9, 4, 1, 5, 8 };
    double t0 = main_now_ms();
    float l0 = 0.0f, l_last = 0.0f;
    for (int step = 0; step < 60; ++step) {
        float loss = rcre_bitnet_qat_step_f32(m, seq, 10, 0.06f);
        if (step == 0) l0 = loss;
        l_last = loss;
        if (step == 0 || step == 19 || step == 39 || step == 59) {
            printf("  step %2d | W1.58A8 STE CE loss = %.4f\n", step, loss);
        }
    }
    double ms = main_now_ms() - t0;
    printf("  Finished 60 QAT steps in %.1f ms (loss %.4f -> %.4f, %.1f%% drop)\n",
           ms, l0, l_last, (1.0f - l_last / l0) * 100.0f);
    printf("============================================================\n");
    rcre_llama_free(m);
    return (l_last < l0 * 0.6f) ? 0 : 1;
}

static int run_bench(size_t threads) {
    RCRE_CpuTopology topo = rcre_cpu_get_topology();
    if (threads == 0) {
        threads = topo.perf_cores > 0 ? topo.perf_cores : (topo.logical_cores > 0 ? topo.logical_cores : 4U);
        if (threads > 8U) threads = 8U;
    }
    RCRE_ThreadPool* pool = rcre_threadpool_create(threads);
    RCRE_Arena* arena = rcre_arena_create(64U * 1024U * 1024U);
    if (!arena) return 1;
    static const struct { const char* name; size_t r, c; int mult; } projs[4] = {
        { "Q/O     2560x2560", 2560, 2560, 2 },
        { "K/V      640x2560",  640, 2560, 2 },
        { "Gate/Up 6912x2560", 6912, 2560, 2 },
        { "Down    2560x6912", 2560, 6912, 1 }
    };
    printf("============================================================\n");
    printf(" BitNet-b1.58-2B-4T 30-Layer Projection Bench (%zu threads)\n", threads);
    printf(" HAL Backend: %s\n", rcre_hal.backend_name);
    printf("============================================================\n");
    double tot_i2 = 0.0, tot_tl1 = 0.0;
    size_t total_body_bytes = 0;
    for (int i = 0; i < 4; ++i) {
        size_t R = projs[i].r, C = projs[i].c;
        rcre_arena_reset(arena);
        float* w = (float*)calloc(R * C, sizeof(float));
        float* x = (float*)calloc(C, sizeof(float));
        float* y = (float*)calloc(R, sizeof(float));
        uint8_t* w_i2 = (uint8_t*)calloc(1, rcre_bitnet_i2_s_nbytes(R, C));
        if (!w || !x || !y || !w_i2) return 1;
        for (size_t k = 0; k < R * C; ++k) w[k] = (float)((int)(k % 3) - 1) * 0.1f;
        for (size_t k = 0; k < C; ++k) x[k] = sinf((float)k * 0.05f);
        (void)rcre_quantize_i2_s(w, w_i2, R, C);
        RCRE_BitNetTL1Weight tl1 = {0};
        (void)rcre_bitnet_pack_tl1_from_i2_s(w_i2, R, C, arena, &tl1);
        total_body_bytes += (size_t)projs[i].mult * 30U * (tl1.rows_pad * (tl1.k_pairs_pad / 2U));
        rcre_bitnet_gemv_i2_s(w_i2, x, y, R, C, arena, pool);
        double t0 = main_now_ms();
        for (int it = 0; it < 20; ++it) rcre_bitnet_gemv_i2_s(w_i2, x, y, R, C, arena, pool);
        double ms_i2 = (main_now_ms() - t0) / 20.0;
        rcre_bitnet_gemv_tl1(&tl1, x, y, arena, pool);
        t0 = main_now_ms();
        for (int it = 0; it < 20; ++it) rcre_bitnet_gemv_tl1(&tl1, x, y, arena, pool);
        double ms_t1 = (main_now_ms() - t0) / 20.0;
        printf("  %-18s | I2_S-MT: %6.3f ms | TL1-MT: %6.3f ms\n", projs[i].name, ms_i2, ms_t1);
        tot_i2  += (double)projs[i].mult * 30.0 * ms_i2;
        tot_tl1 += (double)projs[i].mult * 30.0 * ms_t1;
        free(w); free(x); free(y); free(w_i2);
    }
    printf("------------------------------------------------------------\n");
    printf("  30-Layer Body Footprint : %.1f MB (2.0 bpw TL1)\n", (double)total_body_bytes / (1024.0 * 1024.0));
    printf("  30-Layer I2_S-MT Total  : %.2f ms (%.1f tok/s)\n", tot_i2, 1000.0 / tot_i2);
    printf("  30-Layer TL1-MT  Total  : %.2f ms (%.1f tok/s)\n", tot_tl1, 1000.0 / tot_tl1);
    printf("============================================================\n");
    rcre_threadpool_destroy(pool);
    rcre_arena_destroy(arena);
    return 0;
}

static void generate_cpu(RCRE_BitNetEngine* eng, RCRE_BitNetState* st,
                         const BitNetTokenizer* tok, RCRE_Sampler* smp,
                         const char* prompt, const char* sys_prompt,
                         bool use_chat, bool verify_logits, size_t max_tokens) {
    int32_t prompt_ids[2048];
    size_t n_prompt = tok ? (use_chat
        ? bitnet_tok_format_chat(tok, sys_prompt, prompt, prompt_ids, 2048)
        : bitnet_tok_encode_raw(tok, prompt, true, prompt_ids, 2048)) : 0;
    if (n_prompt == 0) { prompt_ids[0] = BITNET_TOK_BOS_DEFAULT; n_prompt = 1; }

    rcre_bitnet_state_reset(st);
    double tp0 = main_now_ms();
    if (rcre_bitnet_engine_prefill_tokens(eng, st, prompt_ids, n_prompt, 0) != RCRE_OK) return;
    double prefill_ms = main_now_ms() - tp0;
    size_t pos = n_prompt;

    if (verify_logits) {
        printf("Prompt (%zu tok):", n_prompt);
        for (size_t i = 0; i < n_prompt; ++i) printf(" %d", prompt_ids[i]);
        printf("\n");
        print_top5_logits(tok, st->logits, eng->cfg.vocab_size);
    }

    printf("%s", use_chat ? "Assistant: " : prompt);
    fflush(stdout);
    int32_t next_tok = rcre_sampler_sample(smp, st->logits, prompt_ids, n_prompt);
    int32_t gen_hist[2048];
    size_t gen_n = 0;
    double td0 = main_now_ms();
    for (size_t g = 0; g < max_tokens && pos < eng->cfg.max_seq_len; ++g) {
        if (bitnet_tok_is_eos(tok, next_tok)) break;
        if (tok) {
            char piece[256];
            (void)bitnet_tok_decode_piece(tok, next_tok, piece, sizeof(piece));
            fputs(piece, stdout);
            fflush(stdout);
        } else {
            printf(" %d", next_tok);
        }
        gen_hist[gen_n++] = next_tok;
        if (g + 1 == max_tokens || pos >= eng->cfg.max_seq_len) break;
        if (rcre_bitnet_engine_forward_token(eng, st, next_tok, pos++) != RCRE_OK) break;
        next_tok = rcre_sampler_sample(smp, st->logits, gen_hist, gen_n);
    }
    double decode_ms = main_now_ms() - td0;
    printf("\n\n[CPU Perf] prefill: %zu tok in %.1f ms (%.1f tok/s) | decode: %zu tok in %.1f ms (%.1f tok/s)\n",
           n_prompt, prefill_ms, prefill_ms > 0 ? (double)n_prompt * 1000.0 / prefill_ms : 0.0,
           gen_n, decode_ms, (gen_n > 0 && decode_ms > 0) ? (double)gen_n * 1000.0 / decode_ms : 0.0);
}

#if defined(RCRE_BITNET_METAL) && RCRE_BITNET_METAL
static void generate_gpu(RCRE_BitNetMetal* gm, const BitNetTokenizer* tok, RCRE_Sampler* smp,
                         const char* prompt, const char* sys_prompt,
                         bool use_chat, bool verify_logits, bool greedy, size_t max_tokens) {
    const RCRE_LlamaConfig* cfg = rcre_bitnet_metal_config(gm);
    int32_t prompt_ids[512];
    size_t n_prompt = tok ? (use_chat
        ? bitnet_tok_format_chat(tok, sys_prompt, prompt, prompt_ids, 512)
        : bitnet_tok_encode_raw(tok, prompt, true, prompt_ids, 512)) : 0;
    if (n_prompt == 0) { prompt_ids[0] = BITNET_TOK_BOS_DEFAULT; n_prompt = 1; }

    float* logits = (verify_logits || !greedy) ? (float*)malloc(cfg->vocab_size * sizeof(float)) : nullptr;
    int32_t next_tok = 0;
    rcre_bitnet_metal_reset(gm);
    double tp0 = main_now_ms();
    if (rcre_bitnet_metal_prefill(gm, prompt_ids, n_prompt, logits, &next_tok) != RCRE_OK) {
        free(logits);
        return;
    }
    double prefill_ms = main_now_ms() - tp0;
    size_t pos = n_prompt;

    if (verify_logits && logits) {
        printf("Prompt (%zu tok):", n_prompt);
        for (size_t i = 0; i < n_prompt; ++i) printf(" %d", prompt_ids[i]);
        printf("\n");
        print_top5_logits(tok, logits, cfg->vocab_size);
    }
    if (!greedy && logits) next_tok = rcre_sampler_sample(smp, logits, prompt_ids, n_prompt);

    printf("%s", use_chat ? "Assistant: " : prompt);
    fflush(stdout);
    int32_t gen_hist[2048];
    size_t gen_n = 0;
    double td0 = main_now_ms();
    for (size_t g = 0; g < max_tokens && pos < cfg->max_seq_len; ++g) {
        if (bitnet_tok_is_eos(tok, next_tok)) break;
        if (tok) {
            char piece[256];
            (void)bitnet_tok_decode_piece(tok, next_tok, piece, sizeof(piece));
            fputs(piece, stdout);
            fflush(stdout);
        } else {
            printf(" %d", next_tok);
        }
        gen_hist[gen_n++] = next_tok;
        if (g + 1 == max_tokens || pos >= cfg->max_seq_len) break;
        if (rcre_bitnet_metal_decode_token(gm, next_tok, pos++, greedy ? nullptr : logits, &next_tok) != RCRE_OK) break;
        if (!greedy && logits) next_tok = rcre_sampler_sample(smp, logits, gen_hist, gen_n);
    }
    double decode_ms = main_now_ms() - td0;
    printf("\n\n[GPU Perf] prefill: %zu tok in %.1f ms (%.1f tok/s) | decode: %zu tok in %.1f ms (%.1f tok/s)\n",
           n_prompt, prefill_ms, prefill_ms > 0 ? (double)n_prompt * 1000.0 / prefill_ms : 0.0,
           gen_n, decode_ms, (gen_n > 0 && decode_ms > 0) ? (double)gen_n * 1000.0 / decode_ms : 0.0);
    free(logits);
}

static int run_bench_e2e(const char* model_dir, size_t threads) {
    char tok_path[512];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
    BitNetTokenizer* tok = bitnet_tok_load(tok_path);

    printf("==========================================================================\n");
    printf(" RCRE BitNet-b1.58-2B-4T Head-to-Head Benchmark: CPU (TL1) vs Metal GPU\n");
    printf("==========================================================================\n");

    /* 1. CPU Load + Parity + 64-tok Prefill + 128-tok Decode */
    double tc0 = main_now_ms();
    RCRE_BitNetEngine eng = {0};
    if (rcre_bitnet_engine_load_safetensors_dir(model_dir, threads, &eng) != RCRE_OK) {
        bitnet_tok_free(tok); return 1;
    }
    double cpu_load_ms = main_now_ms() - tc0;
    RCRE_BitNetState* st = rcre_bitnet_state_create(&eng.cfg);
    RCRE_Sampler* smp = rcre_sampler_create(eng.cfg.vocab_size, (RCRE_SamplerConfig){ .temperature = 0.0f });

    int32_t parity_ids[32];
    size_t n_par = tok ? bitnet_tok_encode_raw(tok, "The capital of France is", true, parity_ids, 32) : 1;
    (void)rcre_bitnet_engine_prefill_tokens(&eng, st, parity_ids, n_par, 0);
    float* cpu_logits = (float*)malloc(eng.cfg.vocab_size * sizeof(float));
    memcpy(cpu_logits, st->logits, eng.cfg.vocab_size * sizeof(float));
    int32_t cpu_top = rcre_sampler_sample(smp, cpu_logits, nullptr, 0);

    int32_t p64[64];
    for (int i = 0; i < 64; ++i) p64[i] = parity_ids[i % (int)n_par];
    rcre_bitnet_state_reset(st);
    double tp0 = main_now_ms();
    (void)rcre_bitnet_engine_prefill_tokens(&eng, st, p64, 64, 0);
    double cpu_pf_ms = main_now_ms() - tp0;

    int32_t dtok = rcre_sampler_sample(smp, st->logits, nullptr, 0);
    double td0 = main_now_ms();
    for (int g = 0; g < 64; ++g) {
        (void)rcre_bitnet_engine_forward_token(&eng, st, dtok, 64U + (size_t)g);
        dtok = rcre_sampler_sample(smp, st->logits, nullptr, 0);
    }
    double cpu_dec_ms = main_now_ms() - td0;
    size_t cpu_body = eng.packed_weight_bytes, cpu_head = eng.head_bytes, cpu_emb = eng.emb_bytes, cpu_kv = st->kv_bytes;
    rcre_bitnet_state_free(st);
    rcre_bitnet_engine_free(&eng);

    /* 2. Metal GPU Load + Parity + 64-tok Prefill + 128-tok Decode */
    char gpu_name[128] = "Apple Metal";
    size_t gpu_body = 0, gpu_head = 0, gpu_emb = 0, gpu_kv = 0;
    double tg0 = main_now_ms();
    RCRE_BitNetMetal* gm = rcre_bitnet_metal_create_from_safetensors(
        model_dir, gpu_name, sizeof(gpu_name), &gpu_body, &gpu_head, &gpu_emb, &gpu_kv);
    if (!gm) { free(cpu_logits); rcre_sampler_free(smp); bitnet_tok_free(tok); return 1; }
    double gpu_load_ms = main_now_ms() - tg0;
    const RCRE_LlamaConfig* cfg = rcre_bitnet_metal_config(gm);

    float* gpu_logits = (float*)malloc(cfg->vocab_size * sizeof(float));
    int32_t gpu_top = 0;
    (void)rcre_bitnet_metal_prefill(gm, parity_ids, n_par, gpu_logits, &gpu_top);

    float max_diff = 0.0f;
    for (size_t i = 0; i < cfg->vocab_size; ++i) {
        float d = fabsf(cpu_logits[i] - gpu_logits[i]);
        if (d > max_diff) max_diff = d;
    }

    rcre_bitnet_metal_reset(gm);
    /* Warmup */
    (void)rcre_bitnet_metal_prefill(gm, p64, 64, nullptr, &dtok);
    tp0 = main_now_ms();
    (void)rcre_bitnet_metal_prefill(gm, p64, 64, nullptr, &dtok);
    double gpu_pf_ms = main_now_ms() - tp0;

    td0 = main_now_ms();
    for (int g = 0; g < 128; ++g) {
        (void)rcre_bitnet_metal_decode_token(gm, dtok, 64U + (size_t)g, nullptr, &dtok);
    }
    double gpu_dec_ms = main_now_ms() - td0;

    char pbuf_c[64] = {0}, pbuf_g[64] = {0};
    if (tok) {
        (void)bitnet_tok_decode_piece(tok, cpu_top, pbuf_c, sizeof(pbuf_c));
        (void)bitnet_tok_decode_piece(tok, gpu_top, pbuf_g, sizeof(pbuf_g));
    }
    printf("Parity (\"The capital of France is\"):\n");
    printf("  CPU #1 id=%d \"%s\" | GPU #1 id=%d \"%s\" | max |logit diff| = %.4f\n\n",
           cpu_top, pbuf_c, gpu_top, pbuf_g, max_diff);
    printf("%-28s | %18s | %18s\n", "Metric", "CPU (TL1+Q8_0+F16)", gpu_name);
    printf("-----------------------------+--------------------+--------------------\n");
    printf("%-28s | %15.1f ms | %15.1f ms\n", "Model Load Time", cpu_load_ms, gpu_load_ms);
    printf("%-28s | %15.1f MB | %15.1f MB\n", "Ternary Body (2 bpw)", (double)cpu_body/1048576.0, (double)gpu_body/1048576.0);
    printf("%-28s | %15.1f MB | %15.1f MB\n", "Q8_0 Tied LM Head", (double)cpu_head/1048576.0, (double)gpu_head/1048576.0);
    printf("%-28s | %15.1f MB | %15.1f MB\n", "BF16 Embeddings", (double)cpu_emb/1048576.0, (double)gpu_emb/1048576.0);
    printf("%-28s | %15.1f MB | %15.1f MB\n", "F16 KV-Cache (4096 ctx)", (double)cpu_kv/1048576.0, (double)gpu_kv/1048576.0);
    printf("%-28s | %12.1f tok/s | %12.1f tok/s\n", "Prefill (64 tok)", 64000.0/cpu_pf_ms, 64000.0/gpu_pf_ms);
    printf("%-28s | %15.1f ms | %15.1f ms\n", "TTFT (64 tok)", cpu_pf_ms, gpu_pf_ms);
    printf("%-28s | %12.1f tok/s | %12.1f tok/s\n", "Decode (greedy)", 64000.0/cpu_dec_ms, 128000.0/gpu_dec_ms);
    printf("%-28s | %15.2f ms | %15.2f ms\n", "Latency / token", cpu_dec_ms/64.0, gpu_dec_ms/128.0);
    printf("==========================================================================\n");
    printf(" Metal Speedup: %.2fx prefill | %.2fx decode\n",
           (64000.0/gpu_pf_ms) / (64000.0/cpu_pf_ms),
           (128000.0/gpu_dec_ms) / (64000.0/cpu_dec_ms));
    printf("==========================================================================\n");

    free(cpu_logits); free(gpu_logits);
    rcre_sampler_free(smp);
    rcre_bitnet_metal_free(gm);
    bitnet_tok_free(tok);
    return 0;
}
#endif

int main(int argc, char** argv) {
    rcre_hal_init();
    const char* model_dir  = nullptr;
    const char* gguf_path  = nullptr;
    const char* prompt     = "The capital of France is";
    const char* sys_prompt = nullptr;
    size_t max_tokens      = 32;
    size_t threads         = 0;
    float temp             = 0.0f;
    float top_p            = 0.9f;
    bool do_demo = false, do_qat = false, do_bench = false, do_bench_e2e = false;
    bool use_chat = false, do_cli = false, verify_logits = false;
#if defined(RCRE_BITNET_METAL) && RCRE_BITNET_METAL
    bool use_gpu = true;
#else
    bool use_gpu = false;
#endif

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--demo") == 0) do_demo = true;
        else if (strcmp(argv[i], "--train-qat") == 0) do_qat = true;
        else if (strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (strcmp(argv[i], "--bench-e2e") == 0) do_bench_e2e = true;
        else if (strcmp(argv[i], "--gpu") == 0) use_gpu = true;
        else if (strcmp(argv[i], "--cpu") == 0) use_gpu = false;
        else if (strcmp(argv[i], "--chat") == 0) use_chat = true;
        else if (strcmp(argv[i], "--cli") == 0) { do_cli = true; use_chat = true; }
        else if (strcmp(argv[i], "--verify-logits") == 0) verify_logits = true;
        else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--gguf") == 0 && i + 1 < argc) gguf_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) sys_prompt = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = (size_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = (size_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], nullptr);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = strtof(argv[++i], nullptr);
        else { print_usage(argv[0]); return 0; }
    }

    if (do_demo)  return run_demo();
    if (do_qat)   return run_qat();
    if (do_bench) return run_bench(threads);

#if defined(RCRE_BITNET_METAL) && RCRE_BITNET_METAL
    if (do_bench_e2e && model_dir) return run_bench_e2e(model_dir, threads);

    if (use_gpu && model_dir && !gguf_path) {
        char gpu_name[128] = "Apple Metal";
        size_t body_b = 0, head_b = 0, emb_b = 0, kv_b = 0;
        double tl0 = main_now_ms();
        RCRE_BitNetMetal* gm = rcre_bitnet_metal_create_from_safetensors(
            model_dir, gpu_name, sizeof(gpu_name), &body_b, &head_b, &emb_b, &kv_b);
        if (!gm) {
            fprintf(stderr, "Failed to initialize Metal GPU backend\n");
            return 1;
        }
        char tok_path[512];
        snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
        BitNetTokenizer* tok = bitnet_tok_load(tok_path);
        const RCRE_LlamaConfig* cfg = rcre_bitnet_metal_config(gm);
        printf("[Backend] Apple Metal GPU (%s) | loaded in %.1f ms\n", gpu_name, main_now_ms() - tl0);
        printf("RAM: I2 body=%.1f MB | Q8_0 head=%.1f MB | BF16 embed=%.1f MB | F16 KV=%.1f MB\n",
               (double)body_b/1048576.0, (double)head_b/1048576.0, (double)emb_b/1048576.0, (double)kv_b/1048576.0);
        RCRE_Sampler* smp = rcre_sampler_create(cfg->vocab_size, (RCRE_SamplerConfig){
            .temperature = temp, .top_p = top_p, .top_k = 40, .rng_state = 20261230ULL
        });
        if (do_cli) {
            char line[2048];
            printf("Interactive BitNet Metal CLI (empty line or Ctrl-D to exit)\n");
            while (printf("\nUser> "), fflush(stdout), fgets(line, sizeof(line), stdin)) {
                size_t l = strlen(line);
                while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
                if (l == 0) break;
                generate_gpu(gm, tok, smp, line, sys_prompt, true, false, temp <= 0.0f, max_tokens);
            }
        } else {
            generate_gpu(gm, tok, smp, prompt, sys_prompt, use_chat, verify_logits, temp <= 0.0f, max_tokens);
        }
        rcre_sampler_free(smp);
        bitnet_tok_free(tok);
        rcre_bitnet_metal_free(gm);
        return 0;
    }
#else
    (void)do_bench_e2e;
    (void)use_gpu;
#endif

    if (model_dir || gguf_path) {
        double tl0 = main_now_ms();
        RCRE_BitNetEngine eng = {0};
        int rc = model_dir ? rcre_bitnet_engine_load_safetensors_dir(model_dir, threads, &eng)
                           : rcre_bitnet_engine_load_gguf(gguf_path, threads, &eng);
        if (rc != RCRE_OK) {
            fprintf(stderr, "Failed to load BitNet model: %s (%d)\n", rcre_status_str((RCRE_Status)rc), rc);
            return 1;
        }
        BitNetTokenizer* tok = nullptr;
        if (model_dir) {
            char tok_path[512];
            snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
            tok = bitnet_tok_load(tok_path);
        }
        RCRE_BitNetState* st = rcre_bitnet_state_create(&eng.cfg);
        RCRE_Sampler* smp = rcre_sampler_create(eng.cfg.vocab_size, (RCRE_SamplerConfig){
            .temperature = temp, .top_p = top_p, .top_k = 40, .rng_state = 20261230ULL
        });
        printf("[Backend] CPU (%s) | loaded in %.1f ms | RoPE=%s\n",
               rcre_hal.backend_name, main_now_ms() - tl0, eng.rope_neox ? "NeoX" : "interleaved");
        printf("RAM: TL1 body=%.1f MB | Q8_0 head=%.1f MB | embed=%.1f MB | F16 KV=%.1f MB\n",
               (double)eng.packed_weight_bytes/1048576.0, (double)eng.head_bytes/1048576.0,
               (double)eng.emb_bytes/1048576.0, st ? (double)st->kv_bytes/1048576.0 : 0.0);
        if (!st || !smp) {
            rcre_sampler_free(smp); rcre_bitnet_state_free(st);
            bitnet_tok_free(tok); rcre_bitnet_engine_free(&eng);
            return 1;
        }
        if (do_cli) {
            char line[2048];
            printf("Interactive BitNet CPU CLI (empty line or Ctrl-D to exit)\n");
            while (printf("\nUser> "), fflush(stdout), fgets(line, sizeof(line), stdin)) {
                size_t l = strlen(line);
                while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
                if (l == 0) break;
                generate_cpu(&eng, st, tok, smp, line, sys_prompt, true, false, max_tokens);
            }
        } else {
            generate_cpu(&eng, st, tok, smp, prompt, sys_prompt, use_chat, verify_logits, max_tokens);
        }
        rcre_sampler_free(smp);
        rcre_bitnet_state_free(st);
        bitnet_tok_free(tok);
        rcre_bitnet_engine_free(&eng);
        return 0;
    }

    print_usage(argv[0]);
    return 0;
}
