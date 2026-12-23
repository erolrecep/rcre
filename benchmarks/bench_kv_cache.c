/**
 * @file bench_kv_cache.c
 * @brief Benchmark: KV-cache storage precision (F32/F16/Q8), batched prefill vs
 *        token-by-token prefill, and SIMD decode latency.
 */

#include "rcre.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double kv_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

int main(void) {
    rcre_hal_init();
    RCRE_GPTConfig cfg = {
        .vocab_size = 256,
        .seq_len = 512,
        .embed_dim = 512,
        .num_heads = 8,
        .head_dim = 64,
        .num_layers = 4,
        .mlp_dim = 2048
    };
    const int PREFILL_T = 128;
    const int DECODE_T = 128;

    uint64_t seed = 42ULL;
    RCRE_GPTModel *model = rcre_gpt_create(cfg, nullptr);
    if (!model) return 1;
    rcre_gpt_init_weights(model, &seed);

    int *tokens = (int*)malloc(sizeof(int) * (size_t)(PREFILL_T + DECODE_T));
    float *logits = (float*)malloc(sizeof(float) * (size_t)cfg.vocab_size);
    if (!tokens || !logits) return 1;
    for (int i = 0; i < PREFILL_T + DECODE_T; i++) {
        tokens[i] = (i * 17 + 3) % cfg.vocab_size;
    }

    printf("==========================================================================\n");
    printf("RCRE KV-Cache Benchmark (L=%d, H=%d, C=%d, d_k=%d, max_T=%d)\n",
           cfg.num_layers, cfg.num_heads, cfg.embed_dim, cfg.head_dim, cfg.seq_len);
    printf("Host: %s | Backend: %s | Prefill=%d tok | Decode=%d tok\n",
           rcre_cpu_get_brand(), rcre_hal.backend_name, PREFILL_T, DECODE_T);
    printf("==========================================================================\n");
    printf("%-6s %10s %14s %14s %10s %14s\n",
           "DType", "KV(MiB)", "SeqPref(ms)", "BatPref(ms)", "Speedup", "Decode(ms)");
    printf("--------------------------------------------------------------------------\n");

    const RCRE_KVDType dtypes[3] = { RCRE_KV_F32, RCRE_KV_F16, RCRE_KV_Q8 };
    const char *names[3] = { "F32", "F16", "Q8" };

    for (int di = 0; di < 3; di++) {
        RCRE_KVCache *cache = rcre_kv_cache_create_ex(cfg, dtypes[di], nullptr);
        if (!cache) continue;

        /* Warmup */
        rcre_kv_cache_reset(cache);
        (void)rcre_gpt_forward_tokens(model, cache, tokens, 16, 0, logits);

        /* Sequential token-by-token prefill */
        rcre_kv_cache_reset(cache);
        double t0 = kv_now_ms();
        for (int t = 0; t < PREFILL_T; t++) {
            (void)rcre_gpt_forward_token(model, cache, tokens[t], t, logits);
        }
        double seq_ms = kv_now_ms() - t0;

        /* Batched prefill */
        rcre_kv_cache_reset(cache);
        t0 = kv_now_ms();
        (void)rcre_gpt_forward_tokens(model, cache, tokens, PREFILL_T, 0, logits);
        double bat_ms = kv_now_ms() - t0;

        /* Decode DECODE_T tokens after prefill */
        t0 = kv_now_ms();
        for (int t = 0; t < DECODE_T; t++) {
            (void)rcre_gpt_forward_token(model, cache, tokens[PREFILL_T + t], PREFILL_T + t, logits);
        }
        double dec_ms = kv_now_ms() - t0;

        printf("%-6s %10.2f %14.2f %14.2f %9.2fx %10.2f (%.2f tok/s)\n",
               names[di],
               (double)cache->storage_bytes / (1024.0 * 1024.0),
               seq_ms, bat_ms, seq_ms / bat_ms,
               dec_ms, (double)DECODE_T / (dec_ms * 1e-3));

        rcre_kv_cache_free(cache);
    }

    printf("==========================================================================\n");
    free(logits);
    free(tokens);
    rcre_gpt_free(model);
    return 0;
}
