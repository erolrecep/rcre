/**
 * @file qwen4_engine.h
 * @brief Native ISO C23 + Apple Metal Resident Inference Engine for Qwen4-35B-A3B
 *        (Hyper-Connections + 30x Gated DeltaNet + 10x QSA Sparse Attention
 *         + 256-Expert MoE + Zero-RAM NVMe-Streamed 20B Engram Table).
 */

#ifndef RCRE_INFER_QWEN4_ENGINE_H
#define RCRE_INFER_QWEN4_ENGINE_H

#include "qwen4_tokenizer.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen4Engine Qwen4Engine;

typedef struct {
    uint32_t max_seq_len;        /* KV cache capacity (default 8192)                */
    bool     engram_nvme_direct; /* true = F_NOCACHE pread (~0 RAM), false = mmap   */
} Qwen4EngineConfig;

typedef struct {
    uint32_t max_new_tokens;     /* Default 512                                     */
    float    temperature;        /* 0.0 = greedy argmax, else softmax sampling      */
    int      top_k;              /* Default 20                                      */
    float    top_p;              /* Default 0.95                                    */
    float    repeat_penalty;     /* Default 1.05                                    */
    uint64_t seed;               /* Deterministic RNG seed                          */
} Qwen4GenParams;

typedef struct {
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    double   prefill_ms;
    double   decode_ms;
    double   ttft_ms;
    double   prefill_tok_s;
    double   decode_tok_s;
    double   rss_mb;
    double   engram_ms;
    uint64_t engram_bytes;
    int32_t  stop_reason;        /* 0=eos, 1=max_tokens, 2=aborted                  */
} Qwen4GenStats;

/** Streaming callback; return false to abort generation early. */
typedef bool (*qwen4_token_cb)(int32_t token_id, const char* piece_utf8, size_t piece_len, void* ud);

Qwen4Engine* qwen4_engine_open(const char* model_dir, const Qwen4EngineConfig* cfg);
void         qwen4_engine_close(Qwen4Engine* eng);
void         qwen4_engine_reset(Qwen4Engine* eng);

const Qwen4Tokenizer* qwen4_engine_tokenizer(const Qwen4Engine* eng);
const char*           qwen4_engine_gpu_name(const Qwen4Engine* eng);
double                qwen4_engine_rss_mb(void);

/** Low-level forward pass over token_ids[0..n_tokens-1]; writes final token logits[248320] if out_logits != NULL. */
int qwen4_engine_forward(Qwen4Engine* eng, const int32_t* token_ids, size_t n_tokens, float* out_logits);

/** High-level streaming generation from pre-tokenized prompt_ids. */
int qwen4_engine_generate(
    Qwen4Engine* eng,
    const int32_t* prompt_ids,
    size_t n_prompt,
    const Qwen4GenParams* params,
    qwen4_token_cb cb,
    void* ud,
    Qwen4GenStats* out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_INFER_QWEN4_ENGINE_H */
