/**
 * @file bitnet_loader.h
 * @brief Turnkey BitNet b1.58 Model Loader (SafeTensors & GGUF -> TL1 + Q8_0 Head)
 *        with F16 KV-Cache & Batched TL1 CPU Prefill.
 */

#ifndef RCRE_BITNET_LOADER_H
#define RCRE_BITNET_LOADER_H

#include "rcre.h"
#include "rcre_io.h"
#include "rcre_llm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    RCRE_LlamaConfig cfg;
    float*           x;
    float*           xb;
    float*           xb2;
    float*           hb;
    float*           hb2;
    float*           q;
    float*           k;
    float*           v;
    float*           att_out;
    float*           logits;
    uint16_t*        key_cache_f16;   /* [n_layers, max_seq_len, kv_dim] FP16 */
    uint16_t*        value_cache_f16; /* [n_layers, max_seq_len, kv_dim] FP16 */
    size_t           kv_bytes;
} RCRE_BitNetState;

typedef struct {
    RCRE_LlamaConfig      cfg;
    RCRE_Arena*           weight_arena;
    RCRE_Arena*           scratch;
    RCRE_ThreadPool*      pool;
    float*                tok_emb;       /* [vocab, dim] F32 (GGUF path) */
    uint16_t*             tok_emb_bf16;  /* [vocab, dim] BF16 (SafeTensors path, 2x smaller) */
    float*                rms_final;     /* [dim] F32 */
    void*                 lm_head;       /* Q8_0 quantized head (or tied tok_emb) */
    RCRE_LLMWeightType    head_wtype;
    bool                  rope_neox;     /* true for HF BitNet (rotate_half) */
    /* Per-layer TL1 weights + norms */
    float**               rms_att;
    float**               rms_ffn;
    float**               rms_attn_sub;
    float**               rms_ffn_sub;
    RCRE_BitNetTL1Weight* wq;
    RCRE_BitNetTL1Weight* wk;
    RCRE_BitNetTL1Weight* wv;
    RCRE_BitNetTL1Weight* wo;
    RCRE_BitNetTL1Weight* w_gate;
    RCRE_BitNetTL1Weight* w_up;
    RCRE_BitNetTL1Weight* w_down;
    size_t                packed_weight_bytes;
    size_t                head_bytes;
    size_t                emb_bytes;
    size_t                aux_weight_bytes;
} RCRE_BitNetEngine;

RCRE_NODISCARD RCRE_BitNetState* rcre_bitnet_state_create(const RCRE_LlamaConfig* cfg);
void rcre_bitnet_state_reset(RCRE_BitNetState* st);
void rcre_bitnet_state_free(RCRE_BitNetState* st);

RCRE_NODISCARD int rcre_bitnet_engine_load_safetensors_dir(
    const char* dir_path,
    size_t threads,
    RCRE_BitNetEngine* out
);

RCRE_NODISCARD int rcre_bitnet_engine_load_gguf(
    const char* gguf_path,
    size_t threads,
    RCRE_BitNetEngine* out
);

void rcre_bitnet_engine_free(RCRE_BitNetEngine* eng);

RCRE_NODISCARD int rcre_bitnet_engine_forward_token(
    RCRE_BitNetEngine* eng,
    RCRE_BitNetState* state,
    int32_t token,
    size_t pos
);

RCRE_NODISCARD int rcre_bitnet_engine_prefill_tokens(
    RCRE_BitNetEngine* eng,
    RCRE_BitNetState* state,
    const int32_t* tokens,
    size_t n_tokens,
    size_t start_pos
);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_BITNET_LOADER_H */
