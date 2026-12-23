/**
 * @file rcre_transformer.h
 * @brief RCRE Generative AI & Autoregressive Transformer Architecture (ISO C23)
 *
 * Implements a complete Decoder-Only Transformer (Micro-GPT) engine in pure C23:
 *  - Causal Multi-Head Self-Attention with causal masking
 *  - Pre-LayerNorm architecture and GELU non-linearities
 *  - Inference Key-Value (KV) Cache for O(1) token generation
 *  - Subword Byte-Pair Encoding (BPE) & Character Tokenizers
 *  - Analytical backward passes and Decoupled AdamW optimization
 *  - Direct acceleration via RCRE dynamic Hardware Abstraction Layer (HAL)
 */

#ifndef RCRE_TRANSFORMER_H
#define RCRE_TRANSFORMER_H

#include "rcre.h"

struct RCRE_SafeTensorsArchive;

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Architectural Hyperparameters & Configuration                             */
/* ========================================================================= */

#define RCRE_GPT_DEFAULT_BATCH_SIZE   4     /* Sequences per training step   */
#define RCRE_GPT_DEFAULT_SEQ_LEN      64    /* Maximum context length (T)    */
#define RCRE_GPT_DEFAULT_EMBED_DIM    64    /* Model dimension (d_model, C)  */
#define RCRE_GPT_DEFAULT_NUM_HEADS    4     /* Number of attention heads (H) */
#define RCRE_GPT_DEFAULT_NUM_LAYERS   2     /* Transformer blocks depth (L)  */
#define RCRE_GPT_DEFAULT_MLP_MULT     4     /* MLP expansion multiplier (4*C)*/
#define RCRE_MAX_CHAR_VOCAB           256   /* Max size for char tokenizer   */

typedef struct {
    int vocab_size;   /* V: Number of distinct tokens in vocabulary          */
    int seq_len;      /* T: Maximum context window                           */
    int embed_dim;    /* C: Hidden model dimension (d_model)                 */
    int num_heads;    /* H: Number of parallel attention heads               */
    int head_dim;     /* d_k = C / H                                         */
    int num_layers;   /* L: Depth (number of Transformer blocks)             */
    int mlp_dim;      /* Feed-forward network inner dimension (typically 4*C)*/
} RCRE_GPTConfig;

/* Transformer Block Parameters */
typedef struct {
    float *ln1_w;  float *ln1_b;   /* LayerNorm 1: (C), (C)                  */
    float *q_w;    float *q_b;     /* Query projection: (C, C), (C)          */
    float *k_w;    float *k_b;     /* Key projection: (C, C), (C)            */
    float *v_w;    float *v_b;     /* Value projection: (C, C), (C)          */
    float *proj_w; float *proj_b;  /* Multi-head output projection: (C, C),(C)*/
    float *ln2_w;  float *ln2_b;   /* LayerNorm 2: (C), (C)                  */
    float *fc1_w;  float *fc1_b;   /* MLP Expand: (C, mlp_dim), (mlp_dim)    */
    float *fc2_w;  float *fc2_b;   /* MLP Contract: (mlp_dim, C), (C)        */
} RCRE_GPTBlockWeights;

/* Forward Activations cached for backward pass */
typedef struct {
    float *ln1_out;
    float *ln1_mean;
    float *ln1_rstd;
    float *q, *k, *v;
    float *att_scores;
    float *att_out;
    float *proj_out;
    float *resid1_out;

    float *ln2_out;
    float *ln2_mean;
    float *ln2_rstd;
    float *fc1_out;
    float *gelu_out;
    float *fc2_out;
    float *resid2_out;
} RCRE_GPTBlockActs;

/* Full GPT Model Parameters */
typedef struct {
    RCRE_GPTConfig config;
    size_t num_params;

    /* Contiguous flat parameter buffers */
    float *params;
    float *grads;
    float *m; /* AdamW 1st moment vector */
    float *v; /* AdamW 2nd moment vector */

    /* Named pointers into params */
    float *wte;                      /* Token Embedding: (V, C)             */
    float *wpe;                      /* Positional Embedding: (T, C)        */
    RCRE_GPTBlockWeights *blocks;    /* Array of L blocks                   */
    float *ln_f_w;                   /* Final LayerNorm weight: (C)         */
    float *ln_f_b;                   /* Final LayerNorm bias: (C)           */
    float *head_w;                   /* LM Head Projection: (C, V)          */

    RCRE_Arena *arena;               /* Non-null if arena-resident          */
    bool owns_heap;                  /* True if heap-allocated              */
} RCRE_GPTModel;

/* Full Model Forward Activations */
typedef struct {
    float *emb_out;
    RCRE_GPTBlockActs *blocks;
    float *ln_f_out;
    float *ln_f_mean;
    float *ln_f_rstd;
    float *logits;
    float *probs;
    int num_layers; /* set at creation; used by rcre_gpt_acts_free */
    RCRE_Arena *arena;
    bool owns_heap;
} RCRE_GPTActs;

/* Storage precision for the inference Key-Value (KV) Cache */
typedef enum {
    RCRE_KV_F32 = 0,   /* Full 32-bit float (default, exact parity)         */
    RCRE_KV_F16 = 1,   /* IEEE-754 half precision (2x memory reduction)     */
    RCRE_KV_Q8  = 2    /* Per-(layer,head,pos) int8 + f32 scale (~3.6-4x)   */
} RCRE_KVDType;

/* Inference Key-Value (KV) Cache for O(1) Token Generation */
typedef struct {
    float *k;          /* F32 Key cache view (NULL for F16/Q8)               */
    float *v;          /* F32 Value cache view (NULL for F16/Q8)             */
    int max_seq_len;
    int current_pos;
    RCRE_Arena *arena;
    bool owns_heap;
    /* Extended precision / metadata fields (appended for compatibility) */
    RCRE_KVDType dtype;
    int num_layers;
    int num_heads;
    int head_dim;
    void *k_data;      /* Raw K storage: [L, H, max_T, d_k]                  */
    void *v_data;      /* Raw V storage: [L, H, max_T, d_k]                  */
    float *k_scales;   /* Per-slot scales for RCRE_KV_Q8: [L, H, max_T]      */
    float *v_scales;   /* Per-slot scales for RCRE_KV_Q8: [L, H, max_T]      */
    size_t storage_bytes; /* Total K + V (+ scales) backing bytes            */
} RCRE_KVCache;

/* AdamW Optimizer Configuration for Transformers */
typedef struct {
    float lr_max;
    float lr_min;
    int warmup_steps;
    int max_steps;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float grad_clip;
    int current_step;
} RCRE_GPTAdamWConfig;

/*
 * Validates an AdamW config: lr_max > 0, 0 <= lr_min <= lr_max,
 * 0 <= beta1 < 1 and 0 <= beta2 < 1 (beta == 1 divides by zero in the bias
 * correction and would NaN every parameter), eps > 0, warmup_steps >= 0,
 * max_steps > warmup_steps. rcre_gpt_adamw_step() no-ops (with a warning
 * under RCRE_DEBUG) on invalid configs instead of corrupting the model.
 */
bool rcre_gpt_adamw_config_valid(const RCRE_GPTAdamWConfig *cfg);

/* Generation & Sampling Configuration */
typedef struct {
    float temperature; /* Sampling temperature (> 0.0, default 0.8)          */
    int top_k;         /* Top-K filtering (0 to disable)                     */
    int max_new_tokens;/* Maximum number of tokens to generate               */
} RCRE_GPTGenerateConfig;

/* Character-Level Tokenizer */
typedef struct {
    int vocab_size;
    int char_to_id[256];
    unsigned char id_to_char[256];
} RCRE_CharTokenizer;

/* Subword Byte-Pair Encoding (BPE) Rule & Tokenizer */
typedef struct {
    uint16_t id1;
    uint16_t id2;
    uint16_t new_id;
} RCRE_BPEMergeRule;

typedef struct {
    int vocab_size;
    int num_rules;
    RCRE_BPEMergeRule *rules;
    char **id_to_token_str;
} RCRE_BPETokenizer;

/* Dataset / DataLoader */
typedef struct {
    int *tokens;
    size_t num_tokens;
    int batch_size;
    int seq_len;
    size_t current_idx;
} RCRE_GPTDataLoader;

/* ========================================================================= */
/*
 * Binary serialization formats (all files start with a 4-byte magic and a
 * uint8 version, followed by size fields):
 *   char vocab:  "RCC1" | RCRE_CHAR_TOK_FORMAT_VERSION
 *   BPE:         "RPE1" | RCRE_BPE_FORMAT_VERSION
 *   checkpoint:  "GPT1" | RCRE_GPT_CKPT_FORMAT_VERSION
 * Loaders reject unknown magic/version and out-of-range sizes (a corrupt or
 * truncated file must never cause an out-of-bounds allocation/write).
 */
#define RCRE_CHAR_TOK_FORMAT_VERSION 1
#define RCRE_BPE_FORMAT_VERSION      1
#define RCRE_GPT_CKPT_FORMAT_VERSION 1

/* Core Neural Network Forward and Backward Kernels                          */
/* ========================================================================= */

/* 1. Linear Projection: Y = X * W + b */
void rcre_transformer_linear_forward(float *out, const float *x, const float *w, const float *b, int N, int Din, int Dout);
void rcre_transformer_linear_backward(float *dx, float *dw, float *db, const float *dout, const float *x, const float *w, int N, int Din, int Dout);

/* 2. GELU Non-linearity */
RCRE_NODISCARD float rcre_transformer_gelu_scalar(float x);
RCRE_NODISCARD float rcre_transformer_gelu_scalar_backward(float x, float dout);
void rcre_transformer_gelu_forward(float *out, const float *x, int N);
void rcre_transformer_gelu_backward(float *dx, const float *x, const float *dout, int N);

/* 3. Layer Normalization (Pre-norm Transformer standard) */
void rcre_transformer_layernorm_forward(float *out, float *mean, float *rstd, const float *x, const float *weight, const float *bias, int N, int C);
void rcre_transformer_layernorm_backward(float *dx, float *dweight, float *dbias, const float *dout, const float *x, const float *mean, const float *rstd, const float *weight, int N, int C);

/* 4. Numerically Stable Softmax */
void rcre_transformer_softmax_forward(float *out, const float *inp, int N, int C);
void rcre_transformer_softmax_backward(float *dinp, const float *dout, const float *out, int N, int C);

/* 5. Causal Multi-Head Self-Attention */
void rcre_transformer_attention_forward(
    float *out, float *att_scores,
    const float *q, const float *k, const float *v,
    int B, int T, int C, int H
);
void rcre_transformer_attention_backward(
    float *dq, float *dk, float *dv,
    float *datt_scores,
    const float *dout, const float *att_scores,
    const float *q, const float *k, const float *v,
    int B, int T, int C, int H
);

/* 6. Cross-Entropy Loss with Softmax over Vocabulary */
float rcre_transformer_cross_entropy_forward(float *probs, const float *logits, const int *targets, int N, int V);
void rcre_transformer_cross_entropy_backward(float *dlogits, const float *probs, const int *targets, int N, int V);

/* ========================================================================= */
/* Model Lifecycle, Forward, Backward & KV-Cache                             */
/* ========================================================================= */

RCRE_NODISCARD RCRE_GPTModel* rcre_gpt_create(RCRE_GPTConfig config, RCRE_Arena *arena);
void rcre_gpt_init_weights(RCRE_GPTModel *model, uint64_t *rng_state);
void rcre_gpt_zero_grads(RCRE_GPTModel *model);
void rcre_gpt_free(RCRE_GPTModel *model);

RCRE_NODISCARD RCRE_GPTActs* rcre_gpt_acts_create(RCRE_GPTConfig config, int B, int T, RCRE_Arena *arena);
/* num_layers is stored in the struct itself; no need to remember it. */
void rcre_gpt_acts_free(RCRE_GPTActs *acts);

/* Returns -1.0f when any input/target token is outside [0, vocab_size)
 * (unambiguous sentinel instead of an out-of-bounds read). */
float rcre_gpt_forward(RCRE_GPTModel *model, RCRE_GPTActs *acts, const int *inputs, const int *targets, int B, int T);
void rcre_gpt_backward(RCRE_GPTModel *model, RCRE_GPTActs *acts, const int *inputs, const int *targets, int B, int T);

/* KV-Cache Functions */
RCRE_NODISCARD RCRE_KVCache* rcre_kv_cache_create(RCRE_GPTConfig config, RCRE_Arena *arena);
RCRE_NODISCARD RCRE_KVCache* rcre_kv_cache_create_ex(RCRE_GPTConfig config, RCRE_KVDType dtype, RCRE_Arena *arena);
void rcre_kv_cache_reset(RCRE_KVCache *cache);
void rcre_kv_cache_free(RCRE_KVCache *cache);
/* Returns false on invalid pos/token or allocation failure (out_logits
 * left unchanged). */
bool rcre_gpt_forward_token(RCRE_GPTModel *model, RCRE_KVCache *cache, int token, int pos, float *out_logits);
/* Batched prefill / chunked forward pass writing tokens[0..num_tokens-1]
 * starting at start_pos into cache. If out_last_logits is non-NULL, runs
 * final LayerNorm + LM head on the last token only. */
bool rcre_gpt_forward_tokens(RCRE_GPTModel *model, RCRE_KVCache *cache, const int *tokens, int num_tokens, int start_pos, float *out_last_logits);

/* ========================================================================= */
/* Tokenization Subsystems                                                   */
/* ========================================================================= */

/* Character Tokenizer */
void rcre_char_tokenizer_init(RCRE_CharTokenizer *tok);
bool rcre_char_tokenizer_train_from_file(RCRE_CharTokenizer *tok, const char *filepath);
bool rcre_char_tokenizer_save(const RCRE_CharTokenizer *tok, const char *filepath);
bool rcre_char_tokenizer_load(RCRE_CharTokenizer *tok, const char *filepath);
/* Writes at most max_tokens ids (truncates longer texts); unknown characters
 * are skipped. Returns the number of ids written. */
int rcre_char_tokenizer_encode(const RCRE_CharTokenizer *tok, const char *text, size_t len, int *out_tokens, int max_tokens);
size_t rcre_char_tokenizer_decode(const RCRE_CharTokenizer *tok, const int *tokens, size_t num_tokens, char *out_text, size_t max_out_len);
void rcre_char_tokenizer_print_info(const RCRE_CharTokenizer *tok);

/* Byte-Pair Encoding (BPE) Tokenizer */
/* Heap-owned (malloc); the only transformer object without an arena mode.
 * id_to_token_str is sized for the 2048-vocab ceiling enforced by train/load. */
RCRE_NODISCARD RCRE_BPETokenizer* rcre_bpe_create(void);
bool rcre_bpe_train_from_file(RCRE_BPETokenizer *tok, const char *filepath, int target_vocab_size);
bool rcre_bpe_save(const RCRE_BPETokenizer *tok, const char *filepath);
bool rcre_bpe_load(RCRE_BPETokenizer *tok, const char *filepath);
int rcre_bpe_encode(const RCRE_BPETokenizer *tok, const char *text, size_t text_len, int *out_tokens, int max_tokens);
size_t rcre_bpe_decode(const RCRE_BPETokenizer *tok, const int *tokens, size_t num_tokens, char *out_text, size_t max_out_len);
void rcre_bpe_print_summary(const RCRE_BPETokenizer *tok);
void rcre_bpe_free(RCRE_BPETokenizer *tok);

/* ========================================================================= */
/* Dataset & DataLoader                                                      */
/* ========================================================================= */

RCRE_NODISCARD RCRE_GPTDataLoader* rcre_gpt_dataloader_create(const char *filepath, const RCRE_CharTokenizer *tok, int batch_size, int seq_len);
void rcre_gpt_dataloader_next_batch_random(RCRE_GPTDataLoader *loader, int *x_batch, int *y_batch, uint64_t *rng_state);
void rcre_gpt_dataloader_next_batch_sequential(RCRE_GPTDataLoader *loader, int *x_batch, int *y_batch);
void rcre_gpt_dataloader_reset(RCRE_GPTDataLoader *loader);
void rcre_gpt_dataloader_free(RCRE_GPTDataLoader *loader);

/* ========================================================================= */
/* Optimization & Text Generation                                            */
/* ========================================================================= */

RCRE_NODISCARD float rcre_gpt_get_scheduled_lr(const RCRE_GPTAdamWConfig *cfg, int step);
float rcre_gpt_clip_gradients(float *grads, size_t num_params, float max_norm);
void rcre_gpt_adamw_step(RCRE_GPTModel *model, RCRE_GPTAdamWConfig *cfg);

/* Returns a token in [0, vocab_size), or -1 on allocation failure. */
int rcre_gpt_sample_token(const float *logits, int vocab_size, float temperature, int top_k, uint64_t *rng_state);
/*
 * Convenience demo driver: encodes `prompt` with the CHARACTER tokenizer,
 * prints the generated text to stdout, and returns the number of new tokens
 * generated (0 on setup failure). For programmatic use (or BPE models),
 * drive rcre_gpt_forward_token + rcre_gpt_sample_token directly.
 */
int rcre_gpt_generate(
    RCRE_GPTModel *model,
    const RCRE_CharTokenizer *tok,
    const char *prompt,
    const RCRE_GPTGenerateConfig *gen_cfg,
    uint64_t *rng_state
);

bool rcre_gpt_save_checkpoint(const RCRE_GPTModel *model, const char *filepath);
bool rcre_gpt_load_checkpoint(RCRE_GPTModel *model, const char *filepath);

/**
 * @brief Binds an RCRE_GPTModel's internal layer weight pointers (wte, wpe,
 *        blocks[0..L-1], ln_f, head_w) directly to an external 64-byte aligned
 *        memory buffer (e.g. a zero-copy mmap'd .safetensors or .npy view).
 * @param model Target initialized GPT model.
 * @param external_params 64-byte aligned read/write or read-only float buffer.
 * @param num_floats Element count of external_params (must equal model->num_params).
 * @return RCRE_OK on success, RCRE_ERR_INVALID_ARG on size or alignment mismatch.
 */
RCRE_NODISCARD int rcre_gpt_bind_weights_zero_copy(
    RCRE_GPTModel *model,
    const float *external_params,
    size_t num_floats
);

/**
 * @brief Serializes an RCRE_GPTModel's parameters into a 64-byte aligned
 *        Hugging Face .safetensors archive ("gpt.params") via rcre_io.
 * @param model Trained GPT model.
 * @param filepath Destination .safetensors file path.
 * @param scratch Transient arena for JSON header assembly.
 * @return RCRE_OK on success, error code otherwise.
 */
RCRE_NODISCARD int rcre_gpt_save_safetensors(
    const RCRE_GPTModel *model,
    const char *filepath,
    RCRE_Arena *scratch
);

/**
 * @brief Memory-maps a .safetensors checkpoint and binds its 64-byte aligned
 *        weights directly into model with ZERO memory copies.
 * @param model Target GPT model with matching RCRE_GPTConfig.
 * @param filepath Source .safetensors file path.
 * @param out_archive Output archive handle (must stay open while model is used).
 * @return RCRE_OK on success, error code otherwise.
 */
RCRE_NODISCARD int rcre_gpt_load_safetensors_zero_copy(
    RCRE_GPTModel *model,
    const char *filepath,
    struct RCRE_SafeTensorsArchive *out_archive
);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_TRANSFORMER_H */
