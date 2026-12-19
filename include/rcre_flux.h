/**
 * @file rcre_flux.h
 * @brief Native ISO C23 FLUX.1-schnell Text-to-Image Inference Engine (Apache-2.0 Weights)
 *
 * Full end-to-end, zero-dependency local Text-to-Image pipeline built on RCRE:
 *   - CLIP-L (ViT-L/14, 12 layers, Byte-BPE tokenizer) from GGUF
 *   - T5-XXL (24 layers, SentencePiece Unigram Viterbi tokenizer, Q4_0/Q8_0/F16) from GGUF
 *   - FLUX.1-schnell 12B MMDiT (19 Double-Stream + 38 Single-Stream blocks, 3D RoPE,
 *     QK-RMSNorm, AdaLN-Zero, 4-step Rectified Flow ODE) from GGUF
 *   - FLUX 16-channel AutoencoderKL VAE Decoder (8x spatial upsampling) from GGUF
 *   - Hardware-accelerated via Apple Metal + MPS (16+ TFLOPS Q4_0/F16 GEMM) with
 *     automatic multi-threaded CPU HAL fallback.
 */

#ifndef RCRE_FLUX_H
#define RCRE_FLUX_H

#include "rcre_core.h"
#include "rcre_llm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char* dit_gguf;      /* flux1-schnell-Q4_0.gguf (or Q8_0 / F16) */
    const char* t5_gguf;       /* t5xxl-Q4_0.gguf (or Q8_0 / F16)         */
    const char* clip_gguf;     /* clip_l-f16.gguf (or Q8_0)               */
    const char* vae_gguf;      /* ae-f16.gguf                             */
    const char* clip_vocab;    /* clip_vocab.json                         */
    const char* clip_merges;   /* clip_merges.txt                         */
    const char* t5_tokenizer;  /* t5_tokenizer.json                       */
} RCRE_FluxPaths;

typedef void (*rcre_flux_progress_fn)(
    const char* stage, int step, int total_steps, double elapsed_ms, void* user_data);

typedef struct RCRE_FluxLoRASet RCRE_FluxLoRASet;

typedef struct {
    uint32_t                width;        /* Multiple of 16 (default 512, supports 512..1024) */
    uint32_t                height;       /* Multiple of 16 (default 512, supports 512..1024) */
    uint32_t                steps;        /* Default 4 for FLUX.1-schnell (1..8)              */
    uint64_t                seed;         /* Deterministic RNG seed (0 -> default seed)       */
    uint32_t                t5_max_len;   /* Default 256 for FLUX.1-schnell                   */
    uint32_t                num_threads;  /* 0 = auto detect                                  */
    rcre_flux_progress_fn   progress_cb;  /* Optional stage/step callback                     */
    void*                   user_data;
    const RCRE_FluxLoRASet* loras;        /* Optional multi-LoRA adapter set (NULL = base)    */
} RCRE_FluxGenConfig;

/* Opaque tokenizer & pipeline handles */
typedef struct RCRE_ClipTokenizer RCRE_ClipTokenizer;
typedef struct RCRE_T5Tokenizer   RCRE_T5Tokenizer;
typedef struct RCRE_FluxPipeline  RCRE_FluxPipeline;

/* --- Tokenizers --- */
RCRE_API RCRE_NODISCARD RCRE_ClipTokenizer* rcre_clip_tok_load(const char* vocab_json, const char* merges_txt);
RCRE_API void rcre_clip_tok_free(RCRE_ClipTokenizer* tok);
/** Tokenizes prompt into fixed 77-token array (BOS=49406, EOS=49407); returns EOS index. */
RCRE_API RCRE_NODISCARD size_t rcre_clip_tok_encode(const RCRE_ClipTokenizer* tok, const char* prompt, uint32_t out_ids[77]);

RCRE_API RCRE_NODISCARD RCRE_T5Tokenizer* rcre_t5_tok_load(const char* tokenizer_json);
RCRE_API void rcre_t5_tok_free(RCRE_T5Tokenizer* tok);
/** Tokenizes prompt into max_len array (EOS=1, PAD=0); returns token count incl. EOS. */
RCRE_API RCRE_NODISCARD size_t rcre_t5_tok_encode(const RCRE_T5Tokenizer* tok, const char* prompt, uint32_t* out_ids, size_t max_len);

/* --- Modular Stage Entrypoints (for parity testing & custom workflows) --- */

/** Runs CLIP-L text encoder on 77 token IDs -> out_pooled[768]. */
RCRE_API RCRE_NODISCARD int rcre_flux_clip_encode(
    const RCRE_GGUFFile* clip_gguf,
    const uint32_t token_ids[77],
    size_t eos_pos,
    RCRE_ThreadPool* pool,
    float out_pooled[768]
);

/** Runs T5-XXL text encoder on seq_len token IDs -> out_hidden[seq_len * 4096]. */
RCRE_API RCRE_NODISCARD int rcre_flux_t5_encode(
    const RCRE_GGUFFile* t5_gguf,
    const uint32_t* token_ids,
    size_t seq_len,
    RCRE_ThreadPool* pool,
    float* out_hidden
);

/** Decodes scaled FLUX latent z[16, lat_h, lat_w] -> out_rgb_u8[lat_h*8 * lat_w*8 * 3]. */
RCRE_API RCRE_NODISCARD int rcre_flux_vae_decode(
    const RCRE_GGUFFile* vae_gguf,
    const float* z_latent,
    size_t lat_h,
    size_t lat_w,
    RCRE_ThreadPool* pool,
    uint8_t* out_rgb_u8
);

/** Encodes RGB image [img_h, img_w, 3] (H, W multiples of 8) -> scaled FLUX latent [16, H/8, W/8]. */
RCRE_API RCRE_NODISCARD int rcre_flux_vae_encode(
    const RCRE_GGUFFile* vae_gguf,
    const uint8_t* rgb_u8,
    size_t img_h,
    size_t img_w,
    RCRE_ThreadPool* pool,
    float* out_latent
);

/** Single FLUX.1-schnell MMDiT velocity prediction: v_out[16, lat_h, lat_w]. */
RCRE_API RCRE_NODISCARD int rcre_flux_dit_forward(
    const RCRE_GGUFFile* dit_gguf,
    const float* x_latent,       /* [16, lat_h, lat_w] (lat_h, lat_w even) */
    size_t lat_h,
    size_t lat_w,
    float timestep,              /* Flow sigma in [0, 1]                   */
    const float clip_pooled[768],
    const float* t5_hidden,      /* [t5_len, 4096]                         */
    size_t t5_len,
    RCRE_ThreadPool* pool,
    float* out_velocity          /* [16, lat_h, lat_w]                     */
);

/* --- High-Level Pipeline API --- */
RCRE_API RCRE_NODISCARD RCRE_FluxPipeline* rcre_flux_open(const RCRE_FluxPaths* paths);
RCRE_API void rcre_flux_close(RCRE_FluxPipeline* pipe);

/**
 * @brief Generates a photorealistic RGB image [height * width * 3] (uint8_t, HWC)
 *        using FLUX.1-schnell's 4-step Rectified Flow pipeline.
 */
RCRE_API RCRE_NODISCARD int rcre_flux_generate(
    RCRE_FluxPipeline* pipe,
    const char* prompt,
    const RCRE_FluxGenConfig* cfg,
    uint8_t* out_rgb_u8
);

/* ========================================================================= */
/* Cryptographic Provenance (FIPS 180-4 SHA-256)                             */
/* ========================================================================= */

RCRE_API void rcre_flux_sha256_bytes(const void* data, size_t len, char out_hex[65]);
RCRE_API RCRE_NODISCARD int rcre_flux_sha256_file(const char* filepath, char out_hex[65]);

/* ========================================================================= */
/* Commercial Multi-LoRA Runtime & Dual-Format (.rlora + .safetensors) I/O   */
/* ========================================================================= */

typedef enum {
    RCRE_FLUX_LORA_TARGET_ATTN        = 0, /* 152 layers: double qkv/proj + single linear1/linear2 */
    RCRE_FLUX_LORA_TARGET_ALL         = 1, /* 228 layers: + double img_mlp/txt_mlp                 */
    RCRE_FLUX_LORA_TARGET_DOUBLE_ATTN = 2  /*  76 layers: double qkv/proj only (fast preset)       */
} RCRE_FluxLoRATargetPreset;

typedef struct {
    char   target[96]; /* Canonical BFL name, e.g. "double_blocks.0.img_attn.qkv" */
    size_t in_dim;     /* K */
    size_t out_dim;    /* N */
    size_t rank;       /* r */
    float  alpha;      /* scaling numerator: effective factor = scale * alpha / rank */
    float* A;          /* [rank, in_dim] row-major */
    float* B;          /* [out_dim, rank] row-major */
} RCRE_FluxLoRALayer;

typedef struct {
    char     base_model[128];
    char     base_sha256[65];
    char     dataset_sha256[65];
    char     trigger_word[128];
    char     license[64];
    uint32_t rank;
    float    alpha;
    uint32_t train_steps;
} RCRE_FluxLoRAMeta;

typedef struct {
    RCRE_FluxLoRAMeta   meta;
    RCRE_FluxLoRALayer* layers;
    size_t              n_layers;
    size_t              cap_layers;
} RCRE_FluxLoRA;

#define RCRE_FLUX_MAX_ACTIVE_LORAS 16

struct RCRE_FluxLoRASet {
    const RCRE_FluxLoRA* adapters[RCRE_FLUX_MAX_ACTIVE_LORAS];
    float                scales[RCRE_FLUX_MAX_ACTIVE_LORAS];
    size_t               count;
};

RCRE_API RCRE_NODISCARD int rcre_flux_lora_create_for_dit(
    const RCRE_GGUFFile* dit_gguf,
    uint32_t rank,
    float alpha,
    RCRE_FluxLoRATargetPreset preset,
    uint64_t seed,
    RCRE_FluxLoRA* out_lora
);
RCRE_API void rcre_flux_lora_free(RCRE_FluxLoRA* lora);

RCRE_API RCRE_NODISCARD RCRE_FluxLoRALayer* rcre_flux_lora_find_mut(RCRE_FluxLoRA* lora, const char* target_or_wname);
RCRE_API RCRE_NODISCARD const RCRE_FluxLoRALayer* rcre_flux_lora_find(const RCRE_FluxLoRA* lora, const char* target_or_wname);

RCRE_API RCRE_NODISCARD int rcre_flux_lora_save_rlora(const RCRE_FluxLoRA* lora, const char* path, bool save_f16);
RCRE_API RCRE_NODISCARD int rcre_flux_lora_load_rlora(const char* path, RCRE_FluxLoRA* out_lora);
RCRE_API RCRE_NODISCARD int rcre_flux_lora_save_safetensors(const RCRE_FluxLoRA* lora, const char* path, bool save_f16);
RCRE_API RCRE_NODISCARD int rcre_flux_lora_load_safetensors(const char* path, RCRE_FluxLoRA* out_lora);
/** Auto-detects .rlora (GGUF magic) vs .safetensors. */
RCRE_API RCRE_NODISCARD int rcre_flux_lora_load(const char* path, RCRE_FluxLoRA* out_lora);

/** Adds sum_k scale_k * (alpha_k/r_k) * ((X @ A_k^T) @ B_k^T) to Y[M, N]. */
RCRE_API RCRE_NODISCARD int rcre_flux_lora_apply_linear(
    const RCRE_FluxLoRASet* loras,
    const char* w_name,
    const float* X,
    size_t M, size_t K, size_t N,
    float* Y
);

/** Single FLUX.1-schnell MMDiT velocity prediction with optional Multi-LoRA composition. */
RCRE_API RCRE_NODISCARD int rcre_flux_dit_forward_lora(
    const RCRE_GGUFFile* dit_gguf,
    const RCRE_FluxLoRASet* loras,
    const float* x_latent,
    size_t lat_h,
    size_t lat_w,
    float timestep,
    const float clip_pooled[768],
    const float* t5_hidden,
    size_t t5_len,
    RCRE_ThreadPool* pool,
    float* out_velocity
);

/** Exposes loaded GGUFs/tokenizers on an open pipeline for caching & training workflows. */
RCRE_API RCRE_NODISCARD const RCRE_GGUFFile* rcre_flux_pipe_dit(const RCRE_FluxPipeline* pipe);
RCRE_API RCRE_NODISCARD const RCRE_GGUFFile* rcre_flux_pipe_vae(const RCRE_FluxPipeline* pipe);
RCRE_API RCRE_NODISCARD const RCRE_GGUFFile* rcre_flux_pipe_clip(const RCRE_FluxPipeline* pipe);
RCRE_API RCRE_NODISCARD const RCRE_GGUFFile* rcre_flux_pipe_t5(const RCRE_FluxPipeline* pipe);

/* ========================================================================= */
/* Dataset Latent/Embedding Cache (.rcache) & Provenance                     */
/* ========================================================================= */

typedef struct {
    char*  caption;
    char   image_sha256[65];
    float* latent;       /* [16, lat_h, lat_w] */
    float* clip_pooled;  /* [768]              */
    float* t5_hidden;    /* [t5_len, 4096]     */
} RCRE_FluxCachedSample;

typedef struct {
    uint32_t               width;
    uint32_t               height;
    uint32_t               lat_h;
    uint32_t               lat_w;
    uint32_t               t5_len;
    char                   base_sha256[65];
    char                   dataset_sha256[65];
    size_t                 n_samples;
    RCRE_FluxCachedSample* samples;
} RCRE_FluxDatasetCache;

/**
 * @brief Scans dataset_dir for images (.png/.jpg/.jpeg/.bmp/.ppm) paired with .txt captions,
 *        center-crops & resizes to width x height, encodes via VAE + CLIP-L + T5-XXL,
 *        writes binary cache_out_path (.rcache) and <cache_out_path>.provenance.json.
 */
RCRE_API RCRE_NODISCARD int rcre_flux_cache_dataset(
    RCRE_FluxPipeline* pipe,
    const char* dataset_dir,
    const char* cache_out_path,
    uint32_t width,
    uint32_t height,
    uint32_t t5_len,
    uint32_t num_threads
);

RCRE_API RCRE_NODISCARD int rcre_flux_cache_load(const char* cache_path, RCRE_FluxDatasetCache* out_cache);
RCRE_API void rcre_flux_cache_free(RCRE_FluxDatasetCache* cache);

/* ========================================================================= */
/* Native ISO C23 + Apple Metal Block-Checkpointed QLoRA Trainer             */
/* ========================================================================= */

typedef void (*rcre_flux_train_cb)(
    uint32_t step, uint32_t total_steps, float loss, float ema_loss,
    float lr, float grad_norm, double step_ms, void* user_data);

typedef struct {
    uint32_t                  rank;            /* Default 8 (or 16)                      */
    float                     alpha;           /* Default == rank                        */
    RCRE_FluxLoRATargetPreset target_preset;   /* Default RCRE_FLUX_LORA_TARGET_ATTN     */
    uint32_t                  steps;           /* Optimizer steps (default 100)          */
    uint32_t                  grad_accum;      /* Gradient accumulation steps (default 1)*/
    float                     lr;              /* Peak learning rate (default 1e-4)      */
    float                     weight_decay;    /* AdamW weight decay (default 1e-2)      */
    uint32_t                  warmup_steps;    /* Linear warmup steps (default 10)       */
    float                     max_grad_norm;   /* Global L2 clip (default 1.0)           */
    uint64_t                  seed;            /* Deterministic RNG seed (default 42)    */
    uint32_t                  num_threads;     /* 0 = auto                               */
    uint32_t                  save_every;      /* Checkpoint interval (0 = only at end)  */
    bool                      save_f16;        /* Store weights in F16 (default true)    */
    const char*               trigger_word;    /* Recorded in provenance metadata        */
    const char*               out_rlora_path;  /* Output .rlora path                     */
    const char*               out_st_path;     /* Optional .safetensors export path      */
    const char*               resume_path;     /* Optional existing .rlora/.safetensors  */
    rcre_flux_train_cb        progress_cb;
    void*                     user_data;
} RCRE_FluxTrainConfig;

RCRE_API RCRE_NODISCARD int rcre_flux_train_qlora(
    const RCRE_GGUFFile* dit_gguf,
    const RCRE_FluxDatasetCache* cache,
    const RCRE_FluxTrainConfig* cfg,
    RCRE_FluxLoRA* out_lora
);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_FLUX_H */
