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

#include "rcre.h"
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

typedef struct {
    uint32_t              width;        /* Multiple of 16 (default 512, supports 512..1024) */
    uint32_t              height;       /* Multiple of 16 (default 512, supports 512..1024) */
    uint32_t              steps;        /* Default 4 for FLUX.1-schnell (1..8)              */
    uint64_t              seed;         /* Deterministic RNG seed (0 -> default seed)       */
    uint32_t              t5_max_len;   /* Default 256 for FLUX.1-schnell                   */
    uint32_t              num_threads;  /* 0 = auto detect                                  */
    rcre_flux_progress_fn progress_cb;  /* Optional stage/step callback                     */
    void*                 user_data;
} RCRE_FluxGenConfig;

/* Opaque tokenizer & pipeline handles */
typedef struct RCRE_ClipTokenizer RCRE_ClipTokenizer;
typedef struct RCRE_T5Tokenizer   RCRE_T5Tokenizer;
typedef struct RCRE_FluxPipeline  RCRE_FluxPipeline;

/* --- Tokenizers --- */
RCRE_NODISCARD RCRE_ClipTokenizer* rcre_clip_tok_load(const char* vocab_json, const char* merges_txt);
void rcre_clip_tok_free(RCRE_ClipTokenizer* tok);
/** Tokenizes prompt into fixed 77-token array (BOS=49406, EOS=49407); returns EOS index. */
RCRE_NODISCARD size_t rcre_clip_tok_encode(const RCRE_ClipTokenizer* tok, const char* prompt, uint32_t out_ids[77]);

RCRE_NODISCARD RCRE_T5Tokenizer* rcre_t5_tok_load(const char* tokenizer_json);
void rcre_t5_tok_free(RCRE_T5Tokenizer* tok);
/** Tokenizes prompt into max_len array (EOS=1, PAD=0); returns token count incl. EOS. */
RCRE_NODISCARD size_t rcre_t5_tok_encode(const RCRE_T5Tokenizer* tok, const char* prompt, uint32_t* out_ids, size_t max_len);

/* --- Modular Stage Entrypoints (for parity testing & custom workflows) --- */

/** Runs CLIP-L text encoder on 77 token IDs -> out_pooled[768]. */
RCRE_NODISCARD int rcre_flux_clip_encode(
    const RCRE_GGUFFile* clip_gguf,
    const uint32_t token_ids[77],
    size_t eos_pos,
    RCRE_ThreadPool* pool,
    float out_pooled[768]
);

/** Runs T5-XXL text encoder on seq_len token IDs -> out_hidden[seq_len * 4096]. */
RCRE_NODISCARD int rcre_flux_t5_encode(
    const RCRE_GGUFFile* t5_gguf,
    const uint32_t* token_ids,
    size_t seq_len,
    RCRE_ThreadPool* pool,
    float* out_hidden
);

/** Decodes scaled FLUX latent z[16, lat_h, lat_w] -> out_rgb_u8[lat_h*8 * lat_w*8 * 3]. */
RCRE_NODISCARD int rcre_flux_vae_decode(
    const RCRE_GGUFFile* vae_gguf,
    const float* z_latent,
    size_t lat_h,
    size_t lat_w,
    RCRE_ThreadPool* pool,
    uint8_t* out_rgb_u8
);

/** Single FLUX.1-schnell MMDiT velocity prediction: v_out[16, lat_h, lat_w]. */
RCRE_NODISCARD int rcre_flux_dit_forward(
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
RCRE_NODISCARD RCRE_FluxPipeline* rcre_flux_open(const RCRE_FluxPaths* paths);
void rcre_flux_close(RCRE_FluxPipeline* pipe);

/**
 * @brief Generates a photorealistic RGB image [height * width * 3] (uint8_t, HWC)
 *        using FLUX.1-schnell's 4-step Rectified Flow pipeline.
 */
RCRE_NODISCARD int rcre_flux_generate(
    RCRE_FluxPipeline* pipe,
    const char* prompt,
    const RCRE_FluxGenConfig* cfg,
    uint8_t* out_rgb_u8
);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_FLUX_H */
