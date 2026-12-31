/**
 * @file bitnet_metal.h
 * @brief Apple Metal Single-CommandBuffer GPU Backend for BitNet-b1.58-2B-4T
 */

#ifndef RCRE_BITNET_METAL_H
#define RCRE_BITNET_METAL_H

#include "rcre.h"
#include "rcre_llm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RCRE_BitNetMetal RCRE_BitNetMetal;

#if defined(RCRE_BITNET_METAL) && RCRE_BITNET_METAL

RCRE_NODISCARD RCRE_BitNetMetal* rcre_bitnet_metal_create_from_safetensors(
    const char* dir_path,
    char* gpu_name_out,
    size_t gpu_name_cap,
    size_t* out_body_bytes,
    size_t* out_head_bytes,
    size_t* out_emb_bytes,
    size_t* out_kv_bytes
);

void rcre_bitnet_metal_reset(RCRE_BitNetMetal* m);
void rcre_bitnet_metal_free(RCRE_BitNetMetal* m);

RCRE_NODISCARD int rcre_bitnet_metal_prefill(
    RCRE_BitNetMetal* m,
    const int32_t* tokens,
    size_t n_tokens,
    float* out_logits,
    int32_t* out_argmax
);

RCRE_NODISCARD int rcre_bitnet_metal_decode_token(
    RCRE_BitNetMetal* m,
    int32_t token,
    size_t pos,
    float* out_logits,
    int32_t* out_argmax
);

RCRE_NODISCARD const RCRE_LlamaConfig* rcre_bitnet_metal_config(const RCRE_BitNetMetal* m);

#endif /* RCRE_BITNET_METAL */

#ifdef __cplusplus
}
#endif

#endif /* RCRE_BITNET_METAL_H */
