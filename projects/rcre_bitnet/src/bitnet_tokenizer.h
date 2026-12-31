/**
 * @file bitnet_tokenizer.h
 * @brief Native ISO C23 Llama-3 Byte-Level BPE Tokenizer for BitNet-b1.58-2B-4T
 *        Loads Hugging Face tokenizer.json (128K vocab + 280K merges + 256 added tokens).
 */

#ifndef RCRE_BITNET_TOKENIZER_H
#define RCRE_BITNET_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BITNET_TOK_BOS_DEFAULT 128000
#define BITNET_TOK_EOS_DEFAULT 128001
#define BITNET_TOK_EOT_DEFAULT 128009

typedef struct BitNetTokenizer BitNetTokenizer;

BitNetTokenizer* bitnet_tok_load(const char* tokenizer_json_path);
void             bitnet_tok_free(BitNetTokenizer* tok);

size_t bitnet_tok_encode(const BitNetTokenizer* tok, const char* text, size_t len,
                         bool allow_special, int32_t* out_ids, size_t max_ids);

size_t bitnet_tok_encode_raw(const BitNetTokenizer* tok, const char* prompt,
                             bool add_bos, int32_t* out_ids, size_t max_ids);

/** Formats prompt using BitNet-b1.58-2B-4T's exact chat_template:
 *  <|begin_of_text|>[System: <sys><|eot_id|>]User: <user><|eot_id|>Assistant:  */
size_t bitnet_tok_format_chat(const BitNetTokenizer* tok,
                              const char* system_prompt,
                              const char* user_prompt,
                              int32_t* out_ids, size_t max_ids);

size_t bitnet_tok_decode_piece(const BitNetTokenizer* tok, int32_t id,
                               char* out_buf, size_t buf_cap);
size_t bitnet_tok_decode(const BitNetTokenizer* tok, const int32_t* ids, size_t n_ids,
                         char* out_buf, size_t buf_cap);

int32_t bitnet_tok_bos_id(const BitNetTokenizer* tok);
int32_t bitnet_tok_eos_id(const BitNetTokenizer* tok);
int32_t bitnet_tok_eot_id(const BitNetTokenizer* tok);
bool    bitnet_tok_is_eos(const BitNetTokenizer* tok, int32_t id);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_BITNET_TOKENIZER_H */
