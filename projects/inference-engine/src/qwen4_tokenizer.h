/**
 * @file qwen4_tokenizer.h
 * @brief Native ISO C23 Byte-Level BPE Tokenizer for Qwen4 (248,320 vocab)
 *        with Qwen4 ChatML + Reasoning Effort Template Formatting.
 */

#ifndef RCRE_INFER_QWEN4_TOK_H
#define RCRE_INFER_QWEN4_TOK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN4_TOK_ENDOFTEXT  248044
#define QWEN4_TOK_IM_START   248045
#define QWEN4_TOK_IM_END     248046
#define QWEN4_TOK_THINK_OPEN 248068
#define QWEN4_TOK_THINK_CLOSE 248069

typedef struct Qwen4Tokenizer Qwen4Tokenizer;

typedef struct {
    const char* role;    /* "system", "user", "assistant" */
    const char* content;
} Qwen4ChatMessage;

Qwen4Tokenizer* qwen4_tok_load(const char* tokenizer_json_path);
void            qwen4_tok_free(Qwen4Tokenizer* tok);

/** Encodes raw text (recognizing special tokens when allow_special=true). Returns token count. */
size_t qwen4_tok_encode(const Qwen4Tokenizer* tok, const char* text, size_t len,
                        bool allow_special, int32_t* out_ids, size_t max_ids);

/** Decodes a single token ID into UTF-8 bytes in `out_buf` (null-terminated). Returns byte length. */
size_t qwen4_tok_decode_piece(const Qwen4Tokenizer* tok, int32_t id, char* out_buf, size_t buf_cap);
size_t qwen4_tok_decode(const Qwen4Tokenizer* tok, const int32_t* ids, size_t n_ids,
                        char* out_buf, size_t buf_cap);

/** Formats a multi-turn conversation using Qwen4's exact ChatML + reasoning_effort template and encodes to token IDs. */
size_t qwen4_tok_apply_chat_template(
    const Qwen4Tokenizer* tok,
    const Qwen4ChatMessage* messages,
    size_t n_messages,
    const char* reasoning_effort, /* "off", "low", "high" */
    int32_t* out_ids,
    size_t max_ids
);
static inline size_t qwen4_tok_encode_chat(
    const Qwen4Tokenizer* tok,
    const Qwen4ChatMessage* messages,
    size_t n_messages,
    const char* reasoning_effort,
    int32_t* out_ids,
    size_t max_ids)
{
    return qwen4_tok_apply_chat_template(tok, messages, n_messages, reasoning_effort, out_ids, max_ids);
}
int32_t qwen4_tok_eos_id(const Qwen4Tokenizer* tok);
int32_t qwen4_tok_im_end_id(const Qwen4Tokenizer* tok);
int32_t qwen4_tok_think_end_id(const Qwen4Tokenizer* tok);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_INFER_QWEN4_TOK_H */
