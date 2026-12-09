/**
 * @file qwen4_tokenizer.c
 * @brief Native ISO C23 Qwen4 Byte-Level BPE Tokenizer (loads Hugging Face tokenizer.json).
 */

#include "qwen4_tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char*   str;
    int32_t id;
} SpecialTok;

struct Qwen4Tokenizer {
    size_t   vocab_cap;     /* Max token ID + 1 (248320) */
    char**   id_to_piece;   /* Raw GPT-2 byte-level UTF-8 piece */
    char**   id_to_bytes;   /* Decoded raw UTF-8 bytes */
    size_t*  id_to_blen;

    /* Piece string -> token ID open-addressing hash map */
    char**   v_keys;
    int32_t* v_vals;
    size_t   v_cap;

    /* Merge "left right" -> rank (0 = highest priority) open-addressing hash map */
    uint64_t* m_keys;       /* ((uint64_t)id_a << 32) | (uint32_t)id_b */
    uint32_t* m_ranks;      /* rank + 1 (0 = empty) */
    size_t    m_cap;

    /* Special/control tokens */
    SpecialTok* specials;
    size_t      n_specials;
    int32_t     eos_id;
    int32_t     im_start_id;
    int32_t     im_end_id;
    int32_t     think_start_id;
    int32_t     think_end_id;

    /* GPT-2 ByteLevel tables */
    char        byte_to_utf8[256][4];
    uint8_t     byte_to_ulen[256];
    int16_t     cp_to_byte[512];
};

static uint64_t fnv1a_bytes(const char* s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static void init_gpt2_byte_tables(Qwen4Tokenizer* tok) {
    for (int i = 0; i < 512; ++i) tok->cp_to_byte[i] = -1;
    bool keep[256] = {false};
    for (int b = 33; b <= 126; ++b) keep[b] = true;
    for (int b = 161; b <= 172; ++b) keep[b] = true;
    for (int b = 174; b <= 255; ++b) keep[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        int cp = keep[b] ? b : (256 + extra++);
        tok->cp_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            tok->byte_to_utf8[b][0] = (char)cp;
            tok->byte_to_utf8[b][1] = '\0';
            tok->byte_to_ulen[b] = 1;
        } else {
            tok->byte_to_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            tok->byte_to_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            tok->byte_to_utf8[b][2] = '\0';
            tok->byte_to_ulen[b] = 2;
        }
    }
}

/* Decode GPT-2 byte-level UTF-8 piece into raw UTF-8 bytes */
static size_t decode_bytelevel(const Qwen4Tokenizer* tok, const char* s, char* out, size_t cap) {
    size_t oi = 0;
    const unsigned char* p = (const unsigned char*)s;
    while (*p) {
        uint32_t cp = 0;
        if (*p < 0x80) { cp = *p++; }
        else if ((*p & 0xE0) == 0xC0 && p[1]) { cp = ((*p & 0x1F) << 6) | (p[1] & 0x3F); p += 2; }
        else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) {
            cp = ((*p & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F); p += 3;
        } else if ((*p & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
            cp = ((*p & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F); p += 4;
        } else { p++; continue; }

        if (cp < 512 && tok->cp_to_byte[cp] >= 0) {
            if (oi < cap) out[oi++] = (char)tok->cp_to_byte[cp];
        } else if (cp < 0x80) {
            if (oi < cap) out[oi++] = (char)cp;
        } else if (cp < 0x800) {
            if (oi + 2 <= cap) { out[oi++] = (char)(0xC0 | (cp >> 6)); out[oi++] = (char)(0x80 | (cp & 0x3F)); }
        } else if (cp < 0x10000) {
            if (oi + 3 <= cap) {
                out[oi++] = (char)(0xE0 | (cp >> 12));
                out[oi++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                out[oi++] = (char)(0x80 | (cp & 0x3F));
            }
        } else {
            if (oi + 4 <= cap) {
                out[oi++] = (char)(0xF0 | (cp >> 18));
                out[oi++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                out[oi++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                out[oi++] = (char)(0x80 | (cp & 0x3F));
            }
        }
    }
    return oi;
}

static void vocab_put(Qwen4Tokenizer* tok, const char* key, int32_t id) {
    size_t mask = tok->v_cap - 1U;
    size_t sl = (size_t)fnv1a_bytes(key, strlen(key)) & mask;
    while (tok->v_keys[sl] != nullptr) {
        if (strcmp(tok->v_keys[sl], key) == 0) { tok->v_vals[sl] = id; return; }
        sl = (sl + 1U) & mask;
    }
    tok->v_keys[sl] = (char*)key;
    tok->v_vals[sl] = id;
}

static int32_t vocab_get(const Qwen4Tokenizer* tok, const char* key, size_t len) {
    size_t mask = tok->v_cap - 1U;
    size_t sl = (size_t)fnv1a_bytes(key, len) & mask;
    while (tok->v_keys[sl] != nullptr) {
        if (strlen(tok->v_keys[sl]) == len && memcmp(tok->v_keys[sl], key, len) == 0) {
            return tok->v_vals[sl];
        }
        sl = (sl + 1U) & mask;
    }
    return -1;
}

static void merge_put(Qwen4Tokenizer* tok, int32_t a, int32_t b, uint32_t rank) {
    uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    size_t mask = tok->m_cap - 1U;
    size_t sl = (size_t)hash_u64(k) & mask;
    while (tok->m_ranks[sl] != 0) {
        if (tok->m_keys[sl] == k) return;
        sl = (sl + 1U) & mask;
    }
    tok->m_keys[sl] = k;
    tok->m_ranks[sl] = rank + 1U;
}

static uint32_t merge_rank(const Qwen4Tokenizer* tok, int32_t a, int32_t b) {
    uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    size_t mask = tok->m_cap - 1U;
    size_t sl = (size_t)hash_u64(k) & mask;
    while (tok->m_ranks[sl] != 0) {
        if (tok->m_keys[sl] == k) return tok->m_ranks[sl] - 1U;
        sl = (sl + 1U) & mask;
    }
    return UINT32_MAX;
}

/* Fast JSON string reader supporting \uXXXX escapes (including surrogate pairs!) */
static size_t json_read_str(const char* s, size_t len, size_t* pos, char* out, size_t cap) {
    while (*pos < len && (s[*pos] == ' ' || s[*pos] == '\t' || s[*pos] == '\r' || s[*pos] == '\n')) (*pos)++;
    if (*pos >= len || s[*pos] != '"') return SIZE_MAX;
    (*pos)++;
    size_t oi = 0;
    while (*pos < len && s[*pos] != '"') {
        char c = s[(*pos)++];
        if (c == '\\' && *pos < len) {
            char e = s[(*pos)++];
            if (e == '"' || e == '\\' || e == '/') { if (oi + 1 < cap) out[oi++] = e; }
            else if (e == 'n') { if (oi + 1 < cap) out[oi++] = '\n'; }
            else if (e == 'r') { if (oi + 1 < cap) out[oi++] = '\r'; }
            else if (e == 't') { if (oi + 1 < cap) out[oi++] = '\t'; }
            else if (e == 'b') { if (oi + 1 < cap) out[oi++] = '\b'; }
            else if (e == 'f') { if (oi + 1 < cap) out[oi++] = '\f'; }
            else if (e == 'u' && *pos + 4 <= len) {
                char hx[5] = { s[*pos], s[*pos+1], s[*pos+2], s[*pos+3], '\0' };
                uint32_t cp = (uint32_t)strtoul(hx, nullptr, 16);
                *pos += 4;
                /* Handle UTF-16 surrogate pairs */
                if (cp >= 0xD800 && cp <= 0xDBFF && *pos + 6 <= len && s[*pos] == '\\' && s[*pos+1] == 'u') {
                    char hx2[5] = { s[*pos+2], s[*pos+3], s[*pos+4], s[*pos+5], '\0' };
                    uint32_t lo = (uint32_t)strtoul(hx2, nullptr, 16);
                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000U + (((cp - 0xD800U) << 10) | (lo - 0xDC00U));
                        *pos += 6;
                    }
                }
                if (cp < 0x80) {
                    if (oi + 1 < cap) out[oi++] = (char)cp;
                } else if (cp < 0x800) {
                    if (oi + 2 < cap) { out[oi++] = (char)(0xC0 | (cp >> 6)); out[oi++] = (char)(0x80 | (cp & 0x3F)); }
                } else if (cp < 0x10000) {
                    if (oi + 3 < cap) {
                        out[oi++] = (char)(0xE0 | (cp >> 12));
                        out[oi++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[oi++] = (char)(0x80 | (cp & 0x3F));
                    }
                } else {
                    if (oi + 4 < cap) {
                        out[oi++] = (char)(0xF0 | (cp >> 18));
                        out[oi++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                        out[oi++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[oi++] = (char)(0x80 | (cp & 0x3F));
                    }
                }
            }
        } else {
            if (oi + 1 < cap) out[oi++] = c;
        }
    }
    if (*pos >= len || s[*pos] != '"') return SIZE_MAX;
    (*pos)++;
    if (cap > 0) out[oi] = '\0';
    return oi;
}

static void skip_ws(const char* s, size_t len, size_t* p) {
    while (*p < len && (s[*p] == ' ' || s[*p] == '\t' || s[*p] == '\r' || s[*p] == '\n')) (*p)++;
}

static int cmp_special_len_desc(const void* a, const void* b) {
    size_t la = strlen(((const SpecialTok*)a)->str);
    size_t lb = strlen(((const SpecialTok*)b)->str);
    return (lb > la) ? 1 : (lb < la ? -1 : 0);
}

Qwen4Tokenizer* qwen4_tok_load(const char* path) {
    if (!path) return nullptr;
    FILE* fp = fopen(path, "rb");
    if (!fp) return nullptr;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    if (fsz <= 0) { fclose(fp); return nullptr; }
    rewind(fp);
    char* buf = (char*)malloc((size_t)fsz + 1U);
    if (!buf) { fclose(fp); return nullptr; }
    size_t len = fread(buf, 1, (size_t)fsz, fp);
    fclose(fp);
    buf[len] = '\0';

    Qwen4Tokenizer* tok = (Qwen4Tokenizer*)calloc(1, sizeof(Qwen4Tokenizer));
    if (!tok) { free(buf); return nullptr; }
    init_gpt2_byte_tables(tok);

    tok->vocab_cap = 262144U;
    tok->id_to_piece = (char**)calloc(tok->vocab_cap, sizeof(char*));
    tok->id_to_bytes = (char**)calloc(tok->vocab_cap, sizeof(char*));
    tok->id_to_blen  = (size_t*)calloc(tok->vocab_cap, sizeof(size_t));
    tok->v_cap = 524288U;
    tok->v_keys = (char**)calloc(tok->v_cap, sizeof(char*));
    tok->v_vals = (int32_t*)calloc(tok->v_cap, sizeof(int32_t));
    tok->m_cap = 1048576U;
    tok->m_keys = (uint64_t*)calloc(tok->m_cap, sizeof(uint64_t));
    tok->m_ranks = (uint32_t*)calloc(tok->m_cap, sizeof(uint32_t));
    tok->eos_id = 248044;
    tok->im_start_id = 248045;
    tok->im_end_id = 248046;
    tok->think_start_id = 248068;
    tok->think_end_id = 248069;

    /* 1. Parse added_tokens array */
    const char* at = strstr(buf, "\"added_tokens\"");
    if (at) {
        size_t p = (size_t)(at - buf);
        while (p < len && buf[p] != '[') p++;
        if (p < len) p++;
        size_t scap = 64;
        tok->specials = (SpecialTok*)calloc(scap, sizeof(SpecialTok));
        while (p < len) {
            skip_ws(buf, len, &p);
            if (p >= len || buf[p] == ']') break;
            if (buf[p] == ',') { p++; continue; }
            if (buf[p] != '{') break;
            p++;
            int32_t tid = -1;
            char content[256] = {0};
            while (p < len) {
                skip_ws(buf, len, &p);
                if (buf[p] == '}') { p++; break; }
                if (buf[p] == ',') { p++; continue; }
                char fk[64];
                if (json_read_str(buf, len, &p, fk, sizeof(fk)) == SIZE_MAX) break;
                skip_ws(buf, len, &p);
                if (p < len && buf[p] == ':') p++;
                skip_ws(buf, len, &p);
                if (strcmp(fk, "id") == 0) {
                    tid = (int32_t)strtol(buf + p, nullptr, 10);
                    while (p < len && (isdigit((unsigned char)buf[p]) || buf[p] == '-')) p++;
                } else if (strcmp(fk, "content") == 0) {
                    json_read_str(buf, len, &p, content, sizeof(content));
                } else {
                    if (buf[p] == '"') { char tmp[256]; json_read_str(buf, len, &p, tmp, sizeof(tmp)); }
                    else { while (p < len && buf[p] != ',' && buf[p] != '}') p++; }
                }
            }
            if (tid >= 0 && (size_t)tid < tok->vocab_cap && content[0]) {
                if (tok->n_specials >= scap) {
                    scap *= 2;
                    tok->specials = (SpecialTok*)realloc(tok->specials, scap * sizeof(SpecialTok));
                }
                tok->specials[tok->n_specials].str = strdup(content);
                tok->specials[tok->n_specials].id  = tid;
                tok->n_specials++;
                tok->id_to_piece[tid] = strdup(content);
                tok->id_to_bytes[tid] = strdup(content);
                tok->id_to_blen[tid]  = strlen(content);
                if (strcmp(content, "<|endoftext|>") == 0) tok->eos_id = tid;
                else if (strcmp(content, "<|im_start|>") == 0) tok->im_start_id = tid;
                else if (strcmp(content, "<|im_end|>") == 0) tok->im_end_id = tid;
                else if (strcmp(content, "<think>") == 0) tok->think_start_id = tid;
                else if (strcmp(content, "</think>") == 0) tok->think_end_id = tid;
            }
        }
        qsort(tok->specials, tok->n_specials, sizeof(SpecialTok), cmp_special_len_desc);
    }

    /* 2. Parse model.vocab { "piece": id, ... } */
    const char* mv = strstr(buf, "\"vocab\"");
    if (mv) {
        size_t p = (size_t)(mv - buf);
        while (p < len && buf[p] != '{') p++;
        if (p < len) p++;
        char piece[1024], dec[1024];
        while (p < len) {
            skip_ws(buf, len, &p);
            if (p >= len || buf[p] == '}') break;
            if (buf[p] == ',') { p++; continue; }
            size_t plen = json_read_str(buf, len, &p, piece, sizeof(piece));
            if (plen == SIZE_MAX) break;
            skip_ws(buf, len, &p);
            if (p < len && buf[p] == ':') p++;
            skip_ws(buf, len, &p);
            int32_t id = (int32_t)strtol(buf + p, nullptr, 10);
            while (p < len && (isdigit((unsigned char)buf[p]) || buf[p] == '-')) p++;
            if (id >= 0 && (size_t)id < tok->vocab_cap) {
                char* copy = strdup(piece);
                tok->id_to_piece[id] = copy;
                size_t dlen = decode_bytelevel(tok, piece, dec, sizeof(dec) - 1);
                tok->id_to_bytes[id] = (char*)malloc(dlen + 1U);
                memcpy(tok->id_to_bytes[id], dec, dlen);
                tok->id_to_bytes[id][dlen] = '\0';
                tok->id_to_blen[id] = dlen;
                vocab_put(tok, copy, id);
            }
        }
    }

    /* 3. Parse model.merges [ "a b", ... ] */
    const char* mm = strstr(buf, "\"merges\"");
    if (mm) {
        size_t p = (size_t)(mm - buf);
        while (p < len && buf[p] != '[') p++;
        if (p < len) p++;
        uint32_t rank = 0;
        char pair[1024];
        while (p < len) {
            skip_ws(buf, len, &p);
            if (p >= len || buf[p] == ']') break;
            if (buf[p] == ',') { p++; continue; }
            size_t mlen = json_read_str(buf, len, &p, pair, sizeof(pair));
            if (mlen == SIZE_MAX) break;
            char* sp = strchr(pair, ' ');
            if (sp) {
                int32_t a = vocab_get(tok, pair, (size_t)(sp - pair));
                int32_t b = vocab_get(tok, sp + 1, strlen(sp + 1));
                if (a >= 0 && b >= 0) merge_put(tok, a, b, rank);
            }
            rank++;
        }
    }

    free(buf);
    return tok;
}

void qwen4_tok_free(Qwen4Tokenizer* tok) {
    if (!tok) return;
    for (size_t i = 0; i < tok->vocab_cap; ++i) {
        free(tok->id_to_piece[i]);
        free(tok->id_to_bytes[i]);
    }
    for (size_t i = 0; i < tok->n_specials; ++i) free(tok->specials[i].str);
    free(tok->specials);
    free(tok->id_to_piece);
    free(tok->id_to_bytes);
    free(tok->id_to_blen);
    free(tok->v_keys);
    free(tok->v_vals);
    free(tok->m_keys);
    free(tok->m_ranks);
    free(tok);
}

/* BPE-encode one pre-tokenized byte chunk into out_ids */
static size_t bpe_encode_chunk(const Qwen4Tokenizer* tok, const uint8_t* chunk, size_t clen,
                               int32_t* out_ids, size_t max_ids)
{
    if (clen == 0 || max_ids == 0) return 0;
    /* Convert bytes -> initial single-byte token IDs via GPT-2 byte-level mapping */
    size_t n = clen;
    int32_t* ids = (int32_t*)malloc(n * sizeof(int32_t));
    if (!ids) return 0;
    for (size_t i = 0; i < clen; ++i) {
        uint8_t b = chunk[i];
        ids[i] = vocab_get(tok, tok->byte_to_utf8[b], tok->byte_to_ulen[b]);
        if (ids[i] < 0) ids[i] = 0;
    }

    char merged_buf[2048];
    while (n > 1) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_pos = SIZE_MAX;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t r = merge_rank(tok, ids[i], ids[i + 1]);
            if (r < best_rank) { best_rank = r; best_pos = i; }
        }
        if (best_pos == SIZE_MAX) break;
        const char* pa = tok->id_to_piece[ids[best_pos]];
        const char* pb = tok->id_to_piece[ids[best_pos + 1]];
        if (!pa || !pb) break;
        size_t la = strlen(pa), lb = strlen(pb);
        if (la + lb >= sizeof(merged_buf)) break;
        memcpy(merged_buf, pa, la);
        memcpy(merged_buf + la, pb, lb);
        int32_t mid = vocab_get(tok, merged_buf, la + lb);
        if (mid < 0) break;

        ids[best_pos] = mid;
        memmove(ids + best_pos + 1, ids + best_pos + 2, (n - best_pos - 2) * sizeof(int32_t));
        n--;
    }

    size_t emit = (n < max_ids) ? n : max_ids;
    memcpy(out_ids, ids, emit * sizeof(int32_t));
    free(ids);
    return emit;
}

/* Qwen4/GPT-4o-style pre-tokenizer splitting contractions, words, single digits, punct, spaces/newlines */
static bool is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; }
static bool is_ascii_digit(unsigned char c)  { return c >= '0' && c <= '9'; }
static bool is_space_no_nl(unsigned char c)  { return c == ' ' || c == '\t'; }

static size_t encode_plain(const Qwen4Tokenizer* tok, const char* text, size_t len,
                           int32_t* out_ids, size_t max_ids)
{
    size_t pos = 0, out_n = 0;
    while (pos < len && out_n < max_ids) {
        size_t start = pos;
        unsigned char c = (unsigned char)text[pos];

        /* 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd */
        if (c == '\'' && pos + 1 < len) {
            char c1 = (char)tolower((unsigned char)text[pos + 1]);
            char c2 = (pos + 2 < len) ? (char)tolower((unsigned char)text[pos + 2]) : 0;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                pos += 3;
                out_n += bpe_encode_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
                continue;
            }
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2;
                out_n += bpe_encode_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
                continue;
            }
        }

        /* 2. Single digit (\p{N} in Qwen4 regex!) */
        if (is_ascii_digit(c)) {
            pos++;
            out_n += bpe_encode_chunk(tok, (const uint8_t*)(text + start), 1, out_ids + out_n, max_ids - out_n);
            continue;
        }

        /* 3. Optional leading non-letter/non-digit/non-newline + letters */
        if (is_ascii_letter(c) || (c != '\r' && c != '\n' && pos + 1 < len && is_ascii_letter((unsigned char)text[pos + 1]))) {
            if (!is_ascii_letter(c)) pos++;
            while (pos < len && is_ascii_letter((unsigned char)text[pos])) pos++;
            out_n += bpe_encode_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
            continue;
        }

        /* 4. Newlines (with optional leading spaces) */
        if (c == '\r' || c == '\n') {
            while (pos < len && (text[pos] == '\r' || text[pos] == '\n')) pos++;
            out_n += bpe_encode_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
            continue;
        }

        /* 5. Whitespace run (leave last space attached to next word/punct if applicable) */
        if (is_space_no_nl(c)) {
            while (pos < len && is_space_no_nl((unsigned char)text[pos])) pos++;
            if (pos < len && (text[pos] == '\r' || text[pos] == '\n')) {
                while (pos < len && (text[pos] == '\r' || text[pos] == '\n')) pos++;
            } else if (pos - start > 1 && pos < len) {
                pos--;
            }
            out_n += bpe_encode_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
            continue;
        }

        /* 6. Optional space + punctuation + trailing newlines */
        while (pos < len) {
            unsigned char ch = (unsigned char)text[pos];
            if (is_ascii_letter(ch) || is_ascii_digit(ch) || isspace(ch)) break;
            pos++;
        }
        while (pos < len && (text[pos] == '\r' || text[pos] == '\n')) pos++;
        if (pos == start) pos++;
        out_n += bpe_encode_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
    }
    return out_n;
}

size_t qwen4_tok_encode(const Qwen4Tokenizer* tok, const char* text, size_t len,
                        bool allow_special, int32_t* out_ids, size_t max_ids)
{
    if (!tok || !text || !out_ids || max_ids == 0) return 0;
    if (!allow_special || tok->n_specials == 0) {
        return encode_plain(tok, text, len, out_ids, max_ids);
    }

    size_t pos = 0, out_n = 0;
    while (pos < len && out_n < max_ids) {
        /* Find earliest special token match starting at or after pos */
        size_t best_at = len;
        size_t best_sp = SIZE_MAX;
        for (size_t s = 0; s < tok->n_specials; ++s) {
            const char* sp = tok->specials[s].str;
            size_t slen = strlen(sp);
            if (slen == 0 || slen > len - pos) continue;
            const char* found = strstr(text + pos, sp);
            if (found) {
                size_t idx = (size_t)(found - text);
                if (idx < len && idx < best_at) {
                    best_at = idx;
                    best_sp = s;
                    if (best_at == pos) break;
                }
            }
        }
        if (best_at > pos) {
            out_n += encode_plain(tok, text + pos, best_at - pos, out_ids + out_n, max_ids - out_n);
        }
        if (best_sp != SIZE_MAX && out_n < max_ids) {
            out_ids[out_n++] = tok->specials[best_sp].id;
            pos = best_at + strlen(tok->specials[best_sp].str);
        } else {
            break;
        }
    }
    return out_n;
}

size_t qwen4_tok_decode_piece(const Qwen4Tokenizer* tok, int32_t id, char* out, size_t cap) {
    if (!tok || !out || cap == 0 || id < 0 || (size_t)id >= tok->vocab_cap || !tok->id_to_bytes[id]) {
        if (out && cap > 0) out[0] = '\0';
        return 0;
    }
    size_t n = tok->id_to_blen[id];
    if (n >= cap) n = cap - 1U;
    memcpy(out, tok->id_to_bytes[id], n);
    out[n] = '\0';
    return n;
}

size_t qwen4_tok_decode(const Qwen4Tokenizer* tok, const int32_t* ids, size_t n_ids,
                        char* out, size_t cap)
{
    if (!tok || !out || cap == 0) return 0;
    size_t oi = 0;
    for (size_t i = 0; i < n_ids && oi + 1 < cap; ++i) {
        oi += qwen4_tok_decode_piece(tok, ids[i], out + oi, cap - oi);
    }
    out[oi] = '\0';
    return oi;
}

size_t qwen4_tok_apply_chat_template(
    const Qwen4Tokenizer* tok,
    const Qwen4ChatMessage* msgs,
    size_t n_msgs,
    const char* reasoning_effort,
    int32_t* out_ids,
    size_t max_ids)
{
    if (!tok || !out_ids || max_ids == 0) return 0;
    const char* effort = (reasoning_effort && reasoning_effort[0]) ? reasoning_effort : "off";

    size_t n = 0;
    /* Official Qwen4 system header: <|im_start|>system\nReasoning effort is set to <effort>.<|im_end|>\n */
    char sys_hdr[128];
    snprintf(sys_hdr, sizeof(sys_hdr), "system\nReasoning effort is set to %s.", effort);
    if (n < max_ids) out_ids[n++] = tok->im_start_id;
    n += qwen4_tok_encode(tok, sys_hdr, strlen(sys_hdr), false, out_ids + n, max_ids - n);
    if (n < max_ids) out_ids[n++] = tok->im_end_id;
    n += qwen4_tok_encode(tok, "\n", 1, false, out_ids + n, max_ids - n);

    for (size_t i = 0; i < n_msgs && n < max_ids; ++i) {
        const char* role = msgs[i].role ? msgs[i].role : "user";
        const char* body = msgs[i].content ? msgs[i].content : "";
        if (n < max_ids) out_ids[n++] = tok->im_start_id;
        n += qwen4_tok_encode(tok, role, strlen(role), false, out_ids + n, max_ids - n);
        n += qwen4_tok_encode(tok, "\n", 1, false, out_ids + n, max_ids - n);
        if (strcmp(role, "assistant") == 0) {
            if (n < max_ids) out_ids[n++] = tok->think_start_id;
            if (n < max_ids) out_ids[n++] = tok->think_end_id;
        }
        n += qwen4_tok_encode(tok, body, strlen(body), false, out_ids + n, max_ids - n);
        if (n < max_ids) out_ids[n++] = tok->im_end_id;
        n += qwen4_tok_encode(tok, "\n", 1, false, out_ids + n, max_ids - n);
    }

    /* Generation prompt: <|im_start|>assistant\n<think> (plus </think> when effort == "off") */
    if (n < max_ids) out_ids[n++] = tok->im_start_id;
    n += qwen4_tok_encode(tok, "assistant\n", 10, false, out_ids + n, max_ids - n);
    if (n < max_ids) out_ids[n++] = tok->think_start_id;
    if (strcmp(effort, "off") == 0 && n < max_ids) {
        out_ids[n++] = tok->think_end_id;
    }
    return n;
}

int32_t qwen4_tok_eos_id(const Qwen4Tokenizer* tok)       { return tok ? tok->eos_id : 248044; }
int32_t qwen4_tok_im_end_id(const Qwen4Tokenizer* tok)    { return tok ? tok->im_end_id : 248046; }
int32_t qwen4_tok_think_end_id(const Qwen4Tokenizer* tok) { return tok ? tok->think_end_id : 248069; }
