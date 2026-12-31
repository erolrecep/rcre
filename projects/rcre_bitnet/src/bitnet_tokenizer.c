/**
 * @file bitnet_tokenizer.c
 * @brief Native ISO C23 Llama-3 Byte-Level BPE Tokenizer (loads tokenizer.json)
 */

#include "bitnet_tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char*   str;
    int32_t id;
} BNSpecialTok;

struct BitNetTokenizer {
    size_t   vocab_cap;     /* 131072 */
    char**   id_to_piece;   /* Raw byte-level UTF-8 piece */
    char**   id_to_bytes;   /* Decoded raw UTF-8 bytes */
    size_t*  id_to_blen;

    /* Piece -> token ID open-addressing hash map */
    char**   v_keys;
    int32_t* v_vals;
    size_t   v_cap;

    /* Merge (id_a, id_b) -> rank open-addressing hash map */
    uint64_t* m_keys;
    uint32_t* m_ranks;      /* rank + 1 (0 = empty) */
    size_t    m_cap;

    BNSpecialTok* specials;
    size_t        n_specials;
    int32_t       bos_id;
    int32_t       eos_id;
    int32_t       eot_id;

    char          byte_to_utf8[256][4];
    uint8_t       byte_to_ulen[256];
    int16_t       cp_to_byte[512];
};

static uint64_t bntok_fnv1a(const char* s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t bntok_hash_u64(uint64_t x) {
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static void bntok_init_byte_tables(BitNetTokenizer* tok) {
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

static size_t bntok_decode_bytelevel(const BitNetTokenizer* tok, const char* s, char* out, size_t cap) {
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
        } else if (oi + 4 <= cap) {
            out[oi++] = (char)(0xF0 | (cp >> 18));
            out[oi++] = (char)(0x80 | ((cp >> 12) & 0x3F));
            out[oi++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[oi++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    return oi;
}

static void bntok_vocab_put(BitNetTokenizer* tok, const char* key, int32_t id) {
    size_t mask = tok->v_cap - 1U;
    size_t sl = (size_t)bntok_fnv1a(key, strlen(key)) & mask;
    while (tok->v_keys[sl] != nullptr) {
        if (strcmp(tok->v_keys[sl], key) == 0) { tok->v_vals[sl] = id; return; }
        sl = (sl + 1U) & mask;
    }
    tok->v_keys[sl] = (char*)key;
    tok->v_vals[sl] = id;
}

static int32_t bntok_vocab_get(const BitNetTokenizer* tok, const char* key, size_t len) {
    size_t mask = tok->v_cap - 1U;
    size_t sl = (size_t)bntok_fnv1a(key, len) & mask;
    while (tok->v_keys[sl] != nullptr) {
        if (strlen(tok->v_keys[sl]) == len && memcmp(tok->v_keys[sl], key, len) == 0) {
            return tok->v_vals[sl];
        }
        sl = (sl + 1U) & mask;
    }
    return -1;
}

static void bntok_merge_put(BitNetTokenizer* tok, int32_t a, int32_t b, uint32_t rank) {
    uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    size_t mask = tok->m_cap - 1U;
    size_t sl = (size_t)bntok_hash_u64(k) & mask;
    while (tok->m_ranks[sl] != 0) {
        if (tok->m_keys[sl] == k) return;
        sl = (sl + 1U) & mask;
    }
    tok->m_keys[sl] = k;
    tok->m_ranks[sl] = rank + 1U;
}

static uint32_t bntok_merge_rank(const BitNetTokenizer* tok, int32_t a, int32_t b) {
    uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    size_t mask = tok->m_cap - 1U;
    size_t sl = (size_t)bntok_hash_u64(k) & mask;
    while (tok->m_ranks[sl] != 0) {
        if (tok->m_keys[sl] == k) return tok->m_ranks[sl] - 1U;
        sl = (sl + 1U) & mask;
    }
    return UINT32_MAX;
}

static void bntok_skip_ws(const char* s, size_t len, size_t* p) {
    while (*p < len && (s[*p] == ' ' || s[*p] == '\t' || s[*p] == '\r' || s[*p] == '\n')) (*p)++;
}

static size_t bntok_json_read_str(const char* s, size_t len, size_t* pos, char* out, size_t cap) {
    bntok_skip_ws(s, len, pos);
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
                } else if (oi + 4 < cap) {
                    out[oi++] = (char)(0xF0 | (cp >> 18));
                    out[oi++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                    out[oi++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    out[oi++] = (char)(0x80 | (cp & 0x3F));
                }
            }
        } else if (oi + 1 < cap) {
            out[oi++] = c;
        }
    }
    if (*pos >= len || s[*pos] != '"') return SIZE_MAX;
    (*pos)++;
    if (cap > 0) out[oi] = '\0';
    return oi;
}

static int bntok_cmp_special_len_desc(const void* a, const void* b) {
    size_t la = strlen(((const BNSpecialTok*)a)->str);
    size_t lb = strlen(((const BNSpecialTok*)b)->str);
    return (lb > la) ? 1 : (lb < la ? -1 : 0);
}

BitNetTokenizer* bitnet_tok_load(const char* path) {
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

    BitNetTokenizer* tok = (BitNetTokenizer*)calloc(1, sizeof(BitNetTokenizer));
    if (!tok) { free(buf); return nullptr; }
    bntok_init_byte_tables(tok);

    tok->vocab_cap   = 131072U;
    tok->id_to_piece = (char**)calloc(tok->vocab_cap, sizeof(char*));
    tok->id_to_bytes = (char**)calloc(tok->vocab_cap, sizeof(char*));
    tok->id_to_blen  = (size_t*)calloc(tok->vocab_cap, sizeof(size_t));
    tok->v_cap       = 262144U;
    tok->v_keys      = (char**)calloc(tok->v_cap, sizeof(char*));
    tok->v_vals      = (int32_t*)calloc(tok->v_cap, sizeof(int32_t));
    tok->m_cap       = 1048576U;
    tok->m_keys      = (uint64_t*)calloc(tok->m_cap, sizeof(uint64_t));
    tok->m_ranks     = (uint32_t*)calloc(tok->m_cap, sizeof(uint32_t));
    tok->bos_id      = BITNET_TOK_BOS_DEFAULT;
    tok->eos_id      = BITNET_TOK_EOS_DEFAULT;
    tok->eot_id      = BITNET_TOK_EOT_DEFAULT;

    if (!tok->id_to_piece || !tok->id_to_bytes || !tok->id_to_blen ||
        !tok->v_keys || !tok->v_vals || !tok->m_keys || !tok->m_ranks) {
        free(buf);
        bitnet_tok_free(tok);
        return nullptr;
    }

    /* 1. Parse added_tokens */
    const char* at = strstr(buf, "\"added_tokens\"");
    if (at) {
        size_t p = (size_t)(at - buf);
        while (p < len && buf[p] != '[') p++;
        if (p < len) p++;
        size_t scap = 64U;
        tok->specials = (BNSpecialTok*)calloc(scap, sizeof(BNSpecialTok));
        while (tok->specials && p < len) {
            bntok_skip_ws(buf, len, &p);
            if (p >= len || buf[p] == ']') break;
            if (buf[p] == ',') { p++; continue; }
            if (buf[p] != '{') break;
            p++;
            int32_t tid = -1;
            char content[256] = {0};
            while (p < len) {
                bntok_skip_ws(buf, len, &p);
                if (buf[p] == '}') { p++; break; }
                if (buf[p] == ',') { p++; continue; }
                char fk[64];
                if (bntok_json_read_str(buf, len, &p, fk, sizeof(fk)) == SIZE_MAX) break;
                bntok_skip_ws(buf, len, &p);
                if (p < len && buf[p] == ':') p++;
                bntok_skip_ws(buf, len, &p);
                if (strcmp(fk, "id") == 0) {
                    tid = (int32_t)strtol(buf + p, nullptr, 10);
                    while (p < len && (isdigit((unsigned char)buf[p]) || buf[p] == '-')) p++;
                } else if (strcmp(fk, "content") == 0) {
                    bntok_json_read_str(buf, len, &p, content, sizeof(content));
                } else {
                    if (buf[p] == '"') { char tmp[256]; bntok_json_read_str(buf, len, &p, tmp, sizeof(tmp)); }
                    else { while (p < len && buf[p] != ',' && buf[p] != '}') p++; }
                }
            }
            if (tid >= 0 && (size_t)tid < tok->vocab_cap && content[0]) {
                if (tok->n_specials >= scap) {
                    scap *= 2U;
                    BNSpecialTok* ns = (BNSpecialTok*)realloc(tok->specials, scap * sizeof(BNSpecialTok));
                    if (!ns) break;
                    tok->specials = ns;
                }
                tok->specials[tok->n_specials].str = strdup(content);
                tok->specials[tok->n_specials].id  = tid;
                tok->n_specials++;
                tok->id_to_piece[tid] = strdup(content);
                tok->id_to_bytes[tid] = strdup(content);
                tok->id_to_blen[tid]  = strlen(content);
                if (strcmp(content, "<|begin_of_text|>") == 0) tok->bos_id = tid;
                else if (strcmp(content, "<|end_of_text|>") == 0) tok->eos_id = tid;
                else if (strcmp(content, "<|eot_id|>") == 0) tok->eot_id = tid;
            }
        }
        if (tok->specials && tok->n_specials > 1) {
            qsort(tok->specials, tok->n_specials, sizeof(BNSpecialTok), bntok_cmp_special_len_desc);
        }
    }

    /* 2. Parse model.vocab { "piece": id, ... } */
    const char* mv = strstr(buf, "\"vocab\"");
    if (mv) {
        size_t p = (size_t)(mv - buf);
        while (p < len && buf[p] != '{') p++;
        if (p < len) p++;
        char piece[2048], dec[2048];
        while (p < len) {
            bntok_skip_ws(buf, len, &p);
            if (p >= len || buf[p] == '}') break;
            if (buf[p] == ',') { p++; continue; }
            size_t plen = bntok_json_read_str(buf, len, &p, piece, sizeof(piece));
            if (plen == SIZE_MAX) break;
            bntok_skip_ws(buf, len, &p);
            if (p < len && buf[p] == ':') p++;
            bntok_skip_ws(buf, len, &p);
            int32_t id = (int32_t)strtol(buf + p, nullptr, 10);
            while (p < len && (isdigit((unsigned char)buf[p]) || buf[p] == '-')) p++;
            if (id >= 0 && (size_t)id < tok->vocab_cap) {
                char* copy = strdup(piece);
                if (!copy) break;
                free(tok->id_to_piece[id]);
                free(tok->id_to_bytes[id]);
                tok->id_to_piece[id] = copy;
                size_t dlen = bntok_decode_bytelevel(tok, piece, dec, sizeof(dec) - 1U);
                tok->id_to_bytes[id] = (char*)malloc(dlen + 1U);
                if (tok->id_to_bytes[id]) {
                    memcpy(tok->id_to_bytes[id], dec, dlen);
                    tok->id_to_bytes[id][dlen] = '\0';
                    tok->id_to_blen[id] = dlen;
                }
                bntok_vocab_put(tok, copy, id);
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
        char pair[2048];
        while (p < len) {
            bntok_skip_ws(buf, len, &p);
            if (p >= len || buf[p] == ']') break;
            if (buf[p] == ',') { p++; continue; }
            size_t mlen = bntok_json_read_str(buf, len, &p, pair, sizeof(pair));
            if (mlen == SIZE_MAX) break;
            char* sp = strchr(pair, ' ');
            if (sp) {
                int32_t a = bntok_vocab_get(tok, pair, (size_t)(sp - pair));
                int32_t b = bntok_vocab_get(tok, sp + 1, strlen(sp + 1));
                if (a >= 0 && b >= 0) bntok_merge_put(tok, a, b, rank);
            }
            rank++;
        }
    }

    free(buf);
    return tok;
}

void bitnet_tok_free(BitNetTokenizer* tok) {
    if (!tok) return;
    if (tok->id_to_piece) {
        for (size_t i = 0; i < tok->vocab_cap; ++i) free(tok->id_to_piece[i]);
        free(tok->id_to_piece);
    }
    if (tok->id_to_bytes) {
        for (size_t i = 0; i < tok->vocab_cap; ++i) free(tok->id_to_bytes[i]);
        free(tok->id_to_bytes);
    }
    if (tok->specials) {
        for (size_t i = 0; i < tok->n_specials; ++i) free(tok->specials[i].str);
        free(tok->specials);
    }
    free(tok->id_to_blen);
    free(tok->v_keys);
    free(tok->v_vals);
    free(tok->m_keys);
    free(tok->m_ranks);
    free(tok);
}

static size_t bntok_bpe_chunk(const BitNetTokenizer* tok, const uint8_t* chunk, size_t clen,
                              int32_t* out_ids, size_t max_ids) {
    if (clen == 0 || max_ids == 0) return 0;
    size_t n = clen;
    int32_t* ids = (int32_t*)malloc(n * sizeof(int32_t));
    if (!ids) return 0;
    for (size_t i = 0; i < clen; ++i) {
        uint8_t b = chunk[i];
        ids[i] = bntok_vocab_get(tok, tok->byte_to_utf8[b], tok->byte_to_ulen[b]);
        if (ids[i] < 0) ids[i] = 0;
    }

    char merged_buf[4096];
    while (n > 1) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_pos = SIZE_MAX;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t r = bntok_merge_rank(tok, ids[i], ids[i + 1]);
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
        int32_t mid = bntok_vocab_get(tok, merged_buf, la + lb);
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

static bool bntok_is_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; }
static bool bntok_is_digit(unsigned char c)  { return c >= '0' && c <= '9'; }
static bool bntok_is_space_no_nl(unsigned char c) { return c == ' ' || c == '\t'; }

static size_t bntok_encode_plain(const BitNetTokenizer* tok, const char* text, size_t len,
                                 int32_t* out_ids, size_t max_ids) {
    size_t pos = 0, out_n = 0;
    while (pos < len && out_n < max_ids) {
        size_t start = pos;
        unsigned char c = (unsigned char)text[pos];

        /* 1. English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
        if (c == '\'' && pos + 1 < len) {
            char c1 = (char)tolower((unsigned char)text[pos + 1]);
            char c2 = (pos + 2 < len) ? (char)tolower((unsigned char)text[pos + 2]) : 0;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                pos += 3;
                out_n += bntok_bpe_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
                continue;
            }
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2;
                out_n += bntok_bpe_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
                continue;
            }
        }

        /* 2. Llama-3 numbers: \p{N}{1,3} (up to 3 consecutive digits per chunk) */
        if (bntok_is_digit(c)) {
            size_t cnt = 0;
            while (pos < len && bntok_is_digit((unsigned char)text[pos]) && cnt < 3U) {
                pos++;
                cnt++;
            }
            out_n += bntok_bpe_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
            continue;
        }

        /* 3. Optional non-letter/non-digit/non-newline prefix + letters */
        if (bntok_is_letter(c) || (c != '\r' && c != '\n' && pos + 1 < len && bntok_is_letter((unsigned char)text[pos + 1]))) {
            if (!bntok_is_letter(c)) pos++;
            while (pos < len && bntok_is_letter((unsigned char)text[pos])) pos++;
            out_n += bntok_bpe_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
            continue;
        }

        /* 4. Newlines */
        if (c == '\r' || c == '\n') {
            while (pos < len && (text[pos] == '\r' || text[pos] == '\n')) pos++;
            out_n += bntok_bpe_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
            continue;
        }

        /* 5. Whitespace runs (leaving last space attached to next word/punct) */
        if (bntok_is_space_no_nl(c)) {
            while (pos < len && bntok_is_space_no_nl((unsigned char)text[pos])) pos++;
            if (pos < len && (text[pos] == '\r' || text[pos] == '\n')) {
                while (pos < len && (text[pos] == '\r' || text[pos] == '\n')) pos++;
            } else if (pos - start > 1 && pos < len) {
                pos--;
            }
            out_n += bntok_bpe_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
            continue;
        }

        /* 6. Optional space + punctuation + trailing newlines */
        while (pos < len) {
            unsigned char ch = (unsigned char)text[pos];
            if (bntok_is_letter(ch) || bntok_is_digit(ch) || isspace(ch)) break;
            pos++;
        }
        while (pos < len && (text[pos] == '\r' || text[pos] == '\n')) pos++;
        if (pos == start) pos++;
        out_n += bntok_bpe_chunk(tok, (const uint8_t*)(text + start), pos - start, out_ids + out_n, max_ids - out_n);
    }
    return out_n;
}

size_t bitnet_tok_encode(const BitNetTokenizer* tok, const char* text, size_t len,
                         bool allow_special, int32_t* out_ids, size_t max_ids) {
    if (!tok || !text || !out_ids || max_ids == 0) return 0;
    if (!allow_special || tok->n_specials == 0) {
        return bntok_encode_plain(tok, text, len, out_ids, max_ids);
    }
    size_t pos = 0, out_n = 0;
    while (pos < len && out_n < max_ids) {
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
            out_n += bntok_encode_plain(tok, text + pos, best_at - pos, out_ids + out_n, max_ids - out_n);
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

size_t bitnet_tok_encode_raw(const BitNetTokenizer* tok, const char* prompt,
                             bool add_bos, int32_t* out_ids, size_t max_ids) {
    if (!tok || !prompt || !out_ids || max_ids == 0) return 0;
    size_t n = 0;
    if (add_bos) out_ids[n++] = tok->bos_id;
    n += bitnet_tok_encode(tok, prompt, strlen(prompt), true, out_ids + n, max_ids - n);
    return n;
}

size_t bitnet_tok_format_chat(const BitNetTokenizer* tok,
                              const char* system_prompt,
                              const char* user_prompt,
                              int32_t* out_ids, size_t max_ids) {
    if (!tok || !user_prompt || !out_ids || max_ids == 0) return 0;
    size_t n = 0;
    out_ids[n++] = tok->bos_id;
    if (system_prompt && system_prompt[0] && n < max_ids) {
        n += bitnet_tok_encode(tok, "System: ", 8, false, out_ids + n, max_ids - n);
        n += bitnet_tok_encode(tok, system_prompt, strlen(system_prompt), false, out_ids + n, max_ids - n);
        if (n < max_ids) out_ids[n++] = tok->eot_id;
    }
    n += bitnet_tok_encode(tok, "User: ", 6, false, out_ids + n, max_ids - n);
    n += bitnet_tok_encode(tok, user_prompt, strlen(user_prompt), false, out_ids + n, max_ids - n);
    if (n < max_ids) out_ids[n++] = tok->eot_id;
    n += bitnet_tok_encode(tok, "Assistant: ", 11, false, out_ids + n, max_ids - n);
    return n;
}

size_t bitnet_tok_decode_piece(const BitNetTokenizer* tok, int32_t id,
                               char* out, size_t cap) {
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

size_t bitnet_tok_decode(const BitNetTokenizer* tok, const int32_t* ids, size_t n_ids,
                         char* out, size_t cap) {
    if (!tok || !out || cap == 0) return 0;
    size_t oi = 0;
    for (size_t i = 0; i < n_ids && oi + 1 < cap; ++i) {
        oi += bitnet_tok_decode_piece(tok, ids[i], out + oi, cap - oi);
    }
    out[oi] = '\0';
    return oi;
}

int32_t bitnet_tok_bos_id(const BitNetTokenizer* tok) { return tok ? tok->bos_id : BITNET_TOK_BOS_DEFAULT; }
int32_t bitnet_tok_eos_id(const BitNetTokenizer* tok) { return tok ? tok->eos_id : BITNET_TOK_EOS_DEFAULT; }
int32_t bitnet_tok_eot_id(const BitNetTokenizer* tok) { return tok ? tok->eot_id : BITNET_TOK_EOT_DEFAULT; }
bool    bitnet_tok_is_eos(const BitNetTokenizer* tok, int32_t id) {
    if (!tok) return id == BITNET_TOK_EOS_DEFAULT || id == BITNET_TOK_EOT_DEFAULT;
    return id == tok->eos_id || id == tok->eot_id;
}
