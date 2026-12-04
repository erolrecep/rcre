/**
 * @file flux_tokenizers.c
 * @brief Zero-Dependency Pure C23 CLIP Byte-BPE & T5 SentencePiece Unigram Tokenizers.
 */

#include "rcre_flux.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* Minimal String Hash Table + JSON String Unescaper                         */
/* ========================================================================= */

typedef struct {
    char*    key;
    uint32_t id;
    float    score;
    uint8_t  used;
} TokEntry;

typedef struct {
    TokEntry* entries;
    size_t    cap; /* power of 2 */
} TokMap;

static uint64_t fnv1a_bytes(const char* s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool tokmap_init(TokMap* m, size_t cap_pow2) {
    m->entries = (TokEntry*)calloc(cap_pow2, sizeof(TokEntry));
    m->cap = m->entries ? cap_pow2 : 0;
    return m->entries != nullptr;
}

static void tokmap_free(TokMap* m) {
    if (!m || !m->entries) return;
    for (size_t i = 0; i < m->cap; ++i) free(m->entries[i].key);
    free(m->entries);
    m->entries = nullptr;
    m->cap = 0;
}

static bool tokmap_put(TokMap* m, const char* key, size_t klen, uint32_t id, float score) {
    size_t mask = m->cap - 1U;
    size_t idx = (size_t)(fnv1a_bytes(key, klen) & mask);
    while (m->entries[idx].used) {
        if (strlen(m->entries[idx].key) == klen && memcmp(m->entries[idx].key, key, klen) == 0) {
            m->entries[idx].id = id;
            m->entries[idx].score = score;
            return true;
        }
        idx = (idx + 1U) & mask;
    }
    char* dup = (char*)malloc(klen + 1U);
    if (!dup) return false;
    memcpy(dup, key, klen);
    dup[klen] = '\0';
    m->entries[idx].key = dup;
    m->entries[idx].id = id;
    m->entries[idx].score = score;
    m->entries[idx].used = 1;
    return true;
}

static const TokEntry* tokmap_get(const TokMap* m, const char* key, size_t klen) {
    if (!m || !m->entries || m->cap == 0) return nullptr;
    size_t mask = m->cap - 1U;
    size_t idx = (size_t)(fnv1a_bytes(key, klen) & mask);
    while (m->entries[idx].used) {
        if (strlen(m->entries[idx].key) == klen && memcmp(m->entries[idx].key, key, klen) == 0) {
            return &m->entries[idx];
        }
        idx = (idx + 1U) & mask;
    }
    return nullptr;
}

static char* read_entire_file(const char* path, size_t* out_len) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return nullptr;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return nullptr; }
    char* buf = (char*)malloc((size_t)sz + 1U);
    if (!buf) { fclose(fp); return nullptr; }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static size_t encode_utf8(uint32_t cp, char* dst) {
    if (cp < 0x80U) {
        dst[0] = (char)cp;
        return 1;
    } else if (cp < 0x800U) {
        dst[0] = (char)(0xC0U | (cp >> 6));
        dst[1] = (char)(0x80U | (cp & 0x3FU));
        return 2;
    } else if (cp < 0x10000U) {
        dst[0] = (char)(0xE0U | (cp >> 12));
        dst[1] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        dst[2] = (char)(0x80U | (cp & 0x3FU));
        return 3;
    } else {
        dst[0] = (char)(0xF0U | (cp >> 18));
        dst[1] = (char)(0x80U | ((cp >> 12) & 0x3FU));
        dst[2] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        dst[3] = (char)(0x80U | (cp & 0x3FU));
        return 4;
    }
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Parses a JSON string starting right AT the opening '"', advancing *p past closing '"'. */
static bool parse_json_string(const char** p, const char* end, char* out, size_t out_cap, size_t* out_len) {
    const char* s = *p;
    if (s >= end || *s != '"') return false;
    s++;
    size_t pos = 0;
    while (s < end && *s != '"') {
        if (*s == '\\' && s + 1 < end) {
            s++;
            char esc = *s++;
            if (esc == '"' || esc == '\\' || esc == '/') {
                if (pos + 1 < out_cap) out[pos++] = esc;
            } else if (esc == 'n') {
                if (pos + 1 < out_cap) out[pos++] = '\n';
            } else if (esc == 'r') {
                if (pos + 1 < out_cap) out[pos++] = '\r';
            } else if (esc == 't') {
                if (pos + 1 < out_cap) out[pos++] = '\t';
            } else if (esc == 'b') {
                if (pos + 1 < out_cap) out[pos++] = '\b';
            } else if (esc == 'f') {
                if (pos + 1 < out_cap) out[pos++] = '\f';
            } else if (esc == 'u' && s + 4 <= end) {
                int h0 = hex_val(s[0]), h1 = hex_val(s[1]), h2 = hex_val(s[2]), h3 = hex_val(s[3]);
                if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                    uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    s += 4;
                    char u8[4];
                    size_t ul = encode_utf8(cp, u8);
                    if (pos + ul < out_cap) {
                        memcpy(out + pos, u8, ul);
                        pos += ul;
                    }
                }
            }
        } else {
            if (pos + 1 < out_cap) out[pos++] = *s;
            s++;
        }
    }
    if (s >= end || *s != '"') return false;
    s++;
    out[pos] = '\0';
    *p = s;
    if (out_len) *out_len = pos;
    return true;
}

static void skip_ws(const char** p, const char* end) {
    while (*p < end && (**p == ' ' || **p == '\n' || **p == '\r' || **p == '\t')) (*p)++;
}

/* ========================================================================= */
/* 1. CLIP-L Byte-Level BPE Tokenizer                                        */
/* ========================================================================= */

struct RCRE_ClipTokenizer {
    TokMap vocab;
    TokMap merges; /* "a b" -> merge rank */
    char   byte_enc[256][8];
    uint32_t bos_id;
    uint32_t eos_id;
};

static void clip_build_byte_encoder(char byte_enc[256][8]) {
    bool is_direct[256] = {false};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? (uint32_t)b : (256U + n++);
        size_t len = encode_utf8(cp, byte_enc[b]);
        byte_enc[b][len] = '\0';
    }
}

RCRE_ClipTokenizer* rcre_clip_tok_load(const char* vocab_json, const char* merges_txt) {
    if (!vocab_json || !merges_txt) return nullptr;
    size_t vlen = 0, mlen = 0;
    char* vbuf = read_entire_file(vocab_json, &vlen);
    char* mbuf = read_entire_file(merges_txt, &mlen);
    if (!vbuf || !mbuf) { free(vbuf); free(mbuf); return nullptr; }

    RCRE_ClipTokenizer* tok = (RCRE_ClipTokenizer*)calloc(1, sizeof(RCRE_ClipTokenizer));
    if (!tok || !tokmap_init(&tok->vocab, 131072) || !tokmap_init(&tok->merges, 131072)) {
        free(vbuf); free(mbuf);
        rcre_clip_tok_free(tok);
        return nullptr;
    }

    clip_build_byte_encoder(tok->byte_enc);
    tok->bos_id = 49406;
    tok->eos_id = 49407;

    /* Parse flat JSON object {"token": id, ...} */
    const char* p = vbuf;
    const char* end = vbuf + vlen;
    char key_buf[512];
    skip_ws(&p, end);
    if (p < end && *p == '{') p++;
    while (p < end) {
        skip_ws(&p, end);
        if (p >= end || *p == '}') break;
        size_t klen = 0;
        if (!parse_json_string(&p, end, key_buf, sizeof(key_buf), &klen)) break;
        skip_ws(&p, end);
        if (p < end && *p == ':') p++;
        skip_ws(&p, end);
        char* num_end = nullptr;
        unsigned long id = strtoul(p, &num_end, 10);
        if (num_end == p) break;
        p = num_end;
        tokmap_put(&tok->vocab, key_buf, klen, (uint32_t)id, 0.0f);
        skip_ws(&p, end);
        if (p < end && *p == ',') p++;
    }

    /* Parse merges.txt (skip header line #version) */
    uint32_t rank = 0;
    const char* mp = mbuf;
    const char* mend = mbuf + mlen;
    while (mp < mend) {
        const char* nl = (const char*)memchr(mp, '\n', (size_t)(mend - mp));
        size_t llen = nl ? (size_t)(nl - mp) : (size_t)(mend - mp);
        while (llen > 0 && (mp[llen - 1] == '\r' || mp[llen - 1] == ' ')) llen--;
        if (llen > 0 && mp[0] != '#') {
            tokmap_put(&tok->merges, mp, llen, rank++, 0.0f);
        }
        mp = nl ? (nl + 1) : mend;
    }

    free(vbuf);
    free(mbuf);
    return tok;
}

void rcre_clip_tok_free(RCRE_ClipTokenizer* tok) {
    if (!tok) return;
    tokmap_free(&tok->vocab);
    tokmap_free(&tok->merges);
    free(tok);
}

static void clip_bpe_word(const RCRE_ClipTokenizer* tok, const char* word, size_t wlen,
                          uint32_t* out_ids, size_t* out_pos, size_t max_pos) {
    if (wlen == 0 || *out_pos >= max_pos) return;
    char* syms[256];
    size_t n = 0;

    for (size_t i = 0; i < wlen && n < 255; ++i) {
        const char* enc = tok->byte_enc[(uint8_t)word[i]];
        size_t el = strlen(enc);
        bool is_last = (i + 1 == wlen);
        size_t need = el + (is_last ? 4U : 0U) + 1U;
        syms[n] = (char*)malloc(need);
        if (!syms[n]) break;
        memcpy(syms[n], enc, el);
        if (is_last) memcpy(syms[n] + el, "</w>", 4);
        syms[n][need - 1] = '\0';
        n++;
    }

    char pair_buf[512];
    while (n > 1) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            int pl = snprintf(pair_buf, sizeof(pair_buf), "%s %s", syms[i], syms[i + 1]);
            if (pl <= 0 || (size_t)pl >= sizeof(pair_buf)) continue;
            const TokEntry* e = tokmap_get(&tok->merges, pair_buf, (size_t)pl);
            if (e && e->id < best_rank) {
                best_rank = e->id;
                best_i = i;
            }
        }
        if (best_rank == UINT32_MAX) break;

        size_t l0 = strlen(syms[best_i]);
        size_t l1 = strlen(syms[best_i + 1]);
        char* merged = (char*)malloc(l0 + l1 + 1U);
        if (!merged) break;
        memcpy(merged, syms[best_i], l0);
        memcpy(merged + l0, syms[best_i + 1], l1);
        merged[l0 + l1] = '\0';
        free(syms[best_i]);
        free(syms[best_i + 1]);
        syms[best_i] = merged;
        for (size_t j = best_i + 1; j + 1 < n; ++j) syms[j] = syms[j + 1];
        n--;
    }

    for (size_t i = 0; i < n && *out_pos < max_pos; ++i) {
        const TokEntry* e = tokmap_get(&tok->vocab, syms[i], strlen(syms[i]));
        if (e) out_ids[(*out_pos)++] = e->id;
    }
    for (size_t i = 0; i < n; ++i) free(syms[i]);
}

size_t rcre_clip_tok_encode(const RCRE_ClipTokenizer* tok, const char* prompt, uint32_t out_ids[77]) {
    for (size_t i = 0; i < 77; ++i) out_ids[i] = tok ? tok->eos_id : 49407;
    if (!tok || !prompt) {
        out_ids[0] = 49406;
        return 1;
    }

    size_t pos = 0;
    out_ids[pos++] = tok->bos_id;

    /* Lowercase & split into alphanumeric words and single punctuation tokens */
    const char* p = prompt;
    char wbuf[256];
    while (*p && pos < 76) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;

        size_t wl = 0;
        if (isalnum((unsigned char)*p)) {
            while (*p && isalnum((unsigned char)*p) && wl + 1 < sizeof(wbuf)) {
                wbuf[wl++] = (char)tolower((unsigned char)*p++);
            }
        } else {
            wbuf[wl++] = (char)tolower((unsigned char)*p++);
        }
        wbuf[wl] = '\0';
        clip_bpe_word(tok, wbuf, wl, out_ids, &pos, 76);
    }

    size_t eos_pos = (pos < 77) ? pos : 76;
    out_ids[eos_pos] = tok->eos_id;
    return eos_pos;
}

/* ========================================================================= */
/* 2. T5 SentencePiece Unigram Viterbi Tokenizer                             */
/* ========================================================================= */

struct RCRE_T5Tokenizer {
    TokMap   vocab;
    size_t   max_piece_len;
    uint32_t pad_id;
    uint32_t eos_id;
    uint32_t unk_id;
};

RCRE_T5Tokenizer* rcre_t5_tok_load(const char* tokenizer_json) {
    if (!tokenizer_json) return nullptr;
    size_t len = 0;
    char* buf = read_entire_file(tokenizer_json, &len);
    if (!buf) return nullptr;

    RCRE_T5Tokenizer* tok = (RCRE_T5Tokenizer*)calloc(1, sizeof(RCRE_T5Tokenizer));
    if (!tok || !tokmap_init(&tok->vocab, 65536)) {
        free(buf);
        rcre_t5_tok_free(tok);
        return nullptr;
    }
    tok->pad_id = 0;
    tok->eos_id = 1;
    tok->unk_id = 2;
    tok->max_piece_len = 1;

    /* Locate "vocab":[ inside tokenizer.json */
    const char* vpos = strstr(buf, "\"vocab\"");
    if (!vpos) { free(buf); rcre_t5_tok_free(tok); return nullptr; }
    const char* p = strchr(vpos, '[');
    const char* end = buf + len;
    if (!p) { free(buf); rcre_t5_tok_free(tok); return nullptr; }
    p++; /* past outer '[' */

    uint32_t id = 0;
    char piece_buf[256];
    while (p < end) {
        skip_ws(&p, end);
        if (p >= end || *p == ']') break;
        if (*p != '[') break;
        p++;
        skip_ws(&p, end);
        size_t plen = 0;
        if (!parse_json_string(&p, end, piece_buf, sizeof(piece_buf), &plen)) break;
        skip_ws(&p, end);
        if (p < end && *p == ',') p++;
        skip_ws(&p, end);
        char* num_end = nullptr;
        float score = strtof(p, &num_end);
        if (num_end == p) break;
        p = num_end;
        skip_ws(&p, end);
        if (p < end && *p == ']') p++;

        /* Skip special control tokens (id < 3) from normal surface matching */
        if (id >= 3 && plen > 0) {
            tokmap_put(&tok->vocab, piece_buf, plen, id, score);
            if (plen > tok->max_piece_len) tok->max_piece_len = plen;
        }
        id++;
        skip_ws(&p, end);
        if (p < end && *p == ',') p++;
    }

    free(buf);
    if (id < 100) {
        rcre_t5_tok_free(tok);
        return nullptr;
    }
    return tok;
}

void rcre_t5_tok_free(RCRE_T5Tokenizer* tok) {
    if (!tok) return;
    tokmap_free(&tok->vocab);
    free(tok);
}

size_t rcre_t5_tok_encode(const RCRE_T5Tokenizer* tok, const char* prompt, uint32_t* out_ids, size_t max_len) {
    if (!out_ids || max_len == 0) return 0;
    for (size_t i = 0; i < max_len; ++i) out_ids[i] = 0;
    if (!tok || !prompt || prompt[0] == '\0') {
        out_ids[0] = 1;
        return 1;
    }

    /* Normalize whitespace into SentencePiece metaspace "\xE2\x96\x81" (▁) */
    size_t raw_len = strlen(prompt);
    char* norm = (char*)malloc(raw_len * 3U + 8U);
    if (!norm) { out_ids[0] = 1; return 1; }
    size_t nlen = 0;
    bool prev_space = true;
    for (size_t i = 0; i < raw_len; ++i) {
        unsigned char c = (unsigned char)prompt[i];
        if (isspace(c)) {
            prev_space = true;
        } else {
            if (prev_space) {
                norm[nlen++] = (char)0xE2;
                norm[nlen++] = (char)0x96;
                norm[nlen++] = (char)0x81;
                prev_space = false;
            }
            norm[nlen++] = (char)c;
        }
    }
    norm[nlen] = '\0';
    if (nlen == 0) {
        free(norm);
        out_ids[0] = 1;
        return 1;
    }

    /* Viterbi DP over byte offsets 0..nlen */
    float*    best_score = (float*)malloc((nlen + 1U) * sizeof(float));
    int32_t*  best_prev  = (int32_t*)malloc((nlen + 1U) * sizeof(int32_t));
    uint32_t* best_id    = (uint32_t*)malloc((nlen + 1U) * sizeof(uint32_t));
    if (!best_score || !best_prev || !best_id) {
        free(norm); free(best_score); free(best_prev); free(best_id);
        out_ids[0] = 1;
        return 1;
    }

    for (size_t i = 0; i <= nlen; ++i) {
        best_score[i] = -1e30f;
        best_prev[i] = -1;
        best_id[i] = tok->unk_id;
    }
    best_score[0] = 0.0f;

    for (size_t i = 0; i < nlen; ++i) {
        if (best_score[i] <= -1e29f) continue;
        size_t max_l = tok->max_piece_len;
        if (i + max_l > nlen) max_l = nlen - i;

        bool matched_any = false;
        for (size_t l = 1; l <= max_l; ++l) {
            const TokEntry* e = tokmap_get(&tok->vocab, norm + i, l);
            if (e) {
                float cand = best_score[i] + e->score;
                if (cand > best_score[i + l]) {
                    best_score[i + l] = cand;
                    best_prev[i + l] = (int32_t)i;
                    best_id[i + l] = e->id;
                }
                matched_any = true;
            }
        }
        if (!matched_any) {
            /* Advance one UTF-8 codepoint as <unk> */
            size_t step = 1;
            unsigned char b = (unsigned char)norm[i];
            if ((b & 0xE0U) == 0xC0U) step = 2;
            else if ((b & 0xF0U) == 0xE0U) step = 3;
            else if ((b & 0xF8U) == 0xF0U) step = 4;
            if (i + step > nlen) step = nlen - i;
            float cand = best_score[i] - 20.0f;
            if (cand > best_score[i + step]) {
                best_score[i + step] = cand;
                best_prev[i + step] = (int32_t)i;
                best_id[i + step] = tok->unk_id;
            }
        }
    }

    /* Backtrack */
    uint32_t* rev = (uint32_t*)malloc((nlen + 1U) * sizeof(uint32_t));
    size_t count = 0;
    int32_t cur = (int32_t)nlen;
    while (cur > 0 && best_prev[cur] >= 0) {
        rev[count++] = best_id[cur];
        cur = best_prev[cur];
    }

    size_t out_n = 0;
    for (size_t k = 0; k < count && out_n + 1 < max_len; ++k) {
        out_ids[out_n++] = rev[count - 1U - k];
    }
    out_ids[out_n++] = tok->eos_id;

    free(rev);
    free(best_id);
    free(best_prev);
    free(best_score);
    free(norm);
    return out_n;
}
