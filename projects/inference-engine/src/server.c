/**
 * @file server.c
 * @brief Native ISO C23 OpenAI-Compatible SSE Streaming HTTP Server + Chat Web UI Host
 *        for RCRE Inference Engine (Qwen4-35B-A3B).
 */

#include "qwen4_engine.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int sig) { (void)sig; g_stop = 1; }

static void send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, 0);
        if (n <= 0) break;
        sent += (size_t)n;
    }
}

static size_t json_escape(const char* src, size_t slen, char* dst, size_t cap) {
    size_t oi = 0;
    for (size_t i = 0; i < slen && oi + 6 < cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') { dst[oi++] = '\\'; dst[oi++] = (char)c; }
        else if (c == '\n') { dst[oi++] = '\\'; dst[oi++] = 'n'; }
        else if (c == '\r') { dst[oi++] = '\\'; dst[oi++] = 'r'; }
        else if (c == '\t') { dst[oi++] = '\\'; dst[oi++] = 't'; }
        else if (c < 0x20U) { oi += (size_t)snprintf(dst + oi, cap - oi, "\\u%04x", c); }
        else dst[oi++] = (char)c;
    }
    dst[oi] = '\0';
    return oi;
}

static void send_json(int fd, int status, const char* body) {
    char hdr[512];
    size_t bl = strlen(body);
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status, status == 200 ? "OK" : "Bad Request", bl);
    send_all(fd, hdr, (size_t)hl);
    send_all(fd, body, bl);
}

static void send_file(int fd, const char* path, const char* ctype) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        send_json(fd, 404, "{\"error\":\"UI file not found\"}");
        return;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    rewind(fp);
    char* data = (char*)malloc((size_t)sz + 1U);
    if (!data || fread(data, 1, (size_t)sz, fp) != (size_t)sz) {
        free(data); fclose(fp);
        send_json(fd, 500, "{\"error\":\"Failed reading UI\"}");
        return;
    }
    fclose(fp);
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: %s\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: %ld\r\n"
        "Connection: close\r\n\r\n", ctype, sz);
    send_all(fd, hdr, (size_t)hl);
    send_all(fd, data, (size_t)sz);
    free(data);
}

/* Minimal JSON field extractors for OpenAI /v1/chat/completions requests */
static bool extract_json_string(const char* src, size_t len, size_t* pos, char* out, size_t cap) {
    while (*pos < len && isspace((unsigned char)src[*pos])) (*pos)++;
    if (*pos >= len || src[*pos] != '"') return false;
    (*pos)++;
    size_t oi = 0;
    while (*pos < len && src[*pos] != '"') {
        char c = src[(*pos)++];
        if (c == '\\' && *pos < len) {
            char e = src[(*pos)++];
            if (e == 'n') c = '\n';
            else if (e == 'r') c = '\r';
            else if (e == 't') c = '\t';
            else c = e;
        }
        if (oi + 1 < cap) out[oi++] = c;
    }
    if (*pos < len && src[*pos] == '"') (*pos)++;
    if (cap > 0) out[oi] = '\0';
    return true;
}

static bool json_get_bool(const char* body, const char* key, bool def_v) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(body, pat);
    if (!p) return def_v;
    p = strchr(p + strlen(pat), ':');
    if (!p) return def_v;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (strncmp(p, "true", 4) == 0) return true;
    if (strncmp(p, "false", 5) == 0) return false;
    return def_v;
}

static double json_get_num(const char* body, const char* key, double def_v) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(body, pat);
    if (!p) return def_v;
    p = strchr(p + strlen(pat), ':');
    if (!p) return def_v;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '-' || isdigit((unsigned char)*p)) return strtod(p, nullptr);
    return def_v;
}

static void json_get_str(const char* body, const char* key, char* out, size_t cap, const char* def_v) {
    snprintf(out, cap, "%s", def_v ? def_v : "");
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(body, pat);
    if (!p) return;
    p = strchr(p + strlen(pat), ':');
    if (!p) return;
    size_t pos = (size_t)(p + 1 - body);
    extract_json_string(body, strlen(body), &pos, out, cap);
}

static size_t parse_chat_messages(const char* body, Qwen4ChatMessage* out, char** owned_bufs, size_t max_msgs) {
    const char* m = strstr(body, "\"messages\"");
    if (!m) return 0;
    const char* arr = strchr(m, '[');
    if (!arr) return 0;
    size_t len = strlen(body);
    size_t pos = (size_t)(arr - body) + 1U;
    size_t count = 0;

    while (pos < len && count < max_msgs) {
        while (pos < len && isspace((unsigned char)body[pos])) pos++;
        if (pos >= len || body[pos] == ']') break;
        if (body[pos] == ',') { pos++; continue; }
        if (body[pos] != '{') { pos++; continue; }
        pos++;
        char role[64] = "user";
        char* content = (char*)calloc(1, 32768);
        if (!content) break;

        while (pos < len) {
            while (pos < len && isspace((unsigned char)body[pos])) pos++;
            if (pos >= len || body[pos] == '}') { if (pos < len) pos++; break; }
            if (body[pos] == ',') { pos++; continue; }
            char fk[64];
            if (!extract_json_string(body, len, &pos, fk, sizeof(fk))) break;
            while (pos < len && body[pos] != ':') pos++;
            if (pos < len) pos++;
            while (pos < len && isspace((unsigned char)body[pos])) pos++;
            if (strcmp(fk, "role") == 0) {
                extract_json_string(body, len, &pos, role, sizeof(role));
            } else if (strcmp(fk, "content") == 0) {
                extract_json_string(body, len, &pos, content, 32768);
            } else {
                if (body[pos] == '"') { char tmp[256]; extract_json_string(body, len, &pos, tmp, sizeof(tmp)); }
                else { while (pos < len && body[pos] != ',' && body[pos] != '}') pos++; }
            }
        }
        owned_bufs[count * 2]     = strdup(role);
        owned_bufs[count * 2 + 1] = content;
        out[count].role    = owned_bufs[count * 2];
        out[count].content = owned_bufs[count * 2 + 1];
        count++;
    }
    return count;
}

typedef struct {
    int    fd;
    bool   stream;
    char*  accum;
    size_t accum_len;
    size_t accum_cap;
    int32_t think_start_id;
    int32_t think_end_id;
    bool   in_think;
} StreamState;

static bool on_stream_token(int32_t tok_id, const char* piece, size_t plen, void* ud) {
    StreamState* st = (StreamState*)ud;
    if (tok_id == st->think_start_id) { st->in_think = true; return true; }
    if (tok_id == st->think_end_id)   { st->in_think = false; return true; }

    if (st->stream) {
        char esc[1024];
        json_escape(piece, plen, esc, sizeof(esc));
        char chunk[1536];
        const char* field = st->in_think ? "reasoning_content" : "content";
        int cl = snprintf(chunk, sizeof(chunk),
            "data: {\"id\":\"rcre-qwen4\",\"object\":\"chat.completion.chunk\","
            "\"model\":\"Qwen4-35B-A3B-MLX-4bit\","
            "\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"%s\"},\"finish_reason\":null}]}\n\n",
            field, esc);
        send_all(st->fd, chunk, (size_t)cl);
    } else {
        if (st->accum_len + plen + 16U >= st->accum_cap) {
            st->accum_cap = st->accum_cap ? st->accum_cap * 2U : 8192U;
            st->accum = (char*)realloc(st->accum, st->accum_cap);
        }
        if (st->accum) {
            memcpy(st->accum + st->accum_len, piece, plen);
            st->accum_len += plen;
            st->accum[st->accum_len] = '\0';
        }
    }
    return !g_stop;
}

int qwen4_run_http_server(Qwen4Engine* eng, int port, const char* web_dir) {
    signal(SIGINT, on_sigint);
    signal(SIGPIPE, SIG_IGN);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return 1; }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 8) != 0) {
        perror("bind/listen");
        close(srv);
        return 1;
    }

    char ui_path[1024];
    snprintf(ui_path, sizeof(ui_path), "%s/index.html", web_dir ? web_dir : "web");

    printf("\n🚀 RCRE Inference-Engine (Qwen4-35B-A3B) running at http://127.0.0.1:%d\n", port);
    printf("   Chat Web UI: http://127.0.0.1:%d/\n", port);
    printf("   OpenAI API:  POST http://127.0.0.1:%d/v1/chat/completions\n", port);
    printf("   GPU Backend: %s | RSS: %.1f MB\n\n", qwen4_engine_gpu_name(eng), qwen4_engine_rss_mb());
    fflush(stdout);

    Qwen4GenStats last_stats = {0};

    while (!g_stop) {
        int cli = accept(srv, nullptr, nullptr);
        if (cli < 0) continue;

        /* Read full HTTP request (headers + Content-Length body) */
        size_t req_cap = 131072U, req_len = 0;
        char* req = (char*)malloc(req_cap);
        if (!req) { close(cli); continue; }
        size_t expected_total = 0;
        while (req_len + 1U < req_cap) {
            ssize_t n = recv(cli, req + req_len, req_cap - 1U - req_len, 0);
            if (n <= 0) break;
            req_len += (size_t)n;
            req[req_len] = '\0';
            if (expected_total == 0) {
                char* hdr_end = strstr(req, "\r\n\r\n");
                if (hdr_end) {
                    size_t hdr_sz = (size_t)(hdr_end - req) + 4U;
                    size_t clen = 0;
                    const char* cl = strstr(req, "Content-Length:");
                    if (!cl) cl = strstr(req, "content-length:");
                    if (cl && cl < hdr_end) clen = (size_t)strtoull(cl + 15, nullptr, 10);
                    expected_total = hdr_sz + clen;
                }
            }
            if (expected_total > 0 && req_len >= expected_total) break;
        }

        if (strncmp(req, "OPTIONS ", 8) == 0) {
            send_json(cli, 200, "{}");
        } else if (strncmp(req, "GET / ", 6) == 0 || strncmp(req, "GET /index.html", 15) == 0) {
            send_file(cli, ui_path, "text/html; charset=utf-8");
        } else if (strncmp(req, "GET /health", 11) == 0) {
            char body[512];
            snprintf(body, sizeof(body),
                "{\"ok\":true,\"engine\":\"RCRE inference-engine (ISO C23 + Metal)\","
                "\"model\":\"Qwen4-35B-A3B-MLX-4bit\",\"backend\":\"%s\",\"rss_mb\":%.1f}",
                qwen4_engine_gpu_name(eng), qwen4_engine_rss_mb());
            send_json(cli, 200, body);
        } else if (strncmp(req, "GET /v1/models", 14) == 0) {
            send_json(cli, 200,
                "{\"object\":\"list\",\"data\":[{\"id\":\"Qwen4-35B-A3B-MLX-4bit\","
                "\"object\":\"model\",\"owned_by\":\"rcre-inference-engine\"}]}");
        } else if (strncmp(req, "GET /api/metrics", 16) == 0) {
            char body[1024];
            snprintf(body, sizeof(body),
                "{\"backend\":\"%s\",\"rss_mb\":%.1f,\"last_prefill_tok_s\":%.2f,"
                "\"last_decode_tok_s\":%.2f,\"last_ttft_ms\":%.1f,\"last_engram_kb\":%.2f,"
                "\"last_prompt_tokens\":%u,\"last_generated_tokens\":%u}",
                qwen4_engine_gpu_name(eng), qwen4_engine_rss_mb(),
                last_stats.prefill_tok_s, last_stats.decode_tok_s, last_stats.ttft_ms,
                (double)last_stats.engram_bytes / 1024.0,
                last_stats.prompt_tokens, last_stats.generated_tokens);
            send_json(cli, 200, body);
        } else if (strncmp(req, "GET /api/benchmarks", 19) == 0) {
            char bpath[1024];
            snprintf(bpath, sizeof(bpath), "%s/benchmarks.json", web_dir ? web_dir : "web");
            FILE* bf = fopen(bpath, "rb");
            if (bf) { fclose(bf); send_file(cli, bpath, "application/json; charset=utf-8"); }
            else { send_json(cli, 200, "{\"results\":[]}"); }
        } else if (strncmp(req, "POST /v1/chat/completions", 25) == 0) {
            char* body = strstr(req, "\r\n\r\n");
            if (!body) {
                send_json(cli, 400, "{\"error\":\"Missing HTTP body\"}");
            } else {
                body += 4;
                bool stream = json_get_bool(body, "stream", false);
                uint32_t max_toks = (uint32_t)json_get_num(body, "max_tokens", 512.0);
                float temp = (float)json_get_num(body, "temperature", 0.7);
                int top_k = (int)json_get_num(body, "top_k", 20.0);
                float top_p = (float)json_get_num(body, "top_p", 0.95);
                char effort[32];
                json_get_str(body, "reasoning_effort", effort, sizeof(effort), "off");

                Qwen4ChatMessage msgs[32];
                char* owned[64] = {0};
                size_t n_msgs = parse_chat_messages(body, msgs, owned, 32);

                int32_t* prompt_ids = (int32_t*)malloc(8192U * sizeof(int32_t));
                size_t n_prompt = qwen4_tok_apply_chat_template(
                    qwen4_engine_tokenizer(eng), msgs, n_msgs, effort, prompt_ids, 8192U);

                if (stream) {
                    const char* sse_hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n";
                    send_all(cli, sse_hdr, strlen(sse_hdr));
                }

                StreamState ss = {
                    .fd = cli, .stream = stream,
                    .think_start_id = 248068,
                    .think_end_id   = qwen4_tok_think_end_id(qwen4_engine_tokenizer(eng)),
                    .in_think       = (strcmp(effort, "off") != 0)
                };
                Qwen4GenParams gp = {
                    .max_new_tokens = max_toks ? max_toks : 512U,
                    .temperature = temp, .top_k = top_k, .top_p = top_p,
                    .repeat_penalty = 1.05f, .seed = 42
                };

                qwen4_engine_generate(eng, prompt_ids, n_prompt, &gp, on_stream_token, &ss, &last_stats);
                printf("[HTTP] prompt=%u tok (%.1f tok/s) | gen=%u tok (%.1f tok/s) | TTFT=%.0fms | RSS=%.0fMB | Engram=%.1fKB\n",
                       last_stats.prompt_tokens, last_stats.prefill_tok_s,
                       last_stats.generated_tokens, last_stats.decode_tok_s,
                       last_stats.ttft_ms, last_stats.rss_mb, (double)last_stats.engram_bytes / 1024.0);
                fflush(stdout);

                if (stream) {
                    char done_ev[768];
                    int dl = snprintf(done_ev, sizeof(done_ev),
                        "data: {\"id\":\"rcre-qwen4\",\"object\":\"chat.completion.chunk\","
                        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                        "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u},"
                        "\"timings\":{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"ttft_ms\":%.1f,"
                        "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"rss_mb\":%.1f,\"engram_kb\":%.2f}}\n\n"
                        "data: [DONE]\n\n",
                        last_stats.prompt_tokens, last_stats.generated_tokens,
                        last_stats.prompt_tokens + last_stats.generated_tokens,
                        last_stats.prefill_ms, last_stats.decode_ms, last_stats.ttft_ms,
                        last_stats.prefill_tok_s, last_stats.decode_tok_s, last_stats.rss_mb,
                        (double)last_stats.engram_bytes / 1024.0);
                    send_all(cli, done_ev, (size_t)dl);
                } else {
                    size_t esc_cap = ss.accum_len * 2U + 128U;
                    char* esc = (char*)malloc(esc_cap);
                    json_escape(ss.accum ? ss.accum : "", ss.accum_len, esc, esc_cap);
                    size_t resp_cap = esc_cap + 1024U;
                    char* resp = (char*)malloc(resp_cap);
                    snprintf(resp, resp_cap,
                        "{\"id\":\"rcre-qwen4\",\"object\":\"chat.completion\","
                        "\"model\":\"Qwen4-35B-A3B-MLX-4bit\","
                        "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                        "\"finish_reason\":\"stop\"}],"
                        "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u},"
                        "\"timings\":{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"ttft_ms\":%.1f,"
                        "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"rss_mb\":%.1f,\"engram_kb\":%.2f}}",
                        esc, last_stats.prompt_tokens, last_stats.generated_tokens,
                        last_stats.prompt_tokens + last_stats.generated_tokens,
                        last_stats.prefill_ms, last_stats.decode_ms, last_stats.ttft_ms,
                        last_stats.prefill_tok_s, last_stats.decode_tok_s, last_stats.rss_mb,
                        (double)last_stats.engram_bytes / 1024.0);
                    send_json(cli, 200, resp);
                    free(esc); free(resp);
                }

                free(ss.accum);
                free(prompt_ids);
                for (size_t i = 0; i < n_msgs * 2U; ++i) free(owned[i]);
            }
        } else {
            send_json(cli, 404, "{\"error\":\"Not Found\"}");
        }

        free(req);
        close(cli);
    }

    close(srv);
    return 0;
}
