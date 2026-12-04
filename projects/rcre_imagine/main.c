/**
 * @file main.c
 * @brief rcre-imagine: Native ISO C23 FLUX.1-schnell Local Text-to-Image CLI & Localhost HTTP Server.
 *
 * Usage:
 *   rcre-imagine --prompt "a cinematic golden sunset over the Bosphorus in Istanbul" \
 *                --width 512 --height 512 --steps 4 --seed 42 --out bosphorus.png
 *   rcre-imagine --serve 8090
 */

#include "rcre.h"
#include "rcre_codec.h"
#include "rcre_flux.h"
#include "extras/rcre_gpu.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static void progress_printer(const char* stage, int step, int total, double ms, void* ud) {
    (void)ud;
    if (ms == 0.0) {
        if (strcmp(stage, "dit") == 0) {
            printf("  [FLUX MMDiT] Step %d/%d running...\n", step + 1, total);
        } else {
            printf("  [%s] Running...\n", stage);
        }
        fflush(stdout);
    } else {
        printf("  ✓ [%s] %d/%d done in %.1f ms (%.2f s)\n", stage, step, total, ms, ms / 1000.0);
        fflush(stdout);
    }
}

static int save_rgb_png(const char* path, const uint8_t* rgb, uint32_t w, uint32_t h) {
    size_t shape[3] = { h, w, 3 };
    size_t strides[3] = { (size_t)w * 3U, 3U, 1U };
    RCRE_Tensor t = {0};
    t.data = (void*)rgb;
    t.dtype = RCRE_DTYPE_U8;
    t.layout = RCRE_LAYOUT_HWC;
    t.ndim = 3;
    t.numel = (size_t)w * h * 3U;
    memcpy(t.shape, shape, sizeof(shape));
    memcpy(t.strides, strides, sizeof(strides));
    return rcre_codec_save_png(&t, path);
}

static void build_default_paths(const char* dir, RCRE_FluxPaths* p,
                                char bufs[7][512]) {
    snprintf(bufs[0], 512, "%s/flux1-schnell-Q4_0.gguf", dir);
    snprintf(bufs[1], 512, "%s/t5xxl-Q4_0.gguf", dir);
    snprintf(bufs[2], 512, "%s/clip_l-f16.gguf", dir);
    snprintf(bufs[3], 512, "%s/ae-f16.gguf", dir);
    snprintf(bufs[4], 512, "%s/clip_vocab.json", dir);
    snprintf(bufs[5], 512, "%s/clip_merges.txt", dir);
    snprintf(bufs[6], 512, "%s/t5_tokenizer.json", dir);
    p->dit_gguf     = bufs[0];
    p->t5_gguf      = bufs[1];
    p->clip_gguf    = bufs[2];
    p->vae_gguf     = bufs[3];
    p->clip_vocab   = bufs[4];
    p->clip_merges  = bufs[5];
    p->t5_tokenizer = bufs[6];
}

/* Minimal URL-query parameter extractor for localhost --serve bridge */
static void url_decode_param(const char* query, const char* key, char* out, size_t cap) {
    out[0] = '\0';
    size_t klen = strlen(key);
    const char* p = query;
    while (p && *p) {
        if (strncmp(p, key, klen) == 0 && p[klen] == '=') {
            const char* v = p + klen + 1;
            size_t o = 0;
            while (*v && *v != '&' && *v != ' ' && o + 1 < cap) {
                if (*v == '+') { out[o++] = ' '; v++; }
                else if (*v == '%' && v[1] && v[2]) {
                    char hex[3] = { v[1], v[2], '\0' };
                    out[o++] = (char)strtol(hex, nullptr, 16);
                    v += 3;
                } else {
                    out[o++] = *v++;
                }
            }
            out[o] = '\0';
            return;
        }
        p = strchr(p, '&');
        if (p) p++;
    }
}

static int run_local_server(RCRE_FluxPipeline* pipe, int port) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return 1; }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); /* localhost ONLY for safety */

    if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 4) != 0) {
        perror("bind/listen");
        close(srv);
        return 1;
    }

    printf("\n🚀 rcre-imagine local FLUX.1-schnell daemon listening on http://127.0.0.1:%d\n", port);
    printf("   GPU Backend: %s\n", rcre_gpu_device_name());
    printf("   Endpoints:   GET /health   |   GET /generate?prompt=...&width=512&height=512&steps=4&seed=42\n\n");
    fflush(stdout);

    for (;;) {
        int cli = accept(srv, nullptr, nullptr);
        if (cli < 0) continue;

        char req[4096] = {0};
        ssize_t n = recv(cli, req, sizeof(req) - 1, 0);
        if (n <= 0) { close(cli); continue; }

        if (strncmp(req, "OPTIONS ", 8) == 0) {
            const char* resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, OPTIONS\r\n"
                "Access-Control-Allow-Headers: *\r\n"
                "Connection: close\r\n\r\n";
            (void)send(cli, resp, strlen(resp), 0);
            close(cli);
            continue;
        }

        if (strncmp(req, "GET /health", 11) == 0) {
            char body[512];
            int bl = snprintf(body, sizeof(body),
                "{\"ok\":true,\"model\":\"FLUX.1-schnell (Q4_0 GGUF)\",\"backend\":\"%s\"}",
                rcre_gpu_device_name());
            char hdr[512];
            int hl = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Content-Length: %d\r\n"
                "Connection: close\r\n\r\n", bl);
            (void)send(cli, hdr, (size_t)hl, 0);
            (void)send(cli, body, (size_t)bl, 0);
            close(cli);
            continue;
        }

        if (strncmp(req, "GET /generate?", 14) == 0) {
            const char* q = req + 14;
            char prompt[512], sw[32], sh[32], ss[32], sseed[32];
            url_decode_param(q, "prompt", prompt, sizeof(prompt));
            url_decode_param(q, "width", sw, sizeof(sw));
            url_decode_param(q, "height", sh, sizeof(sh));
            url_decode_param(q, "steps", ss, sizeof(ss));
            url_decode_param(q, "seed", sseed, sizeof(sseed));

            uint32_t w = sw[0] ? (uint32_t)atoi(sw) : 512U;
            uint32_t h = sh[0] ? (uint32_t)atoi(sh) : 512U;
            uint32_t steps = ss[0] ? (uint32_t)atoi(ss) : 4U;
            uint64_t seed = sseed[0] ? strtoull(sseed, nullptr, 10) : 42ULL;
            if (w < 256) w = 256;
            if (w > 1024) w = 1024;
            if (h < 256) h = 256;
            if (h > 1024) h = 1024;
            w = (w / 16U) * 16U;
            h = (h / 16U) * 16U;
            if (steps < 1) steps = 1;
            if (steps > 8) steps = 8;

            printf("[HTTP] Generating %ux%u (%u steps, seed=%llu): \"%s\"\n",
                   w, h, steps, (unsigned long long)seed, prompt);
            fflush(stdout);

            uint8_t* rgb = (uint8_t*)malloc((size_t)w * h * 3U);
            RCRE_FluxGenConfig gcfg = {
                .width = w, .height = h, .steps = steps, .seed = seed,
                .t5_max_len = 256, .num_threads = 0,
                .progress_cb = progress_printer, .user_data = nullptr,
            };

            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            int rc = rgb ? rcre_flux_generate(pipe, prompt, &gcfg, rgb) : RCRE_ERR_OUT_OF_MEMORY;
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double total_s = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;

            const char* tmp_png = "/tmp/rcre_imagine_http.png";
            if (rc == RCRE_OK && save_rgb_png(tmp_png, rgb, w, h) == RCRE_OK) {
                FILE* fp = fopen(tmp_png, "rb");
                if (fp) {
                    fseek(fp, 0, SEEK_END);
                    long sz = ftell(fp);
                    fseek(fp, 0, SEEK_SET);
                    uint8_t* png = (uint8_t*)malloc((size_t)sz);
                    if (png && fread(png, 1, (size_t)sz, fp) == (size_t)sz) {
                        char hdr[512];
                        int hl = snprintf(hdr, sizeof(hdr),
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: image/png\r\n"
                            "Access-Control-Allow-Origin: *\r\n"
                            "Access-Control-Expose-Headers: X-RCRE-Time-Sec, X-RCRE-Backend\r\n"
                            "X-RCRE-Time-Sec: %.2f\r\n"
                            "X-RCRE-Backend: %s\r\n"
                            "Content-Length: %ld\r\n"
                            "Connection: close\r\n\r\n",
                            total_s, rcre_gpu_device_name(), sz);
                        (void)send(cli, hdr, (size_t)hl, 0);
                        (void)send(cli, png, (size_t)sz, 0);
                    }
                    free(png);
                    fclose(fp);
                }
                remove(tmp_png);
            } else {
                const char* err = "HTTP/1.1 500 Internal Server Error\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 17\r\nConnection: close\r\n\r\nGeneration failed";
                (void)send(cli, err, strlen(err), 0);
            }
            free(rgb);
            close(cli);
            continue;
        }

        const char* nf = "HTTP/1.1 404 Not Found\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
        (void)send(cli, nf, strlen(nf), 0);
        close(cli);
    }
    close(srv);
    return 0;
}

int main(int argc, char** argv) {
    const char* home = getenv("HOME");
    char default_dir[512];
    snprintf(default_dir, sizeof(default_dir), "%s/.cache/rcre/models/flux1-schnell", home ? home : ".");

    const char* model_dir = default_dir;
    const char* prompt    = "a cinematic golden sunset over the Bosphorus in Istanbul, ultra detailed photography";
    const char* out_path  = "flux_out.png";
    uint32_t width = 512, height = 512, steps = 4;
    uint64_t seed = 42;
    int serve_port = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) width = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) height = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("rcre-imagine — Native ISO C23 FLUX.1-schnell Text-to-Image Engine\n"
                   "Usage:\n"
                   "  rcre-imagine --prompt \"...\" [--width 512] [--height 512] [--steps 4] [--seed 42] [--out flux.png]\n"
                   "  rcre-imagine --serve 8090 [--model-dir ~/.cache/rcre/models/flux1-schnell]\n");
            return 0;
        }
    }

    printf("======================================================================\n");
    printf("🎨 RCRE-Imagine — Native C23 FLUX.1-schnell (Apache-2.0 GGUF)\n");
    printf("   GPU Backend: %s\n", rcre_gpu_device_name());
    printf("   Models:      %s\n", model_dir);
    printf("======================================================================\n");

    char bufs[7][512];
    RCRE_FluxPaths paths = {0};
    build_default_paths(model_dir, &paths, bufs);

    RCRE_FluxPipeline* pipe = rcre_flux_open(&paths);
    if (!pipe) {
        fprintf(stderr, "Error: Failed to load FLUX.1-schnell GGUF weights from %s\n", model_dir);
        fprintf(stderr, "Run: python3 scripts/download_flux_schnell.py\n");
        return 1;
    }

    if (serve_port > 0) {
        int rc = run_local_server(pipe, serve_port);
        rcre_flux_close(pipe);
        return rc;
    }

    printf("Prompt: \"%s\"\n", prompt);
    printf("Config: %ux%u, %u steps, seed=%llu\n\n", width, height, steps, (unsigned long long)seed);

    uint8_t* rgb = (uint8_t*)malloc((size_t)width * height * 3U);
    if (!rgb) { rcre_flux_close(pipe); return 1; }

    RCRE_FluxGenConfig gcfg = {
        .width = width, .height = height, .steps = steps, .seed = seed,
        .t5_max_len = 256, .num_threads = 0,
        .progress_cb = progress_printer, .user_data = nullptr,
    };

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc = rcre_flux_generate(pipe, prompt, &gcfg, rgb);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double total_s = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;

    if (rc == RCRE_OK) {
        rc = save_rgb_png(out_path, rgb, width, height);
        if (rc == RCRE_OK) {
            printf("\n✅ Saved %s (%ux%u) in %.2f seconds!\n", out_path, width, height, total_s);
        } else {
            fprintf(stderr, "Error: Failed to write PNG %s (rc=%d)\n", out_path, rc);
        }
    } else {
        fprintf(stderr, "Error: FLUX generation failed (rc=%d)\n", rc);
    }

    free(rgb);
    rcre_flux_close(pipe);
    return rc == RCRE_OK ? 0 : 1;
}
