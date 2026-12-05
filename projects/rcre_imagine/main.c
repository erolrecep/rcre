/**
 * @file main.c
 * @brief rcre-imagine: Commercial ISO C23 FLUX.1-schnell Text-to-Image Engine,
 *        Multi-LoRA Inference, Dataset Latent Caching, Native Metal QLoRA Trainer,
 *        A/B Evaluation Harness & Localhost HTTP Bridge.
 */

#include "rcre.h"
#include "rcre_codec.h"
#include "rcre_flux.h"
#include "extras/rcre_gpu.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <math.h>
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

/** Parses "path/to/adapter.rlora:0.85" -> path + scale (default 1.0). */
static void parse_lora_spec(const char* spec, char* out_path, size_t path_cap, float* out_scale) {
    *out_scale = 1.0f;
    const char* colon = strrchr(spec, ':');
    /* Avoid splitting Windows drive letters or paths with no float after ':' */
    if (colon && colon > spec + 1) {
        char* endp = nullptr;
        float v = strtof(colon + 1, &endp);
        if (endp && *endp == '\0') {
            size_t plen = (size_t)(colon - spec);
            if (plen >= path_cap) plen = path_cap - 1U;
            memcpy(out_path, spec, plen);
            out_path[plen] = '\0';
            *out_scale = v;
            return;
        }
    }
    snprintf(out_path, path_cap, "%s", spec);
}

static bool has_lora_ext(const char* fn) {
    size_t n = strlen(fn);
    return (n > 6 && strcmp(fn + n - 6, ".rlora") == 0) ||
           (n > 12 && strcmp(fn + n - 12, ".safetensors") == 0);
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

static int run_local_server(RCRE_FluxPipeline* pipe, int port, const char* lora_dir,
                            const RCRE_FluxLoRASet* default_loras) {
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
    printf("   LoRA Dir:    %s\n", lora_dir);
    printf("   Endpoints:   GET /health  |  GET /loras  |  GET /generate?prompt=...&lora=...&lora_scale=1.0\n\n");
    fflush(stdout);

    /* Cache last dynamically requested LoRA to avoid re-reading disk every request */
    char cached_lora_name[256] = {0};
    RCRE_FluxLoRA cached_lora = {0};
    bool has_cached_lora = false;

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
                "{\"ok\":true,\"model\":\"FLUX.1-schnell (Q4_0 GGUF)\",\"backend\":\"%s\",\"lora_ready\":true}",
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

        if (strncmp(req, "GET /loras", 10) == 0) {
            char body[8192];
            size_t bl = (size_t)snprintf(body, sizeof(body), "{\"loras\":[");
            DIR* d = opendir(lora_dir);
            bool first = true;
            if (d) {
                struct dirent* e;
                while ((e = readdir(d)) != nullptr) {
                    if (e->d_name[0] == '.' || !has_lora_ext(e->d_name)) continue;
                    if (bl + 300U < sizeof(body)) {
                        bl += (size_t)snprintf(body + bl, sizeof(body) - bl, "%s\"%s\"",
                                               first ? "" : ",", e->d_name);
                        first = false;
                    }
                }
                closedir(d);
            }
            bl += (size_t)snprintf(body + bl, sizeof(body) - bl, "]}");
            char hdr[512];
            int hl = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Content-Length: %zu\r\n"
                "Connection: close\r\n\r\n", bl);
            (void)send(cli, hdr, (size_t)hl, 0);
            (void)send(cli, body, bl, 0);
            close(cli);
            continue;
        }

        if (strncmp(req, "GET /generate?", 14) == 0) {
            const char* q = req + 14;
            char prompt[512], sw[32], sh[32], ss[32], sseed[32], slora[256], slscale[32];
            url_decode_param(q, "prompt", prompt, sizeof(prompt));
            url_decode_param(q, "width", sw, sizeof(sw));
            url_decode_param(q, "height", sh, sizeof(sh));
            url_decode_param(q, "steps", ss, sizeof(ss));
            url_decode_param(q, "seed", sseed, sizeof(sseed));
            url_decode_param(q, "lora", slora, sizeof(slora));
            url_decode_param(q, "lora_scale", slscale, sizeof(slscale));

            uint32_t w = sw[0] ? (uint32_t)atoi(sw) : 512U;
            uint32_t h = sh[0] ? (uint32_t)atoi(sh) : 512U;
            uint32_t steps = ss[0] ? (uint32_t)atoi(ss) : 4U;
            uint64_t seed = sseed[0] ? strtoull(sseed, nullptr, 10) : 42ULL;
            float lscale = slscale[0] ? strtof(slscale, nullptr) : 1.0f;
            if (w < 256) w = 256;
            if (w > 1024) w = 1024;
            if (h < 256) h = 256;
            if (h > 1024) h = 1024;
            w = (w / 16U) * 16U;
            h = (h / 16U) * 16U;
            if (steps < 1) steps = 1;
            if (steps > 8) steps = 8;

            RCRE_FluxLoRASet req_loras = {0};
            const RCRE_FluxLoRASet* active_loras = (default_loras && default_loras->count > 0) ? default_loras : nullptr;

            /* Restrict HTTP lora param to a plain filename inside lora_dir (no path traversal) */
            if (slora[0] && strcmp(slora, "none") != 0 && !strchr(slora, '/') && !strchr(slora, '\\') && !strstr(slora, "..")) {
                if (!has_cached_lora || strcmp(cached_lora_name, slora) != 0) {
                    if (has_cached_lora) { rcre_flux_lora_free(&cached_lora); has_cached_lora = false; }
                    char full[768];
                    snprintf(full, sizeof(full), "%s/%s", lora_dir, slora);
                    if (rcre_flux_lora_load(full, &cached_lora) == RCRE_OK) {
                        snprintf(cached_lora_name, sizeof(cached_lora_name), "%s", slora);
                        has_cached_lora = true;
                        printf("[HTTP] Loaded LoRA %s (%zu layers)\n", slora, cached_lora.n_layers);
                    }
                }
                if (has_cached_lora) {
                    req_loras.adapters[0] = &cached_lora;
                    req_loras.scales[0]   = lscale;
                    req_loras.count       = 1;
                    active_loras          = &req_loras;
                }
            }

            printf("[HTTP] Generating %ux%u (%u steps, seed=%llu, lora=%s@%.2f): \"%s\"\n",
                   w, h, steps, (unsigned long long)seed,
                   slora[0] ? slora : "base", (double)lscale, prompt);
            fflush(stdout);

            uint8_t* rgb = (uint8_t*)malloc((size_t)w * h * 3U);
            RCRE_FluxGenConfig gcfg = {
                .width = w, .height = h, .steps = steps, .seed = seed,
                .t5_max_len = 256, .num_threads = 0,
                .progress_cb = progress_printer, .user_data = nullptr,
                .loras = active_loras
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
    if (has_cached_lora) rcre_flux_lora_free(&cached_lora);
    close(srv);
    return 0;
}

static void blit_tile(uint8_t* canvas, uint32_t cw, uint32_t ox, uint32_t oy,
                      const uint8_t* tile, uint32_t tw, uint32_t th) {
    for (uint32_t y = 0; y < th; ++y) {
        memcpy(canvas + ((size_t)(oy + y) * cw + ox) * 3U,
               tile + ((size_t)y * tw) * 3U,
               (size_t)tw * 3U);
    }
}

static double mean_abs_diff_rgb(const uint8_t* a, const uint8_t* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += fabs((double)a[i] - (double)b[i]);
    return s / (double)n;
}

static void print_help(void) {
    printf("rcre-imagine — Commercial ISO C23 FLUX.1-schnell Inference & QLoRA Engine\n\n"
           "Inference (with optional Multi-LoRA composition):\n"
           "  rcre-imagine --prompt \"...\" [--lora adapter.rlora[:scale]]... \\\n"
           "               [--width 512] [--height 512] [--steps 4] [--seed 42] [--out flux.png]\n\n"
           "Dataset Caching (.rcache + cryptographic .provenance.json):\n"
           "  rcre-imagine --cache-dataset <dir> --cache-out <ds.rcache> \\\n"
           "               [--width 512] [--height 512] [--t5-len 256]\n\n"
           "Native C23 + Metal QLoRA Fine-Tuning (.rlora + .safetensors export):\n"
           "  rcre-imagine --train-lora <ds.rcache> --out-lora <out.rlora> \\\n"
           "               [--out-safetensors <out.safetensors>] [--rank 8] [--alpha 8] \\\n"
           "               [--preset attn|all|double_attn] [--train-steps 100] [--grad-accum 1] \\\n"
           "               [--lr 1e-4] [--warmup 10] [--trigger \"sks dog\"] [--resume <path>]\n\n"
           "Side-by-Side Base vs. LoRA A/B Evaluation Grid:\n"
           "  rcre-imagine --eval-ab --lora <adapter[:scale]> --prompt \"trigger prompt\" \\\n"
           "               [--control-prompt \"non-trigger control\"] --out ab_grid.png\n\n"
           "Localhost HTTP Server (Playground Tier 4 Bridge):\n"
           "  rcre-imagine --serve 8090 [--lora-dir ~/.cache/rcre/loras]\n");
}

int main(int argc, char** argv) {
    const char* home = getenv("HOME");
    char default_dir[512], default_lora_dir[512];
    snprintf(default_dir, sizeof(default_dir), "%s/.cache/rcre/models/flux1-schnell", home ? home : ".");
    snprintf(default_lora_dir, sizeof(default_lora_dir), "%s/.cache/rcre/loras", home ? home : ".");

    const char* model_dir       = default_dir;
    const char* lora_dir        = default_lora_dir;
    const char* prompt          = "a cinematic golden sunset over the Bosphorus in Istanbul, ultra detailed photography";
    const char* control_prompt  = nullptr;
    const char* out_path        = "flux_out.png";
    const char* cache_dir       = nullptr;
    const char* cache_out       = nullptr;
    const char* train_cache     = nullptr;
    const char* out_lora_path   = nullptr;
    const char* out_st_path     = nullptr;
    const char* resume_path     = nullptr;
    const char* trigger_word    = "";
    const char* preset_str      = "attn";
    bool eval_ab                = false;

    const char* lora_specs[RCRE_FLUX_MAX_ACTIVE_LORAS];
    size_t n_lora_specs = 0;

    uint32_t width = 512, height = 512, steps = 4, t5_len = 256;
    uint32_t rank = 8, train_steps = 100, grad_accum = 1, warmup = 10, save_every = 25;
    float alpha = 0.0f, lr = 1e-4f, weight_decay = 1e-2f;
    uint64_t seed = 42;
    int serve_port = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--lora-dir") == 0 && i + 1 < argc) lora_dir = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--control-prompt") == 0 && i + 1 < argc) control_prompt = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) width = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) height = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--t5-len") == 0 && i + 1 < argc) t5_len = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) {
            if (n_lora_specs < RCRE_FLUX_MAX_ACTIVE_LORAS) lora_specs[n_lora_specs++] = argv[++i];
        }
        else if (strcmp(argv[i], "--cache-dataset") == 0 && i + 1 < argc) cache_dir = argv[++i];
        else if (strcmp(argv[i], "--cache-out") == 0 && i + 1 < argc) cache_out = argv[++i];
        else if (strcmp(argv[i], "--train-lora") == 0 && i + 1 < argc) train_cache = argv[++i];
        else if (strcmp(argv[i], "--out-lora") == 0 && i + 1 < argc) out_lora_path = argv[++i];
        else if (strcmp(argv[i], "--out-safetensors") == 0 && i + 1 < argc) out_st_path = argv[++i];
        else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) resume_path = argv[++i];
        else if (strcmp(argv[i], "--trigger") == 0 && i + 1 < argc) trigger_word = argv[++i];
        else if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) preset_str = argv[++i];
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--alpha") == 0 && i + 1 < argc) alpha = strtof(argv[++i], nullptr);
        else if (strcmp(argv[i], "--train-steps") == 0 && i + 1 < argc) train_steps = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--grad-accum") == 0 && i + 1 < argc) grad_accum = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = strtof(argv[++i], nullptr);
        else if (strcmp(argv[i], "--wd") == 0 && i + 1 < argc) weight_decay = strtof(argv[++i], nullptr);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--save-every") == 0 && i + 1 < argc) save_every = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-ab") == 0) eval_ab = true;
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_help();
            return 0;
        }
    }

    printf("======================================================================\n");
    printf("🎨 RCRE-Imagine — Native C23 FLUX.1-schnell (Apache-2.0 GGUF + QLoRA)\n");
    printf("   GPU Backend: %s\n", rcre_gpu_device_name());
    printf("   Models:      %s\n", model_dir);
    printf("======================================================================\n");

    char bufs[7][512];
    RCRE_FluxPaths paths = {0};
    build_default_paths(model_dir, &paths, bufs);

    /* Mode 1: Native QLoRA Training (only loads DiT GGUF — zero T5/CLIP/VAE overhead!) */
    if (train_cache) {
        RCRE_GGUFFile dit;
        if (rcre_gguf_open(paths.dit_gguf, &dit) != RCRE_OK) {
            fprintf(stderr, "Error: Failed to open DiT GGUF: %s\n", paths.dit_gguf);
            return 1;
        }
        rcre_gpu_register_mmap_region(dit.map.data, dit.map.size);

        RCRE_FluxDatasetCache cache = {0};
        if (rcre_flux_cache_load(train_cache, &cache) != RCRE_OK) {
            fprintf(stderr, "Error: Failed to load dataset cache: %s\n", train_cache);
            rcre_gpu_unregister_mmap_region(dit.map.data);
            rcre_gguf_close(&dit);
            return 1;
        }

        RCRE_FluxLoRATargetPreset preset = RCRE_FLUX_LORA_TARGET_ATTN;
        if (strcmp(preset_str, "all") == 0) preset = RCRE_FLUX_LORA_TARGET_ALL;
        else if (strcmp(preset_str, "double_attn") == 0) preset = RCRE_FLUX_LORA_TARGET_DOUBLE_ATTN;

        RCRE_FluxTrainConfig tcfg = {
            .rank           = rank,
            .alpha          = (alpha > 0.0f) ? alpha : (float)rank,
            .target_preset  = preset,
            .steps          = train_steps,
            .grad_accum     = grad_accum,
            .lr             = lr,
            .weight_decay   = weight_decay,
            .warmup_steps   = warmup,
            .max_grad_norm  = 1.0f,
            .seed           = seed,
            .num_threads    = 0,
            .save_every     = save_every,
            .save_f16       = true,
            .trigger_word   = trigger_word,
            .out_rlora_path = out_lora_path ? out_lora_path : "adapter.rlora",
            .out_st_path    = out_st_path,
            .resume_path    = resume_path,
        };

        RCRE_FluxLoRA trained = {0};
        int rc = rcre_flux_train_qlora(&dit, &cache, &tcfg, &trained);
        rcre_flux_lora_free(&trained);
        rcre_flux_cache_free(&cache);
        rcre_gpu_unregister_mmap_region(dit.map.data);
        rcre_gguf_close(&dit);
        return (rc == RCRE_OK) ? 0 : 1;
    }

    /* All remaining modes need the full FLUX pipeline */
    RCRE_FluxPipeline* pipe = rcre_flux_open(&paths);
    if (!pipe) {
        fprintf(stderr, "Error: Failed to load FLUX.1-schnell GGUF weights from %s\n", model_dir);
        fprintf(stderr, "Run: make t2i-download\n");
        return 1;
    }

    /* Mode 2: Dataset Latent & Embedding Caching */
    if (cache_dir) {
        const char* out_c = cache_out ? cache_out : "dataset.rcache";
        int rc = rcre_flux_cache_dataset(pipe, cache_dir, out_c, width, height, t5_len, 0);
        rcre_flux_close(pipe);
        return (rc == RCRE_OK) ? 0 : 1;
    }

    /* Load any CLI-specified LoRA adapters */
    RCRE_FluxLoRA loaded_loras[RCRE_FLUX_MAX_ACTIVE_LORAS];
    memset(loaded_loras, 0, sizeof(loaded_loras));
    RCRE_FluxLoRASet lset = {0};
    for (size_t i = 0; i < n_lora_specs; ++i) {
        char lp[512];
        float lsc = 1.0f;
        parse_lora_spec(lora_specs[i], lp, sizeof(lp), &lsc);
        if (rcre_flux_lora_load(lp, &loaded_loras[i]) != RCRE_OK) {
            fprintf(stderr, "Error: Failed to load LoRA adapter: %s\n", lp);
            for (size_t k = 0; k < i; ++k) rcre_flux_lora_free(&loaded_loras[k]);
            rcre_flux_close(pipe);
            return 1;
        }
        lset.adapters[lset.count] = &loaded_loras[i];
        lset.scales[lset.count]   = lsc;
        lset.count++;
        printf("🔌 Loaded LoRA #%zu: %s (%zu layers, r=%u, scale=%.2f, trigger=\"%s\")\n",
               lset.count, lp, loaded_loras[i].n_layers, loaded_loras[i].meta.rank,
               (double)lsc, loaded_loras[i].meta.trigger_word);
    }

    /* Mode 3: Localhost HTTP Bridge */
    if (serve_port > 0) {
        int rc = run_local_server(pipe, serve_port, lora_dir, lset.count > 0 ? &lset : nullptr);
        for (size_t k = 0; k < lset.count; ++k) rcre_flux_lora_free(&loaded_loras[k]);
        rcre_flux_close(pipe);
        return rc;
    }

    /* Mode 4: Commercial Side-by-Side Base vs LoRA A/B Evaluation Grid */
    if (eval_ab) {
        if (lset.count == 0) {
            fprintf(stderr, "Error: --eval-ab requires at least one --lora <path[:scale]>\n");
            rcre_flux_close(pipe);
            return 1;
        }
        uint32_t rows = control_prompt ? 2U : 1U;
        uint32_t gap  = 8U;
        uint32_t gw   = width * 2U + gap;
        uint32_t gh   = height * rows + (rows > 1U ? gap : 0U);
        uint8_t* grid = (uint8_t*)calloc((size_t)gw * gh * 3U, 1);
        uint8_t* tile_base = (uint8_t*)malloc((size_t)width * height * 3U);
        uint8_t* tile_lora = (uint8_t*)malloc((size_t)width * height * 3U);
        if (!grid || !tile_base || !tile_lora) {
            free(grid); free(tile_base); free(tile_lora);
            for (size_t k = 0; k < lset.count; ++k) rcre_flux_lora_free(&loaded_loras[k]);
            rcre_flux_close(pipe);
            return 1;
        }

        const char* prompts[2] = { prompt, control_prompt };
        const char* labels[2]  = { "Trigger Prompt", "Control Prompt (Forgetting Check)" };
        int rc = RCRE_OK;
        for (uint32_t r = 0; r < rows && rc == RCRE_OK; ++r) {
            printf("\n[A/B EVAL Row %u/%u — %s]\n  Prompt: \"%s\"\n", r + 1U, rows, labels[r], prompts[r]);
            RCRE_FluxGenConfig cfg_base = {
                .width = width, .height = height, .steps = steps, .seed = seed + r,
                .t5_max_len = 256, .progress_cb = progress_printer, .loras = nullptr
            };
            RCRE_FluxGenConfig cfg_lora = cfg_base;
            cfg_lora.loras = &lset;

            printf("  -> Generating BASE...\n");
            rc = rcre_flux_generate(pipe, prompts[r], &cfg_base, tile_base);
            if (rc != RCRE_OK) break;
            printf("  -> Generating LoRA...\n");
            rc = rcre_flux_generate(pipe, prompts[r], &cfg_lora, tile_lora);
            if (rc != RCRE_OK) break;

            double mad = mean_abs_diff_rgb(tile_base, tile_lora, (size_t)width * height * 3U);
            printf("  📊 Base vs LoRA Mean Abs Pixel Diff (0..255): %.2f\n", mad);

            uint32_t oy = r * (height + gap);
            blit_tile(grid, gw, 0,           oy, tile_base, width, height);
            blit_tile(grid, gw, width + gap, oy, tile_lora, width, height);
        }

        if (rc == RCRE_OK) {
            rc = save_rgb_png(out_path, grid, gw, gh);
            if (rc == RCRE_OK) {
                printf("\n✅ Saved A/B Evaluation Grid (Left=Base | Right=LoRA) -> %s (%ux%u)\n",
                       out_path, gw, gh);
            }
        }
        free(grid); free(tile_base); free(tile_lora);
        for (size_t k = 0; k < lset.count; ++k) rcre_flux_lora_free(&loaded_loras[k]);
        rcre_flux_close(pipe);
        return (rc == RCRE_OK) ? 0 : 1;
    }

    /* Mode 5: Standard Single-Image Inference (Base or Multi-LoRA) */
    printf("Prompt: \"%s\"\n", prompt);
    printf("Config: %ux%u, %u steps, seed=%llu, loras=%zu\n\n",
           width, height, steps, (unsigned long long)seed, lset.count);

    uint8_t* rgb = (uint8_t*)malloc((size_t)width * height * 3U);
    if (!rgb) {
        for (size_t k = 0; k < lset.count; ++k) rcre_flux_lora_free(&loaded_loras[k]);
        rcre_flux_close(pipe);
        return 1;
    }

    RCRE_FluxGenConfig gcfg = {
        .width = width, .height = height, .steps = steps, .seed = seed,
        .t5_max_len = 256, .num_threads = 0,
        .progress_cb = progress_printer, .user_data = nullptr,
        .loras = (lset.count > 0) ? &lset : nullptr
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
    for (size_t k = 0; k < lset.count; ++k) rcre_flux_lora_free(&loaded_loras[k]);
    rcre_flux_close(pipe);
    return rc == RCRE_OK ? 0 : 1;
}
