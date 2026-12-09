/**
 * @file main.c
 * @brief rcre-infer: Native ISO C23 + Apple Metal Qwen4-35B-A3B Inference Engine
 *        with NVMe-Streamed 20B Engram, CLI Benchmark Mode & OpenAI SSE Chat Web Server.
 */

#include "qwen4_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int qwen4_run_http_server(Qwen4Engine* eng, int port, const char* web_dir);

static bool cli_print_cb(int32_t tok_id, const char* piece, size_t len, void* ud) {
    (void)tok_id; (void)ud;
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
    return true;
}

static void print_usage(void) {
    printf("rcre-infer — Native ISO C23 + Apple Metal Qwen4-35B-A3B Inference Engine\n\n"
           "Usage:\n"
           "  rcre-infer --serve 8088 [--model-dir ~/.lmstudio/models/lmstudio-community/Qwen4-35B-A3B-MLX-4bit]\n"
           "  rcre-infer --prompt \"Explain Gated DeltaNet\" [--max-tokens 128] [--temp 0.0] [--effort off|low|high]\n"
           "  rcre-infer --bench [--max-tokens 128] [--mmap-engram]\n"
           "  rcre-infer --verify-logits \"Hello world\"\n");
}

int main(int argc, char** argv) {
    const char* home = getenv("HOME");
    char default_model[512];
    snprintf(default_model, sizeof(default_model),
             "%s/.lmstudio/models/lmstudio-community/Qwen4-35B-A3B-MLX-4bit",
             home ? home : ".");

    const char* model_dir   = default_model;
    const char* web_dir     = "web";
    const char* prompt      = nullptr;
    const char* verify_text = nullptr;
    const char* effort      = "off";
    int         serve_port  = 0;
    bool        bench_mode  = false;
    bool        nvme_direct = true;
    uint32_t    max_tokens  = 128;
    uint32_t    max_seq     = 8192;
    float       temp        = 0.0f;
    uint64_t    seed        = 42;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--web-dir") == 0 && i + 1 < argc) web_dir = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--verify-logits") == 0 && i + 1 < argc) verify_text = argv[++i];
        else if (strcmp(argv[i], "--effort") == 0 && i + 1 < argc) effort = argv[++i];
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], nullptr);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--bench") == 0) bench_mode = true;
        else if (strcmp(argv[i], "--mmap-engram") == 0) nvme_direct = false;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage();
            return 0;
        }
    }

    Qwen4EngineConfig ecfg = {
        .max_seq_len        = max_seq,
        .engram_nvme_direct = nvme_direct
    };
    Qwen4Engine* eng = qwen4_engine_open(model_dir, &ecfg);
    if (!eng) {
        fprintf(stderr, "Error: Failed to initialize Qwen4 engine from %s\n", model_dir);
        return 1;
    }

    /* Mode 1: Logit / Top-5 Parity Verification Mode */
    if (verify_text) {
        int32_t ids[512];
        size_t n = qwen4_tok_encode(qwen4_engine_tokenizer(eng), verify_text, strlen(verify_text), true, ids, 512);
        printf("Encoded (%zu tokens):", n);
        for (size_t i = 0; i < n; ++i) printf(" %d", ids[i]);
        printf("\n");

        float* logits = (float*)malloc(248320U * sizeof(float));
        qwen4_engine_reset(eng);
        if (qwen4_engine_forward(eng, ids, n, logits) == 0) {
            printf("Top-5 next-token logits:\n");
            for (int k = 0; k < 5; ++k) {
                int32_t best = 0;
                float bv = -1e30f;
                for (uint32_t v = 0; v < 248320U; ++v) {
                    if (logits[v] > bv) { bv = logits[v]; best = (int32_t)v; }
                }
                char pc[128];
                qwen4_tok_decode_piece(qwen4_engine_tokenizer(eng), best, pc, sizeof(pc));
                printf("  #%d: id=%d logit=%.4f piece=\"%s\"\n", k + 1, best, (double)bv, pc);
                logits[best] = -1e30f;
            }
        }
        free(logits);
        qwen4_engine_close(eng);
        return 0;
    }

    /* Mode 2: HTTP OpenAI SSE Server + Web Chat UI */
    if (serve_port > 0) {
        int rc = qwen4_run_http_server(eng, serve_port, web_dir);
        qwen4_engine_close(eng);
        return rc;
    }

    /* Mode 3: CLI Prompt / Benchmark */
    const char* user_prompt = prompt ? prompt :
        "Write a concise technical explanation of how Mixture-of-Experts and Gated DeltaNet reduce LLM memory bandwidth on Apple Silicon.";
    Qwen4ChatMessage msg = { .role = "user", .content = user_prompt };
    int32_t prompt_ids[4096];
    size_t n_prompt = qwen4_tok_apply_chat_template(
        qwen4_engine_tokenizer(eng), &msg, 1, effort, prompt_ids, 4096);

    printf("\nPrompt (%zu tokens, effort=%s): %s\n", n_prompt, effort, user_prompt);
    printf("----------------------------------------------------------------------\n");
    Qwen4GenParams gp = {
        .max_new_tokens = max_tokens,
        .temperature    = temp,
        .top_k          = 20,
        .top_p          = 0.95f,
        .repeat_penalty = bench_mode ? 1.0f : 1.05f,
        .seed           = seed
    };
    Qwen4GenStats st = {0};
    qwen4_engine_generate(eng, prompt_ids, n_prompt, &gp, cli_print_cb, nullptr, &st);
    printf("\n----------------------------------------------------------------------\n");
    printf("📊 Benchmark Telemetry (%s)\n", qwen4_engine_gpu_name(eng));
    printf("   Prompt Tokens:  %u  | Prefill: %.1f ms (%.2f tok/s)\n", st.prompt_tokens, st.prefill_ms, st.prefill_tok_s);
    printf("   Output Tokens:  %u  | Decode:  %.1f ms (%.2f tok/s)\n", st.generated_tokens, st.decode_ms, st.decode_tok_s);
    printf("   TTFT:           %.1f ms | RSS RAM: %.1f MB | Engram NVMe: %.1f KB (%.2f ms)\n",
           st.ttft_ms, st.rss_mb, (double)st.engram_bytes / 1024.0, st.engram_ms);

    qwen4_engine_close(eng);
    return 0;
}
