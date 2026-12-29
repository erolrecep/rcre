/**
 * @file rcre_t2i_export.c
 * @brief Native C23 Parity Verifier & RGQ1 Q8_0 Quantizer for RCRE Text-to-Image Models.
 *
 * Usage:
 *   rcre_t2i_export dit <in.f32> <out.rgq1> <parity_in.bin> <parity_out.bin> \
 *                   <in_ch> <H> <W> <patch> <embed> <heads> <layers> <mlp> <vocab> <max_toks>
 *   rcre_t2i_export vae <in.f32> <out.rgq1> <parity_in.bin> <parity_out.bin> \
 *                   <in_ch> <H> <W> <base_ch> <latent_ch> <latent_scale>
 */

#include "rcre.h"
#include "rcre_gen.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int load_flat_f32_into_params(const char* path, RCRE_Tensor* const* params, size_t nparams) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Error: cannot open %s\n", path);
        return 1;
    }
    for (size_t i = 0; i < nparams; ++i) {
        size_t n = params[i]->numel;
        if (fread(params[i]->data, sizeof(float), n, fp) != n) {
            fprintf(stderr, "Error: short read at param %zu (%s, need %zu floats)\n",
                    i, params[i]->label ? params[i]->label : "?", n);
            fclose(fp);
            return 1;
        }
    }
    fclose(fp);
    return 0;
}

static int read_raw_f32(const char* path, float* dst, size_t count) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return 1;
    size_t got = fread(dst, sizeof(float), count, fp);
    fclose(fp);
    return (got == count) ? 0 : 1;
}

static int verify_mem_reload(RCRE_Tensor* const* params, size_t nparams, const char* rgq1_path) {
    FILE* fp = fopen(rgq1_path, "rb");
    if (!fp) return 1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(fp); return 1; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return 1; }
    fclose(fp);

    RCRE_GenQuantType qt = RCRE_GEN_QUANT_F16;
    int rc = rcre_gen_load_quantized_mem(params, nparams, buf, (size_t)sz, &qt);
    free(buf);
    if (rc != RCRE_OK || qt != RCRE_GEN_QUANT_Q8_0) {
        fprintf(stderr, "Error: rcre_gen_load_quantized_mem failed (rc=%d, qt=%d)\n", rc, (int)qt);
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    rcre_hal_init();
    if (argc < 6) {
        fprintf(stderr, "Usage: %s dit|vae ...\n", argv[0]);
        return 1;
    }

    const char* kind    = argv[1];
    const char* f32_in  = argv[2];
    const char* rgq_out = argv[3];
    const char* pin     = argv[4];
    const char* pout    = argv[5];

    RCRE_Arena* arena   = rcre_arena_create(64 * 1024 * 1024);
    RCRE_Arena* scratch = rcre_arena_create(64 * 1024 * 1024);
    if (!arena || !scratch) {
        fprintf(stderr, "Error: arena allocation failed\n");
        return 1;
    }

    uint64_t rng = 42;
    RCRE_Tensor* params[256];
    size_t nparams = 0;

    if (strcmp(kind, "dit") == 0) {
        if (argc < 16) {
            fprintf(stderr, "Error: dit requires 10 config args\n");
            return 1;
        }
        RCRE_TextDiTConfig cfg = {
            .in_channels = (size_t)strtoull(argv[6], nullptr, 10),
            .height      = (size_t)strtoull(argv[7], nullptr, 10),
            .width       = (size_t)strtoull(argv[8], nullptr, 10),
            .patch_size  = (size_t)strtoull(argv[9], nullptr, 10),
            .embed_dim   = (size_t)strtoull(argv[10], nullptr, 10),
            .num_heads   = (size_t)strtoull(argv[11], nullptr, 10),
            .num_layers  = (size_t)strtoull(argv[12], nullptr, 10),
            .mlp_dim     = (size_t)strtoull(argv[13], nullptr, 10),
            .vocab_size  = (size_t)strtoull(argv[14], nullptr, 10),
            .max_tokens  = (size_t)strtoull(argv[15], nullptr, 10),
        };
        RCRE_TextDiT* m = rcre_textdit_create(arena, cfg, &rng);
        if (!m) { fprintf(stderr, "Error: rcre_textdit_create failed\n"); return 1; }
        nparams = rcre_textdit_params(m, params, 256);
        if (load_flat_f32_into_params(f32_in, params, nparams) != 0) return 1;

        /* C23 vs DL framework exact F32 forward parity check */
        RCRE_TensorTape* tape = rcre_tensor_tape_create(scratch, 4096);
        RCRE_Tensor* x = rcre_tensor_alloc_4d(scratch, 1, cfg.in_channels, cfg.height, cfg.width);
        float* ref = (float*)malloc(x->numel * sizeof(float));
        if (read_raw_f32(pin, rcre_tensor_f32_data(x), x->numel) != 0 ||
            read_raw_f32(pout, ref, x->numel) != 0) {
            fprintf(stderr, "Error: cannot read parity vectors\n");
            return 1;
        }
        size_t toks[64] = {0};
        toks[0] = 1;
        toks[1] = (cfg.vocab_size > 2) ? 2 : 1;
        float ts[1] = { 50.0f };
        RCRE_Tensor* out = rcre_textdit_forward(m, tape, x, ts, toks);
        if (!out) { fprintf(stderr, "Error: rcre_textdit_forward returned NULL\n"); return 1; }

        const float* od = rcre_tensor_f32_data(out);
        float max_err = 0.0f;
        double mse = 0.0;
        for (size_t i = 0; i < out->numel; ++i) {
            float d = fabsf(od[i] - ref[i]);
            if (d > max_err) max_err = d;
            mse += (double)d * (double)d;
        }
        float rmse = (float)sqrt(mse / (double)out->numel);
        printf("[PARITY DiT] max_abs_err=%.3e, rmse=%.3e\n", max_err, rmse);
        free(ref);
        rcre_tensor_tape_destroy(tape);
        if (max_err > 1e-3f) {
            fprintf(stderr, "FAIL: parity mismatch > 1e-3!\n");
            return 1;
        }
    } else if (strcmp(kind, "vae") == 0) {
        if (argc < 12) {
            fprintf(stderr, "Error: vae requires 6 config args\n");
            return 1;
        }
        RCRE_SpatialVAEConfig cfg = {
            .in_channels     = (size_t)strtoull(argv[6], nullptr, 10),
            .height          = (size_t)strtoull(argv[7], nullptr, 10),
            .width           = (size_t)strtoull(argv[8], nullptr, 10),
            .base_channels   = (size_t)strtoull(argv[9], nullptr, 10),
            .latent_channels = (size_t)strtoull(argv[10], nullptr, 10),
            .latent_scale    = strtof(argv[11], nullptr),
        };
        RCRE_SpatialVAE* m = rcre_spatialvae_create(arena, cfg, &rng);
        if (!m) { fprintf(stderr, "Error: rcre_spatialvae_create failed\n"); return 1; }
        nparams = rcre_spatialvae_params(m, params, 256);
        if (load_flat_f32_into_params(f32_in, params, nparams) != 0) return 1;

        RCRE_TensorTape* tape = rcre_tensor_tape_create(scratch, 2048);
        RCRE_Tensor* z = rcre_tensor_alloc_4d(scratch, 1, cfg.latent_channels, cfg.height / 4U, cfg.width / 4U);
        size_t out_numel = cfg.in_channels * cfg.height * cfg.width;
        float* ref = (float*)malloc(out_numel * sizeof(float));
        if (read_raw_f32(pin, rcre_tensor_f32_data(z), z->numel) != 0 ||
            read_raw_f32(pout, ref, out_numel) != 0) {
            fprintf(stderr, "Error: cannot read VAE parity vectors\n");
            return 1;
        }
        RCRE_Tensor* out = rcre_spatialvae_decode(m, tape, z);
        if (!out) { fprintf(stderr, "Error: rcre_spatialvae_decode returned NULL\n"); return 1; }

        const float* od = rcre_tensor_f32_data(out);
        float max_err = 0.0f;
        double mse = 0.0;
        for (size_t i = 0; i < out_numel; ++i) {
            float d = fabsf(od[i] - ref[i]);
            if (d > max_err) max_err = d;
            mse += (double)d * (double)d;
        }
        float rmse = (float)sqrt(mse / (double)out_numel);
        printf("[PARITY VAE] max_abs_err=%.3e, rmse=%.3e\n", max_err, rmse);
        free(ref);
        rcre_tensor_tape_destroy(tape);
        if (max_err > 1e-3f) {
            fprintf(stderr, "FAIL: VAE parity mismatch > 1e-3!\n");
            return 1;
        }
    } else {
        fprintf(stderr, "Error: unknown kind '%s'\n", kind);
        return 1;
    }

    rcre_arena_reset(scratch);
    RCRE_GenModelStats stats = {0};
    int rc = rcre_gen_save_quantized(params, nparams, RCRE_GEN_QUANT_Q8_0, rgq_out, scratch, &stats);
    if (rc != RCRE_OK) {
        fprintf(stderr, "Error: rcre_gen_save_quantized failed (%d)\n", rc);
        return 1;
    }
    printf("[RGQ1 Q8_0] %s | params=%zu | raw=%.2f MB -> q8=%.2f MB (%.2fx) | SQNR=%.2f dB | RMSE=%.2e\n",
           rgq_out, stats.total_params,
           (double)stats.raw_bytes / 1e6,
           (double)stats.artifact_bytes / 1e6,
           stats.compression_ratio, stats.sqnr_db, stats.rmse);

    if (verify_mem_reload(params, nparams, rgq_out) != 0) return 1;
    printf("[MEM RELOAD] Verified rcre_gen_load_quantized_mem OK\n");

    rcre_arena_destroy(scratch);
    rcre_arena_destroy(arena);
    return 0;
}
