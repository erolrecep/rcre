/**
 * @file t2i_wasm.c
 * @brief WebAssembly SIMD128 C23 Export Bridge for RCRE Text-to-Image Studio
 *        (Supports Pixel-Space RCRE_TextDiT + Latent-Space RCRE_TextDiT + RCRE_SpatialVAE)
 */

#include "rcre.h"
#include "rcre_gen.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define T2I_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define T2I_EXPORT
#endif

static RCRE_Arena*            g_model_arena   = nullptr;
static RCRE_Arena*            g_state_arena   = nullptr;
static RCRE_Arena*            g_scratch_arena = nullptr;
static RCRE_DiffSchedule*     g_sched         = nullptr;
static RCRE_TextDiT*          g_dit           = nullptr;
static RCRE_SpatialVAE*       g_vae           = nullptr;
static RCRE_TextDiTDdimState  g_ddim          = {0};
static uint8_t*               g_rgba_out      = nullptr;
static size_t                 g_out_w         = 0;
static size_t                 g_out_h         = 0;
static uint8_t*               g_latent_rgba   = nullptr;
static size_t                 g_lat_w         = 0;
static size_t                 g_lat_h         = 0;
static size_t                 g_total_params  = 0;

static inline uint8_t clamp_u8_from_m11(float v) {
    float s = (v + 1.0f) * 127.5f;
    if (s < 0.0f) s = 0.0f;
    if (s > 255.0f) s = 255.0f;
    return (uint8_t)(s + 0.5f);
}

static void chw_f32_to_rgba(const float* chw, size_t C, size_t H, size_t W, float scale, uint8_t* rgba) {
    size_t hw = H * W;
    for (size_t i = 0; i < hw; ++i) {
        float r = chw[i] * scale;
        float g = (C >= 2) ? chw[hw + i] * scale : r;
        float b = (C >= 3) ? chw[2 * hw + i] * scale : r;
        rgba[i * 4 + 0] = clamp_u8_from_m11(r);
        rgba[i * 4 + 1] = clamp_u8_from_m11(g);
        rgba[i * 4 + 2] = clamp_u8_from_m11(b);
        rgba[i * 4 + 3] = 255;
    }
}

T2I_EXPORT int t2i_init(void) {
    rcre_hal_init();
    if (!g_model_arena)   g_model_arena   = rcre_arena_create(32 * 1024 * 1024);
    if (!g_state_arena)   g_state_arena   = rcre_arena_create(4  * 1024 * 1024);
    if (!g_scratch_arena) g_scratch_arena = rcre_arena_create(24 * 1024 * 1024);
    return (g_model_arena && g_state_arena && g_scratch_arena) ? 0 : -1;
}

T2I_EXPORT void* t2i_alloc_buf(uint32_t nbytes) {
    return malloc((size_t)nbytes);
}

T2I_EXPORT void t2i_free_buf(void* ptr) {
    free(ptr);
}

T2I_EXPORT int t2i_configure(
    uint32_t dit_in_ch, uint32_t dit_h, uint32_t dit_w, uint32_t patch_size,
    uint32_t embed_dim, uint32_t num_heads, uint32_t num_layers, uint32_t mlp_dim,
    uint32_t vocab_size, uint32_t max_tokens, uint32_t sched_steps,
    uint32_t use_vae, uint32_t vae_h, uint32_t vae_w, uint32_t vae_base_ch,
    uint32_t vae_latent_ch, float vae_latent_scale)
{
    if (!g_model_arena && t2i_init() != 0) return -1;

    rcre_arena_reset(g_model_arena);
    rcre_arena_reset(g_state_arena);
    rcre_arena_reset(g_scratch_arena);
    g_dit = nullptr;
    g_vae = nullptr;
    g_sched = nullptr;
    g_total_params = 0;

    g_sched = rcre_diff_schedule_create(g_model_arena, sched_steps, RCRE_DIFF_SCHED_COSINE, 1e-4f, 0.02f);
    if (!g_sched) return -2;

    uint64_t rng = 12345;
    RCRE_TextDiTConfig dcfg = {
        .in_channels = dit_in_ch,
        .height      = dit_h,
        .width       = dit_w,
        .patch_size  = patch_size,
        .embed_dim   = embed_dim,
        .num_heads   = num_heads,
        .num_layers  = num_layers,
        .mlp_dim     = mlp_dim,
        .vocab_size  = vocab_size,
        .max_tokens  = max_tokens,
    };
    g_dit = rcre_textdit_create(g_model_arena, dcfg, &rng);
    if (!g_dit) return -3;

    RCRE_Tensor* tmp[256];
    size_t np = rcre_textdit_params(g_dit, tmp, 256);
    for (size_t i = 0; i < np; ++i) g_total_params += tmp[i]->numel;

    if (use_vae) {
        RCRE_SpatialVAEConfig vcfg = {
            .in_channels     = 3,
            .height          = vae_h,
            .width           = vae_w,
            .base_channels   = vae_base_ch,
            .latent_channels = vae_latent_ch,
            .latent_scale    = vae_latent_scale,
        };
        g_vae = rcre_spatialvae_create(g_model_arena, vcfg, &rng);
        if (!g_vae) return -4;

        size_t vnp = rcre_spatialvae_params(g_vae, tmp, 256);
        for (size_t i = 0; i < vnp; ++i) g_total_params += tmp[i]->numel;

        g_out_w = vae_w;
        g_out_h = vae_h;
        g_lat_w = dit_w;
        g_lat_h = dit_h;
    } else {
        g_out_w = dit_w;
        g_out_h = dit_h;
        g_lat_w = 0;
        g_lat_h = 0;
    }

    g_rgba_out = (uint8_t*)rcre_arena_alloc(g_model_arena, g_out_w * g_out_h * 4U, 16);
    if (!g_rgba_out) return -5;
    if (use_vae) {
        g_latent_rgba = (uint8_t*)rcre_arena_alloc(g_model_arena, g_lat_w * g_lat_h * 4U, 16);
        if (!g_latent_rgba) return -6;
    } else {
        g_latent_rgba = nullptr;
    }
    return 0;
}

T2I_EXPORT int t2i_load_dit_rgq1(const uint8_t* data, uint32_t nbytes) {
    if (!g_dit || !data || nbytes == 0) return -1;
    RCRE_Tensor* params[256];
    size_t np = rcre_textdit_params(g_dit, params, 256);
    if (np == 0) return -2;
    return rcre_gen_load_quantized_mem(params, np, data, (size_t)nbytes, nullptr);
}

T2I_EXPORT int t2i_load_vae_rgq1(const uint8_t* data, uint32_t nbytes) {
    if (!g_vae || !data || nbytes == 0) return -1;
    RCRE_Tensor* params[64];
    size_t np = rcre_spatialvae_params(g_vae, params, 64);
    if (np == 0) return -2;
    return rcre_gen_load_quantized_mem(params, np, data, (size_t)nbytes, nullptr);
}

static void render_current_state(bool final_step) {
    if (!g_dit || !g_ddim.x) return;
    if (g_vae) {
        /* Latent preview: visualize first 3 channels of noisy x_t scaled into [-1, 1] */
        chw_f32_to_rgba(rcre_tensor_f32_data(g_ddim.x), g_dit->cfg.in_channels,
                        g_lat_h, g_lat_w, 0.45f, g_latent_rgba);

        /* Decode x0_pred (clean preview during denoising; equals x at final step) via SpatialVAE */
        RCRE_ArenaTemp tmp = rcre_arena_temp_begin(g_scratch_arena);
        RCRE_TensorTape* tape = rcre_tensor_tape_create(g_scratch_arena, 256);
        if (tape) {
            RCRE_Tensor* src_z = final_step ? g_ddim.x : g_ddim.x0_pred;
            RCRE_Tensor* rgb = rcre_spatialvae_decode(g_vae, tape, src_z);
            if (rgb) {
                chw_f32_to_rgba(rcre_tensor_f32_data(rgb), 3, g_out_h, g_out_w, 1.0f, g_rgba_out);
            }
            rcre_tensor_tape_destroy(tape);
        }
        rcre_arena_temp_end(tmp);
    } else {
        /* Pixel-space DiT: show x_t smoothly crystallizing from Gaussian noise */
        chw_f32_to_rgba(rcre_tensor_f32_data(g_ddim.x), 3, g_out_h, g_out_w, 1.0f, g_rgba_out);
    }
}

T2I_EXPORT int t2i_begin(
    const uint32_t* tok_ids, uint32_t tok_len,
    uint32_t flow_steps, float guidance_scale, float eta, float clip_limit, uint32_t seed)
{
    (void)eta;
    if (!g_dit || !tok_ids) return -1;
    rcre_arena_reset(g_state_arena);

    size_t max_t = g_dit->cfg.max_tokens;
    size_t tokens[64] = {0};
    size_t ncopy = (tok_len < max_t) ? tok_len : max_t;
    if (ncopy > 64) ncopy = 64;
    for (size_t i = 0; i < ncopy; ++i) {
        size_t tid = (size_t)tok_ids[i];
        tokens[i] = (tid < g_dit->cfg.vocab_size) ? tid : 0;
    }

    uint64_t seed64 = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
    int rc = rcre_textdit_flow_init(&g_ddim, g_dit, g_state_arena, g_scratch_arena,
                                    tokens, flow_steps, guidance_scale, clip_limit, seed64);
    if (rc != RCRE_OK) return rc;

    render_current_state(false);
    return 0;
}

T2I_EXPORT int t2i_step(void) {
    if (!g_dit || !g_ddim.x) return -1;
    int rem = rcre_textdit_flow_step(&g_ddim, g_scratch_arena);
    if (rem < 0) return rem;
    render_current_state(rem == 0);
    return rem;
}

T2I_EXPORT uint8_t* t2i_get_rgba_ptr(void)        { return g_rgba_out; }
T2I_EXPORT uint32_t t2i_get_out_width(void)       { return (uint32_t)g_out_w; }
T2I_EXPORT uint32_t t2i_get_out_height(void)      { return (uint32_t)g_out_h; }
T2I_EXPORT uint8_t* t2i_get_latent_rgba_ptr(void) { return g_latent_rgba; }
T2I_EXPORT uint32_t t2i_get_latent_width(void)    { return (uint32_t)g_lat_w; }
T2I_EXPORT uint32_t t2i_get_latent_height(void)   { return (uint32_t)g_lat_h; }
T2I_EXPORT uint32_t t2i_get_param_count(void)     { return (uint32_t)g_total_params; }
T2I_EXPORT uint32_t t2i_is_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1U;
#else
    return 0U;
#endif
}
