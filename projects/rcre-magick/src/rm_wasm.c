/**
 * @file rm_wasm.c
 * @brief WebAssembly SIMD128 export bridge for RCRE-Magick Studio.
 *
 * Keeps a single source image and working output image in WASM linear memory,
 * exporting RGBA U8 buffers directly to HTML5 Canvas2D ImageData with zero
 * JS-side pixel manipulation.
 */

#include "rcre_magick.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define RM_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define RM_EXPORT
#endif

static RM_Image g_src = {0};
static RM_Image g_dst = {0};
static uint8_t* g_rgba_out = nullptr;
static size_t   g_rgba_cap = 0;
static double   g_last_ms  = 0.0;

static double w_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int sync_rgba_out(void) {
    if (!g_dst.data) return -1;
    size_t need = (size_t)g_dst.w * g_dst.h * 4U;
    if (need > g_rgba_cap) {
        free(g_rgba_out);
        g_rgba_out = (uint8_t*)malloc(need);
        if (!g_rgba_out) { g_rgba_cap = 0; return -1; }
        g_rgba_cap = need;
    }
    return (rm_image_to_u8(&g_dst, g_rgba_out, 4) == RM_OK) ? 0 : -1;
}

RM_EXPORT int rm_wasm_init(void) {
    rm_image_destroy(&g_src);
    rm_image_destroy(&g_dst);
    g_last_ms = 0.0;
    return 0;
}

RM_EXPORT void* rm_wasm_alloc(size_t bytes) {
    return malloc(bytes);
}

RM_EXPORT void rm_wasm_free(void* ptr) {
    free(ptr);
}

RM_EXPORT int rm_wasm_is_simd(void) {
#if defined(__wasm_simd128__) || defined(__aarch64__) || defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

RM_EXPORT int rm_wasm_load_rgba8(const uint8_t* rgba, uint32_t w, uint32_t h) {
    rm_image_destroy(&g_src);
    rm_image_destroy(&g_dst);
    RM_Status st = rm_image_from_u8(&g_src, rgba, w, h, 4);
    if (st != RM_OK) return (int)st;
    st = rm_image_clone(&g_src, &g_dst);
    if (st != RM_OK) return (int)st;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_commit_dst_as_src(void) {
    if (!g_dst.data) return -1;
    rm_image_destroy(&g_src);
    return (rm_image_clone(&g_dst, &g_src) == RM_OK) ? 0 : -1;
}

RM_EXPORT int rm_wasm_reset(void) {
    if (!g_src.data) return -1;
    rm_image_destroy(&g_dst);
    RM_Status st = rm_image_clone(&g_src, &g_dst);
    if (st != RM_OK) return (int)st;
    return sync_rgba_out();
}

RM_EXPORT const uint8_t* rm_wasm_get_rgba_ptr(void) { return g_rgba_out; }
RM_EXPORT uint32_t rm_wasm_get_width(void)  { return g_dst.w; }
RM_EXPORT uint32_t rm_wasm_get_height(void) { return g_dst.h; }
RM_EXPORT double   rm_wasm_get_last_ms(void){ return g_last_ms; }

RM_EXPORT int rm_wasm_resize(uint32_t dst_w, uint32_t dst_h, int filter_id) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_resize(&g_src, &out, dst_w, dst_h, (RM_Filter)filter_id, nullptr, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_blur(double sigma) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_blur(&g_src, &out, sigma, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_sharpen(double sigma, double amount) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_sharpen(&g_src, &out, sigma, amount, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_convolve3x3(int preset_id) {
    if (!g_src.data) return -1;
    /* 0=sharpen, 1=emboss, 2=edge, 3=box3 */
    static const float K_SHARP[9]  = {  0, -1,  0, -1,  5, -1,  0, -1,  0 };
    static const float K_EMBOSS[9] = { -2, -1,  0, -1,  1,  1,  0,  1,  2 };
    static const float K_EDGE[9]   = { -1, -1, -1, -1,  8, -1, -1, -1, -1 };
    static const float K_BOX[9]    = { 1/9.f, 1/9.f, 1/9.f, 1/9.f, 1/9.f, 1/9.f, 1/9.f, 1/9.f, 1/9.f };
    const float* k = (preset_id == 1) ? K_EMBOSS
                   : (preset_id == 2) ? K_EDGE
                   : (preset_id == 3) ? K_BOX : K_SHARP;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_convolve(&g_src, &out, k, 3, false, true, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_modulate(double b, double s, double h) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_modulate(&g_src, &out, b, s, h, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_gamma(double gamma) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_gamma(&g_src, &out, gamma, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_negate(void) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_negate(&g_src, &out, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_grayscale(void) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_colorspace(&g_src, &out, RM_CS_GRAY, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_morphology(int op_id, int radius) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_morphology(&g_src, &out, (RM_MorphOp)op_id, radius, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_dither(uint32_t levels) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_dither_fs(&g_src, &out, levels);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_palette(uint32_t k, int dither) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_palette(&g_src, &out, k, 4.0f, 1234ULL, dither != 0, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_flip(void) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_flip(&g_src, &out);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_flop(void) {
    if (!g_src.data) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_op_flop(&g_src, &out);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_rotate(double degrees) {
    if (!g_src.data) return -1;
    RM_Image out;
    const float bg[4] = {0.06f, 0.07f, 0.10f, 1.0f};
    double t0 = w_now_ms();
    RM_Status st = rm_op_rotate(&g_src, &out, degrees, bg, nullptr);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_qr(const char* text, int ecc, uint32_t scale) {
    if (!text) return -1;
    RM_Image out;
    double t0 = w_now_ms();
    RM_Status st = rm_qr_encode(text, strlen(text), (RM_QREcc)ecc, scale, 4, &out);
    g_last_ms = w_now_ms() - t0;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}

RM_EXPORT int rm_wasm_run_pipeline(double b, double s, double h, double gamma, double blur_sigma, int sharpen_on) {
    if (!g_src.data) return -1;
    RM_Pipeline pipe;
    rm_pipeline_init(&pipe);
    pipe.strip_height = 64;
    RM_Stage sm = { .type = RM_STAGE_MODULATE, .p.modulate = {b, s, h} };
    (void)rm_pipeline_add(&pipe, sm);
    if (fabs(gamma - 1.0) > 1e-3) {
        RM_Stage sg = { .type = RM_STAGE_GAMMA, .p.gamma.g = gamma };
        (void)rm_pipeline_add(&pipe, sg);
    }
    if (blur_sigma > 0.1) {
        RM_Stage sb = { .type = RM_STAGE_BLUR, .p.blur.sigma = blur_sigma };
        (void)rm_pipeline_add(&pipe, sb);
    }
    if (sharpen_on) {
        static const float k3[9] = { 0, -1, 0, -1, 5, -1, 0, -1, 0 };
        RM_Stage sc = { .type = RM_STAGE_CONVOLVE };
        memcpy(sc.p.convolve.k, k3, sizeof(k3));
        sc.p.convolve.ksize = 3;
        sc.p.convolve.preserve_alpha = true;
        (void)rm_pipeline_add(&pipe, sc);
    }
    RM_Image out;
    RM_PipelineStats ps;
    RM_Status st = rm_pipeline_run_stream(&pipe, &g_src, &out, nullptr, &ps);
    g_last_ms = ps.elapsed_ms;
    if (st != RM_OK) return (int)st;
    rm_image_destroy(&g_dst);
    g_dst = out;
    return sync_rgba_out();
}
