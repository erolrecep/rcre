/**
 * @file photo_pack.c
 * @brief Mini complete C23 tutorial app for RCRE-Magick.
 *
 * Loads ONE photo (or generates a rich built-in test photo with `--sample`)
 * and emits 6 distinct processed outputs PLUS a combined 3x2 contact sheet:
 *   00_contact_sheet.png        - Combined 3x2 montage overview
 *   01_web_thumb_lanczos.png    - 50% GM-exact Lanczos continuous resize
 *   02_vivid_stream_grade.png   - Fused strip-stream pipeline (modulate+gamma+blur+sharp)
 *   03_editorial_bw_sharp.png   - Grayscale + 3x3 SIMD sharpen
 *   04_emeans_palette_16.png    - Optimal 16-color RCRE e-means + FS dither
 *   05_stylized_edges.png       - 3x3 SIMD edge detect
 *   06_retro_dither.png         - Serpentine Floyd-Steinberg halftone (4 levels/ch)
 *
 * Usage:
 *   ./bin/photo_pack <input_photo|--sample> <output_dir> [-j threads]
 */

#include "rcre_magick.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int ensure_dir(const char* path) {
    if (mkdir(path, 0755) == 0 || errno == EEXIST) return 0;
    return -1;
}

static RM_Status make_demo_photo(RM_Image* out, uint32_t w, uint32_t h) {
    RM_Status st = rm_image_create(out, w, h, 4, 8);
    if (st != RM_OK) return st;

    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float u = (float)x / (float)w;
            float v = (float)y / (float)h;
            float dx = (float)x - (float)w * 0.50f;
            float dy = (float)y - (float)h * 0.45f;
            float dist = sqrtf(dx * dx + dy * dy);
            float max_r = (float)(h < w ? h : w) * 0.36f;

            /* Sunset sky + ocean gradient background */
            float r = 0.08f + 0.85f * (1.0f - v) * (0.4f + 0.6f * u);
            float g = 0.14f + 0.45f * (1.0f - fabsf(v - 0.52f) * 2.0f);
            float b = 0.32f + 0.58f * v;

            /* Zone-plate sun disc (great for testing Lanczos/aliasing/sharpen) */
            if (dist < max_r * 0.55f) {
                float norm = dist / (max_r * 0.55f);
                float ring = 0.5f + 0.5f * cosf(norm * norm * 24.0f);
                r = 0.98f;
                g = 0.55f + 0.40f * ring;
                b = 0.12f + 0.35f * ring;
            }

            /* Horizon & mountain silhouette */
            float ridge = 0.62f + 0.08f * sinf(u * 13.0f) + 0.04f * cosf(u * 29.0f);
            if (v > ridge && v < 0.78f) {
                float shade = 0.12f + 0.18f * (v - ridge) * 4.0f;
                r = shade * 0.85f;
                g = shade * 1.10f;
                b = shade * 1.65f;
            }

            /* Crisp corner checkerboard (tests sharpness & palette quantization) */
            if (x < w / 6 && y > h - h / 4) {
                bool on = (((x / 12U) + (y / 12U)) & 1U) != 0U;
                r = g = b = on ? 0.95f : 0.08f;
            }

            float* p = out->data + ((size_t)y * w + x) * 4U;
            p[0] = r > 1.0f ? 1.0f : (r < 0.0f ? 0.0f : r);
            p[1] = g > 1.0f ? 1.0f : (g < 0.0f ? 0.0f : g);
            p[2] = b > 1.0f ? 1.0f : (b < 0.0f ? 0.0f : b);
            p[3] = 1.0f;
        }
    }

    const float white[4] = {1.0f, 1.0f, 1.0f, 0.95f};
    (void)rm_op_caption(out, "RCRE-MAGICK PHOTO PACK", 18, 18, 2, white);
    return RM_OK;
}

static RM_Status save_with_log(const RM_Image* img, const char* dir, const char* name, double ms) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    RM_Status st = rm_write_image(img, path, 92, 8);
    if (st == RM_OK) {
        double mp = (double)img->w * (double)img->h / 1e6;
        printf("  [OK] %-28s  %4ux%-4u  %6.2f ms  (%5.1f MP/s)\n",
               name, img->w, img->h, ms, ms > 0.001 ? mp / (ms * 1e-3) : 0.0);
    } else {
        fprintf(stderr, "  [ERR] %s: %s\n", path, rm_strerror(st));
    }
    return st;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input_photo|--sample> <output_dir> [-j threads]\n", argv[0]);
        return 1;
    }

    const char* in_arg  = argv[1];
    const char* out_dir = argv[2];
    int threads = 0;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "-j") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
    }
    if (ensure_dir(out_dir) != 0) {
        fprintf(stderr, "Failed to create output dir: %s\n", out_dir);
        return 1;
    }

    RCRE_ThreadPool* pool = rcre_threadpool_create((size_t)(threads < 0 ? 0 : threads));
    printf("RCRE-Magick Photo Pack Tutorial App (SIMD: %s)\n", rm_simd_backend_name());

    RM_Image src = {0};
    RM_Status st = (strcmp(in_arg, "--sample") == 0)
        ? make_demo_photo(&src, 720, 480)
        : rm_read_image(in_arg, &src);
    if (st != RM_OK) {
        fprintf(stderr, "Failed to load '%s': %s\n", in_arg, rm_strerror(st));
        if (pool) rcre_threadpool_destroy(pool);
        return 1;
    }
    printf("Source: %ux%u (%.2f MP) -> writing 6 outputs + contact sheet to %s/\n\n",
           src.w, src.h, (double)src.w * src.h / 1e6, out_dir);

    RM_Image outs[6] = {0};
    double t0, dt;

    /* 1. Web Thumbnail — 50% GM-exact Lanczos continuous resize */
    uint32_t tw = src.w > 1 ? src.w / 2 : 1;
    uint32_t th = src.h > 1 ? src.h / 2 : 1;
    t0 = now_ms();
    st = rm_op_resize(&src, &outs[0], tw, th, RM_FILTER_LANCZOS, nullptr, pool);
    dt = now_ms() - t0;
    if (st != RM_OK) goto fail;
    (void)save_with_log(&outs[0], out_dir, "01_web_thumb_lanczos.png", dt);

    /* 2. Vivid Color Grade — fused strip-streaming DAG pipeline */
    static const float K_SHARP[9] = { 0, -1, 0, -1, 5, -1, 0, -1, 0 };
    RM_Pipeline pipe;
    rm_pipeline_init(&pipe);
    pipe.strip_height = 48;
    (void)rm_pipeline_add(&pipe, (RM_Stage){ .type = RM_STAGE_MODULATE, .p.modulate = {112.0, 128.0, 100.0} });
    (void)rm_pipeline_add(&pipe, (RM_Stage){ .type = RM_STAGE_GAMMA,    .p.gamma    = {1.12} });
    (void)rm_pipeline_add(&pipe, (RM_Stage){ .type = RM_STAGE_CONTRAST, .p.contrast = {0.15f} });
    RM_Stage sharp_stage = { .type = RM_STAGE_CONVOLVE };
    memcpy(sharp_stage.p.convolve.k, K_SHARP, sizeof(K_SHARP));
    sharp_stage.p.convolve.ksize = 3;
    sharp_stage.p.convolve.preserve_alpha = true;
    (void)rm_pipeline_add(&pipe, sharp_stage);

    RM_PipelineStats pstats;
    st = rm_pipeline_run_stream(&pipe, &src, &outs[1], pool, &pstats);
    if (st != RM_OK) goto fail;
    (void)save_with_log(&outs[1], out_dir, "02_vivid_stream_grade.png", pstats.elapsed_ms);
    printf("       (strip-stream scratch: %.2f MB/worker vs %.2f MB eager equiv)\n",
           (double)pstats.peak_scratch_bytes / 1048576.0,
           (double)pstats.eager_equiv_bytes / 1048576.0);

    /* 3. Editorial B&W — Grayscale + 3x3 SIMD sharpen */
    RM_Image gray_tmp = {0};
    t0 = now_ms();
    st = rm_op_colorspace(&src, &gray_tmp, RM_CS_GRAY, pool);
    if (st == RM_OK) st = rm_op_convolve(&gray_tmp, &outs[2], K_SHARP, 3, false, true, pool);
    dt = now_ms() - t0;
    rm_image_destroy(&gray_tmp);
    if (st != RM_OK) goto fail;
    (void)save_with_log(&outs[2], out_dir, "03_editorial_bw_sharp.png", dt);

    /* 4. Optimal Palette Poster — RCRE e-means (k=16) + Floyd-Steinberg dither */
    t0 = now_ms();
    st = rm_op_palette(&src, &outs[3], 16, 4.0f, 1234ULL, true, pool);
    dt = now_ms() - t0;
    if (st != RM_OK) goto fail;
    (void)save_with_log(&outs[3], out_dir, "04_emeans_palette_16.png", dt);

    /* 5. Stylized Edge Detect — 3x3 SIMD Laplacian kernel */
    static const float K_EDGE[9] = { -1, -1, -1, -1, 8, -1, -1, -1, -1 };
    t0 = now_ms();
    st = rm_op_convolve(&src, &outs[4], K_EDGE, 3, false, true, pool);
    dt = now_ms() - t0;
    if (st != RM_OK) goto fail;
    (void)save_with_log(&outs[4], out_dir, "05_stylized_edges.png", dt);

    /* 6. Retro Halftone Print — Serpentine Floyd-Steinberg dither (4 levels/ch) */
    t0 = now_ms();
    st = rm_op_dither_fs(&src, &outs[5], 4);
    dt = now_ms() - t0;
    if (st != RM_OK) goto fail;
    (void)save_with_log(&outs[5], out_dir, "06_retro_dither.png", dt);

    /* 0. Combined 3x2 Contact Sheet via rm_op_montage() */
    RM_Image sheet = {0};
    const float bg[4] = {0.06f, 0.08f, 0.12f, 1.0f};
    t0 = now_ms();
    st = rm_op_montage(outs, 6, &sheet, 3, 320, 214, 10, bg, RM_FILTER_MITCHELL, pool);
    dt = now_ms() - t0;
    if (st != RM_OK) goto fail;
    (void)save_with_log(&sheet, out_dir, "00_contact_sheet.png", dt);
    rm_image_destroy(&sheet);

    for (int i = 0; i < 6; ++i) rm_image_destroy(&outs[i]);
    rm_image_destroy(&src);
    if (pool) rcre_threadpool_destroy(pool);
    printf("\nDone! Inspect %s/00_contact_sheet.png\n", out_dir);
    return 0;

fail:
    fprintf(stderr, "Pipeline error: %s\n", rm_strerror(st));
    for (int i = 0; i < 6; ++i) rm_image_destroy(&outs[i]);
    rm_image_destroy(&src);
    if (pool) rcre_threadpool_destroy(pool);
    return 1;
}
