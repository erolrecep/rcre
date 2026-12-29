/**
 * @file test_resampler_conformance.c
 * @brief Conformance suite comparing rcre-img against reference raster engine (`gm convert`).
 *        Skips gracefully if `gm` is not installed.
 */

#include "rcre_img.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void compute_psnr(const RM_Image* a, const RM_Image* b, double* out_psnr, int* out_max_lsb) {
    size_t npx = (size_t)a->w * a->h;
    double mse = 0.0;
    int maxd = 0;
    for (size_t i = 0; i < npx; ++i) {
        for (int c = 0; c < 3; ++c) {
            int va = (int)floorf(fmaxf(0.0f, fminf(1.0f, a->data[i * 4 + c])) * 255.0f + 0.5f);
            int vb = (int)floorf(fmaxf(0.0f, fminf(1.0f, b->data[i * 4 + c])) * 255.0f + 0.5f);
            int d = abs(va - vb);
            if (d > maxd) maxd = d;
            mse += (double)(d * d);
        }
    }
    mse /= (double)(npx * 3U);
    *out_max_lsb = maxd;
    *out_psnr = (mse <= 1e-12) ? 99.99 : (10.0 * log10((255.0 * 255.0) / mse));
}

int main(void) {
    if (system("command -v gm >/dev/null 2>&1") != 0) {
        printf("reference raster engine (gm) not found; skipping conformance suite.\n");
        return 0;
    }

    const uint32_t w = 320, h = 240;
    RM_Image src;
    if (rm_image_create(&src, w, h, 3, 8) != RM_OK) return 1;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float* p = src.data + ((size_t)y * w + x) * 4U;
            p[0] = (float)x / (float)(w - 1);
            p[1] = (float)y / (float)(h - 1);
            p[2] = 0.5f + 0.45f * sinf((float)x * 0.11f) * cosf((float)y * 0.09f);
            p[3] = 1.0f;
        }
    }

    const char* in_ppm = "/tmp/rm_conf_in.ppm";
    const char* gm_ppm = "/tmp/rm_conf_gm.ppm";
    if (rm_write_image(&src, in_ppm, 100, 8) != RM_OK) return 1;

    struct { const char* name; const char* gm_args; RM_Filter filter; bool is_mod; } cases[] = {
        { "resize 50% point",    "-filter Point -resize 50%",    RM_FILTER_POINT,    false },
        { "resize 50% box",      "-filter Box -resize 50%",      RM_FILTER_BOX,      false },
        { "resize 50% triangle", "-filter Triangle -resize 50%", RM_FILTER_TRIANGLE, false },
        { "resize 50% cubic",    "-filter Cubic -resize 50%",    RM_FILTER_CUBIC,    false },
        { "resize 50% catrom",   "-filter Catrom -resize 50%",   RM_FILTER_CATROM,   false },
        { "resize 50% mitchell", "-filter Mitchell -resize 50%", RM_FILTER_MITCHELL, false },
        { "resize 50% lanczos",  "-filter Lanczos -resize 50%",  RM_FILTER_LANCZOS,  false },
        { "modulate 120,130,80", "-modulate 120,130,80",         RM_FILTER_LANCZOS,  true  }
    };

    printf("reference windowed resampling Conformance Suite (320x240 8-bit PPM):\n");
    printf("  %-24s %10s %10s %8s\n", "Case", "PSNR (dB)", "Max LSB", "Status");
    printf("  --------------------------------------------------------\n");

    int fails = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        char cmd[512];
        snprintf(cmd, sizeof(cmd), "gm convert %s %s %s", in_ppm, cases[i].gm_args, gm_ppm);
        if (system(cmd) != 0) {
            printf("  %-24s  gm failed\n", cases[i].name);
            fails++;
            continue;
        }
        RM_Image gm_img, rm_img;
        if (rm_read_image(gm_ppm, &gm_img) != RM_OK) { fails++; continue; }
        RM_Status st = cases[i].is_mod
            ? rm_op_modulate(&src, &rm_img, 120.0, 130.0, 80.0, nullptr)
            : rm_op_resize(&src, &rm_img, w / 2, h / 2, cases[i].filter, nullptr, nullptr);
        if (st != RM_OK) { rm_image_destroy(&gm_img); fails++; continue; }

        double psnr = 0.0; int max_lsb = 0;
        compute_psnr(&rm_img, &gm_img, &psnr, &max_lsb);
        bool ok = (psnr >= 45.0);
        printf("  %-24s %10.2f %10d %8s\n", cases[i].name, psnr, max_lsb, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        rm_image_destroy(&gm_img);
        rm_image_destroy(&rm_img);
    }

    remove(in_ppm);
    remove(gm_ppm);
    rm_image_destroy(&src);
    return fails ? 1 : 0;
}
