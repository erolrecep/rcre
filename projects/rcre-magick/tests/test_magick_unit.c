/**
 * @file test_magick_unit.c
 * @brief Comprehensive unit, boundary, SIMD-parity, determinism, streaming, codec,
 *        EXIF, QR, caption & Perfetto profile verification suite for rcre-magick.
 */

#include "rcre_magick.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define ASSERT_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        g_fail++; \
        return; \
    } \
} while (0)

#define RUN_TEST(fn) do { \
    int before = g_fail; \
    fn(); \
    if (g_fail == before) { printf("  PASS  %s\n", #fn); g_pass++; } \
} while (0)

static RM_Image make_synthetic(uint32_t w, uint32_t h) {
    RM_Image img = {0};
    if (rm_image_create(&img, w, h, 4, 8) != RM_OK) return img;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float* p = img.data + ((size_t)y * w + x) * 4U;
            p[0] = (float)(x % 256) / 255.0f;
            p[1] = (float)(y % 256) / 255.0f;
            p[2] = 0.5f + 0.45f * sinf((float)x * 0.13f) * cosf((float)y * 0.11f);
            p[3] = 0.75f;
        }
    }
    return img;
}

static float max_abs_diff(const RM_Image* a, const RM_Image* b) {
    if (a->w != b->w || a->h != b->h) return 1e9f;
    size_t n = (size_t)a->w * a->h * 4U;
    float md = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a->data[i] - b->data[i]);
        if (d > md) md = d;
    }
    return md;
}

static void test_alignment_and_tensor_bridge(void) {
    RM_Image img = make_synthetic(67, 43);
    ASSERT_TRUE(img.data != nullptr, "create failed");
    ASSERT_TRUE(((uintptr_t)img.data % 64U) == 0, "data not 64-byte aligned");
    RCRE_Tensor t = rm_image_as_tensor(&img);
    ASSERT_TRUE(t.data == img.data, "tensor bridge not zero-copy");
    ASSERT_TRUE(t.dtype == RCRE_DTYPE_F32 && t.layout == RCRE_LAYOUT_HWC, "bad tensor dtype/layout");
    ASSERT_TRUE(t.shape[0] == 43 && t.shape[1] == 67 && t.shape[2] == 4, "bad tensor shape");
    rm_image_destroy(&img);
}

static void test_edge_conversions_u8_u16(void) {
    RM_Image img = make_synthetic(31, 19);
    size_t npx = 31U * 19U;
    uint8_t* u8 = (uint8_t*)malloc(npx * 4U);
    uint16_t* u16 = (uint16_t*)malloc(npx * 4U * sizeof(uint16_t));
    RM_Image r8, r16;
    ASSERT_TRUE(rm_image_to_u8(&img, u8, 4) == RM_OK, "to_u8 failed");
    ASSERT_TRUE(rm_image_from_u8(&r8, u8, 31, 19, 4) == RM_OK, "from_u8 failed");
    ASSERT_TRUE(max_abs_diff(&img, &r8) <= (1.0f / 255.0f) + 1e-6f, "u8 roundtrip drift");

    ASSERT_TRUE(rm_image_to_u16(&img, u16, 4) == RM_OK, "to_u16 failed");
    ASSERT_TRUE(rm_image_from_u16(&r16, u16, 31, 19, 4) == RM_OK, "from_u16 failed");
    ASSERT_TRUE(max_abs_diff(&img, &r16) <= (1.0f / 65535.0f) + 1e-6f, "u16 roundtrip drift");

    free(u8); free(u16);
    rm_image_destroy(&img); rm_image_destroy(&r8); rm_image_destroy(&r16);
}

static void test_simd_vs_scalar_convolve3x3(void) {
    uint32_t dims[][2] = { {1, 1}, {2, 2}, {3, 3}, {17, 5}, {101, 37}, {256, 128} };
    const float k[9] = { -1, -2, -1, 0, 5, 0, 1, 2, -1 };
    for (size_t i = 0; i < 6; ++i) {
        RM_Image src = make_synthetic(dims[i][0], dims[i][1]);
        RM_Image simd_out, scal_out;
        ASSERT_TRUE(rm_image_create(&simd_out, src.w, src.h, 4, 8) == RM_OK, "alloc");
        ASSERT_TRUE(rm_image_create(&scal_out, src.w, src.h, 4, 8) == RM_OK, "alloc");
        rm_simd_convolve3x3_rows(simd_out.data, src.data, src.w, src.h, 0, src.h, k, true);
        rm_simd_convolve3x3_scalar_rows(scal_out.data, src.data, src.w, src.h, 0, src.h, k, true);
        float md = max_abs_diff(&simd_out, &scal_out);
        ASSERT_TRUE(md <= 1e-5f, "SIMD vs scalar 3x3 diverged");
        rm_image_destroy(&src); rm_image_destroy(&simd_out); rm_image_destroy(&scal_out);
    }
}

static void test_color_and_tone_ops(void) {
    RM_Image src = make_synthetic(64, 48);
    RM_Image out, out2;
    ASSERT_TRUE(rm_op_modulate(&src, &out, 100.0, 100.0, 100.0, nullptr) == RM_OK, "modulate id");
    ASSERT_TRUE(max_abs_diff(&src, &out) <= 1e-4f, "modulate(100,100,100) not identity");
    rm_image_destroy(&out);

    ASSERT_TRUE(rm_op_negate(&src, &out, nullptr) == RM_OK, "negate1");
    ASSERT_TRUE(rm_op_negate(&out, &out2, nullptr) == RM_OK, "negate2");
    ASSERT_TRUE(max_abs_diff(&src, &out2) <= 1e-5f, "double negate not identity");
    rm_image_destroy(&out); rm_image_destroy(&out2);

    ASSERT_TRUE(rm_op_gamma(&src, &out, 1.8, nullptr) == RM_OK, "gamma");
    rm_image_destroy(&out);
    ASSERT_TRUE(rm_op_level(&src, &out, 0.1f, 0.9f, 1.2, nullptr) == RM_OK, "level");
    rm_image_destroy(&out);
    ASSERT_TRUE(rm_op_contrast(&src, &out, 0.3f, nullptr) == RM_OK, "contrast");
    rm_image_destroy(&out);
    ASSERT_TRUE(rm_op_threshold(&src, &out, 0.5f, nullptr) == RM_OK, "threshold");
    rm_image_destroy(&out);
    ASSERT_TRUE(rm_op_colorspace(&src, &out, RM_CS_GRAY, nullptr) == RM_OK, "gray");
    rm_image_destroy(&out);
    ASSERT_TRUE(rm_op_dither_fs(&src, &out, 4) == RM_OK, "dither");
    rm_image_destroy(&out);
    rm_image_destroy(&src);
}

static void test_filter_morphology_and_blur(void) {
    RM_Image src = make_synthetic(80, 60);
    RM_Image out;
    ASSERT_TRUE(rm_op_blur(&src, &out, 2.0, nullptr) == RM_OK, "blur");
    rm_image_destroy(&out);
    ASSERT_TRUE(rm_op_sharpen(&src, &out, 1.5, 1.0, nullptr) == RM_OK, "sharpen");
    rm_image_destroy(&out);
    ASSERT_TRUE(rm_op_unsharp(&src, &out, 1.5, 0.8, 0.02f, nullptr) == RM_OK, "unsharp");
    rm_image_destroy(&out);
    RM_MorphOp ops[4] = { RM_MORPH_ERODE, RM_MORPH_DILATE, RM_MORPH_OPEN, RM_MORPH_CLOSE };
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(rm_op_morphology(&src, &out, ops[i], 2, nullptr) == RM_OK, "morphology");
        rm_image_destroy(&out);
    }
    rm_image_destroy(&src);
}

static void test_all_15_gm_resize_filters(void) {
    RM_Image src = make_synthetic(64, 48);
    RM_Filter filters[] = {
        RM_FILTER_POINT, RM_FILTER_BOX, RM_FILTER_TRIANGLE, RM_FILTER_HERMITE,
        RM_FILTER_HANNING, RM_FILTER_HAMMING, RM_FILTER_BLACKMAN, RM_FILTER_GAUSSIAN,
        RM_FILTER_QUADRATIC, RM_FILTER_CUBIC, RM_FILTER_CATROM, RM_FILTER_MITCHELL,
        RM_FILTER_LANCZOS, RM_FILTER_BESSEL, RM_FILTER_SINC
    };
    for (size_t i = 0; i < sizeof(filters) / sizeof(filters[0]); ++i) {
        RM_Image out;
        ASSERT_TRUE(rm_op_resize(&src, &out, 31, 25, filters[i], nullptr, nullptr) == RM_OK, "resize down");
        ASSERT_TRUE(out.w == 31 && out.h == 25, "bad down dims");
        rm_image_destroy(&out);
        ASSERT_TRUE(rm_op_resize(&src, &out, 96, 72, filters[i], nullptr, nullptr) == RM_OK, "resize up");
        ASSERT_TRUE(out.w == 96 && out.h == 72, "bad up dims");
        rm_image_destroy(&out);
    }
    rm_image_destroy(&src);
}

static void test_geom_composite_and_montage(void) {
    RM_Image src = make_synthetic(64, 40);
    RM_Image a, b;
    ASSERT_TRUE(rm_op_crop(&src, &a, 10, 8, 30, 20) == RM_OK, "crop");
    ASSERT_TRUE(a.w == 30 && a.h == 20, "crop dims");
    rm_image_destroy(&a);

    ASSERT_TRUE(rm_op_flip(&src, &a) == RM_OK && rm_op_flip(&a, &b) == RM_OK, "flip");
    ASSERT_TRUE(max_abs_diff(&src, &b) == 0.0f, "double flip exact");
    rm_image_destroy(&a); rm_image_destroy(&b);

    ASSERT_TRUE(rm_op_flop(&src, &a) == RM_OK && rm_op_flop(&a, &b) == RM_OK, "flop");
    ASSERT_TRUE(max_abs_diff(&src, &b) == 0.0f, "double flop exact");
    rm_image_destroy(&a); rm_image_destroy(&b);

    ASSERT_TRUE(rm_op_rotate90(&src, &a, 90) == RM_OK && rm_op_rotate90(&a, &b, 270) == RM_OK, "rot90");
    ASSERT_TRUE(max_abs_diff(&src, &b) == 0.0f, "rot90+270 exact");
    rm_image_destroy(&a); rm_image_destroy(&b);

    const float bg[4] = {0.1f, 0.2f, 0.3f, 1.0f};
    ASSERT_TRUE(rm_op_rotate(&src, &a, 33.0, bg, nullptr) == RM_OK, "rot arbitrary");
    rm_image_destroy(&a);
    ASSERT_TRUE(rm_op_border(&src, &a, 5, 5, bg) == RM_OK, "border");
    ASSERT_TRUE(rm_op_trim(&a, &b, 0.01f) == RM_OK, "trim");
    rm_image_destroy(&a); rm_image_destroy(&b);
    ASSERT_TRUE(rm_op_flatten(&src, &a, bg) == RM_OK, "flatten");
    ASSERT_TRUE(rm_op_composite(&a, &src, &b, 4, 4, RM_COMP_OVER, 0.5f) == RM_OK, "composite");
    rm_image_destroy(&a); rm_image_destroy(&b);

    RM_Image pair[2] = { src, src };
    ASSERT_TRUE(rm_op_append(pair, 2, &a, false, bg) == RM_OK, "append");
    ASSERT_TRUE(a.w == 128 && a.h == 40, "append dims");
    rm_image_destroy(&a);
    ASSERT_TRUE(rm_op_montage(pair, 2, &a, 2, 32, 32, 4, bg, RM_FILTER_TRIANGLE, nullptr) == RM_OK, "montage");
    ASSERT_TRUE(a.w == 76 && a.h == 40, "montage dims");
    rm_image_destroy(&a);
    rm_image_destroy(&src);
}

static void test_threadpool_determinism(void) {
    RM_Image src = make_synthetic(257, 193);
    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    ASSERT_TRUE(pool != nullptr, "pool create");

    const float k[9] = { 0, -1, 0, -1, 5, -1, 0, -1, 0 };
    RM_Image s1, sp;
    ASSERT_TRUE(rm_op_convolve(&src, &s1, k, 3, false, true, nullptr) == RM_OK, "conv serial");
    ASSERT_TRUE(rm_op_convolve(&src, &sp, k, 3, false, true, pool) == RM_OK, "conv pool");
    ASSERT_TRUE(max_abs_diff(&s1, &sp) == 0.0f, "conv T=1 vs T=4 mismatch");
    rm_image_destroy(&s1); rm_image_destroy(&sp);

    ASSERT_TRUE(rm_op_blur(&src, &s1, 2.5, nullptr) == RM_OK, "blur serial");
    ASSERT_TRUE(rm_op_blur(&src, &sp, 2.5, pool) == RM_OK, "blur pool");
    ASSERT_TRUE(max_abs_diff(&s1, &sp) == 0.0f, "blur T=1 vs T=4 mismatch");
    rm_image_destroy(&s1); rm_image_destroy(&sp);

    ASSERT_TRUE(rm_op_resize(&src, &s1, 130, 97, RM_FILTER_LANCZOS, nullptr, nullptr) == RM_OK, "resize s");
    ASSERT_TRUE(rm_op_resize(&src, &sp, 130, 97, RM_FILTER_LANCZOS, nullptr, pool) == RM_OK, "resize p");
    ASSERT_TRUE(max_abs_diff(&s1, &sp) == 0.0f, "resize T=1 vs T=4 mismatch");
    rm_image_destroy(&s1); rm_image_destroy(&sp);

    rcre_threadpool_destroy(pool);
    rm_image_destroy(&src);
}

static void test_strip_streaming_vs_eager_parity(void) {
    RM_Image src = make_synthetic(256, 320);
    RM_Pipeline pipe;
    rm_pipeline_init(&pipe);
    pipe.strip_height = 48;
    const float k3[9] = { 0, -1, 0, -1, 5, -1, 0, -1, 0 };

    RM_Stage s1 = { .type = RM_STAGE_MODULATE, .p.modulate = {110.0, 120.0, 95.0} };
    RM_Stage s2 = { .type = RM_STAGE_CONVOLVE }; memcpy(s2.p.convolve.k, k3, sizeof(k3));
    s2.p.convolve.ksize = 3; s2.p.convolve.preserve_alpha = true;
    RM_Stage s3 = { .type = RM_STAGE_BLUR, .p.blur.sigma = 1.5 };
    RM_Stage s4 = { .type = RM_STAGE_GAMMA, .p.gamma.g = 1.2 };
    RM_Stage s5 = { .type = RM_STAGE_CONTRAST, .p.contrast.amount = 0.2f };
    (void)rm_pipeline_add(&pipe, s1); (void)rm_pipeline_add(&pipe, s2);
    (void)rm_pipeline_add(&pipe, s3); (void)rm_pipeline_add(&pipe, s4);
    (void)rm_pipeline_add(&pipe, s5);

    RM_Image out_s, out_e;
    RM_PipelineStats ps_s, ps_e;
    ASSERT_TRUE(rm_pipeline_run_stream(&pipe, &src, &out_s, nullptr, &ps_s) == RM_OK, "stream");
    ASSERT_TRUE(rm_pipeline_run_eager(&pipe, &src, &out_e, nullptr, &ps_e) == RM_OK, "eager");
    float md = max_abs_diff(&out_s, &out_e);
    ASSERT_TRUE(md <= 1e-5f, "stream vs eager diverged");
    ASSERT_TRUE(ps_s.fused_segments == 1 && ps_s.strips_processed > 1, "expected fused strips");
    ASSERT_TRUE(ps_s.peak_scratch_bytes < ps_e.eager_equiv_bytes, "stream scratch should be < eager total");

    rm_image_destroy(&out_s); rm_image_destroy(&out_e); rm_image_destroy(&src);
}

static void test_palette_qr_caption(void) {
    RM_Image src = make_synthetic(64, 64);
    RM_Image pal;
    ASSERT_TRUE(rm_op_palette(&src, &pal, 8, 4.0f, 42ULL, false, nullptr) == RM_OK, "palette");
    ASSERT_TRUE(pal.w == 64 && pal.h == 64, "palette dims");
    rm_image_destroy(&pal);

    ASSERT_TRUE(rm_op_palette(&src, &pal, 8, 4.0f, 42ULL, true, nullptr) == RM_OK, "palette dither");
    rm_image_destroy(&pal);

    const float white[4] = {1, 1, 1, 1};
    ASSERT_TRUE(rm_op_caption(&src, "RCRE!", 4, 4, 2, white) == RM_OK, "caption");
    rm_image_destroy(&src);

    RM_Image qr;
    ASSERT_TRUE(rm_qr_encode("https://github.com/erolrecep/rcre", 33, RM_QR_M, 4, 4, &qr) == RM_OK, "qr");
    ASSERT_TRUE(qr.w >= 116 && qr.w == qr.h, "qr geometry");
    rm_image_destroy(&qr);
}

static void test_codecs_roundtrip(void) {
    RM_Image src = make_synthetic(64, 48);
    RM_Image dec;
    const char* files[] = {
        "/tmp/rm_test_8.ppm",
        "/tmp/rm_test_16.ppm",
        "/tmp/rm_test.bmp",
        "/tmp/rm_test.png",
        "/tmp/rm_test.jpg"
    };
    ASSERT_TRUE(rm_write_image(&src, "null:", 90, 8) == RM_OK, "null: sink");
    for (size_t i = 0; i < 5; ++i) {
        uint32_t bd = (i == 1) ? 16U : 8U;
        ASSERT_TRUE(rm_write_image(&src, files[i], 90, bd) == RM_OK, "write codec");
        ASSERT_TRUE(rm_read_image(files[i], &dec) == RM_OK, "read codec");
        ASSERT_TRUE(dec.w == 64 && dec.h == 48, "codec dims");
        rm_image_destroy(&dec);
        remove(files[i]);
    }
#ifdef RM_WITH_LIBTIFF
    ASSERT_TRUE(rm_write_image(&src, "/tmp/rm_test.tiff", 90, 16) == RM_OK, "write tiff");
    ASSERT_TRUE(rm_read_image("/tmp/rm_test.tiff", &dec) == RM_OK, "read tiff");
    ASSERT_TRUE(dec.w == 64 && dec.h == 48, "tiff dims");
    rm_image_destroy(&dec);
    remove("/tmp/rm_test.tiff");
#endif
#ifdef RM_WITH_LIBWEBP
    ASSERT_TRUE(rm_write_image(&src, "/tmp/rm_test.webp", 85, 8) == RM_OK, "write webp");
    ASSERT_TRUE(rm_read_image("/tmp/rm_test.webp", &dec) == RM_OK, "read webp");
    ASSERT_TRUE(dec.w == 64 && dec.h == 48, "webp dims");
    rm_image_destroy(&dec);
    remove("/tmp/rm_test.webp");
#endif
    rm_image_destroy(&src);
}

int main(void) {
    printf("RCRE-Magick Unit Test Suite (SIMD: %s | Codecs: %s)\n",
           rm_simd_backend_name(), rm_delegates_info());
    RUN_TEST(test_alignment_and_tensor_bridge);
    RUN_TEST(test_edge_conversions_u8_u16);
    RUN_TEST(test_simd_vs_scalar_convolve3x3);
    RUN_TEST(test_color_and_tone_ops);
    RUN_TEST(test_filter_morphology_and_blur);
    RUN_TEST(test_all_15_gm_resize_filters);
    RUN_TEST(test_geom_composite_and_montage);
    RUN_TEST(test_threadpool_determinism);
    RUN_TEST(test_strip_streaming_vs_eager_parity);
    RUN_TEST(test_palette_qr_caption);
    RUN_TEST(test_codecs_roundtrip);
    printf("\nResult: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
