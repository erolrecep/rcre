/**
 * @file test_cv_strip_pipeline.c
 * @brief Unit, parity, custom-stage, arena-residency, and 4K memory-budget tests
 *        for RCRE's bounded strip-streaming CV DAG pipeline (src/cv/strip_pipeline.c).
 */

#include "rcre.h"
#include "test_framework.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void fill_pattern_f32(float* buf, size_t count, unsigned seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < count; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = (float)((s >> 8) & 0xFFFFu) / 65535.0f;
    }
}

static void assert_tensors_near(const float* a, const float* b, size_t n, float tol) {
    float max_diff = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > max_diff) max_diff = d;
    }
    ASSERT_TRUE(max_diff <= tol);
}

static void build_rich_pipeline(RCRE_CV_StripPipeline* pipe, size_t strip_h) {
    rcre_cv_strip_pipeline_init(pipe);
    pipe->strip_height = strip_h;

    RCRE_CV_StripStage s_scale = { .type = RCRE_CV_STAGE_SCALE_SHIFT };
    s_scale.p.scale_shift.channel = 0;
    s_scale.p.scale_shift.scale = 1.05f;
    s_scale.p.scale_shift.shift = 0.02f;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(pipe, s_scale));

    RCRE_CV_StripStage s_conv = { .type = RCRE_CV_STAGE_CONVOLVE_2D };
    float k3[9] = { 0.0f, -0.5f, 0.0f, -0.5f, 3.0f, -0.5f, 0.0f, -0.5f, 0.0f };
    memcpy(s_conv.p.convolve.k, k3, sizeof(k3));
    s_conv.p.convolve.ksize = 3;
    s_conv.p.convolve.auto_norm = false;
    s_conv.p.convolve.clamp_01 = true;
    s_conv.p.convolve.preserve_alpha = true;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(pipe, s_conv));

    RCRE_CV_StripStage s_gamma = { .type = RCRE_CV_STAGE_GAMMA };
    s_gamma.p.gamma.gamma = 1.2f;
    s_gamma.p.gamma.preserve_alpha = true;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(pipe, s_gamma));

    RCRE_CV_StripStage s_blur = { .type = RCRE_CV_STAGE_GAUSSIAN_BLUR };
    s_blur.p.blur.sigma = 0.9f;
    s_blur.p.blur.preserve_alpha = true;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(pipe, s_blur));

    RCRE_CV_StripStage s_morph = { .type = RCRE_CV_STAGE_MORPHOLOGY };
    s_morph.p.morph.op = RCRE_CV_MORPH_CLOSE;
    s_morph.p.morph.radius = 1;
    s_morph.p.morph.preserve_alpha = true;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(pipe, s_morph));

    RCRE_CV_StripStage s_sharp = { .type = RCRE_CV_STAGE_SHARPEN };
    s_sharp.p.sharpen.sigma = 0.6f;
    s_sharp.p.sharpen.amount = 0.5f;
    s_sharp.p.sharpen.clamp_01 = true;
    s_sharp.p.sharpen.preserve_alpha = true;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(pipe, s_sharp));

    RCRE_CV_StripStage s_contrast = { .type = RCRE_CV_STAGE_CONTRAST };
    s_contrast.p.contrast.amount = 1.15f;
    s_contrast.p.contrast.preserve_alpha = true;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(pipe, s_contrast));

    RCRE_CV_StripStage s_clamp = { .type = RCRE_CV_STAGE_CLAMP };
    s_clamp.p.clamp.min_val = 0.0f;
    s_clamp.p.clamp.max_val = 1.0f;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(pipe, s_clamp));
}

static void test_strip_vs_eager_parity_rgb_rgba_gray(void) {
    const size_t H = 103, W = 79; /* awkward height guarantees tail strip < halo */
    const size_t chs[3] = { 1, 3, 4 };
    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    ASSERT_NOT_NULL(pool);

    for (int ci = 0; ci < 3; ++ci) {
        size_t C = chs[ci];
        size_t n = H * W * C;
        RCRE_Arena* arena = rcre_arena_create(n * sizeof(float) * 8U + 1024U * 1024U);
        ASSERT_NOT_NULL(arena);

        size_t shape2[2] = { H, W };
        size_t shape3[3] = { H, W, C };
        RCRE_Tensor src = (C == 1)
            ? rcre_tensor_create(shape2, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena)
            : rcre_tensor_create(shape3, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
        RCRE_Tensor dst_s = (C == 1)
            ? rcre_tensor_create(shape2, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena)
            : rcre_tensor_create(shape3, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
        RCRE_Tensor dst_m = (C == 1)
            ? rcre_tensor_create(shape2, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena)
            : rcre_tensor_create(shape3, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
        RCRE_Tensor dst_e = (C == 1)
            ? rcre_tensor_create(shape2, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena)
            : rcre_tensor_create(shape3, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
        fill_pattern_f32((float*)src.data, n, 42u + (unsigned)ci);

        RCRE_CV_StripPipeline pipe;
        build_rich_pipeline(&pipe, 17);
        RCRE_CV_StripStats st_s, st_m, st_e;
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run_eager(&pipe, &src, &dst_e, arena, &st_e));
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run(&pipe, &src, &dst_s, NULL, arena, &st_s));
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run(&pipe, &src, &dst_m, pool, NULL, &st_m));
        assert_tensors_near((const float*)dst_s.data, (const float*)dst_e.data, n, 1e-5f);
        assert_tensors_near((const float*)dst_m.data, (const float*)dst_e.data, n, 1e-5f);
        ASSERT_TRUE(st_s.strips_processed == 7U); /* ceil(103/17) = 7, tail = 1 row < halo */
        ASSERT_TRUE(st_s.cumulative_halo == rcre_cv_strip_pipeline_halo(&pipe));

        /* Additional point + Sobel + negate + threshold + rgb_to_gray chain */
        RCRE_CV_StripPipeline p2;
        rcre_cv_strip_pipeline_init(&p2);
        p2.strip_height = 20;
        RCRE_CV_StripStage st_gray = { .type = RCRE_CV_STAGE_RGB_TO_GRAY };
        st_gray.p.rgb_to_gray.preserve_alpha = true;
        RCRE_CV_StripStage st_sob = { .type = RCRE_CV_STAGE_SOBEL_MAG };
        st_sob.p.sobel.preserve_alpha = true;
        RCRE_CV_StripStage st_neg = { .type = RCRE_CV_STAGE_NEGATE };
        st_neg.p.negate.preserve_alpha = true;
        RCRE_CV_StripStage st_thr = { .type = RCRE_CV_STAGE_THRESHOLD };
        st_thr.p.threshold.thresh = 0.5f;
        st_thr.p.threshold.preserve_alpha = true;
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&p2, st_gray));
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&p2, st_sob));
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&p2, st_neg));
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&p2, st_thr));

        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run_eager(&p2, &src, &dst_e, arena, &st_e));
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run(&p2, &src, &dst_m, pool, arena, &st_m));
        assert_tensors_near((const float*)dst_m.data, (const float*)dst_e.data, n, 1e-5f);

        rcre_arena_destroy(arena);
    }

    rcre_threadpool_destroy(pool);
}

static void custom_vertical_avg(float* dst, const float* src, float* aux,
                                size_t w, size_t buf_h, size_t c, void* user_data) {
    (void)aux;
    float bias = *(const float*)user_data;
    for (size_t y = 0; y < buf_h; ++y) {
        size_t ym2 = (y >= 2) ? (y - 2) : 0;
        size_t yp2 = (y + 2 < buf_h) ? (y + 2) : (buf_h - 1);
        for (size_t x = 0; x < w; ++x) {
            for (size_t ch = 0; ch < c; ++ch) {
                dst[(y * w + x) * c + ch] =
                    0.5f * src[(ym2 * w + x) * c + ch] +
                    0.5f * src[(yp2 * w + x) * c + ch] + bias;
            }
        }
    }
}

static void test_strip_custom_stage_and_arena_zero_malloc(void) {
    const size_t H = 64, W = 48, C = 3;
    const size_t n = H * W * C;
    RCRE_Arena* arena = rcre_arena_create(4 * 1024 * 1024);
    ASSERT_NOT_NULL(arena);

    size_t shape[3] = { H, W, C };
    RCRE_Tensor src   = rcre_tensor_create(shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor dst_s = rcre_tensor_create(shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor dst_e = rcre_tensor_create(shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    fill_pattern_f32((float*)src.data, n, 9001u);

    float bias = 0.125f;
    RCRE_CV_StripPipeline pipe;
    rcre_cv_strip_pipeline_init(&pipe);
    pipe.strip_height = 16;
    RCRE_CV_StripStage st_c = { .type = RCRE_CV_STAGE_CUSTOM };
    st_c.p.custom.fn = custom_vertical_avg;
    st_c.p.custom.user_data = &bias;
    st_c.p.custom.halo_radius = 2;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, st_c));
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, st_c));
    ASSERT_INT_EQ(4, rcre_cv_strip_pipeline_halo(&pipe));

    size_t before = arena->offset;
    RCRE_CV_StripStats st_s, st_e;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run(&pipe, &src, &dst_s, NULL, arena, &st_s));
    ASSERT_TRUE(arena->offset == before); /* Arena temp fully restored */
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run_eager(&pipe, &src, &dst_e, arena, &st_e));
    ASSERT_TRUE(arena->offset == before);
    assert_tensors_near((const float*)dst_s.data, (const float*)dst_e.data, n, 1e-6f);

    rcre_arena_destroy(arena);
}

static void test_strip_4k_memory_budget(void) {
    /* 5-stage 4K chain: scale_shift -> conv3x3 -> gamma -> contrast -> conv3x3 */
    const size_t W = 3840, H = 2160, C = 4;
    RCRE_CV_StripPipeline pipe;
    rcre_cv_strip_pipeline_init(&pipe);
    pipe.strip_height = 32;

    RCRE_CV_StripStage s1 = { .type = RCRE_CV_STAGE_SCALE_SHIFT };
    s1.p.scale_shift.channel = -1; s1.p.scale_shift.scale = 1.02f; s1.p.scale_shift.shift = 0.0f;
    RCRE_CV_StripStage s2 = { .type = RCRE_CV_STAGE_CONVOLVE_2D };
    float k3[9] = { 0, -1, 0, -1, 5, -1, 0, -1, 0 };
    memcpy(s2.p.convolve.k, k3, sizeof(k3));
    s2.p.convolve.ksize = 3; s2.p.convolve.auto_norm = false; s2.p.convolve.clamp_01 = true; s2.p.convolve.preserve_alpha = true;
    RCRE_CV_StripStage s3 = { .type = RCRE_CV_STAGE_GAMMA };
    s3.p.gamma.gamma = 1.1f; s3.p.gamma.preserve_alpha = true;
    RCRE_CV_StripStage s4 = { .type = RCRE_CV_STAGE_CONTRAST };
    s4.p.contrast.amount = 1.1f; s4.p.contrast.preserve_alpha = true;

    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, s1));
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, s2));
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, s3));
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, s4));
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, s2));

    size_t scratch_4k_1w = rcre_cv_strip_pipeline_scratch_bytes(&pipe, W, C, 1);
    size_t eager_4k = 5U * W * H * C * sizeof(float);
    ASSERT_TRUE(scratch_4k_1w < 10U * 1024U * 1024U); /* ~6.33 MiB */
    ASSERT_TRUE(eager_4k / scratch_4k_1w >= 35U);     /* ~39.9x reduction */

    /* Execute actual bounded strip run on 3840x256x4 (full 4K row width) */
    const size_t H_RUN = 256;
    const size_t n = H_RUN * W * C;
    RCRE_Arena* arena = rcre_arena_create(n * sizeof(float) * 2U + 16U * 1024U * 1024U);
    ASSERT_NOT_NULL(arena);
    size_t shape[3] = { H_RUN, W, C };
    RCRE_Tensor src = rcre_tensor_create(shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor dst_s = rcre_tensor_create(shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor dst_e = rcre_tensor_create(shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    fill_pattern_f32((float*)src.data, n, 77u);

    RCRE_CV_StripStats st_s, st_e;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run(&pipe, &src, &dst_s, NULL, arena, &st_s));
    ASSERT_TRUE(st_s.peak_scratch_bytes == scratch_4k_1w);
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run_eager(&pipe, &src, &dst_e, NULL, &st_e));
    assert_tensors_near((const float*)dst_s.data, (const float*)dst_e.data, n, 1e-5f);

    rcre_arena_destroy(arena);
}

static void test_strip_error_handling(void) {
    RCRE_CV_StripPipeline pipe;
    rcre_cv_strip_pipeline_init(&pipe);

    /* Invalid stage parameters */
    RCRE_CV_StripStage bad_k = { .type = RCRE_CV_STAGE_CONVOLVE_2D };
    bad_k.p.convolve.ksize = 4; /* even */
    ASSERT_INT_EQ(RCRE_ERR_INVALID_ARG, rcre_cv_strip_pipeline_add(&pipe, bad_k));
    RCRE_CV_StripStage bad_g = { .type = RCRE_CV_STAGE_GAMMA };
    bad_g.p.gamma.gamma = 0.0f;
    ASSERT_INT_EQ(RCRE_ERR_INVALID_ARG, rcre_cv_strip_pipeline_add(&pipe, bad_g));
    RCRE_CV_StripStage bad_c = { .type = RCRE_CV_STAGE_CUSTOM };
    bad_c.p.custom.fn = NULL;
    ASSERT_INT_EQ(RCRE_ERR_INVALID_ARG, rcre_cv_strip_pipeline_add(&pipe, bad_c));

    RCRE_Arena* arena = rcre_arena_create(1024 * 1024);
    size_t s1[3] = { 16, 16, 4 };
    size_t s2[3] = { 16, 16, 3 };
    RCRE_Tensor a = rcre_tensor_create(s1, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor b = rcre_tensor_create(s2, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    ASSERT_INT_EQ(RCRE_ERR_SHAPE_MISMATCH, rcre_cv_strip_pipeline_run(&pipe, &a, &b, NULL, NULL, NULL));
    ASSERT_INT_EQ(RCRE_ERR_INVALID_ARG, rcre_cv_strip_pipeline_run(NULL, &a, &a, NULL, NULL, NULL));

    /* In-place allowed for halo == 0, rejected for halo > 0 */
    RCRE_CV_StripStage pt = { .type = RCRE_CV_STAGE_NEGATE };
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, pt));
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run(&pipe, &a, &a, NULL, arena, NULL));

    RCRE_CV_StripStage st = { .type = RCRE_CV_STAGE_SOBEL_MAG };
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, st));
    ASSERT_INT_EQ(RCRE_ERR_INVALID_ARG, rcre_cv_strip_pipeline_run(&pipe, &a, &a, NULL, arena, NULL));

    /* Max stage limit */
    rcre_cv_strip_pipeline_init(&pipe);
    for (int i = 0; i < RCRE_CV_STRIP_MAX_STAGES; ++i) {
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, pt));
    }
    ASSERT_INT_EQ(RCRE_ERR_INVALID_ARG, rcre_cv_strip_pipeline_add(&pipe, pt));

    rcre_arena_destroy(arena);
}

static void test_strip_rgba_simd_flags_and_narrow_width(void) {
    /* Exercise RGBA (c=4) SIMD conv3x3 + separable Gaussian blur across both
     * (clamp_01=false, preserve_alpha=false) and (clamp_01=true, preserve_alpha=true)
     * and both narrow (w=3 -> scalar fallback) and wide (w=79 -> SIMD path). */
    const size_t widths[2] = { 3U, 79U };
    const size_t H = 41U, C = 4U;
    const float k3[9] = { -0.25f, -0.5f, -0.25f, -0.5f, 4.0f, -0.5f, -0.25f, -0.5f, -0.25f };

    for (int wi = 0; wi < 2; ++wi) {
        size_t W = widths[wi];
        size_t n = H * W * C;
        RCRE_Arena* arena = rcre_arena_create(n * sizeof(float) * 8U + 1024U * 1024U);
        ASSERT_NOT_NULL(arena);
        size_t shape[3] = { H, W, C };
        RCRE_Tensor src = rcre_tensor_create(shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
        RCRE_Tensor dst_s = rcre_tensor_create(shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
        RCRE_Tensor dst_e = rcre_tensor_create(shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
        fill_pattern_f32((float*)src.data, n, 313u + (unsigned)wi);

        for (int mode = 0; mode < 2; ++mode) {
            bool flag = (mode == 1);
            RCRE_CV_StripPipeline pipe;
            rcre_cv_strip_pipeline_init(&pipe);
            pipe.strip_height = 11U;

            RCRE_CV_StripStage sc = { .type = RCRE_CV_STAGE_CONVOLVE_2D };
            memcpy(sc.p.convolve.k, k3, sizeof(k3));
            sc.p.convolve.ksize = 3;
            sc.p.convolve.auto_norm = false;
            sc.p.convolve.clamp_01 = flag;
            sc.p.convolve.preserve_alpha = flag;

            RCRE_CV_StripStage sb = { .type = RCRE_CV_STAGE_GAUSSIAN_BLUR };
            sb.p.blur.sigma = 1.1f;
            sb.p.blur.preserve_alpha = flag;

            ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, sc));
            ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_add(&pipe, sb));

            RCRE_CV_StripStats st_s, st_e;
            ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run_eager(&pipe, &src, &dst_e, arena, &st_e));
            ASSERT_INT_EQ(RCRE_OK, rcre_cv_strip_pipeline_run(&pipe, &src, &dst_s, NULL, arena, &st_s));
            assert_tensors_near((const float*)dst_s.data, (const float*)dst_e.data, n, 1e-5f);
        }
        rcre_arena_destroy(arena);
    }
}

int main(void) {
    test_suite_begin("RCRE Core CV Bounded Strip-Streaming DAG Pipeline");
    TEST_RUN(test_strip_vs_eager_parity_rgb_rgba_gray);
    TEST_RUN(test_strip_rgba_simd_flags_and_narrow_width);
    TEST_RUN(test_strip_custom_stage_and_arena_zero_malloc);
    TEST_RUN(test_strip_4k_memory_budget);
    TEST_RUN(test_strip_error_handling);
    return test_suite_report();
}
