/**
 * @file test_math_conformance.c
 * @brief Self-contained ISO C23 mathematical conformance suite for RCRE v3.0.0.
 *
 * Verifies core CV, FFT, and Classical ML operators directly against exact
 * mathematical specifications, closed-form analytical solutions, conservation
 * laws, and naive reference oracles — zero external library dependencies.
 */

#include "rcre.h"
#include "test_framework.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t lcg_next(uint64_t* state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    return *state;
}

static float lcg_uniform_f32(uint64_t* state, float lo, float hi) {
    double u = (double)((lcg_next(state) >> 11) & ((1ULL << 53) - 1)) / 9007199254740992.0;
    return lo + (float)(u * (double)(hi - lo));
}

/* ------------------------------------------------------------------------- */
/* 1. ITU-R BT.601 15-bit Fixed-Point Grayscale (0-LSB Exact Formula)        */
/* ------------------------------------------------------------------------- */
static void test_rec601_grayscale_exact(void) {
    RCRE_Arena* arena = rcre_arena_create(4 * 1024 * 1024);
    ASSERT_TRUE(arena != nullptr);

    const size_t H = 32, W = 32;
    size_t rgb_shape[3] = {H, W, 3};
    size_t gray_shape[2] = {H, W};
    RCRE_Tensor rgb = rcre_tensor_create(rgb_shape, 3, RCRE_DTYPE_U8, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor gray = rcre_tensor_create(gray_shape, 2, RCRE_DTYPE_U8, RCRE_LAYOUT_HWC, arena);
    uint8_t* rp = (uint8_t*)rgb.data;

    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < H * W; ++i) {
        if (i == 0) { rp[0] = 255; rp[1] = 0;   rp[2] = 0;   }
        else if (i == 1) { rp[3] = 0;   rp[4] = 255; rp[5] = 0;   }
        else if (i == 2) { rp[6] = 0;   rp[7] = 0;   rp[8] = 255; }
        else if (i == 3) { rp[9] = 255; rp[10] = 255; rp[11] = 255; }
        else if (i == 4) { rp[12] = 0;  rp[13] = 0;   rp[14] = 0;   }
        else {
            rp[i * 3 + 0] = (uint8_t)(lcg_next(&rng) >> 56);
            rp[i * 3 + 1] = (uint8_t)(lcg_next(&rng) >> 56);
            rp[i * 3 + 2] = (uint8_t)(lcg_next(&rng) >> 56);
        }
    }

    ASSERT_INT_EQ(RCRE_OK, rcre_cv_rgb_to_gray(&rgb, &gray));
    const uint8_t* gp = (const uint8_t*)gray.data;
    for (size_t i = 0; i < H * W; ++i) {
        uint32_t r = rp[i * 3 + 0];
        uint32_t g = rp[i * 3 + 1];
        uint32_t b = rp[i * 3 + 2];
        /* Canonical 15-bit Rec.601 fixed-point rounding: 0.299, 0.587, 0.114 */
        uint32_t expected = (9798U * r + 19235U * g + 3735U * b + 16384U) >> 15;
        ASSERT_INT_EQ((int)expected, (int)gp[i]);
    }

    rcre_arena_destroy(arena);
}

/* ------------------------------------------------------------------------- */
/* 2. Bilinear & Windowed Resampling Mathematical Invariants                 */
/* ------------------------------------------------------------------------- */
static void test_resampling_invariants(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    ASSERT_TRUE(arena != nullptr);

    const size_t sh = 16, sw = 16, dh = 24, dw = 24;
    size_t s_shape[3] = {sh, sw, 1};
    size_t d_shape[3] = {dh, dw, 1};
    RCRE_Tensor src = rcre_tensor_create(s_shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor dst = rcre_tensor_create(d_shape, 3, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    float* sp = (float*)src.data;
    float* dp = (float*)dst.data;

    /* Constant field preservation (partition of unity) */
    const float cval = 0.375f;
    for (size_t i = 0; i < sh * sw; ++i) sp[i] = cval;

    ASSERT_INT_EQ(RCRE_OK, rcre_cv_resize_bilinear(&src, &dst));
    for (size_t i = 0; i < dh * dw; ++i) {
        ASSERT_FLOAT_NEAR(cval, dp[i], 1e-5f);
    }

    RCRE_CV_Interp filters[] = {
        RCRE_CV_FILTER_BOX,
        RCRE_CV_FILTER_TRIANGLE,
        RCRE_CV_FILTER_MITCHELL,
        RCRE_CV_FILTER_LANCZOS,
    };
    for (size_t f = 0; f < RCRE_ARRAY_LEN(filters); ++f) {
        memset(dp, 0, dh * dw * sizeof(float));
        ASSERT_INT_EQ(RCRE_OK, rcre_cv_resize_windowed(&src, &dst, filters[f], arena));
        for (size_t i = 0; i < dh * dw; ++i) {
            ASSERT_FLOAT_NEAR(cval, dp[i], 1e-4f);
        }
    }

    /* Interior linear ramp reproduction for bilinear resize */
    for (size_t y = 0; y < sh; ++y) {
        for (size_t x = 0; x < sw; ++x) {
            sp[y * sw + x] = 2.0f * (float)x + 3.0f * (float)y;
        }
    }
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_resize_bilinear(&src, &dst));
    for (size_t y = 2; y + 2 < dh; ++y) {
        for (size_t x = 2; x + 2 < dw; ++x) {
            float sx = ((float)x + 0.5f) * ((float)sw / (float)dw) - 0.5f;
            float sy = ((float)y + 0.5f) * ((float)sh / (float)dh) - 0.5f;
            float expected = 2.0f * sx + 3.0f * sy;
            ASSERT_FLOAT_NEAR(expected, dp[y * dw + x], 1e-4f);
        }
    }

    /* Horizontal reflection symmetry for Lanczos windowed resampling */
    for (size_t y = 0; y < sh; ++y) {
        for (size_t x = 0; x < sw; ++x) {
            float dx = (float)x - 0.5f * (float)(sw - 1);
            float dy = (float)y - 0.5f * (float)(sh - 1);
            sp[y * sw + x] = expf(-0.08f * (dx * dx + dy * dy));
        }
    }
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_resize_windowed(&src, &dst, RCRE_CV_FILTER_LANCZOS, arena));
    for (size_t y = 0; y < dh; ++y) {
        for (size_t x = 0; x < dw / 2; ++x) {
            ASSERT_FLOAT_NEAR(dp[y * dw + x], dp[y * dw + (dw - 1 - x)], 1e-5f);
        }
    }

    rcre_arena_destroy(arena);
}

/* ------------------------------------------------------------------------- */
/* 3. Gaussian Blur Unit DC Gain & Sobel Analytic Gradient                   */
/* ------------------------------------------------------------------------- */
static void test_gaussian_and_sobel_analytics(void) {
    RCRE_Arena* arena = rcre_arena_create(4 * 1024 * 1024);
    ASSERT_TRUE(arena != nullptr);

    const size_t H = 20, W = 20;
    size_t shape[2] = {H, W};
    RCRE_Tensor src = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor blurred = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor gx = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor gy = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    float* sp = (float*)src.data;

    /* Constant field preservation (normalized Gaussian weights sum to 1) */
    for (size_t i = 0; i < H * W; ++i) sp[i] = 42.5f;
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_gaussian_blur(&src, &blurred, 1.4f, arena));
    const float* bp = (const float*)blurred.data;
    for (size_t i = 0; i < H * W; ++i) {
        ASSERT_FLOAT_NEAR(42.5f, bp[i], 1e-4f);
    }

    /* Analytic Sobel gradient on linear plane I(x,y) = 3x + 5y */
    /* Kernel [[-1,0,1],[-2,0,2],[-1,0,1]] gives Gx = 8 * (dI/dx), Gy = 8 * (dI/dy) */
    for (size_t y = 0; y < H; ++y) {
        for (size_t x = 0; x < W; ++x) {
            sp[y * W + x] = 3.0f * (float)x + 5.0f * (float)y;
        }
    }
    ASSERT_INT_EQ(RCRE_OK, rcre_cv_sobel(&src, &gx, &gy, arena));
    const float* gxp = (const float*)gx.data;
    const float* gyp = (const float*)gy.data;
    for (size_t y = 1; y + 1 < H; ++y) {
        for (size_t x = 1; x + 1 < W; ++x) {
            ASSERT_FLOAT_NEAR(24.0f, gxp[y * W + x], 1e-4f);
            ASSERT_FLOAT_NEAR(40.0f, gyp[y * W + x], 1e-4f);
        }
    }

    rcre_arena_destroy(arena);
}

/* ------------------------------------------------------------------------- */
/* 4. Integral Image vs Naive O(H^2 W^2) Reference Oracle                    */
/* ------------------------------------------------------------------------- */
static void test_integral_image_oracle(void) {
    RCRE_Arena* arena = rcre_arena_create(2 * 1024 * 1024);
    ASSERT_TRUE(arena != nullptr);

    const size_t H = 12, W = 15;
    size_t shape[2] = {H, W};
    RCRE_Tensor src = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor sat = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    float* sp = (float*)src.data;

    uint64_t rng = 0xCAFEBABE13579BDFULL;
    for (size_t i = 0; i < H * W; ++i) {
        sp[i] = lcg_uniform_f32(&rng, 0.0f, 10.0f);
    }

    ASSERT_INT_EQ(RCRE_OK, rcre_cv_integral_image(&src, &sat));
    const float* satp = (const float*)sat.data;
    for (size_t y = 0; y < H; ++y) {
        for (size_t x = 0; x < W; ++x) {
            double ref = 0.0;
            for (size_t r = 0; r <= y; ++r) {
                for (size_t c = 0; c <= x; ++c) {
                    ref += (double)sp[r * W + c];
                }
            }
            ASSERT_FLOAT_NEAR((float)ref, satp[y * W + x], 1e-3f);
        }
    }

    rcre_arena_destroy(arena);
}

/* ------------------------------------------------------------------------- */
/* 5. 2D FFT / IFFT Round-Trip & Parseval's Energy Theorem                   */
/* ------------------------------------------------------------------------- */
static void test_fft2d_parseval_and_roundtrip(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    ASSERT_TRUE(arena != nullptr);

    const size_t H = 16, W = 16;
    size_t shape[2] = {H, W};
    RCRE_Tensor in = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor re = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor im = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    RCRE_Tensor rec = rcre_tensor_create(shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, arena);
    float* inp = (float*)in.data;

    uint64_t rng = 0xFEEDFACE01020304ULL;
    double spatial_energy = 0.0;
    for (size_t i = 0; i < H * W; ++i) {
        float v = lcg_uniform_f32(&rng, -1.0f, 1.0f);
        inp[i] = v;
        spatial_energy += (double)v * (double)v;
    }

    ASSERT_INT_EQ(RCRE_OK, rcre_fft_2d(&in, &re, &im, arena));
    const float* rep = (const float*)re.data;
    const float* imp = (const float*)im.data;
    double freq_energy = 0.0;
    for (size_t i = 0; i < H * W; ++i) {
        freq_energy += (double)rep[i] * (double)rep[i] + (double)imp[i] * (double)imp[i];
    }
    freq_energy /= (double)(H * W);
    ASSERT_FLOAT_NEAR((float)spatial_energy, (float)freq_energy, 1e-3f);

    ASSERT_INT_EQ(RCRE_OK, rcre_ifft_2d(&re, &im, &rec, arena));
    const float* recp = (const float*)rec.data;
    for (size_t i = 0; i < H * W; ++i) {
        ASSERT_FLOAT_NEAR(inp[i], recp[i], 1e-4f);
    }

    rcre_arena_destroy(arena);
}

/* ------------------------------------------------------------------------- */
/* 6. Classical ML Invariants: OLS, Logistic, k-Means, DBSCAN, PCA           */
/* ------------------------------------------------------------------------- */
static void test_ml_ols_and_logistic(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    ASSERT_TRUE(arena != nullptr);

    const size_t N = 64, D = 3;
    const float w_true[3] = {2.5f, -1.25f, 0.75f};

    size_t x_shape[2] = {N, D};
    size_t y_shape[2] = {N, 1};
    size_t w_shape[2] = {D, 1};
    RCRE_Tensor X = rcre_tensor_create(x_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
    RCRE_Tensor y = rcre_tensor_create(y_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
    RCRE_Tensor w = rcre_tensor_create(w_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
    float* Xp = (float*)X.data;
    float* yp = (float*)y.data;

    uint64_t rng = 0x9988776655443322ULL;
    for (size_t i = 0; i < N; ++i) {
        float acc = 0.0f;
        for (size_t j = 0; j < D; ++j) {
            float v = lcg_uniform_f32(&rng, -2.0f, 2.0f);
            Xp[i * D + j] = v;
            acc += v * w_true[j];
        }
        yp[i] = acc;
    }

    ASSERT_INT_EQ(RCRE_OK, rcre_ml_ols_fit(&X, &y, &w, arena));
    const float* wp = (const float*)w.data;
    for (size_t j = 0; j < D; ++j) {
        ASSERT_FLOAT_NEAR(w_true[j], wp[j], 1e-4f);
    }

    /* Normal equations residual X^T (Xw - y) == 0 */
    for (size_t j = 0; j < D; ++j) {
        double grad_j = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double pred = 0.0;
            for (size_t k = 0; k < D; ++k) pred += (double)Xp[i * D + k] * (double)wp[k];
            grad_j += (double)Xp[i * D + j] * (pred - (double)yp[i]);
        }
        ASSERT_TRUE(fabs(grad_j) < 1e-2);
    }

    /* Logistic regression separates two linearly separable classes */
    for (size_t i = 0; i < N; ++i) {
        float score = 0.0f;
        for (size_t j = 0; j < D; ++j) score += Xp[i * D + j] * w_true[j];
        yp[i] = (score >= 0.0f) ? 1.0f : 0.0f;
    }
    memset(w.data, 0, D * sizeof(float));
    ASSERT_INT_EQ(RCRE_OK, rcre_ml_logistic_fit(&X, &y, &w, 0.5f, 400, arena));
    size_t correct = 0;
    for (size_t i = 0; i < N; ++i) {
        float z = 0.0f;
        for (size_t j = 0; j < D; ++j) z += Xp[i * D + j] * wp[j];
        float pred_cls = (z >= 0.0f) ? 1.0f : 0.0f;
        if (pred_cls == yp[i]) ++correct;
    }
    ASSERT_TRUE(correct >= (N * 95) / 100);

    rcre_arena_destroy(arena);
}

static void test_ml_kmeans_dbscan_and_pca(void) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    ASSERT_TRUE(arena != nullptr);

    /* k-Means on 2 well-separated 2D clusters */
    const size_t N = 20, D = 2, K = 2;
    size_t x_shape[2] = {N, D};
    size_t c_shape[2] = {K, D};
    size_t l_shape[1] = {N};
    RCRE_Tensor X = rcre_tensor_create(x_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
    RCRE_Tensor C = rcre_tensor_create(c_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
    RCRE_Tensor L = rcre_tensor_create(l_shape, 1, RCRE_DTYPE_I32, RCRE_LAYOUT_TABULAR, arena);
    float* Xp = (float*)X.data;

    uint64_t rng = 0x1122334455667788ULL;
    for (size_t i = 0; i < N / 2; ++i) {
        Xp[i * 2 + 0] = -10.0f + lcg_uniform_f32(&rng, -0.25f, 0.25f);
        Xp[i * 2 + 1] =   0.0f + lcg_uniform_f32(&rng, -0.25f, 0.25f);
    }
    for (size_t i = N / 2; i < N; ++i) {
        Xp[i * 2 + 0] =  10.0f + lcg_uniform_f32(&rng, -0.25f, 0.25f);
        Xp[i * 2 + 1] =   0.0f + lcg_uniform_f32(&rng, -0.25f, 0.25f);
    }

    ASSERT_INT_EQ(RCRE_OK, rcre_ml_kmeans_fit(&X, K, 50, &C, &L, arena));
    const int32_t* Lp = (const int32_t*)L.data;
    for (size_t i = 1; i < N / 2; ++i) ASSERT_INT_EQ(Lp[0], Lp[i]);
    for (size_t i = N / 2 + 1; i < N; ++i) ASSERT_INT_EQ(Lp[N / 2], Lp[i]);
    ASSERT_TRUE(Lp[0] != Lp[N / 2]);

    /* DBSCAN: 2 dense blobs + 1 isolated outlier */
    const size_t ND = 13;
    size_t xd_shape[2] = {ND, D};
    size_t ld_shape[2] = {ND, 1};
    RCRE_Tensor XD = rcre_tensor_create(xd_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
    RCRE_Tensor LD = rcre_tensor_create(ld_shape, 2, RCRE_DTYPE_I32, RCRE_LAYOUT_TABULAR, arena);
    float* XDp = (float*)XD.data;
    for (size_t i = 0; i < 6; ++i) {
        XDp[i * 2 + 0] = 0.0f + 0.05f * (float)i;
        XDp[i * 2 + 1] = 0.0f;
    }
    for (size_t i = 6; i < 12; ++i) {
        XDp[i * 2 + 0] = 20.0f + 0.05f * (float)(i - 6);
        XDp[i * 2 + 1] = 0.0f;
    }
    XDp[12 * 2 + 0] = 100.0f;
    XDp[12 * 2 + 1] = 100.0f;

    RCRE_DBSCANParams dp = { .eps = 1.0f, .min_samples = 3 };
    size_t n_clusters = 0;
    ASSERT_INT_EQ(RCRE_OK, rcre_ml_dbscan_fit(&XD, &dp, &LD, &n_clusters, arena));
    ASSERT_INT_EQ(2, (int)n_clusters);
    const int32_t* LDp = (const int32_t*)LD.data;
    ASSERT_TRUE(LDp[0] >= 0);
    ASSERT_TRUE(LDp[6] >= 0);
    ASSERT_TRUE(LDp[0] != LDp[6]);
    ASSERT_INT_EQ(-1, LDp[12]);

    /* PCA: orthonormality (V^T V = I) and dominant axis alignment */
    const size_t NP = 64;
    size_t xp_shape[2] = {NP, D};
    size_t v_shape[2] = {D, D};
    size_t m_shape[2] = {D, 1};
    RCRE_Tensor XP = rcre_tensor_create(xp_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
    RCRE_Tensor V = rcre_tensor_create(v_shape, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
    RCRE_Tensor mean = rcre_tensor_create(m_shape, 1, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
    float* XPp = (float*)XP.data;
    for (size_t i = 0; i < NP; ++i) {
        float t = -3.0f + 6.0f * ((float)i / (float)(NP - 1));
        float n = 0.05f * lcg_uniform_f32(&rng, -1.0f, 1.0f);
        /* Variance dominates along (1, 0) direction */
        XPp[i * 2 + 0] = 5.0f * t;
        XPp[i * 2 + 1] = n;
    }
    ASSERT_INT_EQ(RCRE_OK, rcre_ml_pca_fit(&XP, D, &V, &mean, arena));
    const float* Vp = (const float*)V.data;
    /* Unit norms & orthogonality of rows (components) */
    for (size_t r = 0; r < D; ++r) {
        double norm2 = (double)Vp[r * D + 0] * Vp[r * D + 0] + (double)Vp[r * D + 1] * Vp[r * D + 1];
        ASSERT_FLOAT_NEAR(1.0f, (float)norm2, 1e-4f);
    }
    double dot01 = (double)Vp[0] * Vp[2] + (double)Vp[1] * Vp[3];
    ASSERT_FLOAT_NEAR(0.0f, (float)dot01, 1e-4f);
    ASSERT_TRUE(fabsf(Vp[0]) > 0.99f);

    rcre_arena_destroy(arena);
}

int main(void) {
    test_suite_begin("Self-Contained Math Conformance (v3.0.0)");
    TEST_RUN(test_rec601_grayscale_exact);
    TEST_RUN(test_resampling_invariants);
    TEST_RUN(test_gaussian_and_sobel_analytics);
    TEST_RUN(test_integral_image_oracle);
    TEST_RUN(test_fft2d_parseval_and_roundtrip);
    TEST_RUN(test_ml_ols_and_logistic);
    TEST_RUN(test_ml_kmeans_dbscan_and_pca);
    return test_suite_report();
}
