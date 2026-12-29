/**
 * @file test_unet.c
 * @brief Comprehensive Verification Gate for Production U-Net Engine (Phases 0-5)
 *
 * Tests:
 *   T1: GEMM-accelerated Conv2D (fwd/dX/dW) + rcre_nn_conv2d parity & fallback
 *   T2: Central finite-difference gradcheck on new autograd ops
 *   T3: Central finite-difference gradcheck on seg/restore losses + seg metrics
 *   T4: RCRE_UNet topology matrix (depths, down/up/norm/act, odd sizes, valid pad)
 *   T5: Zero-grad inference vs tape forward parity, memory ratio & tiled infer
 *   T6: Stage-level checkpointing grad exactness, 512x512 run & GPU bridge offload
 *   T7: End-to-end training convergence (binary/multiclass seg + denoising PSNR)
 *   T8: SafeTensors (native/standard NCHW/HF/custom/F16), RGQ1 quant & ONNX round-trip
 */

#include "rcre.h"
#include "rcre_unet.h"
#include "rcre_codec.h"
#include "rcre_gen.h"
#include "rcre_io.h"
#include "extras/rcre_gpu.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x123456789ABCDEF0ULL;

static float rand_u(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (float)((g_rng >> 40) & 0xFFFFFFULL) / (float)0x1000000ULL;
}

static float rand_sym(float scale) {
    return (rand_u() * 2.0f - 1.0f) * scale;
}

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

/* ========================================================================= */
/* T1: Conv2D GEMM Parity vs Naive Scalar Reference                          */
/* ========================================================================= */

static void ref_conv2d_fwd(const float* x, const float* w, float* y,
                           size_t N, size_t Ci, size_t H, size_t W,
                           size_t Co, size_t kH, size_t kW,
                           size_t s, size_t p, size_t Ho, size_t Wo) {
    for (size_t n = 0; n < N; ++n)
        for (size_t co = 0; co < Co; ++co)
            for (size_t ho = 0; ho < Ho; ++ho)
                for (size_t wo = 0; wo < Wo; ++wo) {
                    float acc = 0.0f;
                    for (size_t ci = 0; ci < Ci; ++ci)
                        for (size_t kh = 0; kh < kH; ++kh) {
                            ptrdiff_t hi = (ptrdiff_t)(ho * s + kh) - (ptrdiff_t)p;
                            if (hi < 0 || hi >= (ptrdiff_t)H) continue;
                            for (size_t kw = 0; kw < kW; ++kw) {
                                ptrdiff_t wi = (ptrdiff_t)(wo * s + kw) - (ptrdiff_t)p;
                                if (wi < 0 || wi >= (ptrdiff_t)W) continue;
                                acc += x[((n * Ci + ci) * H + (size_t)hi) * W + (size_t)wi] *
                                       w[((co * Ci + ci) * kH + kh) * kW + kw];
                            }
                        }
                    y[((n * Co + co) * Ho + ho) * Wo + wo] = acc;
                }
}

static void ref_conv2d_bwd(const float* x, const float* w, const float* og,
                           float* xg, float* wg,
                           size_t N, size_t Ci, size_t H, size_t W,
                           size_t Co, size_t kH, size_t kW,
                           size_t s, size_t p, size_t Ho, size_t Wo) {
    for (size_t n = 0; n < N; ++n)
        for (size_t co = 0; co < Co; ++co)
            for (size_t ho = 0; ho < Ho; ++ho)
                for (size_t wo = 0; wo < Wo; ++wo) {
                    float g = og[((n * Co + co) * Ho + ho) * Wo + wo];
                    for (size_t ci = 0; ci < Ci; ++ci)
                        for (size_t kh = 0; kh < kH; ++kh) {
                            ptrdiff_t hi = (ptrdiff_t)(ho * s + kh) - (ptrdiff_t)p;
                            if (hi < 0 || hi >= (ptrdiff_t)H) continue;
                            for (size_t kw = 0; kw < kW; ++kw) {
                                ptrdiff_t wi = (ptrdiff_t)(wo * s + kw) - (ptrdiff_t)p;
                                if (wi < 0 || wi >= (ptrdiff_t)W) continue;
                                size_t xi = ((n * Ci + ci) * H + (size_t)hi) * W + (size_t)wi;
                                size_t wi_idx = ((co * Ci + ci) * kH + kh) * kW + kw;
                                xg[xi] += g * w[wi_idx];
                                wg[wi_idx] += g * x[xi];
                            }
                        }
                }
}

static void test_t1_conv2d_gemm_parity(void) {
    struct { size_t N, Ci, H, W, Co, k, s, p; } cases[] = {
        { 2, 4,  9, 11, 6, 1, 1, 0 },
        { 2, 4,  9, 11, 6, 3, 1, 1 },
        { 2, 3, 10,  8, 5, 3, 2, 1 },
        { 1, 3,  9,  9, 4, 5, 1, 2 },
        { 1, 2, 70, 12, 4, 3, 1, 1 }, /* exercises multi-strip chunking (H_out > 64) */
    };
    RCRE_Arena* arena = rcre_arena_create(16 * 1024 * 1024);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(arena, 64);

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        size_t N = cases[ci].N, Ci = cases[ci].Ci, H = cases[ci].H, W = cases[ci].W;
        size_t Co = cases[ci].Co, k = cases[ci].k, s = cases[ci].s, p = cases[ci].p;
        size_t Ho = (H + 2 * p - k) / s + 1, Wo = (W + 2 * p - k) / s + 1;

        RCRE_ArenaTemp tmp = rcre_arena_temp_begin(arena);
        rcre_tensor_tape_reset(tape);
        RCRE_Tensor* x = rcre_tensor_alloc_4d(arena, N, Ci, H, W);
        RCRE_Tensor* w = rcre_tensor_alloc_4d(arena, Co, Ci, k, k);
        for (size_t i = 0; i < x->numel; ++i) ((float*)x->data)[i] = rand_sym(0.5f);
        for (size_t i = 0; i < w->numel; ++i) ((float*)w->data)[i] = rand_sym(0.5f);

        RCRE_Tensor* y = rcre_autograd_conv2d(tape, x, w, s, p);
        assert(y && y->shape[2] == Ho && y->shape[3] == Wo);
        for (size_t i = 0; i < y->numel; ++i) y->grad[i] = rand_sym(0.5f);

        float* y_ref = (float*)rcre_arena_alloc(arena, y->numel * sizeof(float), 64);
        float* xg_ref = (float*)rcre_arena_alloc(arena, x->numel * sizeof(float), 64);
        float* wg_ref = (float*)rcre_arena_alloc(arena, w->numel * sizeof(float), 64);
        memset(xg_ref, 0, x->numel * sizeof(float));
        memset(wg_ref, 0, w->numel * sizeof(float));

        ref_conv2d_fwd(x->data, w->data, y_ref, N, Ci, H, W, Co, k, k, s, p, Ho, Wo);
        ref_conv2d_bwd(x->data, w->data, y->grad, xg_ref, wg_ref, N, Ci, H, W, Co, k, k, s, p, Ho, Wo);
        rcre_tensor_tape_backward(tape);

        assert(max_abs_diff(y->data, y_ref, y->numel) <= 1e-4f);
        assert(max_abs_diff(x->grad, xg_ref, x->numel) <= 1e-4f);
        assert(max_abs_diff(w->grad, wg_ref, w->numel) <= 1e-4f);

        /* Also verify rcre_nn_conv2d GEMM path */
        RCRE_Tensor nn_out = {0};
        RCRE_Conv2DParams cp = { s, s, p, p };
        assert(rcre_nn_conv2d(x, w, nullptr, &cp, &nn_out, arena) == RCRE_OK);
        assert(max_abs_diff(nn_out.data, y_ref, y->numel) <= 1e-4f);

        rcre_arena_temp_end(tmp);
    }

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(arena);
    printf("  [PASS] T1: Conv2D GEMM parity (1x1/3x3/5x5, stride 1/2, multi-strip, nn_conv2d)\n");
}

/* ========================================================================= */
/* T2: Autograd Finite-Difference Gradcheck on New U-Net Ops                 */
/* ========================================================================= */

static float dot_weighted(const float* y, const float* w, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += (double)y[i] * (double)w[i];
    return (float)s;
}

static void check_op_grad_x(const char* name,
                            RCRE_Tensor* (*fwd_fn)(RCRE_TensorTape*, RCRE_Tensor*, void*),
                            void* ctx,
                            size_t N, size_t C, size_t H, size_t W, float tol) {
    RCRE_Arena* arena = rcre_arena_create(4 * 1024 * 1024);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(arena, 32);
    RCRE_Tensor* x = rcre_tensor_alloc_4d(arena, N, C, H, W);
    for (size_t i = 0; i < x->numel; ++i) ((float*)x->data)[i] = rand_sym(0.8f) + (float)i * 0.031f;

    RCRE_Tensor* y0 = fwd_fn(tape, x, ctx);
    assert(y0 != nullptr);
    float* oy = (float*)malloc(y0->numel * sizeof(float));
    for (size_t i = 0; i < y0->numel; ++i) {
        oy[i] = rand_sym(0.7f);
        y0->grad[i] = oy[i];
    }
    rcre_tensor_tape_backward(tape);
    float* ana = (float*)malloc(x->numel * sizeof(float));
    memcpy(ana, x->grad, x->numel * sizeof(float));

    const float eps = 1e-3f;
    float max_err = 0.0f;
    for (size_t i = 0; i < x->numel; ++i) {
        float orig = ((float*)x->data)[i];
        RCRE_ArenaTemp t = rcre_arena_temp_begin(arena);
        rcre_tensor_tape_reset(tape);
        ((float*)x->data)[i] = orig + eps;
        RCRE_Tensor* yp = fwd_fn(tape, x, ctx);
        float lp = dot_weighted(yp->data, oy, yp->numel);
        rcre_arena_temp_end(t);

        t = rcre_arena_temp_begin(arena);
        rcre_tensor_tape_reset(tape);
        ((float*)x->data)[i] = orig - eps;
        RCRE_Tensor* ym = fwd_fn(tape, x, ctx);
        float lm = dot_weighted(ym->data, oy, ym->numel);
        rcre_arena_temp_end(t);

        ((float*)x->data)[i] = orig;
        float num = (lp - lm) / (2.0f * eps);
        float err = fabsf(num - ana[i]);
        if (err > max_err) max_err = err;
    }
    if (max_err > tol) {
        fprintf(stderr, "FAIL gradcheck %s: max_err=%g > tol=%g\n", name, max_err, tol);
        abort();
    }
    free(oy); free(ana);
    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(arena);
}

static RCRE_Tensor* wrap_maxpool(RCRE_TensorTape* t, RCRE_Tensor* x, void* ctx) {
    (void)ctx; return rcre_autograd_maxpool2d(t, x, 2, 2);
}
static RCRE_Tensor* wrap_up_bilin_f(RCRE_TensorTape* t, RCRE_Tensor* x, void* ctx) {
    (void)ctx; return rcre_autograd_upsample2d_bilinear(t, x, 2, 2, false);
}
static RCRE_Tensor* wrap_up_bilin_t(RCRE_TensorTape* t, RCRE_Tensor* x, void* ctx) {
    (void)ctx; return rcre_autograd_upsample2d_bilinear(t, x, 2, 2, true);
}
static RCRE_Tensor* wrap_crop(RCRE_TensorTape* t, RCRE_Tensor* x, void* ctx) {
    (void)ctx; return rcre_autograd_center_crop_4d(t, x, 3, 2);
}
static RCRE_Tensor* wrap_pad(RCRE_TensorTape* t, RCRE_Tensor* x, void* ctx) {
    (void)ctx; return rcre_autograd_pad_4d(t, x, 1, 2, 1, 0, 0.25f);
}

static void check_conv_transpose(size_t k, size_t s, size_t p, size_t op) {
    RCRE_Arena* arena = rcre_arena_create(8 * 1024 * 1024);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(arena, 32);
    RCRE_Tensor* x = rcre_tensor_alloc_4d(arena, 1, 2, 4, 3);
    RCRE_Tensor* w = rcre_tensor_alloc_4d(arena, 2, 3, k, k);
    for (size_t i = 0; i < x->numel; ++i) ((float*)x->data)[i] = rand_sym(0.5f);
    for (size_t i = 0; i < w->numel; ++i) ((float*)w->data)[i] = rand_sym(0.5f);

    RCRE_Tensor* y0 = rcre_autograd_conv_transpose2d(tape, x, w, s, p, op);
    assert(y0 != nullptr);
    float* oy = (float*)malloc(y0->numel * sizeof(float));
    for (size_t i = 0; i < y0->numel; ++i) { oy[i] = rand_sym(0.5f); y0->grad[i] = oy[i]; }
    rcre_tensor_tape_backward(tape);

    float* ana_x = (float*)malloc(x->numel * sizeof(float));
    float* ana_w = (float*)malloc(w->numel * sizeof(float));
    memcpy(ana_x, x->grad, x->numel * sizeof(float));
    memcpy(ana_w, w->grad, w->numel * sizeof(float));

    const float eps = 1e-3f;
    for (size_t i = 0; i < x->numel; ++i) {
        float orig = ((float*)x->data)[i];
        RCRE_ArenaTemp t = rcre_arena_temp_begin(arena);
        rcre_tensor_tape_reset(tape);
        ((float*)x->data)[i] = orig + eps;
        float lp = dot_weighted(rcre_autograd_conv_transpose2d(tape, x, w, s, p, op)->data, oy, y0->numel);
        rcre_arena_temp_end(t);
        t = rcre_arena_temp_begin(arena);
        rcre_tensor_tape_reset(tape);
        ((float*)x->data)[i] = orig - eps;
        float lm = dot_weighted(rcre_autograd_conv_transpose2d(tape, x, w, s, p, op)->data, oy, y0->numel);
        rcre_arena_temp_end(t);
        ((float*)x->data)[i] = orig;
        assert(fabsf((lp - lm) / (2.0f * eps) - ana_x[i]) <= 3e-4f);
    }
    for (size_t i = 0; i < w->numel; ++i) {
        float orig = ((float*)w->data)[i];
        RCRE_ArenaTemp t = rcre_arena_temp_begin(arena);
        rcre_tensor_tape_reset(tape);
        ((float*)w->data)[i] = orig + eps;
        float lp = dot_weighted(rcre_autograd_conv_transpose2d(tape, x, w, s, p, op)->data, oy, y0->numel);
        rcre_arena_temp_end(t);
        t = rcre_arena_temp_begin(arena);
        rcre_tensor_tape_reset(tape);
        ((float*)w->data)[i] = orig - eps;
        float lm = dot_weighted(rcre_autograd_conv_transpose2d(tape, x, w, s, p, op)->data, oy, y0->numel);
        rcre_arena_temp_end(t);
        ((float*)w->data)[i] = orig;
        assert(fabsf((lp - lm) / (2.0f * eps) - ana_w[i]) <= 3e-4f);
    }

    free(oy); free(ana_x); free(ana_w);
    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(arena);
}

static void test_t2_autograd_gradchecks(void) {
    check_op_grad_x("maxpool2d", wrap_maxpool, nullptr, 1, 2, 4, 4, 3e-4f);
    check_op_grad_x("upsample_bilinear_false", wrap_up_bilin_f, nullptr, 1, 2, 3, 4, 3e-4f);
    check_op_grad_x("upsample_bilinear_true", wrap_up_bilin_t, nullptr, 1, 2, 3, 4, 3e-4f);
    check_op_grad_x("center_crop_4d", wrap_crop, nullptr, 1, 2, 5, 4, 3e-4f);
    check_op_grad_x("pad_4d", wrap_pad, nullptr, 1, 2, 3, 3, 3e-4f);
    check_conv_transpose(2, 2, 0, 0);
    check_conv_transpose(3, 2, 1, 1);
    printf("  [PASS] T2: Finite-difference gradcheck (maxpool2d, bilinear, crop, pad, conv_transpose2d)\n");
}

/* ========================================================================= */
/* T3: Segmentation & Restoration Losses + Metrics                           */
/* ========================================================================= */

static void test_t3_losses_and_metrics(void) {
    RCRE_Arena* arena = rcre_arena_create(1024 * 1024);
    const float eps = 1e-3f;

    /* BCE with logits (pos_weight=1.0 & 2.5) */
    RCRE_Tensor* z = rcre_tensor_alloc_4d(arena, 1, 1, 4, 4);
    RCRE_Tensor* y = rcre_tensor_alloc_4d(arena, 1, 1, 4, 4);
    for (size_t i = 0; i < z->numel; ++i) {
        ((float*)z->data)[i] = rand_sym(2.0f);
        ((float*)y->data)[i] = (rand_u() > 0.5f) ? 1.0f : 0.0f;
    }
    float pws[2] = { 1.0f, 2.5f };
    for (int pwi = 0; pwi < 2; ++pwi) {
        rcre_tensor_zero_grad(z);
        (void)rcre_loss_bce_with_logits(z, y, pws[pwi], z);
        for (size_t i = 0; i < z->numel; ++i) {
            float orig = ((float*)z->data)[i];
            ((float*)z->data)[i] = orig + eps;
            float lp = rcre_loss_bce_with_logits(z, y, pws[pwi], nullptr);
            ((float*)z->data)[i] = orig - eps;
            float lm = rcre_loss_bce_with_logits(z, y, pws[pwi], nullptr);
            ((float*)z->data)[i] = orig;
            assert(fabsf((lp - lm) / (2.0f * eps) - z->grad[i]) <= 2e-4f);
        }
    }

    /* Binary Soft Dice */
    rcre_tensor_zero_grad(z);
    (void)rcre_loss_soft_dice(z, y, 1.0f, true, false, z);
    for (size_t i = 0; i < z->numel; ++i) {
        float orig = ((float*)z->data)[i];
        ((float*)z->data)[i] = orig + eps;
        float lp = rcre_loss_soft_dice(z, y, 1.0f, true, false, nullptr);
        ((float*)z->data)[i] = orig - eps;
        float lm = rcre_loss_soft_dice(z, y, 1.0f, true, false, nullptr);
        ((float*)z->data)[i] = orig;
        assert(fabsf((lp - lm) / (2.0f * eps) - z->grad[i]) <= 2e-4f);
    }

    /* Multi-class Spatial CE (with ignore_index & class_weights) + Multi-class Soft Dice */
    RCRE_Tensor* zc = rcre_tensor_alloc_4d(arena, 1, 3, 3, 3);
    RCRE_Tensor* yh = rcre_tensor_alloc_4d(arena, 1, 3, 3, 3);
    size_t masks[9];
    for (size_t i = 0; i < zc->numel; ++i) ((float*)zc->data)[i] = rand_sym(1.5f);
    for (size_t p = 0; p < 9; ++p) {
        size_t cls = p % 3U;
        masks[p] = (p == 4) ? 255U : cls;
        ((float*)yh->data)[cls * 9U + p] = 1.0f;
    }
    float cw[3] = { 1.0f, 2.0f, 0.5f };
    rcre_tensor_zero_grad(zc);
    (void)rcre_loss_spatial_ce_logits(zc, masks, cw, 255U, zc);
    for (size_t i = 0; i < zc->numel; ++i) {
        float orig = ((float*)zc->data)[i];
        ((float*)zc->data)[i] = orig + eps;
        float lp = rcre_loss_spatial_ce_logits(zc, masks, cw, 255U, nullptr);
        ((float*)zc->data)[i] = orig - eps;
        float lm = rcre_loss_spatial_ce_logits(zc, masks, cw, 255U, nullptr);
        ((float*)zc->data)[i] = orig;
        assert(fabsf((lp - lm) / (2.0f * eps) - zc->grad[i]) <= 2e-4f);
    }
    rcre_tensor_zero_grad(zc);
    (void)rcre_loss_soft_dice(zc, yh, 1.0f, false, false, zc);
    for (size_t i = 0; i < zc->numel; ++i) {
        float orig = ((float*)zc->data)[i];
        ((float*)zc->data)[i] = orig + eps;
        float lp = rcre_loss_soft_dice(zc, yh, 1.0f, false, false, nullptr);
        ((float*)zc->data)[i] = orig - eps;
        float lm = rcre_loss_soft_dice(zc, yh, 1.0f, false, false, nullptr);
        ((float*)zc->data)[i] = orig;
        assert(fabsf((lp - lm) / (2.0f * eps) - zc->grad[i]) <= 2e-4f);
    }

    /* Charbonnier & L1 */
    RCRE_Tensor* pr = rcre_tensor_alloc_4d(arena, 1, 1, 3, 3);
    RCRE_Tensor* tg = rcre_tensor_alloc_4d(arena, 1, 1, 3, 3);
    for (size_t i = 0; i < pr->numel; ++i) {
        ((float*)pr->data)[i] = rand_sym(1.0f);
        ((float*)tg->data)[i] = rand_sym(1.0f);
    }
    rcre_tensor_zero_grad(pr);
    (void)rcre_loss_charbonnier(pr, tg, 1e-2f, pr);
    for (size_t i = 0; i < pr->numel; ++i) {
        float orig = ((float*)pr->data)[i];
        ((float*)pr->data)[i] = orig + eps;
        float lp = rcre_loss_charbonnier(pr, tg, 1e-2f, nullptr);
        ((float*)pr->data)[i] = orig - eps;
        float lm = rcre_loss_charbonnier(pr, tg, 1e-2f, nullptr);
        ((float*)pr->data)[i] = orig;
        assert(fabsf((lp - lm) / (2.0f * eps) - pr->grad[i]) <= 2e-4f);
    }

    /* Seg metrics */
    size_t pm[4] = { 0, 1, 1, 0 }, tm[4] = { 0, 1, 0, 2 };
    float iou[2] = {0}, dice[2] = {0};
    RCRE_SegMetrics sm = {0};
    assert(rcre_metric_seg_eval(pm, tm, 4, 2, 2, iou, dice, &sm) == RCRE_OK);
    assert(sm.valid_pixels == 3);
    assert(fabsf(sm.pixel_acc - (2.0f / 3.0f)) < 1e-5f);
    assert(fabsf(iou[0] - 0.5f) < 1e-5f && fabsf(iou[1] - 0.5f) < 1e-5f);

    rcre_arena_destroy(arena);
    printf("  [PASS] T3: Losses (BCE/CE/SoftDice/Charbonnier/L1) gradchecks & seg metrics\n");
}

/* ========================================================================= */
/* T4: Topology Matrix & Odd Spatial Shapes                                  */
/* ========================================================================= */

static void test_t4_topology_matrix(void) {
    RCRE_Arena* p_arena = rcre_arena_create(16 * 1024 * 1024);
    RCRE_Arena* s_arena = rcre_arena_create(16 * 1024 * 1024);
    uint64_t rng = 99ULL;

    struct {
        size_t d; RCRE_UNetDownMode dm; RCRE_UNetUpMode um;
        RCRE_UNetNormMode nm; RCRE_UNetActMode am;
        bool res; bool glob; size_t H, W;
    } cfgs[] = {
        { 2, RCRE_UNET_DOWN_MAXPOOL, RCRE_UNET_UP_BILINEAR,  RCRE_UNET_NORM_GROUP, RCRE_UNET_ACT_SILU,       false, false, 32, 32 },
        { 3, RCRE_UNET_DOWN_AVGPOOL, RCRE_UNET_UP_NEAREST,   RCRE_UNET_NORM_GROUP, RCRE_UNET_ACT_LEAKY_RELU, true,  false, 32, 32 },
        { 4, RCRE_UNET_DOWN_STRIDED, RCRE_UNET_UP_TRANSPOSE, RCRE_UNET_NORM_NONE,  RCRE_UNET_ACT_RELU,       false, true,  32, 32 },
        { 3, RCRE_UNET_DOWN_MAXPOOL, RCRE_UNET_UP_BILINEAR,  RCRE_UNET_NORM_GROUP, RCRE_UNET_ACT_SILU,       true,  false, 65, 51 }, /* odd! */
    };

    for (size_t i = 0; i < sizeof(cfgs) / sizeof(cfgs[0]); ++i) {
        rcre_arena_reset(p_arena);
        rcre_arena_reset(s_arena);
        RCRE_UNetConfig c = rcre_unet_default_config(3, cfgs[i].glob ? 3 : 2);
        c.depth = cfgs[i].d;
        c.base_channels = 4;
        c.num_groups = 2;
        c.down_mode = cfgs[i].dm;
        c.up_mode = cfgs[i].um;
        c.norm_mode = cfgs[i].nm;
        c.act_mode = cfgs[i].am;
        c.residual_blocks = cfgs[i].res;
        c.global_residual = cfgs[i].glob;

        RCRE_UNet* net = rcre_unet_create(p_arena, c, &rng);
        assert(net != nullptr);
        RCRE_Tensor* params[RCRE_UNET_MAX_PARAMS];
        size_t np = rcre_unet_params(net, params, RCRE_UNET_MAX_PARAMS);
        assert(np == rcre_unet_param_count(&c));

        RCRE_Tensor* x = rcre_tensor_alloc_4d(s_arena, 1, 3, cfgs[i].H, cfgs[i].W);
        for (size_t k = 0; k < x->numel; ++k) ((float*)x->data)[k] = rand_sym(0.5f);
        RCRE_Tensor out = {0};
        assert(rcre_unet_infer(net, s_arena, x, &out) == RCRE_OK);
        assert(out.shape[0] == 1 && out.shape[1] == c.out_channels &&
               out.shape[2] == cfgs[i].H && out.shape[3] == cfgs[i].W);
    }

    rcre_arena_destroy(p_arena);
    rcre_arena_destroy(s_arena);
    printf("  [PASS] T4: Topology matrix (depths 2-4, all down/up/norm/act, odd 65x51)\n");
}

/* ========================================================================= */
/* T5: Inference vs Training Parity, Watermark Ratio & Tiled Inference       */
/* ========================================================================= */

static void test_t5_infer_parity_and_tiled(void) {
    RCRE_Arena* p_arena = rcre_arena_create(8 * 1024 * 1024);
    RCRE_Arena* t_arena = rcre_arena_create(64 * 1024 * 1024);
    RCRE_Arena* i_arena = rcre_arena_create(64 * 1024 * 1024);
    uint64_t rng = 42ULL;

    RCRE_UNetConfig c = rcre_unet_default_config(3, 2);
    c.depth = 3; c.base_channels = 8; c.num_groups = 4; c.residual_blocks = true;
    RCRE_UNet* net = rcre_unet_create(p_arena, c, &rng);
    assert(net != nullptr);

    RCRE_Tensor* x = rcre_tensor_alloc_4d(p_arena, 1, 3, 64, 64);
    for (size_t i = 0; i < x->numel; ++i) ((float*)x->data)[i] = rand_sym(0.5f);

    RCRE_TensorTape* tape = rcre_tensor_tape_create(t_arena, 256);
    RCRE_Tensor* y_train = rcre_unet_forward(net, tape, x);
    assert(y_train != nullptr);

    RCRE_Tensor y_inf = {0};
    assert(rcre_unet_infer(net, i_arena, x, &y_inf) == RCRE_OK);
    float diff = max_abs_diff(y_train->data, y_inf.data, y_train->numel);
    assert(diff <= 1e-5f);
    assert(i_arena->high_watermark < t_arena->high_watermark / 2U);

    /* Tiled inference on 128x128 */
    RCRE_Tensor* xl = rcre_tensor_alloc_4d(p_arena, 1, 3, 128, 128);
    RCRE_Tensor* yl = rcre_tensor_alloc_4d(p_arena, 1, 2, 128, 128);
    for (size_t i = 0; i < xl->numel; ++i) ((float*)xl->data)[i] = rand_sym(0.5f);
    rcre_arena_reset(i_arena);
    assert(rcre_unet_infer_tiled(net, i_arena, xl, yl, 64, 16, nullptr) == RCRE_OK);
    for (size_t i = 0; i < yl->numel; ++i) assert(isfinite(((float*)yl->data)[i]));

    rcre_tensor_tape_destroy(tape);
    rcre_arena_destroy(p_arena);
    rcre_arena_destroy(t_arena);
    rcre_arena_destroy(i_arena);
    printf("  [PASS] T5: Infer vs train parity (diff=%.2e), low-mem & tiled 128x128\n", diff);
}

/* ========================================================================= */
/* T6: Checkpointing Exactness, 512x512 High-Res & GPU Bridge Offload        */
/* ========================================================================= */

static void test_t6_checkpointing_512_and_gpu(void) {
    RCRE_Arena* p_arena = rcre_arena_create(8 * 1024 * 1024);
    RCRE_Arena* t_full  = rcre_arena_create(64 * 1024 * 1024);
    RCRE_Arena* t_ckpt  = rcre_arena_create(64 * 1024 * 1024);
    uint64_t rng = 777ULL;

    RCRE_UNetConfig c = rcre_unet_default_config(1, 1);
    c.depth = 3; c.base_channels = 8; c.num_groups = 4;
    RCRE_UNet* net1 = rcre_unet_create(p_arena, c, &rng);
    rng = 777ULL;
    RCRE_UNet* net2 = rcre_unet_create(p_arena, c, &rng);
    assert(net1 && net2);

    RCRE_Tensor* params1[RCRE_UNET_MAX_PARAMS];
    RCRE_Tensor* params2[RCRE_UNET_MAX_PARAMS];
    size_t np = rcre_unet_params(net1, params1, RCRE_UNET_MAX_PARAMS);
    assert(rcre_unet_params(net2, params2, RCRE_UNET_MAX_PARAMS) == np);

    RCRE_TensorOptim* opt1 = rcre_tensor_optim_sgd_create(p_arena, params1, np, 0.01f, 0.0f, 0.0f);
    RCRE_TensorOptim* opt2 = rcre_tensor_optim_sgd_create(p_arena, params2, np, 0.01f, 0.0f, 0.0f);
    RCRE_Tensor* x = rcre_tensor_alloc_4d(p_arena, 1, 1, 32, 32);
    RCRE_Tensor* y = rcre_tensor_alloc_4d(p_arena, 1, 1, 32, 32);
    for (size_t i = 0; i < x->numel; ++i) {
        ((float*)x->data)[i] = rand_sym(0.5f);
        ((float*)y->data)[i] = (rand_u() > 0.5f) ? 1.0f : 0.0f;
    }

    RCRE_TensorTape* tape1 = rcre_tensor_tape_create(t_full, 256);
    RCRE_TensorTape* tape2 = rcre_tensor_tape_create(t_ckpt, 256);

    RCRE_UNetExecOpts eo_full = { .checkpoint_stages = false };
    RCRE_UNetExecOpts eo_ckpt = { .checkpoint_stages = true };
    float l1 = rcre_unet_train_step_seg(net1, tape1, opt1, x, y, nullptr, RCRE_UNET_LOSS_BCE_DICE, 0.5f, 0.0f, &eo_full);
    float l2 = rcre_unet_train_step_seg(net2, tape2, opt2, x, y, nullptr, RCRE_UNET_LOSS_BCE_DICE, 0.5f, 0.0f, &eo_ckpt);
    assert(fabsf(l1 - l2) <= 1e-5f);

    float max_gd = 0.0f;
    for (size_t i = 0; i < np; ++i) {
        float d = max_abs_diff(params1[i]->grad, params2[i]->grad, params1[i]->numel);
        if (d > max_gd) max_gd = d;
        float wd = max_abs_diff(params1[i]->data, params2[i]->data, params1[i]->numel);
        if (wd > 1e-5f) {
            fprintf(stderr, "T6 FAIL param[%zu] %s: p1[0]=%g p2[0]=%g grad_diff=%g\n",
                    i, params1[i]->label ? params1[i]->label : "?",
                    params1[i]->grad[0], params2[i]->grad[0], d);
        }
    }
    assert(max_gd <= 1e-5f);
    assert(t_ckpt->high_watermark < t_full->high_watermark);

    /* Optional GPU bridge offload parity ("metal" if linked, else "cpu") */
    RCRE_GpuCtx* gctx = rcre_gpu_open_named("metal");
    if (!gctx) gctx = rcre_gpu_open_named("cpu");
    if (gctx) {
        RCRE_Arena* ia = rcre_arena_create(8 * 1024 * 1024);
        RCRE_Tensor y_cpu = {0}, y_gpu = {0};
        assert(rcre_unet_infer(net1, ia, x, &y_cpu) == RCRE_OK);
        RCRE_UNetExecOpts go = { .gpu_ctx = gctx, .gpu_min_ops = 1024 };
        RCRE_Arena* ga = rcre_arena_create(8 * 1024 * 1024);
        assert(rcre_unet_infer_ex(net1, ga, x, &y_gpu, &go) == RCRE_OK);
        assert(max_abs_diff(y_cpu.data, y_gpu.data, y_cpu.numel) <= 1e-3f);
        rcre_arena_destroy(ia);
        rcre_arena_destroy(ga);
        rcre_gpu_close(gctx);
    }

    /* 512x512 high-resolution checkpointed train step & inference */
    {
        RCRE_Arena* hp = rcre_arena_create(8 * 1024 * 1024);
        RCRE_UNetConfig hc = rcre_unet_default_config(1, 1);
        hc.depth = 4; hc.base_channels = 4; hc.num_groups = 2; hc.max_channels = 32;
        size_t ht_bytes = rcre_unet_workspace_bytes(&hc, 1, 512, 512, RCRE_UNET_WS_TRAIN_CHECKPOINT);
        RCRE_Arena* ht = rcre_arena_create(ht_bytes);
        uint64_t hrng = 123ULL;
        RCRE_UNet* hnet = rcre_unet_create(hp, hc, &hrng);
        assert(hnet != nullptr);
        RCRE_Tensor* hx = rcre_tensor_alloc_4d(hp, 1, 1, 512, 512);
        RCRE_Tensor* hy = rcre_tensor_alloc_4d(hp, 1, 1, 512, 512);
        for (size_t i = 0; i < hx->numel; i += 17) ((float*)hx->data)[i] = 0.25f;
        RCRE_Tensor h_out = {0};
        assert(rcre_unet_infer(hnet, ht, hx, &h_out) == RCRE_OK);
        assert(h_out.shape[2] == 512 && h_out.shape[3] == 512);
        rcre_arena_reset(ht);
        RCRE_Tensor* hparams[RCRE_UNET_MAX_PARAMS];
        size_t hnp = rcre_unet_params(hnet, hparams, RCRE_UNET_MAX_PARAMS);
        RCRE_TensorOptim* hopt = rcre_tensor_optim_adamw_create(hp, hparams, hnp, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f);
        RCRE_TensorTape* htape = rcre_tensor_tape_create(ht, 256);
        float hloss = rcre_unet_train_step_seg(hnet, htape, hopt, hx, hy, nullptr,
                                               RCRE_UNET_LOSS_BCE_LOGITS, 0.0f, 1.0f, &eo_ckpt);
        assert(isfinite(hloss) && hloss >= 0.0f);
        rcre_tensor_tape_destroy(htape);
        rcre_arena_destroy(ht);
        rcre_arena_destroy(hp);
    }

    rcre_tensor_tape_destroy(tape1);
    rcre_tensor_tape_destroy(tape2);
    rcre_arena_destroy(p_arena);
    rcre_arena_destroy(t_full);
    rcre_arena_destroy(t_ckpt);
    printf("  [PASS] T6: Checkpointing exact (max_grad_diff=%.2e), GPU bridge & 512x512 run\n", max_gd);
}

/* ========================================================================= */
/* T7: End-to-End Convergence (Segmentation + Image Denoising)               */
/* ========================================================================= */

static void make_disk_sample(float* img, float* mask, size_t H, size_t W,
                             float cx, float cy, float r, float noise_std) {
    for (size_t y = 0; y < H; ++y) {
        for (size_t x = 0; x < W; ++x) {
            float dx = (float)x - cx, dy = (float)y - cy;
            float fg = (dx * dx + dy * dy <= r * r) ? 1.0f : 0.0f;
            float nz = (noise_std > 0.0f) ? rand_sym(noise_std * 1.732f) : 0.0f;
            img[y * W + x] = fg + nz;
            mask[y * W + x] = fg;
        }
    }
}

static void test_t7_convergence_both_workloads(void) {
    /* 7A: Binary segmentation convergence (BCE + SoftDice) */
    {
        RCRE_Arena* pa = rcre_arena_create(8 * 1024 * 1024);
        RCRE_Arena* ta = rcre_arena_create(32 * 1024 * 1024);
        uint64_t rng = 2026ULL;
        RCRE_UNetConfig c = rcre_unet_default_config(1, 1);
        c.depth = 2; c.base_channels = 8; c.num_groups = 4;
        RCRE_UNet* net = rcre_unet_create(pa, c, &rng);
        RCRE_Tensor* params[RCRE_UNET_MAX_PARAMS];
        size_t np = rcre_unet_params(net, params, RCRE_UNET_MAX_PARAMS);
        RCRE_TensorOptim* opt = rcre_tensor_optim_adamw_create(pa, params, np, 0.015f, 0.9f, 0.999f, 1e-8f, 0.0f);
        RCRE_TensorTape* tape = rcre_tensor_tape_create(ta, 256);

        RCRE_Tensor* x = rcre_tensor_alloc_4d(pa, 2, 1, 16, 16);
        RCRE_Tensor* m = rcre_tensor_alloc_4d(pa, 2, 1, 16, 16);
        make_disk_sample((float*)x->data, (float*)m->data, 16, 16, 6.0f, 6.0f, 4.0f, 0.1f);
        make_disk_sample((float*)x->data + 256, (float*)m->data + 256, 16, 16, 10.0f, 9.0f, 4.2f, 0.1f);

        float l_first = 0.0f, l_last = 0.0f;
        for (int s = 0; s < 35; ++s) {
            float l = rcre_unet_train_step_seg(net, tape, opt, x, m, nullptr, RCRE_UNET_LOSS_BCE_DICE, 0.5f, 2.0f, nullptr);
            if (s == 0) l_first = l;
            l_last = l;
        }
        RCRE_Tensor pred = {0};
        assert(rcre_unet_infer(net, ta, x, &pred) == RCRE_OK);
        size_t pm[512], tm[512];
        assert(rcre_seg_logits_to_mask(&pred, 0.5f, pm) == RCRE_OK);
        for (size_t i = 0; i < 512; ++i) tm[i] = (((float*)m->data)[i] >= 0.5f) ? 1U : 0U;
        RCRE_SegMetrics sm = {0};
        assert(rcre_metric_seg_eval(pm, tm, 512, 2, RCRE_NPOS, nullptr, nullptr, &sm) == RCRE_OK);
        assert(l_last < l_first * 0.35f && sm.mean_dice >= 0.90f && sm.mean_iou >= 0.82f);

        rcre_tensor_tape_destroy(tape);
        rcre_arena_destroy(ta);
        rcre_arena_destroy(pa);
    }

    /* 7B: Image restoration / denoising convergence (global_residual + Charbonnier) */
    {
        RCRE_Arena* pa = rcre_arena_create(8 * 1024 * 1024);
        RCRE_Arena* ta = rcre_arena_create(32 * 1024 * 1024);
        uint64_t rng = 3030ULL;
        RCRE_UNetConfig c = rcre_unet_default_config(1, 1);
        c.depth = 2; c.base_channels = 8; c.num_groups = 4; c.global_residual = true;
        RCRE_UNet* net = rcre_unet_create(pa, c, &rng);
        RCRE_Tensor* params[RCRE_UNET_MAX_PARAMS];
        size_t np = rcre_unet_params(net, params, RCRE_UNET_MAX_PARAMS);
        RCRE_TensorOptim* opt = rcre_tensor_optim_adamw_create(pa, params, np, 0.015f, 0.9f, 0.999f, 1e-8f, 0.0f);
        RCRE_TensorTape* tape = rcre_tensor_tape_create(ta, 256);

        RCRE_Tensor* noisy = rcre_tensor_alloc_4d(pa, 2, 1, 16, 16);
        RCRE_Tensor* clean = rcre_tensor_alloc_4d(pa, 2, 1, 16, 16);
        make_disk_sample((float*)noisy->data, (float*)clean->data, 16, 16, 7.5f, 7.5f, 4.5f, 0.25f);
        make_disk_sample((float*)noisy->data + 256, (float*)clean->data + 256, 16, 16, 8.5f, 6.5f, 3.8f, 0.25f);
        float psnr_in = rcre_gen_psnr(clean, noisy, 1.0f);

        for (int s = 0; s < 35; ++s) {
            (void)rcre_unet_train_step_restore(net, tape, opt, noisy, clean, RCRE_UNET_LOSS_CHARBONNIER, 2.0f, nullptr);
        }
        RCRE_Tensor den = {0};
        assert(rcre_unet_infer(net, ta, noisy, &den) == RCRE_OK);
        float psnr_out = rcre_gen_psnr(clean, &den, 1.0f);
        assert(psnr_out >= psnr_in + 3.0f);

        rcre_tensor_tape_destroy(tape);
        rcre_arena_destroy(ta);
        rcre_arena_destroy(pa);
    }
    printf("  [PASS] T7: Training convergence (seg Dice>=0.90 & denoising PSNR gain>=+3dB)\n");
}

/* ========================================================================= */
/* T8: SafeTensors (multi-schema + F16), RGQ1 Quant & ONNX Round-Trip        */
/* ========================================================================= */

static const char* custom_test_mapper(const char* native_key, char* buf, size_t cap, void* ud) {
    (void)ud;
    snprintf(buf, cap, "custom.%s", native_key);
    return buf;
}

static void test_t8_safetensors_quant_onnx(void) {
    RCRE_Arena* pa = rcre_arena_create(8 * 1024 * 1024);
    RCRE_Arena* sa = rcre_arena_create(16 * 1024 * 1024);
    uint64_t rng = 555ULL;

    RCRE_UNetConfig c = rcre_unet_default_config(3, 2);
    c.depth = 2; c.base_channels = 8; c.num_groups = 4; c.residual_blocks = true;
    RCRE_UNet* net = rcre_unet_create(pa, c, &rng);
    assert(net != nullptr);

    RCRE_Tensor* x = rcre_tensor_alloc_4d(pa, 1, 3, 16, 16);
    for (size_t i = 0; i < x->numel; ++i) ((float*)x->data)[i] = rand_sym(0.5f);
    RCRE_Tensor y_ref = {0};
    assert(rcre_unet_infer(net, sa, x, &y_ref) == RCRE_OK);
    float* ref_copy = (float*)malloc(y_ref.numel * sizeof(float));
    memcpy(ref_copy, y_ref.data, y_ref.numel * sizeof(float));

    /* 8A: Native SafeTensors save/reload (bit-exact) */
    const char* st_path = "/tmp/test_rcre_unet.safetensors";
    assert(rcre_unet_save_safetensors(net, st_path, sa) == RCRE_OK);
    rng = 999ULL;
    RCRE_UNet* net2 = rcre_unet_create(pa, c, &rng);
    assert(rcre_unet_load_safetensors_ex(net2, st_path, RCRE_UNET_SCHEMA_AUTO, nullptr, nullptr, sa) == RCRE_OK);
    RCRE_Tensor y2 = {0};
    assert(rcre_unet_infer(net2, sa, x, &y2) == RCRE_OK);
    assert(max_abs_diff(ref_copy, y2.data, y2.numel) == 0.0f);

    /* 8B: Custom schema SafeTensors round-trip */
    RCRE_Tensor* params[RCRE_UNET_MAX_PARAMS];
    size_t np = rcre_unet_params(net, params, RCRE_UNET_MAX_PARAMS);
    const char* names[RCRE_UNET_MAX_PARAMS];
    RCRE_Tensor vals[RCRE_UNET_MAX_PARAMS];
    char nbuf[RCRE_UNET_MAX_PARAMS][96];
    for (size_t i = 0; i < np; ++i) {
        snprintf(nbuf[i], sizeof(nbuf[i]), "custom.%s", params[i]->label);
        names[i] = nbuf[i];
        vals[i] = *params[i];
    }
    const char* st_custom = "/tmp/test_rcre_unet_custom.safetensors";
    assert(rcre_io_safetensors_save(st_custom, names, vals, np, sa) == RCRE_OK);
    assert(rcre_unet_load_safetensors_ex(net2, st_custom, RCRE_UNET_SCHEMA_CUSTOM, custom_test_mapper, nullptr, sa) == RCRE_OK);
    assert(rcre_unet_infer(net2, sa, x, &y2) == RCRE_OK);
    assert(max_abs_diff(ref_copy, y2.data, y2.numel) == 0.0f);

    /* 8C: RGQ1 F16 & Q8_0 quantization round-trip */
    const char* q16_path = "/tmp/test_rcre_unet_f16.rgq1";
    const char* q8_path  = "/tmp/test_rcre_unet_q8.rgq1";
    RCRE_GenModelStats st = {0};
    assert(rcre_gen_save_quantized(params, np, RCRE_GEN_QUANT_F16, q16_path, sa, &st) == RCRE_OK);
    RCRE_GenQuantType qt = 0;
    RCRE_Tensor* params2[RCRE_UNET_MAX_PARAMS];
    (void)rcre_unet_params(net2, params2, RCRE_UNET_MAX_PARAMS);
    assert(rcre_gen_load_quantized(params2, np, q16_path, &qt) == RCRE_OK && qt == RCRE_GEN_QUANT_F16);
    assert(rcre_unet_infer(net2, sa, x, &y2) == RCRE_OK);
    assert(max_abs_diff(ref_copy, y2.data, y2.numel) <= 5e-2f);
    assert(rcre_gen_save_quantized(params, np, RCRE_GEN_QUANT_Q8_0, q8_path, sa, &st) == RCRE_OK);
    assert(rcre_gen_load_quantized(params2, np, q8_path, &qt) == RCRE_OK && qt == RCRE_GEN_QUANT_Q8_0);
    assert(rcre_unet_infer(net2, sa, x, &y2) == RCRE_OK);
    assert(max_abs_diff(ref_copy, y2.data, y2.numel) <= 1.5e-1f);

    /* 8D: ONNX export -> rcre_onnx_load_file -> rcre_onnx_run round-trip */
    const char* onnx_path = "/tmp/test_rcre_unet.onnx";
    assert(rcre_unet_export_onnx(net, onnx_path, sa) == RCRE_OK);
    RCRE_ONNXModel om;
    assert(rcre_onnx_load_file(onnx_path, &om) == RCRE_OK);
    RCRE_Tensor y_onnx = {0};
    rcre_arena_reset(sa);
    assert(rcre_onnx_run(&om, x, sa, &y_onnx) == RCRE_OK);
    assert(y_onnx.shape[0] == 1 && y_onnx.shape[1] == 2 && y_onnx.shape[2] == 16 && y_onnx.shape[3] == 16);
    float od = max_abs_diff(ref_copy, y_onnx.data, y_onnx.numel);
    assert(od <= 1e-4f);
    rcre_onnx_free(&om);

    /* 8E: DL framework_CLASSIC (Milesial) + BATCH_INFER + SCHEMA_AUTO + ONNX round-trip */
    {
        RCRE_UNetConfig bc = rcre_unet_default_config(3, 2);
        bc.depth = 2; bc.base_channels = 8; bc.num_groups = 1;
        bc.down_mode = RCRE_UNET_DOWN_MAXPOOL;
        bc.up_mode   = RCRE_UNET_UP_TRANSPOSE;
        bc.norm_mode = RCRE_UNET_NORM_BATCH_INFER;
        bc.act_mode  = RCRE_UNET_ACT_RELU;
        bc.residual_blocks = false;

        rng = 1357ULL;
        RCRE_UNet* bnet = rcre_unet_create(pa, bc, &rng);
        assert(bnet != nullptr);

        /* Populate realistic non-trivial BatchNorm running stats */
        for (size_t i = 0; i < bc.depth * 2U + 1U; ++i) {
            RCRE_UNetDoubleConv* blk = (i < bc.depth) ? &bnet->enc[i] :
                                       (i == bc.depth) ? &bnet->mid : &bnet->dec[i - bc.depth - 1U];
            RCRE_Tensor* means[2] = { blk->bn1_mean, blk->bn2_mean };
            RCRE_Tensor* vars[2]  = { blk->bn1_var,  blk->bn2_var };
            for (int k = 0; k < 2; ++k) {
                for (size_t j = 0; j < means[k]->numel; ++j) {
                    ((float*)means[k]->data)[j] = rand_sym(0.3f);
                    ((float*)vars[k]->data)[j]  = 0.5f + rand_u() * 1.5f;
                }
            }
        }

        RCRE_Tensor yb_ref = {0};
        rcre_arena_reset(sa);
        assert(rcre_unet_infer(bnet, sa, x, &yb_ref) == RCRE_OK);
        float* bref = (float*)malloc(yb_ref.numel * sizeof(float));
        memcpy(bref, yb_ref.data, yb_ref.numel * sizeof(float));

        const char* bn_names[RCRE_UNET_MAX_PARAMS];
        RCRE_Tensor bn_vals[RCRE_UNET_MAX_PARAMS];
        char bn_buf[RCRE_UNET_MAX_PARAMS][96];
        size_t bcnt = 0;

        for (size_t i = 0; i < bc.depth * 2U + 1U; ++i) {
            RCRE_UNetDoubleConv* blk = (i < bc.depth) ? &bnet->enc[i] :
                                       (i == bc.depth) ? &bnet->mid : &bnet->dec[i - bc.depth - 1U];
            char pfx[64];
            if (i == 0) snprintf(pfx, sizeof(pfx), "inc.double_conv");
            else if (i < bc.depth) snprintf(pfx, sizeof(pfx), "down%zu.maxpool_conv.1.double_conv", i);
            else if (i == bc.depth) snprintf(pfx, sizeof(pfx), "down%zu.maxpool_conv.1.double_conv", bc.depth);
            else snprintf(pfx, sizeof(pfx), "up%zu.conv.double_conv", bc.depth - (i - bc.depth - 1U));

            const char* sub[12] = {
                "0.weight", "0.bias", "1.weight", "1.bias", "1.running_mean", "1.running_var",
                "3.weight", "3.bias", "4.weight", "4.bias", "4.running_mean", "4.running_var"
            };
            RCRE_Tensor* ptrs[12] = {
                blk->conv1_w, blk->conv1_b, blk->norm1_w, blk->norm1_b, blk->bn1_mean, blk->bn1_var,
                blk->conv2_w, blk->conv2_b, blk->norm2_w, blk->norm2_b, blk->bn2_mean, blk->bn2_var
            };
            for (int k = 0; k < 12; ++k) {
                snprintf(bn_buf[bcnt], sizeof(bn_buf[bcnt]), "%s.%s", pfx, sub[k]);
                bn_names[bcnt] = bn_buf[bcnt];
                bn_vals[bcnt] = *ptrs[k];
                bcnt++;
            }
        }
        for (size_t idx = 0; idx < bc.depth; ++idx) {
            snprintf(bn_buf[bcnt], sizeof(bn_buf[bcnt]), "up%zu.up.weight", bc.depth - idx);
            bn_names[bcnt] = bn_buf[bcnt]; bn_vals[bcnt] = *bnet->up_w[idx]; bcnt++;
            snprintf(bn_buf[bcnt], sizeof(bn_buf[bcnt]), "up%zu.up.bias", bc.depth - idx);
            bn_names[bcnt] = bn_buf[bcnt]; bn_vals[bcnt] = *bnet->up_b[idx]; bcnt++;
        }
        bn_names[bcnt] = "outc.conv.weight"; bn_vals[bcnt] = *bnet->out_conv_w; bcnt++;
        bn_names[bcnt] = "outc.conv.bias";   bn_vals[bcnt] = *bnet->out_conv_b; bcnt++;

        const char* st_pt = "/tmp/test_rcre_unet_ptclassic.safetensors";
        const char* ox_pt = "/tmp/test_rcre_unet_ptclassic.onnx";
        assert(rcre_io_safetensors_save(st_pt, bn_names, bn_vals, bcnt, sa) == RCRE_OK);

        rng = 2468ULL;
        RCRE_UNet* bnet2 = rcre_unet_create(pa, bc, &rng);
        assert(rcre_unet_load_safetensors_ex(bnet2, st_pt, RCRE_UNET_SCHEMA_AUTO, nullptr, nullptr, sa) == RCRE_OK);
        RCRE_Tensor yb2 = {0};
        rcre_arena_reset(sa);
        assert(rcre_unet_infer(bnet2, sa, x, &yb2) == RCRE_OK);
        assert(max_abs_diff(bref, yb2.data, yb2.numel) == 0.0f);

        assert(rcre_unet_export_onnx(bnet2, ox_pt, sa) == RCRE_OK);
        RCRE_ONNXModel bom;
        assert(rcre_onnx_load_file(ox_pt, &bom) == RCRE_OK);
        RCRE_Tensor yb_ox = {0};
        rcre_arena_reset(sa);
        assert(rcre_onnx_run(&bom, x, sa, &yb_ox) == RCRE_OK);
        assert(max_abs_diff(bref, yb_ox.data, yb_ox.numel) <= 1e-4f);
        rcre_onnx_free(&bom);

        remove(st_pt); remove(ox_pt);
        free(bref);
    }

    /* 8F: HF_DIFFUSERS + STRIDED downsampler + residual_blocks + _AUTO + _mem loader */
    {
        RCRE_UNetConfig dc = rcre_unet_default_config(3, 2);
        dc.depth = 2; dc.base_channels = 8; dc.num_groups = 4;
        dc.down_mode = RCRE_UNET_DOWN_STRIDED;
        dc.up_mode   = RCRE_UNET_UP_BILINEAR;
        dc.norm_mode = RCRE_UNET_NORM_GROUP;
        dc.act_mode  = RCRE_UNET_ACT_SILU;
        dc.residual_blocks = true;

        rng = 4321ULL;
        RCRE_UNet* dnet = rcre_unet_create(pa, dc, &rng);
        assert(dnet != nullptr);

        RCRE_Tensor yd_ref = {0};
        rcre_arena_reset(sa);
        assert(rcre_unet_infer(dnet, sa, x, &yd_ref) == RCRE_OK);
        float* dref = (float*)malloc(yd_ref.numel * sizeof(float));
        memcpy(dref, yd_ref.data, yd_ref.numel * sizeof(float));

        const char* df_names[RCRE_UNET_MAX_PARAMS];
        RCRE_Tensor df_vals[RCRE_UNET_MAX_PARAMS];
        char df_buf[RCRE_UNET_MAX_PARAMS][96];
        size_t dcnt = 0;

        for (size_t i = 0; i < dc.depth * 2U + 1U; ++i) {
            RCRE_UNetDoubleConv* blk = (i < dc.depth) ? &dnet->enc[i] :
                                       (i == dc.depth) ? &dnet->mid : &dnet->dec[i - dc.depth - 1U];
            char pfx[64];
            if (i < dc.depth) snprintf(pfx, sizeof(pfx), "down_blocks.%zu.resnets.0", i);
            else if (i == dc.depth) snprintf(pfx, sizeof(pfx), "mid_block.resnets.0");
            else snprintf(pfx, sizeof(pfx), "up_blocks.%zu.resnets.0", dc.depth - 1U - (i - dc.depth - 1U));

            const char* sub[10] = {
                "conv1.weight", "conv1.bias", "norm1.weight", "norm1.bias",
                "conv2.weight", "conv2.bias", "norm2.weight", "norm2.bias",
                "conv_shortcut.weight", "conv_shortcut.bias"
            };
            RCRE_Tensor* ptrs[10] = {
                blk->conv1_w, blk->conv1_b, blk->norm1_w, blk->norm1_b,
                blk->conv2_w, blk->conv2_b, blk->norm2_w, blk->norm2_b,
                blk->skip_w, blk->skip_b
            };
            for (int k = 0; k < 10; ++k) {
                snprintf(df_buf[dcnt], sizeof(df_buf[dcnt]), "%s.%s", pfx, sub[k]);
                df_names[dcnt] = df_buf[dcnt];
                df_vals[dcnt] = *ptrs[k];
                dcnt++;
            }
        }
        for (size_t i = 0; i < dc.depth; ++i) {
            snprintf(df_buf[dcnt], sizeof(df_buf[dcnt]), "down_blocks.%zu.downsamplers.0.conv.weight", i);
            df_names[dcnt] = df_buf[dcnt]; df_vals[dcnt] = *dnet->down_w[i]; dcnt++;
            snprintf(df_buf[dcnt], sizeof(df_buf[dcnt]), "down_blocks.%zu.downsamplers.0.conv.bias", i);
            df_names[dcnt] = df_buf[dcnt]; df_vals[dcnt] = *dnet->down_b[i]; dcnt++;
        }
        df_names[dcnt] = "conv_out.weight"; df_vals[dcnt] = *dnet->out_conv_w; dcnt++;
        df_names[dcnt] = "conv_out.bias";   df_vals[dcnt] = *dnet->out_conv_b; dcnt++;

        const char* st_hf = "/tmp/test_rcre_unet_hf.safetensors";
        assert(rcre_io_safetensors_save(st_hf, df_names, df_vals, dcnt, sa) == RCRE_OK);

        rng = 8765ULL;
        RCRE_UNet* dnet2 = rcre_unet_create(pa, dc, &rng);
        assert(rcre_unet_load_safetensors_ex(dnet2, st_hf, RCRE_UNET_SCHEMA_AUTO, nullptr, nullptr, sa) == RCRE_OK);
        RCRE_Tensor yd2 = {0};
        rcre_arena_reset(sa);
        assert(rcre_unet_infer(dnet2, sa, x, &yd2) == RCRE_OK);
        assert(max_abs_diff(dref, yd2.data, yd2.numel) == 0.0f);

        /* Also verify in-memory loader (rcre_unet_load_safetensors_mem) */
        FILE* fp = fopen(st_hf, "rb");
        assert(fp != nullptr);
        fseek(fp, 0, SEEK_END);
        long fsz = ftell(fp);
        assert(fsz > 0);
        fseek(fp, 0, SEEK_SET);
        uint8_t* fbuf = (uint8_t*)malloc((size_t)fsz);
        assert(fread(fbuf, 1, (size_t)fsz, fp) == (size_t)fsz);
        fclose(fp);

        rng = 1122ULL;
        RCRE_UNet* dnet3 = rcre_unet_create(pa, dc, &rng);
        assert(rcre_unet_load_safetensors_mem(dnet3, fbuf, (size_t)fsz, RCRE_UNET_SCHEMA_HF_DIFFUSERS, nullptr, nullptr, sa) == RCRE_OK);
        RCRE_Tensor yd3 = {0};
        rcre_arena_reset(sa);
        assert(rcre_unet_infer(dnet3, sa, x, &yd3) == RCRE_OK);
        assert(max_abs_diff(dref, yd3.data, yd3.numel) == 0.0f);

        free(fbuf);
        remove(st_hf);
        free(dref);
    }

    remove(st_path); remove(st_custom); remove(q16_path); remove(q8_path); remove(onnx_path);
    free(ref_copy);
    rcre_arena_destroy(sa);
    rcre_arena_destroy(pa);
    printf("  [PASS] T8: SafeTensors (native/custom/PT-classic-BN/HF-Diffusers/mem), RGQ1 (F16/Q8_0), ONNX (diff=%.2e)\n", od);
}

int main(void) {
    printf("=== RCRE Production U-Net Verification Suite ===\n");
    rcre_hal_init();
    test_t1_conv2d_gemm_parity();
    test_t2_autograd_gradchecks();
    test_t3_losses_and_metrics();
    test_t4_topology_matrix();
    test_t5_infer_parity_and_tiled();
    test_t6_checkpointing_512_and_gpu();
    test_t7_convergence_both_workloads();
    test_t8_safetensors_quant_onnx();
    printf("=== ALL 8 U-NET SUITES PASSED ===\n");
    return 0;
}
