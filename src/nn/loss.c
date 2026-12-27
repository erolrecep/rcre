/**
 * @file loss.c
 * @brief Numerical and autograd loss functions: MSE, BCE, Cross-Entropy, and KL Divergence.
 *
 * Part of RCRE Unified Engine.
 *
 * Gradient contract (v0.2.2): analytic gradients are written to
 * `grad_out->grad` ONLY. The legacy dual write into `grad_out->data` has
 * been retired: `.data` is the forward-pass buffer and must never be
 * clobbered by a loss function. When `grad_out->grad == NULL` (borrowed
 * core view), only the scalar loss value is computed.
 */

#include "rcre_autograd.h"
#include <math.h>
#include <string.h>
#include <stdio.h>

static bool loss_is_f32(const RCRE_Tensor* t) {
    return t != nullptr && t->data != nullptr && t->dtype == RCRE_DTYPE_F32;
}

float rcre_loss_mse(const RCRE_Tensor* preds, const RCRE_Tensor* targets, RCRE_Tensor* grad_out) {
    if (!loss_is_f32(preds) || !loss_is_f32(targets) ||
        preds->numel != targets->numel || preds->numel == 0) return 0.0f;

    const float* pd = rcre_tensor_f32_data(preds);
    const float* td = rcre_tensor_f32_data(targets);
    float* g = (grad_out != nullptr) ? grad_out->grad : nullptr;

    size_t n = preds->numel;
    float sum_sq = 0.0f;
    float scale = 2.0f / (float)n;

    for (size_t i = 0; i < n; ++i) {
        float diff = pd[i] - td[i];
        sum_sq += diff * diff;
        if (g != nullptr) g[i] = diff * scale;
    }
    return sum_sq / (float)n;
}

float rcre_loss_bce(const RCRE_Tensor* preds, const RCRE_Tensor* targets, RCRE_Tensor* grad_out) {
    if (!loss_is_f32(preds) || !loss_is_f32(targets) ||
        preds->numel != targets->numel || preds->numel == 0) return 0.0f;

    const float* pd = rcre_tensor_f32_data(preds);
    const float* td = rcre_tensor_f32_data(targets);
    float* g = (grad_out != nullptr) ? grad_out->grad : nullptr;

    size_t n = preds->numel;
    float total_loss = 0.0f;
    const float eps = 1e-12f;

    for (size_t i = 0; i < n; ++i) {
        float p = pd[i];
        if (p < eps) p = eps;
        if (p > 1.0f - eps) p = 1.0f - eps;
        float y = td[i];

        total_loss -= (y * logf(p) + (1.0f - y) * logf(1.0f - p));
        if (g != nullptr) g[i] = ((p - y) / (p * (1.0f - p))) / (float)n;
    }
    return total_loss / (float)n;
}

float rcre_loss_cross_entropy_logits(const RCRE_Tensor* logits, const size_t* targets, size_t batch_size, size_t num_classes, RCRE_Tensor* grad_out) {
    if (!loss_is_f32(logits) || !targets || batch_size == 0 || num_classes == 0) return 0.0f;

    const float* ld = rcre_tensor_f32_data(logits);
    float* g = (grad_out != nullptr) ? grad_out->grad : nullptr;

    float total_loss = 0.0f;
#if defined(RCRE_DEBUG)
    int warned_oob = 0;
#endif

    for (size_t b = 0; b < batch_size; ++b) {
        const float* row = ld + b * num_classes;
        float max_val = row[0];
        for (size_t c = 1; c < num_classes; ++c) {
            if (row[c] > max_val) max_val = row[c];
        }

        float sum_exp = 0.0f;
        for (size_t c = 0; c < num_classes; ++c) {
            sum_exp += expf(row[c] - max_val);
        }

        /* Out-of-range labels: clamp (keeps training alive) and report once
         * per call under RCRE_DEBUG. Validate with rcre_data_validate_labels(). */
        size_t target_cls = targets[b];
        if (target_cls >= num_classes) {
            target_cls = num_classes - 1;
#if defined(RCRE_DEBUG)
            if (!warned_oob) {
                fprintf(stderr,
                        "[rcre] WARNING: rcre_loss_cross_entropy_logits: target[%zu]=%zu is out of "
                        "range [0,%zu); clamping. Validate labels before training.\n",
                        b, targets[b], num_classes);
                warned_oob = 1;
            }
#endif
        }

        float log_p = (row[target_cls] - max_val) - logf(sum_exp + 1e-12f);
        total_loss -= log_p;

        if (g != nullptr) {
            for (size_t c = 0; c < num_classes; ++c) {
                float prob = expf(row[c] - max_val) / (sum_exp + 1e-12f);
                g[b * num_classes + c] = (c == target_cls) ? (prob - 1.0f) / (float)batch_size : prob / (float)batch_size;
            }
        }
    }

    return total_loss / (float)batch_size;
}

float rcre_loss_kl_divergence(const RCRE_Tensor* mu, const RCRE_Tensor* logvar, RCRE_Tensor* grad_mu, RCRE_Tensor* grad_logvar) {
    if (!loss_is_f32(mu) || !loss_is_f32(logvar) ||
        mu->numel != logvar->numel || mu->numel == 0) return 0.0f;

    const float* md = rcre_tensor_f32_data(mu);
    const float* ldv = rcre_tensor_f32_data(logvar);
    float* gm = (grad_mu != nullptr) ? grad_mu->grad : nullptr;
    float* glv = (grad_logvar != nullptr) ? grad_logvar->grad : nullptr;

    size_t n = mu->numel;
    float kl_sum = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        float m = md[i];
        float lv = ldv[i];
        float var = expf(lv);

        /* KL = -0.5 * sum(1 + log(var) - mu^2 - var) */
        kl_sum += -0.5f * (1.0f + lv - m * m - var);

        if (gm != nullptr) gm[i] = m / (float)n;
        if (glv != nullptr) glv[i] = 0.5f * (var - 1.0f) / (float)n;
    }
    return kl_sum / (float)n;
}

float rcre_loss_kl_divergence_add(const RCRE_Tensor* mu, const RCRE_Tensor* logvar,
                                  float beta, RCRE_Tensor* grad_mu, RCRE_Tensor* grad_logvar) {
    if (!loss_is_f32(mu) || !loss_is_f32(logvar) ||
        mu->numel != logvar->numel || mu->numel == 0) return 0.0f;

    const float* md  = rcre_tensor_f32_data(mu);
    const float* ldv = rcre_tensor_f32_data(logvar);
    float* gm  = (grad_mu != nullptr) ? grad_mu->grad : nullptr;
    float* glv = (grad_logvar != nullptr) ? grad_logvar->grad : nullptr;

    size_t n = mu->numel;
    float inv_n = 1.0f / (float)n;
    float kl_sum = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        float m = md[i];
        float raw_lv = ldv[i];
        float lv = raw_lv;
        if (lv < -20.0f) lv = -20.0f;
        if (lv >  20.0f) lv =  20.0f;
        float var = expf(lv);

        kl_sum += -0.5f * (1.0f + lv - m * m - var);

        if (gm != nullptr)  gm[i]  += beta * m * inv_n;
        if (glv != nullptr && raw_lv > -20.0f && raw_lv < 20.0f) {
            glv[i] += beta * 0.5f * (var - 1.0f) * inv_n;
        }
    }
    return kl_sum * inv_n;
}

int rcre_data_validate_labels(const size_t* targets, size_t n, size_t num_classes) {
    if (!targets) return -1;
    for (size_t i = 0; i < n; ++i) {
        if (targets[i] >= num_classes) return (int)i;
    }
    return -1;
}

/* ========================================================================= */
/* Segmentation & Image Restoration Losses + Metrics                         */
/* ========================================================================= */

float rcre_loss_bce_with_logits(const RCRE_Tensor* logits, const RCRE_Tensor* targets,
                                float pos_weight, RCRE_Tensor* grad_out) {
    if (!loss_is_f32(logits) || !loss_is_f32(targets) ||
        logits->numel != targets->numel || logits->numel == 0) {
        return 0.0f;
    }

    const float* zd = rcre_tensor_f32_data(logits);
    const float* yd = rcre_tensor_f32_data(targets);
    float* g = (grad_out != nullptr) ? grad_out->grad : nullptr;

    const size_t n = logits->numel;
    const float wp = (pos_weight > 0.0f) ? pos_weight : 1.0f;
    const float inv_n = 1.0f / (float)n;
    double loss_sum = 0.0;

    for (size_t i = 0; i < n; ++i) {
        float z = zd[i];
        float y = yd[i];
        float max_val = (z < 0.0f) ? -z : 0.0f;
        float log_weight = 1.0f + (wp - 1.0f) * y;
        float abs_z = fabsf(z);
        float term = (1.0f - y) * z + log_weight * (logf(1.0f + expf(-abs_z)) + max_val);
        loss_sum += (double)term;

        if (g != nullptr) {
            float p = (z >= 0.0f) ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));
            g[i] = (log_weight * p - wp * y) * inv_n;
        }
    }
    return (float)(loss_sum * (double)inv_n);
}

float rcre_loss_spatial_ce_logits(const RCRE_Tensor* logits, const size_t* masks,
                                  const float* class_weights, size_t ignore_index,
                                  RCRE_Tensor* grad_out) {
    if (!loss_is_f32(logits) || logits->ndim != 4 || !masks) return 0.0f;

    const size_t N = logits->shape[0];
    const size_t C = logits->shape[1];
    const size_t H = logits->shape[2];
    const size_t W = logits->shape[3];
    if (N == 0 || C == 0 || H == 0 || W == 0) return 0.0f;

    const size_t HW = H * W;
    const float* ld = rcre_tensor_f32_data(logits);
    float* g = (grad_out != nullptr) ? grad_out->grad : nullptr;
    if (g != nullptr) {
        memset(g, 0, logits->numel * sizeof(float));
    }

    double total_weight = 0.0;
    for (size_t n = 0; n < N; ++n) {
        const size_t* m_n = masks + n * HW;
        for (size_t p = 0; p < HW; ++p) {
            size_t cls = m_n[p];
            if (ignore_index != RCRE_NPOS && cls == ignore_index) continue;
            if (cls >= C) cls = C - 1U;
            total_weight += class_weights ? (double)class_weights[cls] : 1.0;
        }
    }
    if (total_weight <= 0.0) return 0.0f;

    const double inv_tw = 1.0 / total_weight;
    double loss_sum = 0.0;

    for (size_t n = 0; n < N; ++n) {
        const float* l_n = ld + n * C * HW;
        const size_t* m_n = masks + n * HW;
        float* g_n = g ? (g + n * C * HW) : nullptr;
        for (size_t p = 0; p < HW; ++p) {
            size_t cls = m_n[p];
            if (ignore_index != RCRE_NPOS && cls == ignore_index) continue;
            if (cls >= C) cls = C - 1U;
            double w = class_weights ? (double)class_weights[cls] : 1.0;

            float max_v = l_n[p];
            for (size_t c = 1; c < C; ++c) {
                float v = l_n[c * HW + p];
                if (v > max_v) max_v = v;
            }
            double sum_exp = 0.0;
            for (size_t c = 0; c < C; ++c) {
                sum_exp += exp((double)l_n[c * HW + p] - (double)max_v);
            }
            double log_p = ((double)l_n[cls * HW + p] - (double)max_v) - log(sum_exp);
            loss_sum -= w * log_p;

            if (g_n != nullptr) {
                double scale = w * inv_tw;
                for (size_t c = 0; c < C; ++c) {
                    double prob = exp((double)l_n[c * HW + p] - (double)max_v) / sum_exp;
                    double d = (c == cls) ? (prob - 1.0) : prob;
                    g_n[c * HW + p] = (float)(d * scale);
                }
            }
        }
    }
    return (float)(loss_sum * inv_tw);
}

float rcre_loss_soft_dice_weighted(const RCRE_Tensor* logits, const RCRE_Tensor* targets,
                                   float smooth, bool binary_mode,
                                   float loss_weight, bool accumulate_grad,
                                   RCRE_Tensor* grad_out) {
    if (!loss_is_f32(logits) || !loss_is_f32(targets) ||
        logits->ndim != 4 || targets->ndim != 4 ||
        logits->numel != targets->numel || logits->numel == 0) {
        return 0.0f;
    }
    const float s = (smooth > 0.0f) ? smooth : 1.0f;
    const float* zd = rcre_tensor_f32_data(logits);
    const float* yd = rcre_tensor_f32_data(targets);
    float* g = (grad_out != nullptr) ? grad_out->grad : nullptr;

    const size_t N = logits->shape[0];
    const size_t C = logits->shape[1];
    const size_t H = logits->shape[2];
    const size_t W = logits->shape[3];
    const size_t HW = H * W;

    if (binary_mode) {
        const size_t total = logits->numel;
        double inter = 0.0;
        double psum = 0.0;
        double ysum = 0.0;
        for (size_t i = 0; i < total; ++i) {
            float z = zd[i];
            float p = (z >= 0.0f) ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));
            float y = yd[i];
            inter += (double)p * (double)y;
            psum += (double)p;
            ysum += (double)y;
        }
        double num = 2.0 * inter + (double)s;
        double den = psum + ysum + (double)s;
        double loss = 1.0 - (num / den);

        if (g != nullptr) {
            double inv_den2 = 1.0 / (den * den);
            for (size_t i = 0; i < total; ++i) {
                float z = zd[i];
                double p = (z >= 0.0f) ? (1.0 / (1.0 + exp(-(double)z))) : (exp((double)z) / (1.0 + exp((double)z)));
                double y = (double)yd[i];
                double dL_dp = -(2.0 * y * den - num) * inv_den2;
                double dL_dz = dL_dp * p * (1.0 - p) * (double)loss_weight;
                if (accumulate_grad) g[i] += (float)dL_dz;
                else                 g[i]  = (float)dL_dz;
            }
        }
        return (float)loss;
    }

    /* Multi-class mode: softmax across channel axis C, mean Soft Dice over C */
    if (g != nullptr && !accumulate_grad) {
        memset(g, 0, logits->numel * sizeof(float));
    }

    double inter[256];
    double psum[256];
    double ysum[256];
    double* inter_p = inter;
    double* psum_p = psum;
    double* ysum_p = ysum;
    bool heap_stats = (C > 256);
    if (heap_stats) {
        /* Fallback only for unusually large class counts (>256) */
        return 0.0f;
    }
    memset(inter_p, 0, C * sizeof(double));
    memset(psum_p, 0, C * sizeof(double));
    memset(ysum_p, 0, C * sizeof(double));

    for (size_t n = 0; n < N; ++n) {
        const float* z_n = zd + n * C * HW;
        const float* y_n = yd + n * C * HW;
        for (size_t px = 0; px < HW; ++px) {
            float max_v = z_n[px];
            for (size_t c = 1; c < C; ++c) {
                float v = z_n[c * HW + px];
                if (v > max_v) max_v = v;
            }
            double sum_exp = 0.0;
            for (size_t c = 0; c < C; ++c) {
                sum_exp += exp((double)z_n[c * HW + px] - (double)max_v);
            }
            for (size_t c = 0; c < C; ++c) {
                double p = exp((double)z_n[c * HW + px] - (double)max_v) / sum_exp;
                double y = (double)y_n[c * HW + px];
                inter_p[c] += p * y;
                psum_p[c] += p;
                ysum_p[c] += y;
            }
        }
    }

    double loss_sum = 0.0;
    double num_arr[256], den_arr[256];
    for (size_t c = 0; c < C; ++c) {
        num_arr[c] = 2.0 * inter_p[c] + (double)s;
        den_arr[c] = psum_p[c] + ysum_p[c] + (double)s;
        loss_sum += 1.0 - (num_arr[c] / den_arr[c]);
    }
    double loss = loss_sum / (double)C;

    if (g != nullptr) {
        double inv_C = (double)loss_weight / (double)C;
        double prob_buf[256];
        double dp_buf[256];
        for (size_t n = 0; n < N; ++n) {
            const float* z_n = zd + n * C * HW;
            const float* y_n = yd + n * C * HW;
            float* g_n = g + n * C * HW;
            for (size_t px = 0; px < HW; ++px) {
                float max_v = z_n[px];
                for (size_t c = 1; c < C; ++c) {
                    float v = z_n[c * HW + px];
                    if (v > max_v) max_v = v;
                }
                double sum_exp = 0.0;
                for (size_t c = 0; c < C; ++c) {
                    double e = exp((double)z_n[c * HW + px] - (double)max_v);
                    prob_buf[c] = e;
                    sum_exp += e;
                }
                double dot_pg = 0.0;
                for (size_t c = 0; c < C; ++c) {
                    double p = prob_buf[c] / sum_exp;
                    prob_buf[c] = p;
                    double y = (double)y_n[c * HW + px];
                    double d = den_arr[c];
                    double dL_dp = -(2.0 * y * d - num_arr[c]) / (d * d);
                    dp_buf[c] = dL_dp;
                    dot_pg += p * dL_dp;
                }
                for (size_t c = 0; c < C; ++c) {
                    double dL_dz = prob_buf[c] * (dp_buf[c] - dot_pg) * inv_C;
                    if (accumulate_grad) g_n[c * HW + px] += (float)dL_dz;
                    else                 g_n[c * HW + px]  = (float)dL_dz;
                }
            }
        }
    }
    return (float)loss;
}

float rcre_loss_soft_dice(const RCRE_Tensor* logits, const RCRE_Tensor* targets,
                          float smooth, bool binary_mode, bool accumulate_grad,
                          RCRE_Tensor* grad_out) {
    return rcre_loss_soft_dice_weighted(logits, targets, smooth, binary_mode,
                                        1.0f, accumulate_grad, grad_out);
}

float rcre_loss_l1(const RCRE_Tensor* preds, const RCRE_Tensor* targets, RCRE_Tensor* grad_out) {
    if (!loss_is_f32(preds) || !loss_is_f32(targets) ||
        preds->numel != targets->numel || preds->numel == 0) {
        return 0.0f;
    }
    const float* pd = rcre_tensor_f32_data(preds);
    const float* td = rcre_tensor_f32_data(targets);
    float* g = (grad_out != nullptr) ? grad_out->grad : nullptr;
    size_t n = preds->numel;
    float inv_n = 1.0f / (float)n;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float diff = pd[i] - td[i];
        sum += (double)fabsf(diff);
        if (g != nullptr) {
            g[i] = (diff > 0.0f) ? inv_n : ((diff < 0.0f) ? -inv_n : 0.0f);
        }
    }
    return (float)(sum * (double)inv_n);
}

float rcre_loss_charbonnier(const RCRE_Tensor* preds, const RCRE_Tensor* targets,
                            float eps, RCRE_Tensor* grad_out) {
    if (!loss_is_f32(preds) || !loss_is_f32(targets) ||
        preds->numel != targets->numel || preds->numel == 0) {
        return 0.0f;
    }
    const float e = (eps > 0.0f) ? eps : 1e-3f;
    const float e2 = e * e;
    const float* pd = rcre_tensor_f32_data(preds);
    const float* td = rcre_tensor_f32_data(targets);
    float* g = (grad_out != nullptr) ? grad_out->grad : nullptr;
    size_t n = preds->numel;
    float inv_n = 1.0f / (float)n;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float diff = pd[i] - td[i];
        float r = sqrtf(diff * diff + e2);
        sum += (double)r;
        if (g != nullptr) g[i] = (diff / r) * inv_n;
    }
    return (float)(sum * (double)inv_n);
}

RCRE_NODISCARD int rcre_seg_logits_to_mask(
    const RCRE_Tensor* logits, float binary_thresh, size_t* out_mask) {
    if (!loss_is_f32(logits) || logits->ndim != 4 || !out_mask) {
        return RCRE_ERR_INVALID_ARG;
    }
    const size_t N = logits->shape[0];
    const size_t C = logits->shape[1];
    const size_t H = logits->shape[2];
    const size_t W = logits->shape[3];
    const size_t HW = H * W;
    const float* ld = rcre_tensor_f32_data(logits);

    if (C == 1) {
        for (size_t i = 0; i < N * HW; ++i) {
            float z = ld[i];
            float p = (z >= 0.0f) ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));
            out_mask[i] = (p >= binary_thresh) ? 1U : 0U;
        }
        return RCRE_OK;
    }

    for (size_t n = 0; n < N; ++n) {
        const float* l_n = ld + n * C * HW;
        size_t* m_n = out_mask + n * HW;
        for (size_t px = 0; px < HW; ++px) {
            size_t best_c = 0;
            float best_v = l_n[px];
            for (size_t c = 1; c < C; ++c) {
                float v = l_n[c * HW + px];
                if (v > best_v) {
                    best_v = v;
                    best_c = c;
                }
            }
            m_n[px] = best_c;
        }
    }
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_metric_seg_eval(
    const size_t* pred_masks, const size_t* target_masks,
    size_t num_pixels, size_t num_classes, size_t ignore_index,
    float* out_class_iou, float* out_class_dice,
    RCRE_SegMetrics* out_summary) {
    if (!pred_masks || !target_masks || num_classes == 0 || num_classes > 256) {
        return RCRE_ERR_INVALID_ARG;
    }
    size_t tp[256] = {0};
    size_t fp[256] = {0};
    size_t fn[256] = {0};
    size_t valid = 0;
    size_t correct = 0;

    for (size_t i = 0; i < num_pixels; ++i) {
        size_t t = target_masks[i];
        if (ignore_index != RCRE_NPOS && t == ignore_index) continue;
        size_t p = pred_masks[i];
        if (t >= num_classes || p >= num_classes) continue;
        valid++;
        if (p == t) {
            tp[t]++;
            correct++;
        } else {
            fp[p]++;
            fn[t]++;
        }
    }

    double iou_sum = 0.0;
    double dice_sum = 0.0;
    size_t active_classes = 0;
    for (size_t c = 0; c < num_classes; ++c) {
        size_t uni = tp[c] + fp[c] + fn[c];
        size_t den_d = 2U * tp[c] + fp[c] + fn[c];
        float iou = (uni > 0) ? ((float)tp[c] / (float)uni) : 1.0f;
        float dice = (den_d > 0) ? ((float)(2U * tp[c]) / (float)den_d) : 1.0f;
        if (out_class_iou)  out_class_iou[c] = iou;
        if (out_class_dice) out_class_dice[c] = dice;
        if (uni > 0) {
            iou_sum += (double)iou;
            dice_sum += (double)dice;
            active_classes++;
        }
    }

    if (out_summary) {
        out_summary->mean_iou = (active_classes > 0) ? (float)(iou_sum / (double)active_classes) : 0.0f;
        out_summary->mean_dice = (active_classes > 0) ? (float)(dice_sum / (double)active_classes) : 0.0f;
        out_summary->pixel_acc = (valid > 0) ? ((float)correct / (float)valid) : 0.0f;
        out_summary->valid_pixels = valid;
    }
    return RCRE_OK;
}

/* Scalar Autograd Losses */
RCRE_ScalarVal* rcre_scalar_loss_mse(RCRE_GraphCtx* ctx, RCRE_ScalarVal** preds, const double* targets, size_t count) {
    if (!preds || !targets || count == 0) return nullptr;
    RCRE_ScalarVal* total_loss = rcre_scalar_val_const(ctx, 0.0);
    RCRE_ScalarVal* two = rcre_scalar_val_const(ctx, 2.0);

    for (size_t i = 0; i < count; ++i) {
        RCRE_ScalarVal* t = rcre_scalar_val_const(ctx, targets[i]);
        RCRE_ScalarVal* diff = rcre_scalar_sub(ctx, preds[i], t);
        RCRE_ScalarVal* sq = rcre_scalar_pow(ctx, diff, two);
        total_loss = rcre_scalar_add(ctx, total_loss, sq);
    }
    RCRE_ScalarVal* n_val = rcre_scalar_val_const(ctx, (double)count);
    return rcre_scalar_div(ctx, total_loss, n_val);
}

RCRE_ScalarVal* rcre_scalar_loss_bce(RCRE_GraphCtx* ctx, RCRE_ScalarVal** preds, const double* targets, size_t count) {
    if (!preds || !targets || count == 0) return nullptr;
    RCRE_ScalarVal* total_loss = rcre_scalar_val_const(ctx, 0.0);
    RCRE_ScalarVal* one = rcre_scalar_val_const(ctx, 1.0);

    for (size_t i = 0; i < count; ++i) {
        RCRE_ScalarVal* p = preds[i];
        RCRE_ScalarVal* y = rcre_scalar_val_const(ctx, targets[i]);
        RCRE_ScalarVal* one_minus_y = rcre_scalar_val_const(ctx, 1.0 - targets[i]);

        RCRE_ScalarVal* log_p = rcre_scalar_log(ctx, p);
        RCRE_ScalarVal* one_minus_p = rcre_scalar_sub(ctx, one, p);
        RCRE_ScalarVal* log_one_minus_p = rcre_scalar_log(ctx, one_minus_p);

        RCRE_ScalarVal* term1 = rcre_scalar_mul(ctx, y, log_p);
        RCRE_ScalarVal* term2 = rcre_scalar_mul(ctx, one_minus_y, log_one_minus_p);
        RCRE_ScalarVal* sample_loss = rcre_scalar_neg(ctx, rcre_scalar_add(ctx, term1, term2));

        total_loss = rcre_scalar_add(ctx, total_loss, sample_loss);
    }
    RCRE_ScalarVal* n_val = rcre_scalar_val_const(ctx, (double)count);
    return rcre_scalar_div(ctx, total_loss, n_val);
}

RCRE_ScalarVal* rcre_scalar_loss_svm_max_margin(RCRE_GraphCtx* ctx, RCRE_ScalarVal** preds, const double* targets, size_t count) {
    if (!ctx || !preds || !targets || count == 0) return nullptr;
    RCRE_ScalarVal* total_loss = rcre_scalar_val_const(ctx, 0.0);
    RCRE_ScalarVal* one = rcre_scalar_val_const(ctx, 1.0);

    for (size_t i = 0; i < count; ++i) {
        RCRE_ScalarVal* y_target = rcre_scalar_val_const(ctx, targets[i]);
        RCRE_ScalarVal* score = preds[i];
        RCRE_ScalarVal* y_score = rcre_scalar_mul(ctx, y_target, score);
        RCRE_ScalarVal* diff = rcre_scalar_sub(ctx, one, y_score);
        RCRE_ScalarVal* margin = rcre_scalar_relu(ctx, diff);
        total_loss = rcre_scalar_add(ctx, total_loss, margin);
    }
    RCRE_ScalarVal* n_val = rcre_scalar_val_const(ctx, (double)count);
    return rcre_scalar_div(ctx, total_loss, n_val);
}
