/**
 * @file flux_ops.c
 * @brief High-Performance Inference Kernels for RCRE FLUX.1-schnell Engine.
 */

#include "flux_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const RCRE_GGUFTensorInfo* flux_require_tensor(const RCRE_GGUFFile* g, const char* name) {
    if (!g || !name) return nullptr;
    const RCRE_GGUFTensorInfo* ti = rcre_gguf_find_tensor(g, name);
    if (!ti) {
        fprintf(stderr, "[RCRE FLUX] Missing GGUF tensor: %s\n", name);
    }
    return ti;
}

static size_t ti_numel(const RCRE_GGUFTensorInfo* ti) {
    size_t n = 1;
    for (uint32_t i = 0; i < ti->n_dims; ++i) n *= (size_t)ti->dims[i];
    return n;
}

static void dequant_any_f32(RCRE_GGMLType t, const void* src, float* dst, size_t n) {
    if (t == RCRE_GGML_TYPE_F32)       memcpy(dst, src, n * sizeof(float));
    else if (t == RCRE_GGML_TYPE_F16)  rcre_f16_to_f32(src, dst, n);
    else if (t == RCRE_GGML_TYPE_BF16) rcre_bf16_to_f32(src, dst, n);
    else if (t == RCRE_GGML_TYPE_Q4_0) rcre_dequantize_q4_0(src, dst, n);
    else if (t == RCRE_GGML_TYPE_Q8_0) rcre_dequantize_q8_0(src, dst, n);
    else memset(dst, 0, n * sizeof(float));
}

float* flux_dequant_tensor_f32(const RCRE_GGUFFile* g, const char* name, size_t* out_numel) {
    const RCRE_GGUFTensorInfo* ti = flux_require_tensor(g, name);
    if (!ti) return nullptr;
    const void* raw = rcre_gguf_tensor_data(g, ti);
    if (!raw) return nullptr;
    size_t n = ti_numel(ti);
    float* out = (float*)malloc(n * sizeof(float));
    if (!out) return nullptr;
    dequant_any_f32(ti->type, raw, out, n);
    if (out_numel) *out_numel = n;
    return out;
}

void flux_dequant_row_f32(const RCRE_GGUFFile* g, const RCRE_GGUFTensorInfo* ti, size_t row, float* dst) {
    size_t cols = (size_t)ti->dims[0];
    const uint8_t* base = (const uint8_t*)rcre_gguf_tensor_data(g, ti);
    if (!base) return;

    size_t row_bytes = 0;
    switch (ti->type) {
        case RCRE_GGML_TYPE_F32:  row_bytes = cols * 4U; break;
        case RCRE_GGML_TYPE_F16:
        case RCRE_GGML_TYPE_BF16: row_bytes = cols * 2U; break;
        case RCRE_GGML_TYPE_Q4_0: row_bytes = (cols / 32U) * sizeof(RCRE_BlockQ4_0); break;
        case RCRE_GGML_TYPE_Q8_0: row_bytes = (cols / 32U) * sizeof(RCRE_BlockQ8_0); break;
        default: return;
    }
    dequant_any_f32(ti->type, base + row * row_bytes, dst, cols);
}

int flux_linear_gguf(
    const RCRE_GGUFFile* g,
    const char* w_name,
    const char* b_name,
    const float* X,
    size_t M, size_t K, size_t N,
    float* Y)
{
    const RCRE_GGUFTensorInfo* wti = flux_require_tensor(g, w_name);
    if (!wti) return RCRE_ERR_INVALID_ARG;
    if ((size_t)wti->dims[0] != K || (size_t)wti->dims[1] != N) {
        fprintf(stderr, "[RCRE FLUX] Shape mismatch for %s: got (%llu,%llu), expected (%zu,%zu)\n",
                w_name, (unsigned long long)wti->dims[0], (unsigned long long)wti->dims[1], K, N);
        return RCRE_ERR_SHAPE_MISMATCH;
    }
    const void* w_raw = rcre_gguf_tensor_data(g, wti);
    if (!w_raw) return RCRE_ERR_IO;

    float* bias_f32 = nullptr;
    if (b_name) {
        size_t b_n = 0;
        bias_f32 = flux_dequant_tensor_f32(g, b_name, &b_n);
        if (!bias_f32 || b_n != N) {
            free(bias_f32);
            return RCRE_ERR_SHAPE_MISMATCH;
        }
    }

    int rc = rcre_gpu_linear_quant(M, N, K, X, w_raw, (uint32_t)wti->type, bias_f32, Y);
    free(bias_f32);
    return rc;
}

int flux_conv2d_chw_f32(
    const float* in, size_t C_in, size_t H, size_t W,
    const float* weight, const float* bias,
    size_t C_out, size_t ksize,
    float* out)
{
    size_t HW = H * W;
    if (ksize == 1) {
        /* Transpose in [C_in, HW] -> col [HW, C_in], GEMM [HW, C_in] @ W[C_out, C_in]^T -> [HW, C_out], transpose back */
        float* col = (float*)malloc(HW * C_in * sizeof(float));
        float* tmp = (float*)malloc(HW * C_out * sizeof(float));
        if (!col || !tmp) { free(col); free(tmp); return RCRE_ERR_OUT_OF_MEMORY; }
        for (size_t c = 0; c < C_in; ++c) {
            const float* src = in + c * HW;
            for (size_t p = 0; p < HW; ++p) col[p * C_in + c] = src[p];
        }
        int rc = rcre_gpu_linear_quant(HW, C_out, C_in, col, weight, RCRE_GGML_TYPE_F32, bias, tmp);
        if (rc == RCRE_OK) {
            for (size_t c = 0; c < C_out; ++c) {
                float* dst = out + c * HW;
                for (size_t p = 0; p < HW; ++p) dst[p] = tmp[p * C_out + c];
            }
        }
        free(col);
        free(tmp);
        return rc;
    }

    /* 3x3 (pad=1, stride=1) im2col in row-major chunks to keep peak scratch modest even at 512x512 */
    size_t K = C_in * ksize * ksize;
    size_t pad = ksize / 2U;
    size_t chunk_h = (H >= 256) ? 64U : H;
    float* col = (float*)malloc(chunk_h * W * K * sizeof(float));
    float* tmp = (float*)malloc(chunk_h * W * C_out * sizeof(float));
    if (!col || !tmp) { free(col); free(tmp); return RCRE_ERR_OUT_OF_MEMORY; }

    for (size_t y0 = 0; y0 < H; y0 += chunk_h) {
        size_t bh = (y0 + chunk_h <= H) ? chunk_h : (H - y0);
        size_t M = bh * W;
        memset(col, 0, M * K * sizeof(float));

        for (size_t c = 0; c < C_in; ++c) {
            const float* plane = in + c * HW;
            for (size_t ky = 0; ky < ksize; ++ky) {
                for (size_t kx = 0; kx < ksize; ++kx) {
                    size_t col_idx = (c * ksize + ky) * ksize + kx;
                    for (size_t dy = 0; dy < bh; ++dy) {
                        int iy = (int)(y0 + dy) + (int)ky - (int)pad;
                        if (iy < 0 || iy >= (int)H) continue;
                        const float* src_row = plane + (size_t)iy * W;
                        size_t row_base = dy * W;
                        for (size_t x = 0; x < W; ++x) {
                            int ix = (int)x + (int)kx - (int)pad;
                            if (ix >= 0 && ix < (int)W) {
                                col[(row_base + x) * K + col_idx] = src_row[ix];
                            }
                        }
                    }
                }
            }
        }

        int rc = rcre_gpu_linear_quant(M, C_out, K, col, weight, RCRE_GGML_TYPE_F32, bias, tmp);
        if (rc != RCRE_OK) { free(col); free(tmp); return rc; }

        for (size_t co = 0; co < C_out; ++co) {
            float* dst = out + co * HW + y0 * W;
            for (size_t p = 0; p < M; ++p) dst[p] = tmp[p * C_out + co];
        }
    }

    free(col);
    free(tmp);
    return RCRE_OK;
}

void flux_layernorm(float* out, const float* x, const float* weight, const float* bias,
                    size_t rows, size_t cols, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        float* or_ = out + r * cols;
        double mean = 0.0;
        for (size_t c = 0; c < cols; ++c) mean += (double)xr[c];
        mean /= (double)cols;
        double var = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            double d = (double)xr[c] - mean;
            var += d * d;
        }
        var /= (double)cols;
        float inv_std = 1.0f / sqrtf((float)var + eps);
        for (size_t c = 0; c < cols; ++c) {
            float v = (xr[c] - (float)mean) * inv_std;
            if (weight) v *= weight[c];
            if (bias)   v += bias[c];
            or_[c] = v;
        }
    }
}

void flux_rmsnorm(float* out, const float* x, const float* weight,
                  size_t rows, size_t cols, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        float* or_ = out + r * cols;
        double ss = 0.0;
        for (size_t c = 0; c < cols; ++c) ss += (double)xr[c] * (double)xr[c];
        float inv = 1.0f / sqrtf((float)(ss / (double)cols) + eps);
        for (size_t c = 0; c < cols; ++c) {
            float v = xr[c] * inv;
            if (weight) v *= weight[c];
            or_[c] = v;
        }
    }
}

void flux_groupnorm_silu(float* out, const float* x, const float* weight, const float* bias,
                         size_t C, size_t H, size_t W, size_t num_groups, float eps, bool apply_silu) {
    size_t HW = H * W;
    size_t cpg = C / num_groups;
    size_t group_sz = cpg * HW;

    for (size_t g = 0; g < num_groups; ++g) {
        size_t c0 = g * cpg;
        double sum = 0.0;
        for (size_t c = c0; c < c0 + cpg; ++c) {
            const float* xc = x + c * HW;
            for (size_t i = 0; i < HW; ++i) sum += (double)xc[i];
        }
        double mean = sum / (double)group_sz;
        double var = 0.0;
        for (size_t c = c0; c < c0 + cpg; ++c) {
            const float* xc = x + c * HW;
            for (size_t i = 0; i < HW; ++i) {
                double d = (double)xc[i] - mean;
                var += d * d;
            }
        }
        float inv_std = 1.0f / sqrtf((float)(var / (double)group_sz) + eps);

        for (size_t c = c0; c < c0 + cpg; ++c) {
            const float* xc = x + c * HW;
            float* oc = out + c * HW;
            float w = weight ? weight[c] : 1.0f;
            float b = bias ? bias[c] : 0.0f;
            for (size_t i = 0; i < HW; ++i) {
                float v = (xc[i] - (float)mean) * inv_std * w + b;
                if (apply_silu) v = v / (1.0f + expf(-v));
                oc[i] = v;
            }
        }
    }
}

void flux_silu_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

void flux_gelu_tanh_inplace(float* x, size_t n) {
    const float c = 0.7978845608028654f;
    const float k = 0.044715f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(c * (v + k * v * v * v)));
    }
}

void flux_quick_gelu_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-1.702f * v));
    }
}

/* --- Multi-Threaded Flash-Style Attention (online softmax, O(head_dim) per query) --- */

typedef struct {
    float*       out;
    const float* Q;
    const float* K;
    const float* V;
    size_t       L;
    size_t       n_heads;
    size_t       head_dim;
    float        scale;
    bool         causal;
    const float* rel_bias;
} FluxAttnJob;

static void flux_attn_worker(void* arg, size_t task_idx) {
    const FluxAttnJob* j = (const FluxAttnJob*)arg;
    size_t h = task_idx / j->L;
    size_t qi = task_idx % j->L;
    size_t D = j->head_dim;
    size_t C = j->n_heads * D;

    const float* q = j->Q + qi * C + h * D;
    float* o = j->out + qi * C + h * D;
    size_t k_end = j->causal ? (qi + 1U) : j->L;
    const float* rb_row = j->rel_bias ? (j->rel_bias + (h * j->L + qi) * j->L) : nullptr;

    for (size_t d = 0; d < D; ++d) o[d] = 0.0f;

    float m = -1e30f;
    float l_sum = 0.0f;

    for (size_t ki = 0; ki < k_end; ++ki) {
        const float* k = j->K + ki * C + h * D;
        float score = rcre_hal.dot_f32(q, k, D) * j->scale;
        if (rb_row) score += rb_row[ki];

        float m_new = (score > m) ? score : m;
        float exp_old = expf(m - m_new);
        float p = expf(score - m_new);

        l_sum = l_sum * exp_old + p;
        const float* v = j->V + ki * C + h * D;
        for (size_t d = 0; d < D; ++d) {
            o[d] = o[d] * exp_old + p * v[d];
        }
        m = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (size_t d = 0; d < D; ++d) o[d] *= inv_l;
}

void flux_flash_attention(
    float* out,
    const float* Q, const float* K, const float* V,
    size_t L, size_t n_heads, size_t head_dim,
    float scale, bool causal,
    const float* rel_bias,
    RCRE_ThreadPool* pool)
{
    if (!rel_bias && rcre_gpu_flash_attention(out, Q, K, V, L, n_heads, head_dim, scale, causal) == RCRE_OK) {
        return;
    }
    rcre_hal_init();
    FluxAttnJob job = {
        .out = out, .Q = Q, .K = K, .V = V,
        .L = L, .n_heads = n_heads, .head_dim = head_dim,
        .scale = scale, .causal = causal, .rel_bias = rel_bias,
    };
    size_t total_tasks = n_heads * L;
    if (pool && total_tasks >= 16) {
        rcre_threadpool_parallel_for(pool, total_tasks, flux_attn_worker, &job);
    } else {
        for (size_t t = 0; t < total_tasks; ++t) flux_attn_worker(&job, t);
    }
}

void flux_timestep_embedding(float t, float* out, size_t dim) {
    /* Official BFL FLUX: t * 1000.0, [cos(args), sin(args)] */
    size_t half = dim / 2U;
    double log_max = log(10000.0);
    double ts = (double)t * 1000.0;
    for (size_t i = 0; i < half; ++i) {
        double freq = exp(-log_max * (double)i / (double)half);
        double arg = ts * freq;
        out[i]        = (float)cos(arg);
        out[half + i] = (float)sin(arg);
    }
}

void flux_precompute_rope_3d(
    size_t L_txt, size_t ph, size_t pw, float theta,
    float* cos_tab, float* sin_tab)
{
    /* Axes dims: [16, 56, 56] -> pairs [8, 28, 28] = 64 pairs (head_dim = 128) */
    const size_t ax_dim[3]   = { 16, 56, 56 };
    const size_t ax_pairs[3] = {  8, 28, 28 };
    const size_t half = 64;
    size_t L_img = ph * pw;
    size_t L_tot = L_txt + L_img;

    double omega0[8], omega1[28], omega2[28];
    for (size_t j = 0; j < ax_pairs[0]; ++j) omega0[j] = 1.0 / pow((double)theta, (double)(2 * j) / (double)ax_dim[0]);
    for (size_t j = 0; j < ax_pairs[1]; ++j) omega1[j] = 1.0 / pow((double)theta, (double)(2 * j) / (double)ax_dim[1]);
    for (size_t j = 0; j < ax_pairs[2]; ++j) omega2[j] = 1.0 / pow((double)theta, (double)(2 * j) / (double)ax_dim[2]);

    /* Text tokens: pos = (0, 0, 0) -> cos=1, sin=0 */
    for (size_t i = 0; i < L_txt; ++i) {
        float* ct = cos_tab + i * half;
        float* st = sin_tab + i * half;
        for (size_t p = 0; p < half; ++p) {
            ct[p] = 1.0f;
            st[p] = 0.0f;
        }
    }

    /* Image tokens: pos = (0, py, px) */
    for (size_t py = 0; py < ph; ++py) {
        for (size_t px = 0; px < pw; ++px) {
            size_t tok = L_txt + py * pw + px;
            float* ct = cos_tab + tok * half;
            float* st = sin_tab + tok * half;
            size_t p = 0;
            for (size_t j = 0; j < ax_pairs[0]; ++j, ++p) {
                ct[p] = 1.0f;
                st[p] = 0.0f;
            }
            for (size_t j = 0; j < ax_pairs[1]; ++j, ++p) {
                double ang = (double)py * omega1[j];
                ct[p] = (float)cos(ang);
                st[p] = (float)sin(ang);
            }
            for (size_t j = 0; j < ax_pairs[2]; ++j, ++p) {
                double ang = (double)px * omega2[j];
                ct[p] = (float)cos(ang);
                st[p] = (float)sin(ang);
            }
        }
    }
    (void)L_tot;
    (void)omega0;
}

void flux_apply_rope_inplace(
    float* X, size_t L, size_t n_heads, size_t head_dim,
    const float* cos_tab, const float* sin_tab)
{
    size_t half = head_dim / 2U;
    size_t C = n_heads * head_dim;
    for (size_t i = 0; i < L; ++i) {
        const float* ct = cos_tab + i * half;
        const float* st = sin_tab + i * half;
        float* xi = X + i * C;
        for (size_t h = 0; h < n_heads; ++h) {
            float* xh = xi + h * head_dim;
            for (size_t p = 0; p < half; ++p) {
                float x0 = xh[2 * p];
                float x1 = xh[2 * p + 1];
                float c  = ct[p];
                float s  = st[p];
                xh[2 * p]     = x0 * c - x1 * s;
                xh[2 * p + 1] = x0 * s + x1 * c;
            }
        }
    }
}
