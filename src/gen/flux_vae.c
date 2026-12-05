/**
 * @file flux_vae.c
 * @brief Native ISO C23 FLUX 16-Channel AutoencoderKL VAE Decoder from GGUF (ae-f16.gguf).
 */

#include "flux_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int vae_conv_named(
    const RCRE_GGUFFile* g, const char* prefix,
    const float* in, size_t C_in, size_t H, size_t W,
    size_t C_out, size_t ksize, float* out)
{
    char wn[128], bn[128];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.bias", prefix);
    float* w = flux_dequant_tensor_f32(g, wn, nullptr);
    float* b = flux_dequant_tensor_f32(g, bn, nullptr);
    if (!w || !b) { free(w); free(b); return RCRE_ERR_INVALID_ARG; }
    int rc = flux_conv2d_chw_f32(in, C_in, H, W, w, b, C_out, ksize, out);
    free(w); free(b);
    return rc;
}

static int vae_conv_named_s2(
    const RCRE_GGUFFile* g, const char* prefix,
    const float* in, size_t C_in, size_t H, size_t W,
    size_t C_out, float* out)
{
    char wn[128], bn[128];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.bias", prefix);
    float* w = flux_dequant_tensor_f32(g, wn, nullptr);
    float* b = flux_dequant_tensor_f32(g, bn, nullptr);
    if (!w || !b) { free(w); free(b); return RCRE_ERR_INVALID_ARG; }
    int rc = flux_conv2d_chw_s2_f32(in, C_in, H, W, w, b, C_out, out);
    free(w); free(b);
    return rc;
}

static int vae_resblock(
    const RCRE_GGUFFile* g, const char* prefix,
    const float* in, size_t C_in, size_t C_out, size_t H, size_t W,
    float* out)
{
    size_t HW = H * W;
    float* h1 = (float*)malloc(C_in * HW * sizeof(float));
    float* h2 = (float*)malloc(C_out * HW * sizeof(float));
    float* h3 = (float*)malloc(C_out * HW * sizeof(float));
    if (!h1 || !h2 || !h3) { free(h1); free(h2); free(h3); return RCRE_ERR_OUT_OF_MEMORY; }

    char n1[128], n2[128];
    /* norm1 + silu -> conv1 */
    snprintf(n1, sizeof(n1), "%s.norm1.weight", prefix);
    snprintf(n2, sizeof(n2), "%s.norm1.bias", prefix);
    float* nw = flux_dequant_tensor_f32(g, n1, nullptr);
    float* nb = flux_dequant_tensor_f32(g, n2, nullptr);
    if (!nw || !nb) { free(nw); free(nb); free(h1); free(h2); free(h3); return RCRE_ERR_INVALID_ARG; }
    flux_groupnorm_silu(h1, in, nw, nb, C_in, H, W, 32, 1e-6f, true);
    free(nw); free(nb);

    snprintf(n1, sizeof(n1), "%s.conv1", prefix);
    int rc = vae_conv_named(g, n1, h1, C_in, H, W, C_out, 3, h2);
    if (rc != RCRE_OK) { free(h1); free(h2); free(h3); return rc; }

    /* norm2 + silu -> conv2 */
    snprintf(n1, sizeof(n1), "%s.norm2.weight", prefix);
    snprintf(n2, sizeof(n2), "%s.norm2.bias", prefix);
    nw = flux_dequant_tensor_f32(g, n1, nullptr);
    nb = flux_dequant_tensor_f32(g, n2, nullptr);
    if (!nw || !nb) { free(nw); free(nb); free(h1); free(h2); free(h3); return RCRE_ERR_INVALID_ARG; }
    flux_groupnorm_silu(h3, h2, nw, nb, C_out, H, W, 32, 1e-6f, true);
    free(nw); free(nb);

    snprintf(n1, sizeof(n1), "%s.conv2", prefix);
    rc = vae_conv_named(g, n1, h3, C_out, H, W, C_out, 3, h2);
    if (rc != RCRE_OK) { free(h1); free(h2); free(h3); return rc; }

    /* Residual shortcut */
    if (C_in != C_out) {
        snprintf(n1, sizeof(n1), "%s.nin_shortcut", prefix);
        rc = vae_conv_named(g, n1, in, C_in, H, W, C_out, 1, out);
        if (rc != RCRE_OK) { free(h1); free(h2); free(h3); return rc; }
        for (size_t i = 0; i < C_out * HW; ++i) out[i] += h2[i];
    } else {
        for (size_t i = 0; i < C_out * HW; ++i) out[i] = in[i] + h2[i];
    }

    free(h1); free(h2); free(h3);
    return RCRE_OK;
}

static int vae_mid_attn(
    const RCRE_GGUFFile* g, const char* prefix, float* x, size_t C, size_t H, size_t W, RCRE_ThreadPool* pool)
{
    size_t HW = H * W;
    float* h = (float*)malloc(C * HW * sizeof(float));
    float* q = (float*)malloc(C * HW * sizeof(float));
    float* k = (float*)malloc(C * HW * sizeof(float));
    float* v = (float*)malloc(C * HW * sizeof(float));
    float* qt = (float*)malloc(HW * C * sizeof(float));
    float* kt = (float*)malloc(HW * C * sizeof(float));
    float* vt = (float*)malloc(HW * C * sizeof(float));
    float* ot = (float*)malloc(HW * C * sizeof(float));
    if (!h || !q || !k || !v || !qt || !kt || !vt || !ot) {
        free(h); free(q); free(k); free(v); free(qt); free(kt); free(vt); free(ot);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    char nm[160], nm2[160];
    snprintf(nm, sizeof(nm), "%s.norm.weight", prefix);
    snprintf(nm2, sizeof(nm2), "%s.norm.bias", prefix);
    float* nw = flux_dequant_tensor_f32(g, nm, nullptr);
    float* nb = flux_dequant_tensor_f32(g, nm2, nullptr);
    if (!nw || !nb) {
        free(nw); free(nb); free(h); free(q); free(k); free(v); free(qt); free(kt); free(vt); free(ot);
        return RCRE_ERR_INVALID_ARG;
    }
    flux_groupnorm_silu(h, x, nw, nb, C, H, W, 32, 1e-6f, false);
    free(nw); free(nb);

    snprintf(nm, sizeof(nm), "%s.q", prefix);
    int rc = vae_conv_named(g, nm, h, C, H, W, C, 1, q);
    snprintf(nm, sizeof(nm), "%s.k", prefix);
    if (rc == RCRE_OK) rc = vae_conv_named(g, nm, h, C, H, W, C, 1, k);
    snprintf(nm, sizeof(nm), "%s.v", prefix);
    if (rc == RCRE_OK) rc = vae_conv_named(g, nm, h, C, H, W, C, 1, v);

    if (rc == RCRE_OK) {
        /* Transpose [C, HW] -> [HW, C] for Flash Attention (1 head, head_dim = C) */
        for (size_t c = 0; c < C; ++c) {
            for (size_t p = 0; p < HW; ++p) {
                qt[p * C + c] = q[c * HW + p];
                kt[p * C + c] = k[c * HW + p];
                vt[p * C + c] = v[c * HW + p];
            }
        }
        flux_flash_attention(ot, qt, kt, vt, HW, 1, C, 1.0f / sqrtf((float)C), false, nullptr, pool);
        for (size_t c = 0; c < C; ++c) {
            for (size_t p = 0; p < HW; ++p) {
                h[c * HW + p] = ot[p * C + c];
            }
        }
        snprintf(nm, sizeof(nm), "%s.proj_out", prefix);
        rc = vae_conv_named(g, nm, h, C, H, W, C, 1, q);
        if (rc == RCRE_OK) {
            for (size_t i = 0; i < C * HW; ++i) x[i] += q[i];
        }
    }

    free(h); free(q); free(k); free(v); free(qt); free(kt); free(vt); free(ot);
    return rc;
}

static float* vae_upsample2x_nearest(const float* in, size_t C, size_t H, size_t W) {
    size_t H2 = H * 2U, W2 = W * 2U;
    float* out = (float*)malloc(C * H2 * W2 * sizeof(float));
    if (!out) return nullptr;
    for (size_t c = 0; c < C; ++c) {
        const float* src = in + c * H * W;
        float* dst = out + c * H2 * W2;
        for (size_t y = 0; y < H; ++y) {
            const float* sr = src + y * W;
            float* dr0 = dst + (2U * y) * W2;
            float* dr1 = dst + (2U * y + 1U) * W2;
            for (size_t x = 0; x < W; ++x) {
                float v = sr[x];
                dr0[2U * x] = v; dr0[2U * x + 1U] = v;
                dr1[2U * x] = v; dr1[2U * x + 1U] = v;
            }
        }
    }
    return out;
}

int rcre_flux_vae_decode(
    const RCRE_GGUFFile* g,
    const float* z_latent,
    size_t lat_h,
    size_t lat_w,
    RCRE_ThreadPool* pool,
    uint8_t* out_rgb_u8)
{
    if (!g || !z_latent || !out_rgb_u8 || lat_h == 0 || lat_w == 0) return RCRE_ERR_INVALID_ARG;

    /* 1. FLUX official latent unscaling: z = z / 0.3611 + 0.1159 */
    const float scale_factor = 0.3611f;
    const float shift_factor = 0.1159f;
    size_t z_n = 16U * lat_h * lat_w;
    float* z = (float*)malloc(z_n * sizeof(float));
    if (!z) return RCRE_ERR_OUT_OF_MEMORY;
    for (size_t i = 0; i < z_n; ++i) z[i] = z_latent[i] / scale_factor + shift_factor;

    size_t H = lat_h, W = lat_w, C = 512;
    float* cur = (float*)malloc(C * H * W * sizeof(float));
    if (!cur) { free(z); return RCRE_ERR_OUT_OF_MEMORY; }
    int rc = vae_conv_named(g, "decoder.conv_in", z, 16, H, W, C, 3, cur);
    free(z);
    if (rc != RCRE_OK) { free(cur); return rc; }

    /* 2. Mid block: block_1 -> attn_1 -> block_2 */
    float* nxt = (float*)malloc(C * H * W * sizeof(float));
    if (!nxt) { free(cur); return RCRE_ERR_OUT_OF_MEMORY; }
    rc = vae_resblock(g, "decoder.mid.block_1", cur, C, C, H, W, nxt);
    free(cur); cur = nxt;
    if (rc != RCRE_OK) { free(cur); return rc; }

    rc = vae_mid_attn(g, "decoder.mid.attn_1", cur, C, H, W, pool);
    if (rc != RCRE_OK) { free(cur); return rc; }

    nxt = (float*)malloc(C * H * W * sizeof(float));
    if (!nxt) { free(cur); return RCRE_ERR_OUT_OF_MEMORY; }
    rc = vae_resblock(g, "decoder.mid.block_2", cur, C, C, H, W, nxt);
    free(cur); cur = nxt;
    if (rc != RCRE_OK) { free(cur); return rc; }

    /* 3. Upsampling stages: up.3 (512) -> up.2 (512) -> up.1 (256) -> up.0 (128) */
    const size_t stage_out_ch[4] = { 128, 256, 512, 512 };
    char pfx[128];
    for (int s = 3; s >= 0; --s) {
        size_t out_ch = stage_out_ch[s];
        for (int b = 0; b < 3; ++b) {
            snprintf(pfx, sizeof(pfx), "decoder.up.%d.block.%d", s, b);
            nxt = (float*)malloc(out_ch * H * W * sizeof(float));
            if (!nxt) { free(cur); return RCRE_ERR_OUT_OF_MEMORY; }
            rc = vae_resblock(g, pfx, cur, C, out_ch, H, W, nxt);
            free(cur); cur = nxt;
            C = out_ch;
            if (rc != RCRE_OK) { free(cur); return rc; }
        }
        if (s > 0) {
            float* up = vae_upsample2x_nearest(cur, C, H, W);
            free(cur);
            if (!up) return RCRE_ERR_OUT_OF_MEMORY;
            H *= 2U; W *= 2U;
            cur = (float*)malloc(C * H * W * sizeof(float));
            if (!cur) { free(up); return RCRE_ERR_OUT_OF_MEMORY; }
            snprintf(pfx, sizeof(pfx), "decoder.up.%d.upsample.conv", s);
            rc = vae_conv_named(g, pfx, up, C, H, W, C, 3, cur);
            free(up);
            if (rc != RCRE_OK) { free(cur); return rc; }
        }
    }

    /* 4. Final norm_out + SiLU + conv_out -> RGB uint8 [H, W, 3] */
    float* norm_buf = (float*)malloc(C * H * W * sizeof(float));
    float* rgb_f32  = (float*)malloc(3U * H * W * sizeof(float));
    float* nw = flux_dequant_tensor_f32(g, "decoder.norm_out.weight", nullptr);
    float* nb = flux_dequant_tensor_f32(g, "decoder.norm_out.bias", nullptr);
    if (!norm_buf || !rgb_f32 || !nw || !nb) {
        free(cur); free(norm_buf); free(rgb_f32); free(nw); free(nb);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    flux_groupnorm_silu(norm_buf, cur, nw, nb, C, H, W, 32, 1e-6f, true);
    free(cur); free(nw); free(nb);

    rc = vae_conv_named(g, "decoder.conv_out", norm_buf, C, H, W, 3, 3, rgb_f32);
    free(norm_buf);

    if (rc == RCRE_OK) {
        size_t HW = H * W;
        for (size_t i = 0; i < HW; ++i) {
            for (size_t ch = 0; ch < 3; ++ch) {
                float v = (rgb_f32[ch * HW + i] + 1.0f) * 127.5f;
                if (v < 0.0f) v = 0.0f;
                if (v > 255.0f) v = 255.0f;
                out_rgb_u8[i * 3U + ch] = (uint8_t)(v + 0.5f);
            }
        }
    }

    free(rgb_f32);
    return rc;
}

int rcre_flux_vae_encode(
    const RCRE_GGUFFile* g,
    const uint8_t* rgb_u8,
    size_t img_h,
    size_t img_w,
    RCRE_ThreadPool* pool,
    float* out_latent)
{
    if (!g || !rgb_u8 || !out_latent || img_h < 8 || img_w < 8 ||
        (img_h % 8U) != 0 || (img_w % 8U) != 0) {
        return RCRE_ERR_INVALID_ARG;
    }

    size_t H = img_h, W = img_w, HW = H * W;
    float* rgb_f32 = (float*)malloc(3U * HW * sizeof(float));
    if (!rgb_f32) return RCRE_ERR_OUT_OF_MEMORY;
    for (size_t i = 0; i < HW; ++i) {
        for (size_t ch = 0; ch < 3U; ++ch) {
            rgb_f32[ch * HW + i] = (float)rgb_u8[i * 3U + ch] / 127.5f - 1.0f;
        }
    }

    size_t C = 128;
    float* cur = (float*)malloc(C * HW * sizeof(float));
    if (!cur) { free(rgb_f32); return RCRE_ERR_OUT_OF_MEMORY; }
    int rc = vae_conv_named(g, "encoder.conv_in", rgb_f32, 3, H, W, C, 3, cur);
    free(rgb_f32);
    if (rc != RCRE_OK) { free(cur); return rc; }

    /* Downsampling stages: down.0 (128) -> down.1 (256) -> down.2 (512) -> down.3 (512) */
    const size_t stage_out_ch[4] = { 128, 256, 512, 512 };
    char pfx[128];
    for (int s = 0; s < 4; ++s) {
        size_t out_ch = stage_out_ch[s];
        for (int b = 0; b < 2; ++b) {
            snprintf(pfx, sizeof(pfx), "encoder.down.%d.block.%d", s, b);
            float* nxt = (float*)malloc(out_ch * H * W * sizeof(float));
            if (!nxt) { free(cur); return RCRE_ERR_OUT_OF_MEMORY; }
            rc = vae_resblock(g, pfx, cur, C, out_ch, H, W, nxt);
            free(cur); cur = nxt;
            C = out_ch;
            if (rc != RCRE_OK) { free(cur); return rc; }
        }
        if (s < 3) {
            size_t oH = H / 2U, oW = W / 2U;
            float* nxt = (float*)malloc(C * oH * oW * sizeof(float));
            if (!nxt) { free(cur); return RCRE_ERR_OUT_OF_MEMORY; }
            snprintf(pfx, sizeof(pfx), "encoder.down.%d.downsample.conv", s);
            rc = vae_conv_named_s2(g, pfx, cur, C, H, W, C, nxt);
            free(cur); cur = nxt;
            H = oH; W = oW;
            if (rc != RCRE_OK) { free(cur); return rc; }
        }
    }

    /* Mid block: block_1 -> attn_1 -> block_2 */
    float* nxt = (float*)malloc(C * H * W * sizeof(float));
    if (!nxt) { free(cur); return RCRE_ERR_OUT_OF_MEMORY; }
    rc = vae_resblock(g, "encoder.mid.block_1", cur, C, C, H, W, nxt);
    free(cur); cur = nxt;
    if (rc != RCRE_OK) { free(cur); return rc; }

    rc = vae_mid_attn(g, "encoder.mid.attn_1", cur, C, H, W, pool);
    if (rc != RCRE_OK) { free(cur); return rc; }

    nxt = (float*)malloc(C * H * W * sizeof(float));
    if (!nxt) { free(cur); return RCRE_ERR_OUT_OF_MEMORY; }
    rc = vae_resblock(g, "encoder.mid.block_2", cur, C, C, H, W, nxt);
    free(cur); cur = nxt;
    if (rc != RCRE_OK) { free(cur); return rc; }

    /* Final norm_out + SiLU + conv_out (512 -> 32: [mean(16), logvar(16)]) */
    float* norm_buf = (float*)malloc(C * H * W * sizeof(float));
    float* moments  = (float*)malloc(32U * H * W * sizeof(float));
    float* nw = flux_dequant_tensor_f32(g, "encoder.norm_out.weight", nullptr);
    float* nb = flux_dequant_tensor_f32(g, "encoder.norm_out.bias", nullptr);
    if (!norm_buf || !moments || !nw || !nb) {
        free(cur); free(norm_buf); free(moments); free(nw); free(nb);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    flux_groupnorm_silu(norm_buf, cur, nw, nb, C, H, W, 32, 1e-6f, true);
    free(cur); free(nw); free(nb);

    rc = vae_conv_named(g, "encoder.conv_out", norm_buf, C, H, W, 32, 3, moments);
    free(norm_buf);

    if (rc == RCRE_OK) {
        /* Deterministic mean mode + official FLUX scaling: z = (mean - 0.1159) * 0.3611 */
        const float scale_factor = 0.3611f;
        const float shift_factor = 0.1159f;
        size_t z_n = 16U * H * W;
        for (size_t i = 0; i < z_n; ++i) {
            out_latent[i] = (moments[i] - shift_factor) * scale_factor;
        }
    }

    free(moments);
    return rc;
}
