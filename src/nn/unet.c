/**
 * @file unet.c
 * @brief General-Purpose Production U-Net Engine (ISO C23)
 *
 * Implements RCRE_UNet for semantic/medical segmentation and image restoration:
 *   - Configurable depth [2..5], channels, Down/Up/Norm/Act modes
 *   - Zero-grad low-memory ping-pong inference & overlap-tiled inference
 *   - Full-tape & stage-level activation checkpointed training
 *   - Multi-schema Hugging Face / PyTorch .safetensors loader (F32/F16/BF16)
 *   - Standard ONNX Protobuf exporter (onnxruntime-compatible)
 */

#include "rcre_unet.h"
#include "rcre_io.h"
#include "rcre_rng.h"
#include "extras/rcre_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

/* ========================================================================= */
/* 1. Internal Helpers (all static names prefixed with unet_)                */
/* ========================================================================= */

static size_t unet_pick_groups(size_t channels, size_t requested) {
    size_t g = (requested > 0) ? requested : 8U;
    if (g > channels) g = channels;
    while (g > 1U && (channels % g) != 0U) g--;
    return g ? g : 1U;
}

static size_t unet_stage_channels(const RCRE_UNetConfig* cfg, size_t stage_idx) {
    size_t c = cfg->base_channels << stage_idx;
    if (cfg->max_channels > 0 && c > cfg->max_channels) c = cfg->max_channels;
    return c;
}

static const char* unet_fmt_label(RCRE_Arena* arena, const char* fmt,
                                  int idx, const char* suffix) {
    char* buf = (char*)rcre_arena_alloc(arena, 64, 8);
    if (!buf) return nullptr;
    if (idx >= 0) {
        snprintf(buf, 64, fmt, idx, suffix);
    } else {
        snprintf(buf, 64, fmt, suffix);
    }
    return buf;
}

static bool unet_validate_cfg(const RCRE_UNetConfig* cfg) {
    if (!cfg) return false;
    if (cfg->in_channels == 0 || cfg->out_channels == 0 || cfg->base_channels == 0) return false;
    if (cfg->depth < 2U || cfg->depth > RCRE_UNET_MAX_DEPTH) return false;
    if (cfg->global_residual && (cfg->in_channels != cfg->out_channels || !cfg->same_padding)) {
        return false;
    }
    if (cfg->norm_mode == RCRE_UNET_NORM_GROUP) {
        size_t req = (cfg->num_groups > 0) ? cfg->num_groups : unet_pick_groups(cfg->base_channels, 8U);
        if ((cfg->base_channels % req) != 0U) return false;
        for (size_t i = 0; i < cfg->depth; ++i) {
            if ((unet_stage_channels(cfg, i) % req) != 0U) return false;
        }
        if ((unet_stage_channels(cfg, cfg->depth) % req) != 0U) return false;
    }
    return true;
}

static void unet_fill_stage_dims(const RCRE_UNetConfig* cfg, size_t stage_ch[RCRE_UNET_MAX_DEPTH], size_t* mid_ch) {
    for (size_t i = 0; i < cfg->depth; ++i) {
        stage_ch[i] = unet_stage_channels(cfg, i);
    }
    *mid_ch = unet_stage_channels(cfg, cfg->depth);
}

static bool unet_dconv_init(RCRE_Arena* arena, RCRE_UNetDoubleConv* b,
                            const RCRE_UNetConfig* cfg, size_t in_ch, size_t out_ch,
                            const char* fmt, int idx, uint64_t* rng) {
    memset(b, 0, sizeof(*b));
    b->in_ch = in_ch;
    b->out_ch = out_ch;
    b->num_groups = (cfg->norm_mode == RCRE_UNET_NORM_GROUP)
                        ? unet_pick_groups(out_ch, cfg->num_groups ? cfg->num_groups : 8U)
                        : 1U;

    b->conv1_w = rcre_tensor_alloc_4d(arena, out_ch, in_ch, 3, 3);
    b->conv1_b = rcre_tensor_alloc_1d(arena, out_ch);
    b->conv2_w = rcre_tensor_alloc_4d(arena, out_ch, out_ch, 3, 3);
    b->conv2_b = rcre_tensor_alloc_1d(arena, out_ch);
    if (!b->conv1_w || !b->conv1_b || !b->conv2_w || !b->conv2_b) return false;

    rcre_tensor_init_he(b->conv1_w, in_ch * 9U, rng);
    rcre_tensor_init_he(b->conv2_w, out_ch * 9U, rng);
    b->conv1_w->label = unet_fmt_label(arena, fmt, idx, "conv1.weight");
    b->conv1_b->label = unet_fmt_label(arena, fmt, idx, "conv1.bias");
    b->conv2_w->label = unet_fmt_label(arena, fmt, idx, "conv2.weight");
    b->conv2_b->label = unet_fmt_label(arena, fmt, idx, "conv2.bias");

    if (cfg->norm_mode == RCRE_UNET_NORM_GROUP || cfg->norm_mode == RCRE_UNET_NORM_BATCH_INFER) {
        b->norm1_w = rcre_tensor_alloc_1d(arena, out_ch);
        b->norm1_b = rcre_tensor_alloc_1d(arena, out_ch);
        b->norm2_w = rcre_tensor_alloc_1d(arena, out_ch);
        b->norm2_b = rcre_tensor_alloc_1d(arena, out_ch);
        if (!b->norm1_w || !b->norm1_b || !b->norm2_w || !b->norm2_b) return false;
        rcre_tensor_ones(b->norm1_w);
        rcre_tensor_ones(b->norm2_w);
        const char* pfx = (cfg->norm_mode == RCRE_UNET_NORM_GROUP) ? "gn" : "bn";
        b->norm1_w->label = unet_fmt_label(arena, fmt, idx, (pfx[0] == 'g') ? "gn1.weight" : "bn1.weight");
        b->norm1_b->label = unet_fmt_label(arena, fmt, idx, (pfx[0] == 'g') ? "gn1.bias"   : "bn1.bias");
        b->norm2_w->label = unet_fmt_label(arena, fmt, idx, (pfx[0] == 'g') ? "gn2.weight" : "bn2.weight");
        b->norm2_b->label = unet_fmt_label(arena, fmt, idx, (pfx[0] == 'g') ? "gn2.bias"   : "bn2.bias");

        if (cfg->norm_mode == RCRE_UNET_NORM_BATCH_INFER) {
            b->bn1_mean = rcre_tensor_alloc_1d(arena, out_ch);
            b->bn1_var  = rcre_tensor_alloc_1d(arena, out_ch);
            b->bn2_mean = rcre_tensor_alloc_1d(arena, out_ch);
            b->bn2_var  = rcre_tensor_alloc_1d(arena, out_ch);
            if (!b->bn1_mean || !b->bn1_var || !b->bn2_mean || !b->bn2_var) return false;
            rcre_tensor_ones(b->bn1_var);
            rcre_tensor_ones(b->bn2_var);
            b->bn1_mean->label = unet_fmt_label(arena, fmt, idx, "bn1.running_mean");
            b->bn1_var->label  = unet_fmt_label(arena, fmt, idx, "bn1.running_var");
            b->bn2_mean->label = unet_fmt_label(arena, fmt, idx, "bn2.running_mean");
            b->bn2_var->label  = unet_fmt_label(arena, fmt, idx, "bn2.running_var");
        }
    }

    if (cfg->residual_blocks) {
        b->skip_w = rcre_tensor_alloc_4d(arena, out_ch, in_ch, 1, 1);
        b->skip_b = rcre_tensor_alloc_1d(arena, out_ch);
        if (!b->skip_w || !b->skip_b) return false;
        rcre_tensor_init_he(b->skip_w, in_ch, rng);
        b->skip_w->label = unet_fmt_label(arena, fmt, idx, "skip.weight");
        b->skip_b->label = unet_fmt_label(arena, fmt, idx, "skip.bias");
    }
    return true;
}

static size_t unet_dconv_collect(const RCRE_UNetDoubleConv* b, RCRE_Tensor** out, size_t pos, size_t max_p) {
    RCRE_Tensor* list[10] = {
        b->conv1_w, b->conv1_b, b->norm1_w, b->norm1_b,
        b->conv2_w, b->conv2_b, b->norm2_w, b->norm2_b,
        b->skip_w, b->skip_b
    };
    for (size_t i = 0; i < 10U; ++i) {
        if (list[i] != nullptr && pos < max_p) out[pos++] = list[i];
    }
    return pos;
}

/* ========================================================================= */
/* 2. Public Lifecycle & Workspace Sizing                                    */
/* ========================================================================= */

RCRE_UNetConfig rcre_unet_default_config(size_t in_channels, size_t out_channels) {
    RCRE_UNetConfig c = {
        .in_channels     = in_channels,
        .out_channels    = out_channels,
        .depth           = 4U,
        .base_channels   = 32U,
        .max_channels    = 512U,
        .num_groups      = 8U,
        .down_mode       = RCRE_UNET_DOWN_MAXPOOL,
        .up_mode         = RCRE_UNET_UP_BILINEAR,
        .norm_mode       = RCRE_UNET_NORM_GROUP,
        .act_mode        = RCRE_UNET_ACT_SILU,
        .leaky_slope     = 0.01f,
        .residual_blocks = false,
        .global_residual = false,
        .same_padding    = true
    };
    return c;
}

static size_t unet_dconv_param_count(const RCRE_UNetConfig* cfg, size_t in_ch, size_t out_ch) {
    size_t n = 4U; /* conv1 w/b, conv2 w/b */
    if (cfg->norm_mode == RCRE_UNET_NORM_GROUP || cfg->norm_mode == RCRE_UNET_NORM_BATCH_INFER) n += 4U;
    if (cfg->residual_blocks) n += 2U;
    (void)in_ch; (void)out_ch;
    return n;
}

static size_t unet_dconv_param_floats(const RCRE_UNetConfig* cfg, size_t in_ch, size_t out_ch) {
    size_t f = out_ch * in_ch * 9U + out_ch + out_ch * out_ch * 9U + out_ch;
    if (cfg->norm_mode == RCRE_UNET_NORM_GROUP) f += 4U * out_ch;
    else if (cfg->norm_mode == RCRE_UNET_NORM_BATCH_INFER) f += 8U * out_ch;
    if (cfg->residual_blocks) f += out_ch * in_ch + out_ch;
    return f;
}

size_t rcre_unet_param_count(const RCRE_UNetConfig* cfg) {
    if (!unet_validate_cfg(cfg)) return 0;
    size_t total = 0;
    size_t sch[RCRE_UNET_MAX_DEPTH] = {0}, mid_ch = 0;
    unet_fill_stage_dims(cfg, sch, &mid_ch);

    for (size_t i = 0; i < cfg->depth; ++i) {
        size_t ic = (i == 0) ? cfg->in_channels : sch[i - 1];
        total += unet_dconv_param_count(cfg, ic, sch[i]);
        if (cfg->down_mode == RCRE_UNET_DOWN_STRIDED) total += 2U;
    }
    total += unet_dconv_param_count(cfg, sch[cfg->depth - 1], mid_ch);
    for (size_t i = cfg->depth; i > 0; --i) {
        size_t idx = i - 1U;
        size_t prev_c = (i == cfg->depth) ? mid_ch : sch[idx + 1];
        size_t concat_c = (cfg->up_mode == RCRE_UNET_UP_TRANSPOSE) ? (2U * sch[idx]) : (prev_c + sch[idx]);
        if (cfg->up_mode == RCRE_UNET_UP_TRANSPOSE) total += 2U;
        total += unet_dconv_param_count(cfg, concat_c, sch[idx]);
    }
    total += 2U; /* out_conv w/b */
    return total;
}

size_t rcre_unet_workspace_bytes(
    const RCRE_UNetConfig* cfg, size_t batch, size_t height, size_t width,
    RCRE_UNetWorkspaceKind kind) {
    if (!unet_validate_cfg(cfg) || batch == 0 || height == 0 || width == 0) return 0;
    size_t sch[RCRE_UNET_MAX_DEPTH] = {0}, mid_ch = 0;
    unet_fill_stage_dims(cfg, sch, &mid_ch);

    if (kind == RCRE_UNET_WS_PARAMS) {
        size_t floats = 0;
        for (size_t i = 0; i < cfg->depth; ++i) {
            size_t ic = (i == 0) ? cfg->in_channels : sch[i - 1];
            floats += unet_dconv_param_floats(cfg, ic, sch[i]);
            if (cfg->down_mode == RCRE_UNET_DOWN_STRIDED) floats += sch[i] * sch[i] * 9U + sch[i];
        }
        floats += unet_dconv_param_floats(cfg, sch[cfg->depth - 1], mid_ch);
        for (size_t i = cfg->depth; i > 0; --i) {
            size_t idx = i - 1U;
            size_t prev_c = (i == cfg->depth) ? mid_ch : sch[idx + 1];
            size_t concat_c = (cfg->up_mode == RCRE_UNET_UP_TRANSPOSE) ? (2U * sch[idx]) : (prev_c + sch[idx]);
            if (cfg->up_mode == RCRE_UNET_UP_TRANSPOSE) floats += prev_c * sch[idx] * 4U + sch[idx];
            floats += unet_dconv_param_floats(cfg, concat_c, sch[idx]);
        }
        floats += cfg->out_channels * sch[0] + cfg->out_channels;
        /* data + grad + struct/label overhead + 64B alignment headroom */
        return floats * 2U * sizeof(float) + 128U * 1024U;
    }

    size_t skip_bytes = 0;
    size_t max_stage_act = 0;
    size_t full_act_floats = batch * cfg->in_channels * height * width;
    size_t h = height, w = width;

    for (size_t i = 0; i < cfg->depth; ++i) {
        size_t stage_fl = batch * sch[i] * h * w;
        skip_bytes += stage_fl * sizeof(float);
        /* Estimate 8 intermediate tensors inside a DoubleConv block */
        size_t prev_c = (i + 1 < cfg->depth) ? sch[i + 1] : mid_ch;
        size_t dec_in = ((cfg->up_mode == RCRE_UNET_UP_TRANSPOSE) ? 2U * sch[i] : (prev_c + sch[i])) * batch * h * w;
        size_t est = (10U * stage_fl + dec_in) * sizeof(float);
        if (est > max_stage_act) max_stage_act = est;
        full_act_floats += 16U * stage_fl + (dec_in / sizeof(float));
        h = (h + 1U) / 2U;
        w = (w + 1U) / 2U;
    }
    full_act_floats += 10U * batch * mid_ch * h * w;
    full_act_floats += batch * cfg->out_channels * height * width;

    /* Strip-chunked im2col scratch headroom (max 64 rows * width * K) */
    size_t max_c = mid_ch;
    size_t strip_h = (height < 64U) ? height : 64U;
    size_t im2col_bytes = (max_c * 9U) * (strip_h * width) * sizeof(float);
    if (im2col_bytes > 64U * 1024U * 1024U) im2col_bytes = 64U * 1024U * 1024U;

    if (kind == RCRE_UNET_WS_INFER) {
        return skip_bytes + max_stage_act + im2col_bytes + 4U * 1024U * 1024U;
    }
    if (kind == RCRE_UNET_WS_TRAIN_CHECKPOINT) {
        /* Boundaries (no grad) + 2x single largest stage tape (data+grad) + im2col */
        return 3U * skip_bytes + 2U * max_stage_act + im2col_bytes + 8U * 1024U * 1024U;
    }
    /* TRAIN_FULL: data + grad for entire graph */
    return 2U * full_act_floats * sizeof(float) + im2col_bytes + 8U * 1024U * 1024U;
}

RCRE_UNet* rcre_unet_create(RCRE_Arena* persistent_arena, RCRE_UNetConfig cfg, uint64_t* rng) {
    if (!persistent_arena || !rng || !unet_validate_cfg(&cfg)) return nullptr;

    if (cfg.num_groups == 0 && cfg.norm_mode == RCRE_UNET_NORM_GROUP) {
        cfg.num_groups = unet_pick_groups(cfg.base_channels, 8U);
    }
    if (cfg.leaky_slope <= 0.0f) cfg.leaky_slope = 0.01f;

    RCRE_UNet* m = (RCRE_UNet*)rcre_arena_alloc(persistent_arena, sizeof(RCRE_UNet), alignof(RCRE_UNet));
    if (!m) return nullptr;
    memset(m, 0, sizeof(*m));
    m->cfg = cfg;
    unet_fill_stage_dims(&cfg, m->stage_ch, &m->mid_ch);

    for (size_t i = 0; i < cfg.depth; ++i) {
        size_t ic = (i == 0) ? cfg.in_channels : m->stage_ch[i - 1];
        if (!unet_dconv_init(persistent_arena, &m->enc[i], &cfg, ic, m->stage_ch[i],
                             "unet.enc%d.%s", (int)i, rng)) {
            return nullptr;
        }
        if (cfg.down_mode == RCRE_UNET_DOWN_STRIDED) {
            m->down_w[i] = rcre_tensor_alloc_4d(persistent_arena, m->stage_ch[i], m->stage_ch[i], 3, 3);
            m->down_b[i] = rcre_tensor_alloc_1d(persistent_arena, m->stage_ch[i]);
            if (!m->down_w[i] || !m->down_b[i]) return nullptr;
            rcre_tensor_init_he(m->down_w[i], m->stage_ch[i] * 9U, rng);
            m->down_w[i]->label = unet_fmt_label(persistent_arena, "unet.down%d.%s", (int)i, "weight");
            m->down_b[i]->label = unet_fmt_label(persistent_arena, "unet.down%d.%s", (int)i, "bias");
        }
    }

    if (!unet_dconv_init(persistent_arena, &m->mid, &cfg,
                         m->stage_ch[cfg.depth - 1], m->mid_ch,
                         "unet.mid.%s", -1, rng)) {
        return nullptr;
    }

    for (size_t i = cfg.depth; i > 0; --i) {
        size_t idx = i - 1U;
        size_t prev_c = (i == cfg.depth) ? m->mid_ch : m->stage_ch[idx + 1];
        size_t concat_c = prev_c + m->stage_ch[idx];
        if (cfg.up_mode == RCRE_UNET_UP_TRANSPOSE) {
            /* PyTorch/ONNX ConvTranspose2d weight layout: [C_in, C_out, kH, kW] */
            m->up_w[idx] = rcre_tensor_alloc_4d(persistent_arena, prev_c, m->stage_ch[idx], 2, 2);
            m->up_b[idx] = rcre_tensor_alloc_1d(persistent_arena, m->stage_ch[idx]);
            if (!m->up_w[idx] || !m->up_b[idx]) return nullptr;
            rcre_tensor_init_he(m->up_w[idx], prev_c * 4U, rng);
            m->up_w[idx]->label = unet_fmt_label(persistent_arena, "unet.up%d.%s", (int)idx, "weight");
            m->up_b[idx]->label = unet_fmt_label(persistent_arena, "unet.up%d.%s", (int)idx, "bias");
            concat_c = 2U * m->stage_ch[idx];
        }
        if (!unet_dconv_init(persistent_arena, &m->dec[idx], &cfg, concat_c, m->stage_ch[idx],
                             "unet.dec%d.%s", (int)idx, rng)) {
            return nullptr;
        }
    }

    m->out_conv_w = rcre_tensor_alloc_4d(persistent_arena, cfg.out_channels, m->stage_ch[0], 1, 1);
    m->out_conv_b = rcre_tensor_alloc_1d(persistent_arena, cfg.out_channels);
    if (!m->out_conv_w || !m->out_conv_b) return nullptr;
    rcre_tensor_init_he(m->out_conv_w, m->stage_ch[0], rng);
    m->out_conv_w->label = "unet.out_conv.weight";
    m->out_conv_b->label = "unet.out_conv.bias";
    return m;
}

size_t rcre_unet_params(const RCRE_UNet* m, RCRE_Tensor** out_params, size_t max_params) {
    if (!m || !out_params || max_params == 0) return 0;
    size_t pos = 0;
    for (size_t i = 0; i < m->cfg.depth; ++i) {
        pos = unet_dconv_collect(&m->enc[i], out_params, pos, max_params);
        if (m->down_w[i] && pos < max_params) out_params[pos++] = m->down_w[i];
        if (m->down_b[i] && pos < max_params) out_params[pos++] = m->down_b[i];
    }
    pos = unet_dconv_collect(&m->mid, out_params, pos, max_params);
    for (size_t i = m->cfg.depth; i > 0; --i) {
        size_t idx = i - 1U;
        if (m->up_w[idx] && pos < max_params) out_params[pos++] = m->up_w[idx];
        if (m->up_b[idx] && pos < max_params) out_params[pos++] = m->up_b[idx];
        pos = unet_dconv_collect(&m->dec[idx], out_params, pos, max_params);
    }
    if (m->out_conv_w && pos < max_params) out_params[pos++] = m->out_conv_w;
    if (m->out_conv_b && pos < max_params) out_params[pos++] = m->out_conv_b;
    return pos;
}

/* ========================================================================= */
/* 3. Differentiable Autograd Forward Blocks                                 */
/* ========================================================================= */

static RCRE_Tensor* unet_ag_act(RCRE_TensorTape* tape, RCRE_Tensor* x, const RCRE_UNetConfig* cfg) {
    if (!x) return nullptr;
    switch (cfg->act_mode) {
        case RCRE_UNET_ACT_SILU:       return rcre_autograd_silu(tape, x);
        case RCRE_UNET_ACT_LEAKY_RELU: return rcre_autograd_leaky_relu(tape, x, cfg->leaky_slope);
        default:                       return rcre_autograd_relu(tape, x);
    }
}

static RCRE_Tensor* unet_ag_dconv(const RCRE_UNetDoubleConv* b, const RCRE_UNetConfig* cfg,
                                  RCRE_TensorTape* tape, RCRE_Tensor* x) {
    size_t pad = cfg->same_padding ? 1U : 0U;
    RCRE_Tensor* h = rcre_autograd_conv2d(tape, x, b->conv1_w, 1, pad);
    h = rcre_autograd_add_bias_4d(tape, h, b->conv1_b);
    if (cfg->norm_mode == RCRE_UNET_NORM_GROUP) {
        h = rcre_autograd_groupnorm(tape, h, b->norm1_w, b->norm1_b, b->num_groups, 1e-5f);
    }
    h = unet_ag_act(tape, h, cfg);

    h = rcre_autograd_conv2d(tape, h, b->conv2_w, 1, pad);
    h = rcre_autograd_add_bias_4d(tape, h, b->conv2_b);
    if (cfg->norm_mode == RCRE_UNET_NORM_GROUP) {
        h = rcre_autograd_groupnorm(tape, h, b->norm2_w, b->norm2_b, b->num_groups, 1e-5f);
    }
    if (cfg->residual_blocks && b->skip_w != nullptr) {
        RCRE_Tensor* res = rcre_autograd_conv2d(tape, x, b->skip_w, 1, 0);
        res = rcre_autograd_add_bias_4d(tape, res, b->skip_b);
        if (!cfg->same_padding && res && h && (res->shape[2] != h->shape[2] || res->shape[3] != h->shape[3])) {
            res = rcre_autograd_center_crop_4d(tape, res, h->shape[2], h->shape[3]);
        }
        h = rcre_autograd_add(tape, h, res);
    }
    return unet_ag_act(tape, h, cfg);
}

static RCRE_Tensor* unet_ag_down(const RCRE_UNet* m, size_t idx, RCRE_TensorTape* tape, RCRE_Tensor* x) {
    if (m->cfg.down_mode == RCRE_UNET_DOWN_AVGPOOL) {
        return rcre_autograd_avgpool2d(tape, x, 2, 2);
    }
    if (m->cfg.down_mode == RCRE_UNET_DOWN_STRIDED) {
        RCRE_Tensor* d = rcre_autograd_conv2d(tape, x, m->down_w[idx], 2, 1);
        return rcre_autograd_add_bias_4d(tape, d, m->down_b[idx]);
    }
    return rcre_autograd_maxpool2d(tape, x, 2, 2);
}

static RCRE_Tensor* unet_ag_dec_stage(const RCRE_UNet* m, size_t idx,
                                      RCRE_TensorTape* tape, RCRE_Tensor* x, RCRE_Tensor* skip) {
    RCRE_Tensor* up = nullptr;
    if (m->cfg.up_mode == RCRE_UNET_UP_TRANSPOSE) {
        up = rcre_autograd_conv_transpose2d(tape, x, m->up_w[idx], 2, 0, 0);
        up = rcre_autograd_add_bias_4d(tape, up, m->up_b[idx]);
    } else if (m->cfg.up_mode == RCRE_UNET_UP_NEAREST) {
        up = rcre_autograd_upsample2d_nearest(tape, x, 2);
    } else {
        up = rcre_autograd_upsample2d_bilinear(tape, x, 2, 2, false);
    }
    if (!up || !skip) return nullptr;

    /* Align spatial dimensions cleanly for odd resolutions & valid padding */
    size_t uh = up->shape[2], uw = up->shape[3];
    size_t sh = skip->shape[2], sw = skip->shape[3];
    if (uh < sh || uw < sw) {
        if (m->cfg.same_padding) {
            size_t pb = sh - uh;
            size_t pr = sw - uw;
            up = rcre_autograd_pad_4d(tape, up, 0, pb, 0, pr, 0.0f);
        } else {
            size_t th = (sh < uh) ? sh : uh;
            size_t tw = (sw < uw) ? sw : uw;
            if (sh > th || sw > tw) skip = rcre_autograd_center_crop_4d(tape, skip, th, tw);
            if (uh > th || uw > tw) up = rcre_autograd_center_crop_4d(tape, up, th, tw);
        }
    } else if (uh > sh || uw > sw) {
        up = rcre_autograd_center_crop_4d(tape, up, sh, sw);
    }

    RCRE_Tensor* cat = rcre_autograd_concat_channels(tape, up, skip);
    return unet_ag_dconv(&m->dec[idx], &m->cfg, tape, cat);
}

static RCRE_Tensor* unet_ag_head(const RCRE_UNet* m, RCRE_TensorTape* tape,
                                 RCRE_Tensor* h, RCRE_Tensor* x_orig) {
    RCRE_Tensor* y = rcre_autograd_conv2d(tape, h, m->out_conv_w, 1, 0);
    y = rcre_autograd_add_bias_4d(tape, y, m->out_conv_b);
    if (m->cfg.global_residual && x_orig) {
        y = rcre_autograd_add(tape, y, x_orig);
    }
    return y;
}

RCRE_Tensor* rcre_unet_forward_ex(const RCRE_UNet* m, RCRE_TensorTape* tape,
                                  RCRE_Tensor* x, const RCRE_UNetExecOpts* opts) {
    if (!m || !tape || !x || x->ndim != 4 || x->shape[1] != m->cfg.in_channels) return nullptr;
    if (m->cfg.norm_mode == RCRE_UNET_NORM_BATCH_INFER) return nullptr; /* inference-only mode */

    RCRE_AutogradExecCtx prev = rcre_autograd_get_exec_ctx();
    if (opts) {
        RCRE_AutogradExecCtx cur = { opts->pool, opts->gpu_ctx, opts->gpu_min_ops };
        rcre_autograd_set_exec_ctx(&cur);
    }

    RCRE_Tensor* skips[RCRE_UNET_MAX_DEPTH] = {0};
    RCRE_Tensor* h = x;
    for (size_t i = 0; i < m->cfg.depth; ++i) {
        skips[i] = unet_ag_dconv(&m->enc[i], &m->cfg, tape, h);
        if (!skips[i]) { rcre_autograd_set_exec_ctx(&prev); return nullptr; }
        h = unet_ag_down(m, i, tape, skips[i]);
        if (!h) { rcre_autograd_set_exec_ctx(&prev); return nullptr; }
    }
    h = unet_ag_dconv(&m->mid, &m->cfg, tape, h);
    if (!h) { rcre_autograd_set_exec_ctx(&prev); return nullptr; }

    for (size_t i = m->cfg.depth; i > 0; --i) {
        h = unet_ag_dec_stage(m, i - 1U, tape, h, skips[i - 1U]);
        if (!h) { rcre_autograd_set_exec_ctx(&prev); return nullptr; }
    }
    RCRE_Tensor* out = unet_ag_head(m, tape, h, x);
    rcre_autograd_set_exec_ctx(&prev);
    return out;
}

RCRE_Tensor* rcre_unet_forward(const RCRE_UNet* m, RCRE_TensorTape* tape, RCRE_Tensor* x) {
    return rcre_unet_forward_ex(m, tape, x, nullptr);
}

/* ========================================================================= */
/* 4. Zero-Grad Low-Memory Ping-Pong Inference (GEMM + Optional GPU Offload) */
/* ========================================================================= */

static RCRE_Tensor unet_inf_alloc_f32(RCRE_Arena* arena, size_t n, size_t c, size_t h, size_t w) {
    size_t sh[4] = { n, c, h, w };
    return rcre_tensor_create(sh, 4, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
}

static void unet_inf_gemm(const RCRE_UNetExecOpts* opts,
                          size_t M, size_t N, size_t K,
                          const float* A, const float* B, size_t ldb,
                          float* C, size_t ldc) {
    if (M == 0 || N == 0 || K == 0) return;
    if (!rcre_hal.gemm_f32) rcre_hal_init();
    uint64_t min_ops = (opts && opts->gpu_min_ops > 0) ? (uint64_t)opts->gpu_min_ops : 2000000ULL;
    if (opts && opts->gpu_ctx && ldb == N && ldc == N &&
        (uint64_t)M * (uint64_t)N * (uint64_t)K >= min_ops) {
        if (rcre_gpu_gemm_f32_host(opts->gpu_ctx, M, N, K, 1.0f, A, K, B, ldb, 0.0f, C, ldc) == RCRE_OK) {
            return;
        }
    }
    if (opts && opts->pool) {
        rcre_hal_gemm_f32_mt(opts->pool, M, N, K, 1.0f, A, K, B, ldb, 0.0f, C, ldc);
    } else {
        rcre_hal.gemm_f32(M, N, K, 1.0f, A, K, B, ldb, 0.0f, C, ldc);
    }
}

static int unet_inf_conv2d(const RCRE_Tensor* x, const RCRE_Tensor* w, const RCRE_Tensor* b,
                           size_t stride, size_t pad, RCRE_Arena* scratch,
                           const RCRE_UNetExecOpts* opts, RCRE_Tensor* out) {
    size_t N = x->shape[0], Ci = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Co = w->shape[0], kH = w->shape[2], kW = w->shape[3];
    size_t Ho = (H + 2U * pad - kH) / stride + 1U;
    size_t Wo = (W + 2U * pad - kW) / stride + 1U;
    *out = unet_inf_alloc_f32(scratch, N, Co, Ho, Wo);
    if (!out->data) return RCRE_ERR_OUT_OF_MEMORY;

    const float* xd = (const float*)x->data;
    const float* wd = (const float*)w->data;
    const float* bd = (b && b->data) ? (const float*)b->data : nullptr;
    float* od = (float*)out->data;
    size_t HW = H * W, HWo = Ho * Wo;

    if (kH == 1 && kW == 1 && stride == 1 && pad == 0) {
        for (size_t n = 0; n < N; ++n) {
            float* yn = od + n * Co * HW;
            unet_inf_gemm(opts, Co, HW, Ci, wd, xd + n * Ci * HW, HW, yn, HW);
            if (bd) {
                for (size_t co = 0; co < Co; ++co) {
                    float bv = bd[co];
                    float* row = yn + co * HW;
                    for (size_t i = 0; i < HW; ++i) row[i] += bv;
                }
            }
        }
        return RCRE_OK;
    }

    size_t K = Ci * kH * kW;
    bool want_gpu = (opts && opts->gpu_ctx != nullptr);
    size_t chunk_h = (want_gpu || Ho <= 64U) ? Ho : 64U;
    size_t budget = (scratch->capacity > scratch->offset + 4096U)
                        ? (scratch->capacity - scratch->offset - 4096U) / 2U : 0U;
    while (chunk_h >= 1U) {
        size_t need = K * (chunk_h * Wo) * sizeof(float) + 64U;
        if (want_gpu && chunk_h < Ho) need += Co * (chunk_h * Wo) * sizeof(float) + 64U;
        if (need <= budget) break;
        if (chunk_h == 1U) { chunk_h = 0; break; }
        chunk_h = (chunk_h + 1U) / 2U;
    }
    if (chunk_h == 0) {
        RCRE_Conv2DParams p = { stride, stride, pad, pad };
        return rcre_nn_conv2d(x, w, b, &p, out, scratch);
    }

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* col = (float*)rcre_arena_alloc(scratch, K * chunk_h * Wo * sizeof(float), 64);
    float* y_pack = (want_gpu && chunk_h < Ho)
                        ? (float*)rcre_arena_alloc(scratch, Co * chunk_h * Wo * sizeof(float), 64)
                        : nullptr;
    if (!col || (want_gpu && chunk_h < Ho && !y_pack)) {
        rcre_arena_temp_end(tmp);
        RCRE_Conv2DParams p = { stride, stride, pad, pad };
        return rcre_nn_conv2d(x, w, b, &p, out, scratch);
    }

    for (size_t n = 0; n < N; ++n) {
        const float* xn = xd + n * Ci * HW;
        float* yn = od + n * Co * HWo;
        for (size_t y0 = 0; y0 < Ho; y0 += chunk_h) {
            size_t bh = (y0 + chunk_h <= Ho) ? chunk_h : (Ho - y0);
            size_t P = bh * Wo;
            for (size_t ci = 0; ci < Ci; ++ci) {
                const float* xc = xn + ci * HW;
                for (size_t kh = 0; kh < kH; ++kh) {
                    for (size_t kw = 0; kw < kW; ++kw) {
                        float* dst_row = col + ((ci * kH + kh) * kW + kw) * P;
                        for (size_t dy = 0; dy < bh; ++dy) {
                            ptrdiff_t hi = (ptrdiff_t)((y0 + dy) * stride + kh) - (ptrdiff_t)pad;
                            float* dl = dst_row + dy * Wo;
                            if (hi < 0 || hi >= (ptrdiff_t)H) {
                                memset(dl, 0, Wo * sizeof(float));
                                continue;
                            }
                            const float* xr = xc + (size_t)hi * W;
                            if (stride == 1 && pad == 1 && kW == 3 && W == Wo) {
                                if (kw == 0) {
                                    dl[0] = 0.0f;
                                    if (W > 1) memcpy(dl + 1, xr, (W - 1) * sizeof(float));
                                } else if (kw == 1) {
                                    memcpy(dl, xr, W * sizeof(float));
                                } else {
                                    if (W > 1) memcpy(dl, xr + 1, (W - 1) * sizeof(float));
                                    dl[W - 1] = 0.0f;
                                }
                            } else {
                                for (size_t wo = 0; wo < Wo; ++wo) {
                                    ptrdiff_t wi = (ptrdiff_t)(wo * stride + kw) - (ptrdiff_t)pad;
                                    dl[wo] = (wi >= 0 && wi < (ptrdiff_t)W) ? xr[(size_t)wi] : 0.0f;
                                }
                            }
                        }
                    }
                }
            }
            if (bh < Ho && y_pack != nullptr) {
                unet_inf_gemm(opts, Co, P, K, wd, col, P, y_pack, P);
                for (size_t co = 0; co < Co; ++co) {
                    float* dst = yn + co * HWo + y0 * Wo;
                    const float* src = y_pack + co * P;
                    float bv = bd ? bd[co] : 0.0f;
                    for (size_t i = 0; i < P; ++i) dst[i] = src[i] + bv;
                }
            } else {
                unet_inf_gemm(opts, Co, P, K, wd, col, P, yn + y0 * Wo, HWo);
                if (bd) {
                    for (size_t co = 0; co < Co; ++co) {
                        float bv = bd[co];
                        float* row = yn + co * HWo + y0 * Wo;
                        for (size_t i = 0; i < P; ++i) row[i] += bv;
                    }
                }
            }
        }
    }
    rcre_arena_temp_end(tmp);
    return RCRE_OK;
}

static void unet_inf_norm_inplace(RCRE_Tensor* t, const RCRE_UNetConfig* cfg,
                                  const RCRE_Tensor* gamma, const RCRE_Tensor* beta,
                                  const RCRE_Tensor* bn_mean, const RCRE_Tensor* bn_var,
                                  size_t num_groups) {
    if (cfg->norm_mode == RCRE_UNET_NORM_NONE) return;
    size_t N = t->shape[0], C = t->shape[1], HW = t->shape[2] * t->shape[3];
    float* d = (float*)t->data;
    const float* gd = (const float*)gamma->data;
    const float* bd = (const float*)beta->data;
    const float eps = 1e-5f;

    if (cfg->norm_mode == RCRE_UNET_NORM_BATCH_INFER) {
        const float* md = (const float*)bn_mean->data;
        const float* vd = (const float*)bn_var->data;
        for (size_t n = 0; n < N; ++n) {
            for (size_t c = 0; c < C; ++c) {
                float a = gd[c] / sqrtf(vd[c] + eps);
                float b = bd[c] - md[c] * a;
                float* ch = d + (n * C + c) * HW;
                for (size_t i = 0; i < HW; ++i) ch[i] = ch[i] * a + b;
            }
        }
        return;
    }

    size_t G = num_groups;
    size_t cpg = C / G;
    size_t gsize = cpg * HW;
    for (size_t n = 0; n < N; ++n) {
        for (size_t g = 0; g < G; ++g) {
            float* xg = d + (n * G + g) * gsize;
            float mean = 0.0f;
            for (size_t i = 0; i < gsize; ++i) mean += xg[i];
            mean /= (float)gsize;
            float var = 0.0f;
            for (size_t i = 0; i < gsize; ++i) {
                float diff = xg[i] - mean;
                var += diff * diff;
            }
            var /= (float)gsize;
            float inv_std = 1.0f / sqrtf(var + eps);
            for (size_t c = 0; c < cpg; ++c) {
                float gv = gd[g * cpg + c];
                float bv = bd[g * cpg + c];
                float* ch = xg + c * HW;
                for (size_t i = 0; i < HW; ++i) ch[i] = ((ch[i] - mean) * inv_std) * gv + bv;
            }
        }
    }
}

static void unet_inf_act_inplace(RCRE_Tensor* t, const RCRE_UNetConfig* cfg) {
    float* d = (float*)t->data;
    size_t n = t->numel;
    if (cfg->act_mode == RCRE_UNET_ACT_SILU) {
        for (size_t i = 0; i < n; ++i) {
            float v = d[i];
            float s = (v >= 0.0f) ? (1.0f / (1.0f + expf(-v))) : (expf(v) / (1.0f + expf(v)));
            d[i] = v * s;
        }
    } else if (cfg->act_mode == RCRE_UNET_ACT_LEAKY_RELU) {
        float a = cfg->leaky_slope;
        for (size_t i = 0; i < n; ++i) {
            if (d[i] < 0.0f) d[i] *= a;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (d[i] < 0.0f) d[i] = 0.0f;
        }
    }
}

static RCRE_Tensor unet_inf_copy_to_arena(const RCRE_Tensor* src, RCRE_Arena* arena) {
    RCRE_Tensor dst = rcre_tensor_create(src->shape, src->ndim, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
    if (dst.data && src->data) memcpy(dst.data, src->data, src->numel * sizeof(float));
    return dst;
}

static void unet_compact_output(RCRE_Arena* arena, RCRE_ArenaTemp tmp, RCRE_Tensor* out) {
    size_t nbytes = out->numel * sizeof(float);
    size_t aligned = (tmp.saved_offset + 63U) & ~((size_t)63U);
    uint8_t* dst = arena->buffer + aligned;
    if (out->data != dst && nbytes > 0) {
        memmove(dst, out->data, nbytes);
        out->data = dst;
    }
    arena->offset = aligned + nbytes;
}

static int unet_inf_dconv(const RCRE_UNetDoubleConv* b, const RCRE_UNetConfig* cfg,
                          const RCRE_Tensor* x, RCRE_Arena* out_arena,
                          RCRE_Arena* scratch, const RCRE_UNetExecOpts* opts,
                          RCRE_Tensor* out) {
    size_t pad = cfg->same_padding ? 1U : 0U;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    RCRE_Tensor h1 = {0}, h2 = {0}, res = {0};

    int rc = unet_inf_conv2d(x, b->conv1_w, b->conv1_b, 1, pad, scratch, opts, &h1);
    if (rc != RCRE_OK) { rcre_arena_temp_end(tmp); return rc; }
    unet_inf_norm_inplace(&h1, cfg, b->norm1_w, b->norm1_b, b->bn1_mean, b->bn1_var, b->num_groups);
    unet_inf_act_inplace(&h1, cfg);

    rc = unet_inf_conv2d(&h1, b->conv2_w, b->conv2_b, 1, pad, scratch, opts, &h2);
    if (rc != RCRE_OK) { rcre_arena_temp_end(tmp); return rc; }
    unet_inf_norm_inplace(&h2, cfg, b->norm2_w, b->norm2_b, b->bn2_mean, b->bn2_var, b->num_groups);

    if (cfg->residual_blocks && b->skip_w != nullptr) {
        rc = unet_inf_conv2d(x, b->skip_w, b->skip_b, 1, 0, scratch, opts, &res);
        if (rc != RCRE_OK) { rcre_arena_temp_end(tmp); return rc; }
        size_t N = h2.shape[0], C = h2.shape[1], H = h2.shape[2], W = h2.shape[3];
        size_t rH = res.shape[2], rW = res.shape[3];
        size_t yo = (rH - H) / 2U, xo = (rW - W) / 2U;
        float* h2d = (float*)h2.data;
        const float* rd = (const float*)res.data;
        for (size_t nc = 0; nc < N * C; ++nc) {
            for (size_t y = 0; y < H; ++y) {
                float* dr = h2d + nc * H * W + y * W;
                const float* sr = rd + nc * rH * rW + (y + yo) * rW + xo;
                for (size_t j = 0; j < W; ++j) dr[j] += sr[j];
            }
        }
    }
    unet_inf_act_inplace(&h2, cfg);

    if (out_arena == scratch) {
        *out = h2;
        unet_compact_output(scratch, tmp, out);
    } else {
        *out = unet_inf_copy_to_arena(&h2, out_arena);
        rcre_arena_temp_end(tmp);
        if (!out->data) return RCRE_ERR_OUT_OF_MEMORY;
    }
    return RCRE_OK;
}

static int unet_inf_down(const RCRE_UNet* m, size_t idx, const RCRE_Tensor* x,
                         RCRE_Arena* out_arena, const RCRE_UNetExecOpts* opts, RCRE_Tensor* out) {
    if (m->cfg.down_mode == RCRE_UNET_DOWN_STRIDED) {
        return unet_inf_conv2d(x, m->down_w[idx], m->down_b[idx], 2, 1, out_arena, opts, out);
    }
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    if (H < 2 || W < 2) return RCRE_ERR_SHAPE_MISMATCH;
    size_t Ho = H / 2U, Wo = W / 2U;
    *out = unet_inf_alloc_f32(out_arena, N, C, Ho, Wo);
    if (!out->data) return RCRE_ERR_OUT_OF_MEMORY;
    const float* xd = (const float*)x->data;
    float* od = (float*)out->data;
    bool is_max = (m->cfg.down_mode == RCRE_UNET_DOWN_MAXPOOL);
    for (size_t nc = 0; nc < N * C; ++nc) {
        const float* xch = xd + nc * H * W;
        float* och = od + nc * Ho * Wo;
        for (size_t ho = 0; ho < Ho; ++ho) {
            for (size_t wo = 0; wo < Wo; ++wo) {
                float a = xch[(ho * 2U) * W + (wo * 2U)];
                float b = xch[(ho * 2U) * W + (wo * 2U + 1U)];
                float c = xch[(ho * 2U + 1U) * W + (wo * 2U)];
                float d = xch[(ho * 2U + 1U) * W + (wo * 2U + 1U)];
                if (is_max) {
                    float m1 = (a > b) ? a : b;
                    float m2 = (c > d) ? c : d;
                    och[ho * Wo + wo] = (m1 > m2) ? m1 : m2;
                } else {
                    och[ho * Wo + wo] = 0.25f * (a + b + c + d);
                }
            }
        }
    }
    return RCRE_OK;
}

static int unet_inf_dec_stage(const RCRE_UNet* m, size_t idx,
                              const RCRE_Tensor* x, const RCRE_Tensor* skip,
                              RCRE_Arena* out_arena, RCRE_Arena* scratch,
                              const RCRE_UNetExecOpts* opts, RCRE_Tensor* out) {
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    RCRE_Tensor up = {0};
    size_t N = x->shape[0], Cx = x->shape[1], H = x->shape[2], W = x->shape[3];

    if (m->cfg.up_mode == RCRE_UNET_UP_TRANSPOSE) {
        size_t Co = m->up_w[idx]->shape[1];
        size_t Ho = H * 2U, Wo = W * 2U;
        up = unet_inf_alloc_f32(scratch, N, Co, Ho, Wo);
        if (!up.data) { rcre_arena_temp_end(tmp); return RCRE_ERR_OUT_OF_MEMORY; }
        const float* xd = (const float*)x->data;
        const float* wd = (const float*)m->up_w[idx]->data;
        const float* bd = (const float*)m->up_b[idx]->data;
        float* od = (float*)up.data;
        memset(od, 0, up.numel * sizeof(float));
        for (size_t n = 0; n < N; ++n) {
            for (size_t ci = 0; ci < Cx; ++ci) {
                for (size_t hi = 0; hi < H; ++hi) {
                    for (size_t wi = 0; wi < W; ++wi) {
                        float xv = xd[((n * Cx + ci) * H + hi) * W + wi];
                        for (size_t co = 0; co < Co; ++co) {
                            const float* wf = wd + (ci * Co + co) * 4U;
                            float* oc = od + (n * Co + co) * Ho * Wo;
                            oc[(hi * 2U) * Wo + (wi * 2U)]         += xv * wf[0];
                            oc[(hi * 2U) * Wo + (wi * 2U + 1U)]    += xv * wf[1];
                            oc[(hi * 2U + 1U) * Wo + (wi * 2U)]    += xv * wf[2];
                            oc[(hi * 2U + 1U) * Wo + (wi * 2U + 1U)] += xv * wf[3];
                        }
                    }
                }
            }
            for (size_t co = 0; co < Co; ++co) {
                float bv = bd[co];
                float* oc = od + (n * Co + co) * Ho * Wo;
                for (size_t i = 0; i < Ho * Wo; ++i) oc[i] += bv;
            }
        }
    } else if (m->cfg.up_mode == RCRE_UNET_UP_NEAREST) {
        size_t Ho = H * 2U, Wo = W * 2U;
        up = unet_inf_alloc_f32(scratch, N, Cx, Ho, Wo);
        if (!up.data) { rcre_arena_temp_end(tmp); return RCRE_ERR_OUT_OF_MEMORY; }
        const float* xd = (const float*)x->data;
        float* od = (float*)up.data;
        for (size_t nc = 0; nc < N * Cx; ++nc) {
            const float* xc = xd + nc * H * W;
            float* oc = od + nc * Ho * Wo;
            for (size_t y = 0; y < H; ++y) {
                for (size_t j = 0; j < W; ++j) {
                    float v = xc[y * W + j];
                    oc[(y * 2U) * Wo + (j * 2U)]         = v;
                    oc[(y * 2U) * Wo + (j * 2U + 1U)]    = v;
                    oc[(y * 2U + 1U) * Wo + (j * 2U)]    = v;
                    oc[(y * 2U + 1U) * Wo + (j * 2U + 1U)] = v;
                }
            }
        }
    } else {
        size_t Ho = H * 2U, Wo = W * 2U;
        up = unet_inf_alloc_f32(scratch, N, Cx, Ho, Wo);
        if (!up.data) { rcre_arena_temp_end(tmp); return RCRE_ERR_OUT_OF_MEMORY; }
        const float* xd = (const float*)x->data;
        float* od = (float*)up.data;
        for (size_t ho = 0; ho < Ho; ++ho) {
            float sy = ((float)ho + 0.5f) * ((float)H / (float)Ho) - 0.5f;
            if (sy < 0.0f) sy = 0.0f;
            if (sy > (float)(H - 1U)) sy = (float)(H - 1U);
            size_t y0 = (size_t)floorf(sy), y1 = (y0 + 1U < H) ? (y0 + 1U) : y0;
            float wy = sy - (float)y0;
            for (size_t wo = 0; wo < Wo; ++wo) {
                float sx = ((float)wo + 0.5f) * ((float)W / (float)Wo) - 0.5f;
                if (sx < 0.0f) sx = 0.0f;
                if (sx > (float)(W - 1U)) sx = (float)(W - 1U);
                size_t x0 = (size_t)floorf(sx), x1 = (x0 + 1U < W) ? (x0 + 1U) : x0;
                float wx = sx - (float)x0;
                float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
                float w10 = wy * (1.0f - wx), w11 = wy * wx;
                for (size_t nc = 0; nc < N * Cx; ++nc) {
                    const float* xc = xd + nc * H * W;
                    od[nc * Ho * Wo + ho * Wo + wo] =
                        xc[y0 * W + x0] * w00 + xc[y0 * W + x1] * w01 +
                        xc[y1 * W + x0] * w10 + xc[y1 * W + x1] * w11;
                }
            }
        }
    }

    size_t Cu = up.shape[1], Hu = up.shape[2], Wu = up.shape[3];
    size_t Cs = skip->shape[1], Hs = skip->shape[2], Ws = skip->shape[3];
    size_t Hc = m->cfg.same_padding ? Hs : (Hu < Hs ? Hu : Hs);
    size_t Wc = m->cfg.same_padding ? Ws : (Wu < Ws ? Wu : Ws);

    RCRE_Tensor cat = unet_inf_alloc_f32(scratch, N, Cu + Cs, Hc, Wc);
    if (!cat.data) { rcre_arena_temp_end(tmp); return RCRE_ERR_OUT_OF_MEMORY; }
    const float* ud = (const float*)up.data;
    const float* sd = (const float*)skip->data;
    float* cd = (float*)cat.data;
    size_t u_yo = (Hu > Hc) ? ((Hu - Hc) / 2U) : 0U;
    size_t u_xo = (Wu > Wc) ? ((Wu - Wc) / 2U) : 0U;
    size_t u_cp_h = (Hu < Hc) ? Hu : Hc;
    size_t u_cp_w = (Wu < Wc) ? Wu : Wc;
    if (u_cp_h < Hc || u_cp_w < Wc) memset(cd, 0, cat.numel * sizeof(float));
    size_t s_yo = (Hs > Hc) ? ((Hs - Hc) / 2U) : 0U;
    size_t s_xo = (Ws > Wc) ? ((Ws - Wc) / 2U) : 0U;

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < Cu; ++c) {
            for (size_t y = 0; y < u_cp_h; ++y) {
                memcpy(cd + ((n * (Cu + Cs) + c) * Hc + y) * Wc,
                       ud + ((n * Cu + c) * Hu + (y + u_yo)) * Wu + u_xo,
                       u_cp_w * sizeof(float));
            }
        }
        for (size_t c = 0; c < Cs; ++c) {
            for (size_t y = 0; y < Hc; ++y) {
                memcpy(cd + ((n * (Cu + Cs) + (Cu + c)) * Hc + y) * Wc,
                       sd + ((n * Cs + c) * Hs + (y + s_yo)) * Ws + s_xo,
                       Wc * sizeof(float));
            }
        }
    }

    int rc = unet_inf_dconv(&m->dec[idx], &m->cfg, &cat, out_arena, scratch, opts, out);
    if (rc == RCRE_OK && out_arena == scratch) {
        unet_compact_output(scratch, tmp, out);
    } else if (out_arena != scratch) {
        rcre_arena_temp_end(tmp);
    }
    return rc;
}

static int unet_inf_head(const RCRE_UNet* m, const RCRE_Tensor* h, const RCRE_Tensor* x_orig,
                         RCRE_Arena* scratch, const RCRE_UNetExecOpts* opts, RCRE_Tensor* out) {
    int rc = unet_inf_conv2d(h, m->out_conv_w, m->out_conv_b, 1, 0, scratch, opts, out);
    if (rc != RCRE_OK) return rc;
    if (m->cfg.global_residual && x_orig) {
        float* od = (float*)out->data;
        const float* xd = (const float*)x_orig->data;
        for (size_t i = 0; i < out->numel; ++i) od[i] += xd[i];
    }
    return RCRE_OK;
}

int rcre_unet_infer_ex(const RCRE_UNet* m, RCRE_Arena* scratch,
                       const RCRE_Tensor* x, RCRE_Tensor* out,
                       const RCRE_UNetExecOpts* opts) {
    if (!m || !scratch || !x || !x->data || !out || x->ndim != 4 ||
        x->shape[1] != m->cfg.in_channels) {
        return RCRE_ERR_INVALID_ARG;
    }

    RCRE_ArenaTemp outer = rcre_arena_temp_begin(scratch);
    RCRE_Tensor skips[RCRE_UNET_MAX_DEPTH] = {0};
    RCRE_Tensor cur = *x;

    for (size_t i = 0; i < m->cfg.depth; ++i) {
        int rc = unet_inf_dconv(&m->enc[i], &m->cfg, &cur, scratch, scratch, opts, &skips[i]);
        if (rc != RCRE_OK) { rcre_arena_temp_end(outer); return rc; }
        rc = unet_inf_down(m, i, &skips[i], scratch, opts, &cur);
        if (rc != RCRE_OK) { rcre_arena_temp_end(outer); return rc; }
    }

    RCRE_Tensor mid_out = {0};
    int rc = unet_inf_dconv(&m->mid, &m->cfg, &cur, scratch, scratch, opts, &mid_out);
    if (rc != RCRE_OK) { rcre_arena_temp_end(outer); return rc; }

    cur = mid_out;
    for (size_t i = m->cfg.depth; i > 0; --i) {
        RCRE_Tensor next = {0};
        rc = unet_inf_dec_stage(m, i - 1U, &cur, &skips[i - 1U], scratch, scratch, opts, &next);
        if (rc != RCRE_OK) { rcre_arena_temp_end(outer); return rc; }
        cur = next;
    }

    RCRE_Tensor y = {0};
    rc = unet_inf_head(m, &cur, x, scratch, opts, &y);
    if (rc != RCRE_OK) { rcre_arena_temp_end(outer); return rc; }

    if (out->data != nullptr) {
        if (out->numel != y.numel) { rcre_arena_temp_end(outer); return RCRE_ERR_SHAPE_MISMATCH; }
        memcpy(out->data, y.data, y.numel * sizeof(float));
        rcre_arena_temp_end(outer);
    } else {
        /* Copy out to front of outer region by keeping allocation */
        *out = y;
    }
    return RCRE_OK;
}

int rcre_unet_infer(const RCRE_UNet* m, RCRE_Arena* scratch,
                    const RCRE_Tensor* x, RCRE_Tensor* out) {
    return rcre_unet_infer_ex(m, scratch, x, out, nullptr);
}

int rcre_unet_infer_tiled(const RCRE_UNet* m, RCRE_Arena* scratch,
                          const RCRE_Tensor* x, RCRE_Tensor* out,
                          size_t tile_size, size_t overlap,
                          const RCRE_UNetExecOpts* opts) {
    if (!m || !scratch || !x || !x->data || !out || !out->data ||
        x->ndim != 4 || out->ndim != 4 || x->shape[1] != m->cfg.in_channels ||
        out->shape[1] != m->cfg.out_channels || x->shape[0] != out->shape[0] ||
        !m->cfg.same_padding) {
        return RCRE_ERR_INVALID_ARG;
    }
    if (tile_size == 0) tile_size = 256U;
    if (overlap * 2U >= tile_size) overlap = tile_size / 4U;

    size_t N = x->shape[0], Ci = x->shape[1], Co = out->shape[1];
    size_t H = x->shape[2], W = x->shape[3];
    if (H <= tile_size && W <= tile_size) {
        return rcre_unet_infer_ex(m, scratch, x, out, opts);
    }

    RCRE_ArenaTemp outer = rcre_arena_temp_begin(scratch);
    float* wsum = (float*)rcre_arena_alloc(scratch, H * W * sizeof(float), 64);
    if (!wsum) { rcre_arena_temp_end(outer); return RCRE_ERR_OUT_OF_MEMORY; }
    memset(wsum, 0, H * W * sizeof(float));
    memset(out->data, 0, out->numel * sizeof(float));

    size_t stride = tile_size - overlap;
    size_t tw = (W < tile_size) ? W : tile_size;
    size_t th = (H < tile_size) ? H : tile_size;
    RCRE_Tensor tile_in = unet_inf_alloc_f32(scratch, 1, Ci, th, tw);
    RCRE_Tensor tile_out = unet_inf_alloc_f32(scratch, 1, Co, th, tw);
    if (!tile_in.data || !tile_out.data) { rcre_arena_temp_end(outer); return RCRE_ERR_OUT_OF_MEMORY; }

    float* tin = (float*)tile_in.data;
    float* tout = (float*)tile_out.data;
    const float* xd = (const float*)x->data;
    float* od = (float*)out->data;

    for (size_t n = 0; n < N; ++n) {
        memset(wsum, 0, H * W * sizeof(float));
        for (size_t y0 = 0; y0 < H; y0 += stride) {
            size_t ys = y0;
            if (ys + th > H) ys = H - th;
            for (size_t x0 = 0; x0 < W; x0 += stride) {
                size_t xs = x0;
                if (xs + tw > W) xs = W - tw;

                for (size_t c = 0; c < Ci; ++c) {
                    for (size_t ty = 0; ty < th; ++ty) {
                        memcpy(tin + (c * th + ty) * tw,
                               xd + ((n * Ci + c) * H + (ys + ty)) * W + xs,
                               tw * sizeof(float));
                    }
                }
                RCRE_ArenaTemp ttmp = rcre_arena_temp_begin(scratch);
                int rc = rcre_unet_infer_ex(m, scratch, &tile_in, &tile_out, opts);
                rcre_arena_temp_end(ttmp);
                if (rc != RCRE_OK) { rcre_arena_temp_end(outer); return rc; }

                for (size_t ty = 0; ty < th; ++ty) {
                    float wy = 1.0f;
                    if (overlap > 0 && H > th) {
                        if (ys > 0 && ty < overlap) wy = 0.5f - 0.5f * cosf(3.14159265f * ((float)ty + 0.5f) / (float)overlap);
                        else if (ys + th < H && th - 1U - ty < overlap) wy = 0.5f - 0.5f * cosf(3.14159265f * ((float)(th - 1U - ty) + 0.5f) / (float)overlap);
                    }
                    for (size_t tx = 0; tx < tw; ++tx) {
                        float wx = 1.0f;
                        if (overlap > 0 && W > tw) {
                            if (xs > 0 && tx < overlap) wx = 0.5f - 0.5f * cosf(3.14159265f * ((float)tx + 0.5f) / (float)overlap);
                            else if (xs + tw < W && tw - 1U - tx < overlap) wx = 0.5f - 0.5f * cosf(3.14159265f * ((float)(tw - 1U - tx) + 0.5f) / (float)overlap);
                        }
                        float wt = wy * wx;
                        size_t pos = (ys + ty) * W + (xs + tx);
                        wsum[pos] += wt;
                        for (size_t c = 0; c < Co; ++c) {
                            od[(n * Co + c) * H * W + pos] += tout[(c * th + ty) * tw + tx] * wt;
                        }
                    }
                }
                if (xs + tw >= W) break;
            }
            if (ys + th >= H) break;
        }
        for (size_t pos = 0; pos < H * W; ++pos) {
            float inv = (wsum[pos] > 1e-8f) ? (1.0f / wsum[pos]) : 0.0f;
            for (size_t c = 0; c < Co; ++c) {
                od[(n * Co + c) * H * W + pos] *= inv;
            }
        }
    }
    rcre_arena_temp_end(outer);
    return RCRE_OK;
}

/* ========================================================================= */
/* 5. Training Steps (Full-Tape & Stage-Level Activation Checkpointing)      */
/* ========================================================================= */

static float unet_eval_loss(const RCRE_Tensor* logits,
                            const RCRE_Tensor* target_tensor,
                            const size_t* target_masks,
                            const RCRE_UNetLossOpts* opts,
                            RCRE_Tensor* grad_out) {
    float dw = (opts->dice_weight > 0.0f) ? opts->dice_weight : 0.5f;
    float ds = (opts->dice_smooth > 0.0f) ? opts->dice_smooth : 1.0f;

    switch (opts->type) {
        case RCRE_UNET_LOSS_BCE_LOGITS:
            return rcre_loss_bce_with_logits(logits, target_tensor, opts->pos_weight, grad_out);
        case RCRE_UNET_LOSS_BCE_DICE: {
            float l_bce = rcre_loss_bce_with_logits(logits, target_tensor, opts->pos_weight, grad_out);
            float bw = 1.0f - dw;
            if (grad_out && grad_out->grad && bw != 1.0f) {
                for (size_t i = 0; i < grad_out->numel; ++i) grad_out->grad[i] *= bw;
            }
            float l_dice = rcre_loss_soft_dice_weighted(logits, target_tensor, ds, true, dw, true, grad_out);
            return bw * l_bce + dw * l_dice;
        }
        case RCRE_UNET_LOSS_SPATIAL_CE:
            return rcre_loss_spatial_ce_logits(logits, target_masks, opts->class_weights,
                                               opts->ignore_index, grad_out);
        case RCRE_UNET_LOSS_SPATIAL_CE_DICE: {
            float l_ce = rcre_loss_spatial_ce_logits(logits, target_masks, opts->class_weights,
                                                     opts->ignore_index, grad_out);
            float cw = 1.0f - dw;
            if (grad_out && grad_out->grad && cw != 1.0f) {
                for (size_t i = 0; i < grad_out->numel; ++i) grad_out->grad[i] *= cw;
            }
            if (target_tensor != nullptr) {
                float l_dice = rcre_loss_soft_dice_weighted(logits, target_tensor, ds, false, dw, true, grad_out);
                return cw * l_ce + dw * l_dice;
            }
            return cw * l_ce;
        }
        case RCRE_UNET_LOSS_L1:
            return rcre_loss_l1(logits, target_tensor, grad_out);
        case RCRE_UNET_LOSS_CHARBONNIER:
            return rcre_loss_charbonnier(logits, target_tensor, opts->charb_eps, grad_out);
        default:
            return rcre_loss_mse(logits, target_tensor, grad_out);
    }
}

static RCRE_Tensor* unet_wrap_leaf(RCRE_Arena* arena, const RCRE_Tensor* src) {
    RCRE_Tensor* leaf = rcre_tensor_alloc(arena, src->shape, src->ndim);
    if (!leaf) return nullptr;
    memcpy(leaf->data, src->data, src->numel * sizeof(float));
    return leaf;
}

float rcre_unet_train_step_ex(
    RCRE_UNet* m,
    RCRE_TensorTape* tape,
    RCRE_TensorOptim* opt,
    const RCRE_Tensor* x,
    const RCRE_Tensor* target_tensor,
    const size_t* target_masks,
    const RCRE_UNetLossOpts* loss_opts,
    float max_grad_norm,
    const RCRE_UNetExecOpts* exec_opts) {
    if (!m || !tape || !opt || !x || !x->data || !loss_opts || x->ndim != 4) return -1.0f;
    if (m->cfg.norm_mode == RCRE_UNET_NORM_BATCH_INFER) return -1.0f;

    const bool use_ckpt = (exec_opts && exec_opts->checkpoint_stages);
    RCRE_AutogradExecCtx prev = rcre_autograd_get_exec_ctx();
    if (exec_opts) {
        RCRE_AutogradExecCtx cur = { exec_opts->pool, exec_opts->gpu_ctx, exec_opts->gpu_min_ops };
        rcre_autograd_set_exec_ctx(&cur);
    }

    RCRE_ArenaTemp outer = rcre_arena_temp_begin(tape->arena);
    rcre_tensor_tape_reset(tape);
    rcre_tensor_optim_zero_grad(opt);

    if (!use_ckpt) {
        RCRE_Tensor* x_in = unet_wrap_leaf(tape->arena, x);
        if (!x_in) { rcre_arena_temp_end(outer); rcre_autograd_set_exec_ctx(&prev); return -1.0f; }
        RCRE_Tensor* logits = rcre_unet_forward_ex(m, tape, x_in, exec_opts);
        if (!logits) { rcre_arena_temp_end(outer); rcre_autograd_set_exec_ctx(&prev); return -1.0f; }

        float loss = unet_eval_loss(logits, target_tensor, target_masks, loss_opts, logits);
        rcre_tensor_tape_backward(tape);
        if (max_grad_norm > 0.0f) (void)rcre_tensor_clip_grad_norm(opt->params, opt->num_params, max_grad_norm);
        rcre_tensor_optim_step(opt);

        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(outer);
        rcre_autograd_set_exec_ctx(&prev);
        return loss;
    }

    /* Stage-level activation checkpointing: save ONLY boundary activations (no grad) */
    size_t D = m->cfg.depth;
    RCRE_Tensor enc_in[RCRE_UNET_MAX_DEPTH]   = {0};
    RCRE_Tensor skip_b[RCRE_UNET_MAX_DEPTH]   = {0};
    RCRE_Tensor down_b[RCRE_UNET_MAX_DEPTH]   = {0};
    RCRE_Tensor dec_in[RCRE_UNET_MAX_DEPTH]   = {0};
    RCRE_Tensor mid_b = {0}, head_in = {0};

    RCRE_Tensor cur = *x;
    for (size_t i = 0; i < D; ++i) {
        enc_in[i] = cur;
        if (unet_inf_dconv(&m->enc[i], &m->cfg, &cur, tape->arena, tape->arena, exec_opts, &skip_b[i]) != RCRE_OK ||
            unet_inf_down(m, i, &skip_b[i], tape->arena, exec_opts, &down_b[i]) != RCRE_OK) {
            rcre_arena_temp_end(outer); rcre_autograd_set_exec_ctx(&prev); return -1.0f;
        }
        cur = down_b[i];
    }
    if (unet_inf_dconv(&m->mid, &m->cfg, &cur, tape->arena, tape->arena, exec_opts, &mid_b) != RCRE_OK) {
        rcre_arena_temp_end(outer); rcre_autograd_set_exec_ctx(&prev); return -1.0f;
    }
    cur = mid_b;
    for (size_t i = D; i > 0; --i) {
        size_t idx = i - 1U;
        dec_in[idx] = cur;
        RCRE_Tensor next = {0};
        if (unet_inf_dec_stage(m, idx, &cur, &skip_b[idx], tape->arena, tape->arena, exec_opts, &next) != RCRE_OK) {
            rcre_arena_temp_end(outer); rcre_autograd_set_exec_ctx(&prev); return -1.0f;
        }
        cur = next;
    }
    head_in = cur;

    /* Compute loss & initial output gradient on logits */
    RCRE_Tensor logits = {0};
    if (unet_inf_head(m, &head_in, x, tape->arena, exec_opts, &logits) != RCRE_OK) {
        rcre_arena_temp_end(outer); rcre_autograd_set_exec_ctx(&prev); return -1.0f;
    }
    logits.grad = (float*)rcre_arena_alloc(tape->arena, logits.numel * sizeof(float), 64);
    if (!logits.grad) {
        rcre_arena_temp_end(outer); rcre_autograd_set_exec_ctx(&prev); return -1.0f;
    }
    memset(logits.grad, 0, logits.numel * sizeof(float));
    float loss = unet_eval_loss(&logits, target_tensor, target_masks, loss_opts, &logits);

    /* Reverse pass through checkpointed stages */
    float* d_skip[RCRE_UNET_MAX_DEPTH] = {0};
    float* cur_grad = logits.grad;

    /* 1. Head backward */
    {
        RCRE_ArenaTemp s_tmp = rcre_arena_temp_begin(tape->arena);
        rcre_tensor_tape_reset(tape);
        RCRE_Tensor* h_leaf = unet_wrap_leaf(tape->arena, &head_in);
        RCRE_Tensor* x_leaf = m->cfg.global_residual ? unet_wrap_leaf(tape->arena, x) : nullptr;
        RCRE_Tensor* y_t = unet_ag_head(m, tape, h_leaf, x_leaf);
        if (!y_t) { rcre_arena_temp_end(outer); rcre_autograd_set_exec_ctx(&prev); return -1.0f; }
        memcpy(y_t->grad, cur_grad, y_t->numel * sizeof(float));
        rcre_tensor_tape_backward(tape);
        size_t gbytes = h_leaf->numel * sizeof(float);
        float* next_g = (float*)malloc(gbytes);
        if (!next_g) { rcre_arena_temp_end(outer); rcre_autograd_set_exec_ctx(&prev); return -1.0f; }
        memcpy(next_g, h_leaf->grad, gbytes);
        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(s_tmp);
        cur_grad = next_g; /* heap-owned inside ckpt step only */
    }

    /* 2. Decoder stages in reverse execution order: idx = 0 .. D-1 */
    for (size_t idx = 0; idx < D; ++idx) {
        RCRE_ArenaTemp s_tmp = rcre_arena_temp_begin(tape->arena);
        rcre_tensor_tape_reset(tape);
        RCRE_Tensor* di_leaf = unet_wrap_leaf(tape->arena, &dec_in[idx]);
        RCRE_Tensor* sk_leaf = unet_wrap_leaf(tape->arena, &skip_b[idx]);
        RCRE_Tensor* out_t = unet_ag_dec_stage(m, idx, tape, di_leaf, sk_leaf);
        if (!out_t) { free(cur_grad); goto ckpt_fail; }
        memcpy(out_t->grad, cur_grad, out_t->numel * sizeof(float));
        rcre_tensor_tape_backward(tape);

        size_t dsb = sk_leaf->numel * sizeof(float);
        d_skip[idx] = (float*)malloc(dsb);
        size_t dib = di_leaf->numel * sizeof(float);
        float* next_g = (float*)malloc(dib);
        if (!d_skip[idx] || !next_g) {
            free(d_skip[idx]); d_skip[idx] = nullptr;
            free(next_g);
            free(cur_grad);
            goto ckpt_fail;
        }
        memcpy(d_skip[idx], sk_leaf->grad, dsb);
        memcpy(next_g, di_leaf->grad, dib);
        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(s_tmp);
        free(cur_grad);
        cur_grad = next_g;
    }

    /* 3. Mid stage backward */
    {
        RCRE_ArenaTemp s_tmp = rcre_arena_temp_begin(tape->arena);
        rcre_tensor_tape_reset(tape);
        RCRE_Tensor* mi_leaf = unet_wrap_leaf(tape->arena, &down_b[D - 1U]);
        RCRE_Tensor* out_t = unet_ag_dconv(&m->mid, &m->cfg, tape, mi_leaf);
        if (!out_t) { free(cur_grad); goto ckpt_fail; }
        memcpy(out_t->grad, cur_grad, out_t->numel * sizeof(float));
        rcre_tensor_tape_backward(tape);
        size_t mib = mi_leaf->numel * sizeof(float);
        float* next_g = (float*)malloc(mib);
        if (!next_g) { free(cur_grad); goto ckpt_fail; }
        memcpy(next_g, mi_leaf->grad, mib);
        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(s_tmp);
        free(cur_grad);
        cur_grad = next_g;
    }

    /* 4. Encoder stages in reverse: idx = D-1 down to 0 */
    for (size_t i = D; i > 0; --i) {
        size_t idx = i - 1U;
        RCRE_ArenaTemp s_tmp = rcre_arena_temp_begin(tape->arena);
        rcre_tensor_tape_reset(tape);

        /* 4a. Backward through down[idx] */
        RCRE_Tensor* sk_leaf = unet_wrap_leaf(tape->arena, &skip_b[idx]);
        RCRE_Tensor* dn_t = unet_ag_down(m, idx, tape, sk_leaf);
        if (!dn_t) { free(cur_grad); goto ckpt_fail; }
        memcpy(dn_t->grad, cur_grad, dn_t->numel * sizeof(float));
        rcre_tensor_tape_backward(tape);

        size_t sk_n = sk_leaf->numel;
        float* d_enc_out = (float*)malloc(sk_n * sizeof(float));
        if (!d_enc_out) { free(cur_grad); goto ckpt_fail; }
        for (size_t k = 0; k < sk_n; ++k) d_enc_out[k] = sk_leaf->grad[k] + d_skip[idx][k];
        free(d_skip[idx]); d_skip[idx] = nullptr;
        free(cur_grad);
        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(s_tmp);

        /* 4b. Backward through enc[idx] */
        s_tmp = rcre_arena_temp_begin(tape->arena);
        rcre_tensor_tape_reset(tape);
        RCRE_Tensor* ei_leaf = unet_wrap_leaf(tape->arena, &enc_in[idx]);
        RCRE_Tensor* enc_t = unet_ag_dconv(&m->enc[idx], &m->cfg, tape, ei_leaf);
        if (!enc_t) { free(d_enc_out); goto ckpt_fail; }
        memcpy(enc_t->grad, d_enc_out, enc_t->numel * sizeof(float));
        free(d_enc_out);
        rcre_tensor_tape_backward(tape);

        float* next_g = nullptr;
        if (idx > 0) {
            size_t eib = ei_leaf->numel * sizeof(float);
            next_g = (float*)malloc(eib);
            if (!next_g) goto ckpt_fail;
            memcpy(next_g, ei_leaf->grad, eib);
        }
        rcre_tensor_tape_reset(tape);
        rcre_arena_temp_end(s_tmp);
        cur_grad = next_g;
    }

    if (max_grad_norm > 0.0f) (void)rcre_tensor_clip_grad_norm(opt->params, opt->num_params, max_grad_norm);
    rcre_tensor_optim_step(opt);

    rcre_tensor_tape_reset(tape);
    rcre_arena_temp_end(outer);
    rcre_autograd_set_exec_ctx(&prev);
    return loss;

ckpt_fail:
    for (size_t i = 0; i < D; ++i) free(d_skip[i]);
    rcre_tensor_tape_reset(tape);
    rcre_arena_temp_end(outer);
    rcre_autograd_set_exec_ctx(&prev);
    return -1.0f;
}

float rcre_unet_train_step_seg(
    RCRE_UNet* m, RCRE_TensorTape* tape, RCRE_TensorOptim* opt,
    const RCRE_Tensor* x, const RCRE_Tensor* target_binary, const size_t* target_masks,
    RCRE_UNetLossType loss_type, float dice_weight, float max_grad_norm,
    const RCRE_UNetExecOpts* exec_opts) {
    RCRE_UNetLossOpts lo = {
        .type = loss_type,
        .dice_weight = dice_weight,
        .dice_smooth = 1.0f,
        .pos_weight = 1.0f,
        .charb_eps = 1e-3f,
        .ignore_index = RCRE_NPOS,
        .class_weights = nullptr
    };
    return rcre_unet_train_step_ex(m, tape, opt, x, target_binary, target_masks,
                                   &lo, max_grad_norm, exec_opts);
}

float rcre_unet_train_step_restore(
    RCRE_UNet* m, RCRE_TensorTape* tape, RCRE_TensorOptim* opt,
    const RCRE_Tensor* x_noisy, const RCRE_Tensor* x_clean,
    RCRE_UNetLossType loss_type, float max_grad_norm,
    const RCRE_UNetExecOpts* exec_opts) {
    RCRE_UNetLossOpts lo = {
        .type = loss_type,
        .dice_weight = 0.0f,
        .dice_smooth = 1.0f,
        .pos_weight = 1.0f,
        .charb_eps = 1e-3f,
        .ignore_index = RCRE_NPOS,
        .class_weights = nullptr
    };
    return rcre_unet_train_step_ex(m, tape, opt, x_noisy, x_clean, nullptr,
                                   &lo, max_grad_norm, exec_opts);
}

/* ========================================================================= */
/* 6. Hugging Face / PyTorch .safetensors Multi-Schema Loader                */
/* ========================================================================= */

static bool unet_arch_has_key(const RCRE_SafeTensorsArchive* arch, const char* key) {
    size_t kl = strlen(key);
    for (size_t i = 0; i < arch->num_tensors; ++i) {
        if (arch->entries[i].name.len == kl &&
            memcmp(arch->entries[i].name.data, key, kl) == 0) {
            return true;
        }
    }
    return false;
}

static const char* unet_map_key(RCRE_UNetWeightSchema schema,
                                const char* native_key,
                                const RCRE_UNetConfig* cfg,
                                rcre_unet_key_map_fn custom_map, void* user_data,
                                char* buf, size_t cap) {
    if (schema == RCRE_UNET_SCHEMA_CUSTOM && custom_map) {
        return custom_map(native_key, buf, cap, user_data);
    }
    if (schema == RCRE_UNET_SCHEMA_NATIVE) {
        return native_key;
    }

    int idx = -1;
    char rest[64] = {0};
    bool is_enc = (sscanf(native_key, "unet.enc%d.%63s", &idx, rest) == 2);
    bool is_dec = (!is_enc && sscanf(native_key, "unet.dec%d.%63s", &idx, rest) == 2);
    bool is_mid = (!is_enc && !is_dec && strncmp(native_key, "unet.mid.", 9) == 0);
    if (is_mid) snprintf(rest, sizeof(rest), "%s", native_key + 9);

    if (schema == RCRE_UNET_SCHEMA_PYTORCH_CLASSIC) {
        if (strcmp(native_key, "unet.out_conv.weight") == 0) { snprintf(buf, cap, "outc.conv.weight"); return buf; }
        if (strcmp(native_key, "unet.out_conv.bias") == 0)   { snprintf(buf, cap, "outc.conv.bias");   return buf; }
        int up_i = -1;
        if (sscanf(native_key, "unet.up%d.%63s", &up_i, rest) == 2) {
            snprintf(buf, cap, "up%d.up.%s", (int)cfg->depth - up_i, rest);
            return buf;
        }
        int step_idx = 0;
        const char* wb = "weight";
        if (strcmp(rest, "conv1.weight") == 0) { step_idx = 0; wb = "weight"; }
        else if (strcmp(rest, "conv1.bias") == 0) { step_idx = 0; wb = "bias"; }
        else if (strcmp(rest, "gn1.weight") == 0 || strcmp(rest, "bn1.weight") == 0) { step_idx = 1; wb = "weight"; }
        else if (strcmp(rest, "gn1.bias") == 0 || strcmp(rest, "bn1.bias") == 0) { step_idx = 1; wb = "bias"; }
        else if (strcmp(rest, "bn1.running_mean") == 0) { step_idx = 1; wb = "running_mean"; }
        else if (strcmp(rest, "bn1.running_var") == 0)  { step_idx = 1; wb = "running_var"; }
        else if (strcmp(rest, "conv2.weight") == 0) { step_idx = (cfg->norm_mode == RCRE_UNET_NORM_NONE) ? 2 : 3; wb = "weight"; }
        else if (strcmp(rest, "conv2.bias") == 0)   { step_idx = (cfg->norm_mode == RCRE_UNET_NORM_NONE) ? 2 : 3; wb = "bias"; }
        else if (strcmp(rest, "gn2.weight") == 0 || strcmp(rest, "bn2.weight") == 0) { step_idx = 4; wb = "weight"; }
        else if (strcmp(rest, "gn2.bias") == 0 || strcmp(rest, "bn2.bias") == 0) { step_idx = 4; wb = "bias"; }
        else if (strcmp(rest, "bn2.running_mean") == 0) { step_idx = 4; wb = "running_mean"; }
        else if (strcmp(rest, "bn2.running_var") == 0)  { step_idx = 4; wb = "running_var"; }
        else return native_key;

        if (is_enc && idx == 0) snprintf(buf, cap, "inc.double_conv.%d.%s", step_idx, wb);
        else if (is_enc)        snprintf(buf, cap, "down%d.maxpool_conv.1.double_conv.%d.%s", idx, step_idx, wb);
        else if (is_mid)        snprintf(buf, cap, "down%d.maxpool_conv.1.double_conv.%d.%s", (int)cfg->depth, step_idx, wb);
        else if (is_dec)        snprintf(buf, cap, "up%d.conv.double_conv.%d.%s", (int)cfg->depth - idx, step_idx, wb);
        else return native_key;
        return buf;
    }

    if (schema == RCRE_UNET_SCHEMA_HF_DIFFUSERS) {
        if (strcmp(native_key, "unet.out_conv.weight") == 0) { snprintf(buf, cap, "conv_out.weight"); return buf; }
        if (strcmp(native_key, "unet.out_conv.bias") == 0)   { snprintf(buf, cap, "conv_out.bias");   return buf; }
        int down_i = -1;
        if (sscanf(native_key, "unet.down%d.%63s", &down_i, rest) == 2) {
            snprintf(buf, cap, "down_blocks.%d.downsamplers.0.conv.%s", down_i, rest);
            return buf;
        }
        const char* mapped_rest = rest;
        if (strcmp(rest, "gn1.weight") == 0 || strcmp(rest, "bn1.weight") == 0) mapped_rest = "norm1.weight";
        else if (strcmp(rest, "gn1.bias") == 0 || strcmp(rest, "bn1.bias") == 0) mapped_rest = "norm1.bias";
        else if (strcmp(rest, "gn2.weight") == 0 || strcmp(rest, "bn2.weight") == 0) mapped_rest = "norm2.weight";
        else if (strcmp(rest, "gn2.bias") == 0 || strcmp(rest, "bn2.bias") == 0) mapped_rest = "norm2.bias";
        else if (strcmp(rest, "skip.weight") == 0) mapped_rest = "conv_shortcut.weight";
        else if (strcmp(rest, "skip.bias") == 0)   mapped_rest = "conv_shortcut.bias";

        if (is_enc)      snprintf(buf, cap, "down_blocks.%d.resnets.0.%s", idx, mapped_rest);
        else if (is_mid) snprintf(buf, cap, "mid_block.resnets.0.%s", mapped_rest);
        else if (is_dec) snprintf(buf, cap, "up_blocks.%d.resnets.0.%s", (int)cfg->depth - 1 - idx, mapped_rest);
        else return native_key;
        return buf;
    }
    return native_key;
}

static int unet_load_from_archive(RCRE_UNet* m, const RCRE_SafeTensorsArchive* arch,
                                  RCRE_UNetWeightSchema schema,
                                  rcre_unet_key_map_fn custom_map, void* user_data,
                                  RCRE_Arena* scratch) {
    if (schema == RCRE_UNET_SCHEMA_AUTO) {
        if (unet_arch_has_key(arch, "unet.enc0.conv1.weight")) schema = RCRE_UNET_SCHEMA_NATIVE;
        else if (unet_arch_has_key(arch, "inc.double_conv.0.weight")) schema = RCRE_UNET_SCHEMA_PYTORCH_CLASSIC;
        else if (unet_arch_has_key(arch, "down_blocks.0.resnets.0.conv1.weight")) schema = RCRE_UNET_SCHEMA_HF_DIFFUSERS;
        else schema = RCRE_UNET_SCHEMA_NATIVE;
    }

    RCRE_Tensor* params[RCRE_UNET_MAX_PARAMS];
    size_t np = rcre_unet_params(m, params, RCRE_UNET_MAX_PARAMS);
    char kbuf[160];

    for (size_t i = 0; i < np; ++i) {
        const char* mapped = unet_map_key(schema, params[i]->label, &m->cfg,
                                          custom_map, user_data, kbuf, sizeof(kbuf));
        RCRE_ArenaTemp t = rcre_arena_temp_begin(scratch);
        RCRE_Tensor loaded = {0};
        int rc = rcre_io_safetensors_get_tensor_f32(arch, mapped, scratch, &loaded);
        if (rc != RCRE_OK || loaded.numel != params[i]->numel) {
            rcre_arena_temp_end(t);
            return (rc != RCRE_OK) ? rc : RCRE_ERR_SHAPE_MISMATCH;
        }
        memcpy(params[i]->data, loaded.data, loaded.numel * sizeof(float));
        rcre_arena_temp_end(t);
    }

    /* Load optional BatchNorm running stats in BATCH_INFER mode */
    if (m->cfg.norm_mode == RCRE_UNET_NORM_BATCH_INFER) {
        for (size_t i = 0; i < m->cfg.depth * 2U + 1U; ++i) {
            RCRE_UNetDoubleConv* b = (i < m->cfg.depth) ? &m->enc[i] :
                                     (i == m->cfg.depth) ? &m->mid : &m->dec[i - m->cfg.depth - 1U];
            RCRE_Tensor* stats[4] = { b->bn1_mean, b->bn1_var, b->bn2_mean, b->bn2_var };
            for (size_t s = 0; s < 4U; ++s) {
                if (!stats[s] || !stats[s]->label) continue;
                const char* mapped = unet_map_key(schema, stats[s]->label, &m->cfg,
                                                  custom_map, user_data, kbuf, sizeof(kbuf));
                RCRE_ArenaTemp t = rcre_arena_temp_begin(scratch);
                RCRE_Tensor loaded = {0};
                if (rcre_io_safetensors_get_tensor_f32(arch, mapped, scratch, &loaded) == RCRE_OK &&
                    loaded.numel == stats[s]->numel) {
                    memcpy(stats[s]->data, loaded.data, loaded.numel * sizeof(float));
                }
                rcre_arena_temp_end(t);
            }
        }
    }
    return RCRE_OK;
}

int rcre_unet_save_safetensors(const RCRE_UNet* m, const char* filepath, RCRE_Arena* scratch) {
    if (!m || !filepath || !scratch) return RCRE_ERR_INVALID_ARG;
    RCRE_Tensor* params[RCRE_UNET_MAX_PARAMS];
    size_t np = rcre_unet_params(m, params, RCRE_UNET_MAX_PARAMS);
    return rcre_gen_save_safetensors(params, np, filepath, scratch);
}

int rcre_unet_load_safetensors_ex(RCRE_UNet* m, const char* filepath,
                                  RCRE_UNetWeightSchema schema,
                                  rcre_unet_key_map_fn custom_map, void* user_data,
                                  RCRE_Arena* scratch) {
    if (!m || !filepath || !scratch) return RCRE_ERR_INVALID_ARG;
    RCRE_SafeTensorsArchive arch;
    int rc = rcre_io_safetensors_open(filepath, &arch);
    if (rc != RCRE_OK) return rc;
    rc = unet_load_from_archive(m, &arch, schema, custom_map, user_data, scratch);
    rcre_io_safetensors_close(&arch);
    return rc;
}

int rcre_unet_load_safetensors_mem(RCRE_UNet* m, const uint8_t* data, size_t size,
                                   RCRE_UNetWeightSchema schema,
                                   rcre_unet_key_map_fn custom_map, void* user_data,
                                   RCRE_Arena* scratch) {
    if (!m || !data || size == 0 || !scratch) return RCRE_ERR_INVALID_ARG;
    RCRE_SafeTensorsArchive arch;
    int rc = rcre_io_safetensors_open_from_buffer(data, size, &arch);
    if (rc != RCRE_OK) return rc;
    rc = unet_load_from_archive(m, &arch, schema, custom_map, user_data, scratch);
    rcre_io_safetensors_close(&arch);
    return rc;
}

/* ========================================================================= */
/* 7. Standard ONNX Protobuf Exporter (onnxruntime-compatible)               */
/* ========================================================================= */

typedef struct {
    uint8_t* data;
    size_t   len;
    size_t   cap;
    bool     oom;
} RCRE_UNetPBBuf;

static void unet_pb_reserve(RCRE_UNetPBBuf* b, size_t add) {
    if (b->oom) return;
    if (b->len + add <= b->cap) return;
    size_t ncap = b->cap ? b->cap * 2U : 1024U;
    while (ncap < b->len + add) ncap *= 2U;
    uint8_t* nb = (uint8_t*)realloc(b->data, ncap);
    if (!nb) { b->oom = true; return; }
    b->data = nb;
    b->cap = ncap;
}

static void unet_pb_varint(RCRE_UNetPBBuf* b, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7FU);
        v >>= 7U;
        if (v != 0) byte |= 0x80U;
        unet_pb_reserve(b, 1);
        if (!b->oom) b->data[b->len++] = byte;
    } while (v != 0);
}

static void unet_pb_raw(RCRE_UNetPBBuf* b, const void* p, size_t n) {
    if (n == 0) return;
    unet_pb_reserve(b, n);
    if (!b->oom) {
        memcpy(b->data + b->len, p, n);
        b->len += n;
    }
}

static void unet_pb_bytes(RCRE_UNetPBBuf* b, uint32_t field, const void* p, size_t n) {
    unet_pb_varint(b, ((uint64_t)field << 3U) | 2U);
    unet_pb_varint(b, (uint64_t)n);
    unet_pb_raw(b, p, n);
}

static void unet_pb_str(RCRE_UNetPBBuf* b, uint32_t field, const char* s) {
    unet_pb_bytes(b, field, s, strlen(s));
}

static void unet_pb_attr_int(RCRE_UNetPBBuf* node, const char* name, int64_t val) {
    RCRE_UNetPBBuf a = {0};
    unet_pb_str(&a, 1, name);
    unet_pb_varint(&a, (3ULL << 3U) | 0U); unet_pb_varint(&a, (uint64_t)val);
    unet_pb_varint(&a, (20ULL << 3U) | 0U); unet_pb_varint(&a, 2ULL); /* INT */
    unet_pb_bytes(node, 5, a.data, a.len);
    free(a.data);
}

static void unet_pb_attr_float(RCRE_UNetPBBuf* node, const char* name, float val) {
    RCRE_UNetPBBuf a = {0};
    unet_pb_str(&a, 1, name);
    unet_pb_varint(&a, (2ULL << 3U) | 5U); unet_pb_raw(&a, &val, 4);
    unet_pb_varint(&a, (20ULL << 3U) | 0U); unet_pb_varint(&a, 1ULL); /* FLOAT */
    unet_pb_bytes(node, 5, a.data, a.len);
    free(a.data);
}

static void unet_pb_attr_str(RCRE_UNetPBBuf* node, const char* name, const char* val) {
    RCRE_UNetPBBuf a = {0};
    unet_pb_str(&a, 1, name);
    unet_pb_str(&a, 4, val);
    unet_pb_varint(&a, (20ULL << 3U) | 0U); unet_pb_varint(&a, 3ULL); /* STRING */
    unet_pb_bytes(node, 5, a.data, a.len);
    free(a.data);
}

static void unet_pb_attr_ints(RCRE_UNetPBBuf* node, const char* name, const int64_t* vals, size_t n) {
    RCRE_UNetPBBuf a = {0};
    unet_pb_str(&a, 1, name);
    for (size_t i = 0; i < n; ++i) {
        unet_pb_varint(&a, (8ULL << 3U) | 0U); /* AttributeProto.ints = field 8 */
        unet_pb_varint(&a, (uint64_t)vals[i]);
    }
    unet_pb_varint(&a, (20ULL << 3U) | 0U); unet_pb_varint(&a, 7ULL); /* INTS */
    unet_pb_bytes(node, 5, a.data, a.len);
    free(a.data);
}

static void unet_pb_add_init_f32(RCRE_UNetPBBuf* graph, const char* name, const RCRE_Tensor* t) {
    RCRE_UNetPBBuf tp = {0};
    for (uint8_t d = 0; d < t->ndim; ++d) {
        unet_pb_varint(&tp, (1ULL << 3U) | 0U);
        unet_pb_varint(&tp, (uint64_t)t->shape[d]);
    }
    unet_pb_varint(&tp, (2ULL << 3U) | 0U); unet_pb_varint(&tp, 1ULL); /* FLOAT */
    unet_pb_str(&tp, 8, name);
    unet_pb_bytes(&tp, 9, t->data, t->numel * sizeof(float));
    unet_pb_bytes(graph, 5, tp.data, tp.len);
    free(tp.data);
}

static void unet_pb_add_init_raw_f32(RCRE_UNetPBBuf* graph, const char* name,
                                     const float* vals, size_t n) {
    RCRE_UNetPBBuf tp = {0};
    unet_pb_varint(&tp, (1ULL << 3U) | 0U); unet_pb_varint(&tp, (uint64_t)n);
    unet_pb_varint(&tp, (2ULL << 3U) | 0U); unet_pb_varint(&tp, 1ULL);
    unet_pb_str(&tp, 8, name);
    unet_pb_bytes(&tp, 9, vals, n * sizeof(float));
    unet_pb_bytes(graph, 5, tp.data, tp.len);
    free(tp.data);
}

static void unet_pb_add_value_info(RCRE_UNetPBBuf* graph, uint32_t field,
                                   const char* name, size_t C) {
    RCRE_UNetPBBuf vi = {0}, ty = {0}, tt = {0}, sh = {0};
    /* dims: [1, C, dynamic("H"), dynamic("W")] */
    size_t vals[2] = { 1, C };
    for (int i = 0; i < 2; ++i) {
        RCRE_UNetPBBuf d = {0};
        unet_pb_varint(&d, (1ULL << 3U) | 0U);
        unet_pb_varint(&d, (uint64_t)vals[i]);
        unet_pb_bytes(&sh, 1, d.data, d.len);
        free(d.data);
    }
    const char* dnames[2] = { "H", "W" };
    for (int i = 0; i < 2; ++i) {
        RCRE_UNetPBBuf d = {0};
        unet_pb_str(&d, 2, dnames[i]);
        unet_pb_bytes(&sh, 1, d.data, d.len);
        free(d.data);
    }
    unet_pb_varint(&tt, (1ULL << 3U) | 0U); unet_pb_varint(&tt, 1ULL); /* FLOAT */
    unet_pb_bytes(&tt, 2, sh.data, sh.len);
    unet_pb_bytes(&ty, 1, tt.data, tt.len);
    unet_pb_str(&vi, 1, name);
    unet_pb_bytes(&vi, 2, ty.data, ty.len);
    unet_pb_bytes(graph, field, vi.data, vi.len);
    free(sh.data); free(tt.data); free(ty.data); free(vi.data);
}

static void unet_pb_emit_act(RCRE_UNetPBBuf* g, const RCRE_UNetConfig* cfg,
                             const char* in_name, char* out_name, size_t out_cap, int* nid) {
    if (cfg->act_mode == RCRE_UNET_ACT_SILU) {
        char sig_name[64];
        snprintf(sig_name, sizeof(sig_name), "t_%d", (*nid)++);
        RCRE_UNetPBBuf n1 = {0};
        unet_pb_str(&n1, 1, in_name); unet_pb_str(&n1, 2, sig_name); unet_pb_str(&n1, 4, "Sigmoid");
        unet_pb_bytes(g, 1, n1.data, n1.len); free(n1.data);

        snprintf(out_name, out_cap, "t_%d", (*nid)++);
        RCRE_UNetPBBuf n2 = {0};
        unet_pb_str(&n2, 1, in_name); unet_pb_str(&n2, 1, sig_name);
        unet_pb_str(&n2, 2, out_name); unet_pb_str(&n2, 4, "Mul");
        unet_pb_bytes(g, 1, n2.data, n2.len); free(n2.data);
    } else if (cfg->act_mode == RCRE_UNET_ACT_LEAKY_RELU) {
        snprintf(out_name, out_cap, "t_%d", (*nid)++);
        RCRE_UNetPBBuf n = {0};
        unet_pb_str(&n, 1, in_name); unet_pb_str(&n, 2, out_name); unet_pb_str(&n, 4, "LeakyRelu");
        unet_pb_attr_float(&n, "alpha", cfg->leaky_slope);
        unet_pb_bytes(g, 1, n.data, n.len); free(n.data);
    } else {
        snprintf(out_name, out_cap, "t_%d", (*nid)++);
        RCRE_UNetPBBuf n = {0};
        unet_pb_str(&n, 1, in_name); unet_pb_str(&n, 2, out_name); unet_pb_str(&n, 4, "Relu");
        unet_pb_bytes(g, 1, n.data, n.len); free(n.data);
    }
}

static void unet_pb_emit_conv(RCRE_UNetPBBuf* g, const char* in_name,
                              const RCRE_Tensor* w, const RCRE_Tensor* b,
                              int64_t stride, int64_t pad,
                              char* out_name, size_t out_cap, int* nid) {
    unet_pb_add_init_f32(g, w->label, w);
    unet_pb_add_init_f32(g, b->label, b);
    snprintf(out_name, out_cap, "t_%d", (*nid)++);
    RCRE_UNetPBBuf n = {0};
    unet_pb_str(&n, 1, in_name);
    unet_pb_str(&n, 1, w->label);
    unet_pb_str(&n, 1, b->label);
    unet_pb_str(&n, 2, out_name);
    unet_pb_str(&n, 4, "Conv");
    int64_t ks[2] = { (int64_t)w->shape[2], (int64_t)w->shape[3] };
    int64_t st[2] = { stride, stride };
    int64_t pd[4] = { pad, pad, pad, pad };
    unet_pb_attr_ints(&n, "kernel_shape", ks, 2);
    unet_pb_attr_ints(&n, "strides", st, 2);
    unet_pb_attr_ints(&n, "pads", pd, 4);
    unet_pb_bytes(g, 1, n.data, n.len);
    free(n.data);
}

static void unet_pb_emit_norm(RCRE_UNetPBBuf* g, const RCRE_UNetConfig* cfg,
                              const char* in_name, const RCRE_Tensor* nw, const RCRE_Tensor* nb,
                              const RCRE_Tensor* mean, const RCRE_Tensor* var, size_t num_groups,
                              char* out_name, size_t out_cap, int* nid) {
    if (cfg->norm_mode == RCRE_UNET_NORM_NONE) {
        snprintf(out_name, out_cap, "%s", in_name);
        return;
    }
    unet_pb_add_init_f32(g, nw->label, nw);
    unet_pb_add_init_f32(g, nb->label, nb);
    snprintf(out_name, out_cap, "t_%d", (*nid)++);
    RCRE_UNetPBBuf n = {0};
    unet_pb_str(&n, 1, in_name);
    unet_pb_str(&n, 1, nw->label);
    unet_pb_str(&n, 1, nb->label);
    if (cfg->norm_mode == RCRE_UNET_NORM_GROUP) {
        unet_pb_str(&n, 2, out_name);
        unet_pb_str(&n, 4, "GroupNormalization");
        unet_pb_attr_int(&n, "num_groups", (int64_t)num_groups);
        unet_pb_attr_float(&n, "epsilon", 1e-5f);
    } else {
        unet_pb_add_init_f32(g, mean->label, mean);
        unet_pb_add_init_f32(g, var->label, var);
        unet_pb_str(&n, 1, mean->label);
        unet_pb_str(&n, 1, var->label);
        unet_pb_str(&n, 2, out_name);
        unet_pb_str(&n, 4, "BatchNormalization");
        unet_pb_attr_float(&n, "epsilon", 1e-5f);
    }
    unet_pb_bytes(g, 1, n.data, n.len);
    free(n.data);
}

static void unet_pb_emit_dconv(RCRE_UNetPBBuf* g, const RCRE_UNetConfig* cfg,
                               const RCRE_UNetDoubleConv* b, const char* in_name,
                               char* out_name, size_t out_cap, int* nid) {
    char t1[64], t2[64], t3[64], t4[64], t5[64];
    int64_t pad = cfg->same_padding ? 1 : 0;
    unet_pb_emit_conv(g, in_name, b->conv1_w, b->conv1_b, 1, pad, t1, sizeof(t1), nid);
    unet_pb_emit_norm(g, cfg, t1, b->norm1_w, b->norm1_b, b->bn1_mean, b->bn1_var, b->num_groups, t2, sizeof(t2), nid);
    unet_pb_emit_act(g, cfg, t2, t3, sizeof(t3), nid);
    unet_pb_emit_conv(g, t3, b->conv2_w, b->conv2_b, 1, pad, t4, sizeof(t4), nid);
    unet_pb_emit_norm(g, cfg, t4, b->norm2_w, b->norm2_b, b->bn2_mean, b->bn2_var, b->num_groups, t5, sizeof(t5), nid);

    if (cfg->residual_blocks && b->skip_w) {
        char sr[64], sa[64];
        unet_pb_emit_conv(g, in_name, b->skip_w, b->skip_b, 1, 0, sr, sizeof(sr), nid);
        snprintf(sa, sizeof(sa), "t_%d", (*nid)++);
        RCRE_UNetPBBuf add = {0};
        unet_pb_str(&add, 1, t5); unet_pb_str(&add, 1, sr);
        unet_pb_str(&add, 2, sa); unet_pb_str(&add, 4, "Add");
        unet_pb_bytes(g, 1, add.data, add.len); free(add.data);
        unet_pb_emit_act(g, cfg, sa, out_name, out_cap, nid);
    } else {
        unet_pb_emit_act(g, cfg, t5, out_name, out_cap, nid);
    }
}

int rcre_unet_export_onnx(const RCRE_UNet* m, const char* filepath, RCRE_Arena* scratch) {
    (void)scratch;
    if (!m || !filepath) return RCRE_ERR_INVALID_ARG;

    RCRE_UNetPBBuf g = {0};
    int nid = 0;
    const char* cur = "input";
    char skip_names[RCRE_UNET_MAX_DEPTH][64];
    char cur_buf[64], tmp_buf[64];
    const float scales2x[4] = { 1.0f, 1.0f, 2.0f, 2.0f };
    bool emitted_scales = false;

    /* Encoder */
    for (size_t i = 0; i < m->cfg.depth; ++i) {
        unet_pb_emit_dconv(&g, &m->cfg, &m->enc[i], cur, skip_names[i], sizeof(skip_names[i]), &nid);
        if (m->cfg.down_mode == RCRE_UNET_DOWN_STRIDED) {
            unet_pb_emit_conv(&g, skip_names[i], m->down_w[i], m->down_b[i], 2, 1, cur_buf, sizeof(cur_buf), &nid);
        } else {
            snprintf(cur_buf, sizeof(cur_buf), "t_%d", nid++);
            RCRE_UNetPBBuf pn = {0};
            unet_pb_str(&pn, 1, skip_names[i]);
            unet_pb_str(&pn, 2, cur_buf);
            unet_pb_str(&pn, 4, (m->cfg.down_mode == RCRE_UNET_DOWN_AVGPOOL) ? "AveragePool" : "MaxPool");
            int64_t ks[2] = { 2, 2 }, st[2] = { 2, 2 };
            unet_pb_attr_ints(&pn, "kernel_shape", ks, 2);
            unet_pb_attr_ints(&pn, "strides", st, 2);
            unet_pb_bytes(&g, 1, pn.data, pn.len);
            free(pn.data);
        }
        cur = cur_buf;
    }

    /* Mid */
    unet_pb_emit_dconv(&g, &m->cfg, &m->mid, cur, tmp_buf, sizeof(tmp_buf), &nid);
    snprintf(cur_buf, sizeof(cur_buf), "%s", tmp_buf);
    cur = cur_buf;

    /* Decoder */
    for (size_t i = m->cfg.depth; i > 0; --i) {
        size_t idx = i - 1U;
        char up_name[64], cat_name[64], dec_out[64];
        if (m->cfg.up_mode == RCRE_UNET_UP_TRANSPOSE) {
            unet_pb_add_init_f32(&g, m->up_w[idx]->label, m->up_w[idx]);
            unet_pb_add_init_f32(&g, m->up_b[idx]->label, m->up_b[idx]);
            snprintf(up_name, sizeof(up_name), "t_%d", nid++);
            RCRE_UNetPBBuf ct = {0};
            unet_pb_str(&ct, 1, cur);
            unet_pb_str(&ct, 1, m->up_w[idx]->label);
            unet_pb_str(&ct, 1, m->up_b[idx]->label);
            unet_pb_str(&ct, 2, up_name);
            unet_pb_str(&ct, 4, "ConvTranspose");
            int64_t ks[2] = { 2, 2 }, st[2] = { 2, 2 };
            unet_pb_attr_ints(&ct, "kernel_shape", ks, 2);
            unet_pb_attr_ints(&ct, "strides", st, 2);
            unet_pb_bytes(&g, 1, ct.data, ct.len);
            free(ct.data);
        } else {
            if (!emitted_scales) {
                unet_pb_add_init_raw_f32(&g, "rcre_scales_2x", scales2x, 4);
                emitted_scales = true;
            }
            snprintf(up_name, sizeof(up_name), "t_%d", nid++);
            RCRE_UNetPBBuf rz = {0};
            unet_pb_str(&rz, 1, cur);
            unet_pb_str(&rz, 1, ""); /* roi */
            unet_pb_str(&rz, 1, "rcre_scales_2x");
            unet_pb_str(&rz, 2, up_name);
            unet_pb_str(&rz, 4, "Resize");
            unet_pb_attr_str(&rz, "mode", (m->cfg.up_mode == RCRE_UNET_UP_NEAREST) ? "nearest" : "linear");
            unet_pb_attr_str(&rz, "coordinate_transformation_mode", "half_pixel");
            unet_pb_bytes(&g, 1, rz.data, rz.len);
            free(rz.data);
        }

        snprintf(cat_name, sizeof(cat_name), "t_%d", nid++);
        RCRE_UNetPBBuf cc = {0};
        unet_pb_str(&cc, 1, up_name);
        unet_pb_str(&cc, 1, skip_names[idx]);
        unet_pb_str(&cc, 2, cat_name);
        unet_pb_str(&cc, 4, "Concat");
        unet_pb_attr_int(&cc, "axis", 1);
        unet_pb_bytes(&g, 1, cc.data, cc.len);
        free(cc.data);

        unet_pb_emit_dconv(&g, &m->cfg, &m->dec[idx], cat_name, dec_out, sizeof(dec_out), &nid);
        snprintf(cur_buf, sizeof(cur_buf), "%s", dec_out);
        cur = cur_buf;
    }

    /* Output head */
    char head_name[64];
    unet_pb_emit_conv(&g, cur, m->out_conv_w, m->out_conv_b, 1, 0, head_name, sizeof(head_name), &nid);
    if (m->cfg.global_residual) {
        RCRE_UNetPBBuf add = {0};
        unet_pb_str(&add, 1, head_name);
        unet_pb_str(&add, 1, "input");
        unet_pb_str(&add, 2, "output");
        unet_pb_str(&add, 4, "Add");
        unet_pb_bytes(&g, 1, add.data, add.len);
        free(add.data);
    } else {
        RCRE_UNetPBBuf id = {0};
        unet_pb_str(&id, 1, head_name);
        unet_pb_str(&id, 2, "output");
        unet_pb_str(&id, 4, "Identity");
        unet_pb_bytes(&g, 1, id.data, id.len);
        free(id.data);
    }

    unet_pb_str(&g, 2, "rcre_unet");
    unet_pb_add_value_info(&g, 11, "input", m->cfg.in_channels);
    unet_pb_add_value_info(&g, 12, "output", m->cfg.out_channels);

    /* Wrap in ModelProto (ir_version=10 for opset 21 GroupNorm, else ir_version=8 opset 13) */
    RCRE_UNetPBBuf model = {0};
    bool need_opset21 = (m->cfg.norm_mode == RCRE_UNET_NORM_GROUP);
    int64_t ir_ver = need_opset21 ? 10 : 8;
    int64_t opset_ver = need_opset21 ? 21 : 13;

    unet_pb_varint(&model, (1ULL << 3U) | 0U); unet_pb_varint(&model, (uint64_t)ir_ver);
    unet_pb_str(&model, 2, "rcre");
    unet_pb_bytes(&model, 7, g.data, g.len);

    RCRE_UNetPBBuf oi = {0};
    unet_pb_str(&oi, 1, "");
    unet_pb_varint(&oi, (2ULL << 3U) | 0U); unet_pb_varint(&oi, (uint64_t)opset_ver);
    unet_pb_bytes(&model, 8, oi.data, oi.len);

    free(oi.data);
    free(g.data);
    if (model.oom) {
        free(model.data);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    int rc = rcre_io_write_atomic(filepath, model.data, model.len);
    free(model.data);
    return rc;
}
