/**
 * @file text_dit.c
 * @brief Text-Conditioned Diffusion Transformer (RCRE_TextDiT) with CFG & Streaming DDIM
 *        and 4x Spatial Convolutional VAE (RCRE_SpatialVAE) for Latent Diffusion.
 *
 * Part of Recep's Code Run Everywhere (RCRE).
 * Strict ISO C23 compliant, zero external dependencies, zero hot-loop heap allocations.
 */

#include "rcre_gen.h"
#include "rng_internal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const char* gen_td_fmt_label(RCRE_Arena* arena, const char* prefix, size_t layer, const char* name) {
    char* buf = (char*)rcre_arena_alloc(arena, 56, 8);
    if (!buf) return nullptr;
    snprintf(buf, 56, "%s.b%zu.%s", prefix, layer, name);
    return buf;
}

/* ========================================================================= */
/* 1. Text-Conditioned Diffusion Transformer (RCRE_TextDiT)                  */
/* ========================================================================= */

RCRE_TextDiT* rcre_textdit_create(RCRE_Arena* arena, RCRE_TextDiTConfig cfg, uint64_t* rng) {
    if (!arena || !rng || cfg.in_channels == 0 || cfg.patch_size == 0 ||
        cfg.height == 0 || cfg.width == 0 ||
        (cfg.height % cfg.patch_size) != 0 || (cfg.width % cfg.patch_size) != 0 ||
        cfg.embed_dim < 2 || (cfg.embed_dim & 1U) != 0 ||
        cfg.num_heads == 0 || (cfg.embed_dim % cfg.num_heads) != 0 ||
        cfg.num_layers == 0 || cfg.mlp_dim == 0 ||
        cfg.vocab_size == 0 || cfg.max_tokens == 0) {
        return nullptr;
    }

    RCRE_TextDiT* m = (RCRE_TextDiT*)rcre_arena_alloc(arena, sizeof(RCRE_TextDiT), alignof(RCRE_TextDiT));
    if (!m) return nullptr;
    memset(m, 0, sizeof(*m));

    m->cfg         = cfg;
    m->num_patches = (cfg.height / cfg.patch_size) * (cfg.width / cfg.patch_size);
    m->patch_dim   = cfg.in_channels * cfg.patch_size * cfg.patch_size;
    size_t C       = cfg.embed_dim;
    size_t M       = cfg.mlp_dim;

    /* Image patch embedder */
    m->patch_w = rcre_tensor_alloc_2d(arena, m->patch_dim, C);
    m->patch_b = rcre_tensor_alloc_1d(arena, C);
    m->pos_emb = rcre_tensor_alloc_2d(arena, m->num_patches, C);

    /* Timestep MLP */
    m->time_fc1_w = rcre_tensor_alloc_2d(arena, C, C);
    m->time_fc1_b = rcre_tensor_alloc_1d(arena, C);
    m->time_fc2_w = rcre_tensor_alloc_2d(arena, C, C);
    m->time_fc2_b = rcre_tensor_alloc_1d(arena, C);

    /* 1-layer Sequence-Aware Transformer Text Encoder */
    m->txt_tok_emb = rcre_tensor_alloc_2d(arena, cfg.vocab_size, C);
    m->txt_pos_emb = rcre_tensor_alloc_2d(arena, cfg.max_tokens, C);
    m->txt_ln1_g   = rcre_tensor_alloc_1d(arena, C);
    m->txt_ln1_b   = rcre_tensor_alloc_1d(arena, C);
    m->txt_wq      = rcre_tensor_alloc_2d(arena, C, C);
    m->txt_bq      = rcre_tensor_alloc_1d(arena, C);
    m->txt_wk      = rcre_tensor_alloc_2d(arena, C, C);
    m->txt_bk      = rcre_tensor_alloc_1d(arena, C);
    m->txt_wv      = rcre_tensor_alloc_2d(arena, C, C);
    m->txt_bv      = rcre_tensor_alloc_1d(arena, C);
    m->txt_wo      = rcre_tensor_alloc_2d(arena, C, C);
    m->txt_bo      = rcre_tensor_alloc_1d(arena, C);
    m->txt_ln2_g   = rcre_tensor_alloc_1d(arena, C);
    m->txt_ln2_b   = rcre_tensor_alloc_1d(arena, C);
    m->txt_fc1_w   = rcre_tensor_alloc_2d(arena, C, M);
    m->txt_fc1_b   = rcre_tensor_alloc_1d(arena, M);
    m->txt_fc2_w   = rcre_tensor_alloc_2d(arena, M, C);
    m->txt_fc2_b   = rcre_tensor_alloc_1d(arena, C);
    m->txt_ln_f_g  = rcre_tensor_alloc_1d(arena, C);
    m->txt_ln_f_b  = rcre_tensor_alloc_1d(arena, C);
    m->txt_proj1_w = rcre_tensor_alloc_2d(arena, C, C);
    m->txt_proj1_b = rcre_tensor_alloc_1d(arena, C);
    m->txt_proj2_w = rcre_tensor_alloc_2d(arena, C, C);
    m->txt_proj2_b = rcre_tensor_alloc_1d(arena, C);

    /* DiT blocks & final head */
    m->blocks      = (RCRE_DiTBlock*)rcre_arena_alloc(arena, cfg.num_layers * sizeof(RCRE_DiTBlock), alignof(RCRE_DiTBlock));
    m->final_ada_w = rcre_tensor_alloc_2d(arena, C, 2U * C);
    m->final_ada_b = rcre_tensor_alloc_1d(arena, 2U * C);
    m->final_w     = rcre_tensor_alloc_2d(arena, C, m->patch_dim);
    m->final_b     = rcre_tensor_alloc_1d(arena, m->patch_dim);

    if (!m->patch_w || !m->patch_b || !m->pos_emb ||
        !m->time_fc1_w || !m->time_fc1_b || !m->time_fc2_w || !m->time_fc2_b ||
        !m->txt_tok_emb || !m->txt_pos_emb || !m->txt_ln1_g || !m->txt_ln1_b ||
        !m->txt_wq || !m->txt_bq || !m->txt_wk || !m->txt_bk ||
        !m->txt_wv || !m->txt_bv || !m->txt_wo || !m->txt_bo ||
        !m->txt_ln2_g || !m->txt_ln2_b || !m->txt_fc1_w || !m->txt_fc1_b ||
        !m->txt_fc2_w || !m->txt_fc2_b || !m->txt_ln_f_g || !m->txt_ln_f_b ||
        !m->txt_proj1_w || !m->txt_proj1_b || !m->txt_proj2_w || !m->txt_proj2_b ||
        !m->blocks || !m->final_ada_w || !m->final_ada_b || !m->final_w || !m->final_b) {
        return nullptr;
    }

    /* Standard DiT / Transformer initializations */
    rcre_tensor_init_xavier(m->patch_w, m->patch_dim, C, rng);
    rcre_tensor_fill_normal(m->pos_emb, 0.0f, 0.02f, rng);
    rcre_tensor_init_xavier(m->time_fc1_w, C, C, rng);
    rcre_tensor_init_xavier(m->time_fc2_w, C, C, rng);

    rcre_tensor_fill_normal(m->txt_tok_emb, 0.0f, 0.02f, rng);
    rcre_tensor_fill_normal(m->txt_pos_emb, 0.0f, 0.02f, rng);
    rcre_tensor_ones(m->txt_ln1_g);
    rcre_tensor_ones(m->txt_ln2_g);
    rcre_tensor_ones(m->txt_ln_f_g);
    rcre_tensor_init_xavier(m->txt_wq, C, C, rng);
    rcre_tensor_init_xavier(m->txt_wk, C, C, rng);
    rcre_tensor_init_xavier(m->txt_wv, C, C, rng);
    rcre_tensor_init_xavier(m->txt_wo, C, C, rng);
    rcre_tensor_init_xavier(m->txt_fc1_w, C, M, rng);
    rcre_tensor_init_xavier(m->txt_fc2_w, M, C, rng);
    rcre_tensor_init_xavier(m->txt_proj1_w, C, C, rng);
    rcre_tensor_init_xavier(m->txt_proj2_w, C, C, rng);

    /* AdaLN-Zero output head starts at zero */
    rcre_tensor_zeros(m->final_ada_w);
    rcre_tensor_zeros(m->final_ada_b);
    rcre_tensor_zeros(m->final_w);
    rcre_tensor_zeros(m->final_b);

    m->patch_w->label     = "tdit.patch.w";     m->patch_b->label     = "tdit.patch.b";
    m->pos_emb->label     = "tdit.pos_emb";
    m->time_fc1_w->label  = "tdit.time1.w";     m->time_fc1_b->label  = "tdit.time1.b";
    m->time_fc2_w->label  = "tdit.time2.w";     m->time_fc2_b->label  = "tdit.time2.b";
    m->txt_tok_emb->label = "tdit.txt.tok_emb"; m->txt_pos_emb->label = "tdit.txt.pos_emb";
    m->txt_ln1_g->label   = "tdit.txt.ln1.g";   m->txt_ln1_b->label   = "tdit.txt.ln1.b";
    m->txt_wq->label      = "tdit.txt.wq";      m->txt_bq->label      = "tdit.txt.bq";
    m->txt_wk->label      = "tdit.txt.wk";      m->txt_bk->label      = "tdit.txt.bk";
    m->txt_wv->label      = "tdit.txt.wv";      m->txt_bv->label      = "tdit.txt.bv";
    m->txt_wo->label      = "tdit.txt.wo";      m->txt_bo->label      = "tdit.txt.bo";
    m->txt_ln2_g->label   = "tdit.txt.ln2.g";   m->txt_ln2_b->label   = "tdit.txt.ln2.b";
    m->txt_fc1_w->label   = "tdit.txt.fc1.w";   m->txt_fc1_b->label   = "tdit.txt.fc1.b";
    m->txt_fc2_w->label   = "tdit.txt.fc2.w";   m->txt_fc2_b->label   = "tdit.txt.fc2.b";
    m->txt_ln_f_g->label  = "tdit.txt.lnf.g";   m->txt_ln_f_b->label  = "tdit.txt.lnf.b";
    m->txt_proj1_w->label = "tdit.txt.proj1.w"; m->txt_proj1_b->label = "tdit.txt.proj1.b";
    m->txt_proj2_w->label = "tdit.txt.proj2.w"; m->txt_proj2_b->label = "tdit.txt.proj2.b";
    m->final_ada_w->label = "tdit.final_ada.w"; m->final_ada_b->label = "tdit.final_ada.b";
    m->final_w->label     = "tdit.final.w";     m->final_b->label     = "tdit.final.b";

    for (size_t l = 0; l < cfg.num_layers; ++l) {
        RCRE_DiTBlock* b = &m->blocks[l];
        b->ada_w = rcre_tensor_alloc_2d(arena, C, 6U * C);
        b->ada_b = rcre_tensor_alloc_1d(arena, 6U * C);
        b->wq    = rcre_tensor_alloc_2d(arena, C, C); b->bq = rcre_tensor_alloc_1d(arena, C);
        b->wk    = rcre_tensor_alloc_2d(arena, C, C); b->bk = rcre_tensor_alloc_1d(arena, C);
        b->wv    = rcre_tensor_alloc_2d(arena, C, C); b->bv = rcre_tensor_alloc_1d(arena, C);
        b->wo    = rcre_tensor_alloc_2d(arena, C, C); b->bo = rcre_tensor_alloc_1d(arena, C);
        b->fc1_w = rcre_tensor_alloc_2d(arena, C, M); b->fc1_b = rcre_tensor_alloc_1d(arena, M);
        b->fc2_w = rcre_tensor_alloc_2d(arena, M, C); b->fc2_b = rcre_tensor_alloc_1d(arena, C);

        if (!b->ada_w || !b->ada_b || !b->wq || !b->bq || !b->wk || !b->bk ||
            !b->wv || !b->bv || !b->wo || !b->bo || !b->fc1_w || !b->fc1_b ||
            !b->fc2_w || !b->fc2_b) {
            return nullptr;
        }

        rcre_tensor_zeros(b->ada_w);
        rcre_tensor_zeros(b->ada_b);
        rcre_tensor_init_xavier(b->wq, C, C, rng);
        rcre_tensor_init_xavier(b->wk, C, C, rng);
        rcre_tensor_init_xavier(b->wv, C, C, rng);
        rcre_tensor_init_xavier(b->wo, C, C, rng);
        rcre_tensor_init_xavier(b->fc1_w, C, M, rng);
        rcre_tensor_init_xavier(b->fc2_w, M, C, rng);

        b->ada_w->label = gen_td_fmt_label(arena, "tdit", l, "ada.w");
        b->ada_b->label = gen_td_fmt_label(arena, "tdit", l, "ada.b");
        b->wq->label    = gen_td_fmt_label(arena, "tdit", l, "wq");
        b->bq->label    = gen_td_fmt_label(arena, "tdit", l, "bq");
        b->wk->label    = gen_td_fmt_label(arena, "tdit", l, "wk");
        b->bk->label    = gen_td_fmt_label(arena, "tdit", l, "bk");
        b->wv->label    = gen_td_fmt_label(arena, "tdit", l, "wv");
        b->bv->label    = gen_td_fmt_label(arena, "tdit", l, "bv");
        b->wo->label    = gen_td_fmt_label(arena, "tdit", l, "wo");
        b->bo->label    = gen_td_fmt_label(arena, "tdit", l, "bo");
        b->fc1_w->label = gen_td_fmt_label(arena, "tdit", l, "fc1.w");
        b->fc1_b->label = gen_td_fmt_label(arena, "tdit", l, "fc1.b");
        b->fc2_w->label = gen_td_fmt_label(arena, "tdit", l, "fc2.w");
        b->fc2_b->label = gen_td_fmt_label(arena, "tdit", l, "fc2.b");
    }

    return m;
}

size_t rcre_textdit_param_count(const RCRE_TextDiT* m) {
    if (!m) return 0;
    /* 3 (patch/pos) + 4 (time) + 24 (text encoder) + 4 (final) = 35 base params */
    return 35U + m->cfg.num_layers * 14U;
}

size_t rcre_textdit_params(const RCRE_TextDiT* m, RCRE_Tensor** out_params, size_t max_params) {
    size_t needed = rcre_textdit_param_count(m);
    if (!m || !out_params || max_params < needed) return 0;
    size_t pos = 0;

    out_params[pos++] = m->patch_w;
    out_params[pos++] = m->patch_b;
    out_params[pos++] = m->pos_emb;

    out_params[pos++] = m->time_fc1_w;
    out_params[pos++] = m->time_fc1_b;
    out_params[pos++] = m->time_fc2_w;
    out_params[pos++] = m->time_fc2_b;

    out_params[pos++] = m->txt_tok_emb;
    out_params[pos++] = m->txt_pos_emb;
    out_params[pos++] = m->txt_ln1_g;
    out_params[pos++] = m->txt_ln1_b;
    out_params[pos++] = m->txt_wq;
    out_params[pos++] = m->txt_bq;
    out_params[pos++] = m->txt_wk;
    out_params[pos++] = m->txt_bk;
    out_params[pos++] = m->txt_wv;
    out_params[pos++] = m->txt_bv;
    out_params[pos++] = m->txt_wo;
    out_params[pos++] = m->txt_bo;
    out_params[pos++] = m->txt_ln2_g;
    out_params[pos++] = m->txt_ln2_b;
    out_params[pos++] = m->txt_fc1_w;
    out_params[pos++] = m->txt_fc1_b;
    out_params[pos++] = m->txt_fc2_w;
    out_params[pos++] = m->txt_fc2_b;
    out_params[pos++] = m->txt_ln_f_g;
    out_params[pos++] = m->txt_ln_f_b;
    out_params[pos++] = m->txt_proj1_w;
    out_params[pos++] = m->txt_proj1_b;
    out_params[pos++] = m->txt_proj2_w;
    out_params[pos++] = m->txt_proj2_b;

    for (size_t l = 0; l < m->cfg.num_layers; ++l) {
        const RCRE_DiTBlock* b = &m->blocks[l];
        out_params[pos++] = b->ada_w; out_params[pos++] = b->ada_b;
        out_params[pos++] = b->wq;    out_params[pos++] = b->bq;
        out_params[pos++] = b->wk;    out_params[pos++] = b->bk;
        out_params[pos++] = b->wv;    out_params[pos++] = b->bv;
        out_params[pos++] = b->wo;    out_params[pos++] = b->bo;
        out_params[pos++] = b->fc1_w; out_params[pos++] = b->fc1_b;
        out_params[pos++] = b->fc2_w; out_params[pos++] = b->fc2_b;
    }

    out_params[pos++] = m->final_ada_w;
    out_params[pos++] = m->final_ada_b;
    out_params[pos++] = m->final_w;
    out_params[pos++] = m->final_b;
    return pos;
}

RCRE_Tensor* rcre_textdit_encode_text(
    const RCRE_TextDiT* m, RCRE_TensorTape* tape,
    const size_t* token_ids, size_t batch_size)
{
    if (!m || !tape || !token_ids || batch_size == 0) return nullptr;
    size_t L = m->cfg.max_tokens;
    size_t C = m->cfg.embed_dim;

    RCRE_Tensor* flat_emb = rcre_autograd_embed_lookup(tape, m->txt_tok_emb, token_ids, batch_size * L);
    if (!flat_emb) return nullptr;

    size_t seq_shape[3] = { batch_size, L, C };
    RCRE_Tensor* h = rcre_autograd_reshape(tape, flat_emb, seq_shape, 3);
    h = rcre_autograd_add_pos_emb_3d(tape, h, m->txt_pos_emb);

    /* 1-layer Pre-LN Transformer Encoder block */
    RCRE_Tensor* h1 = rcre_autograd_layernorm(tape, h, m->txt_ln1_g, m->txt_ln1_b, 1e-5f);
    RCRE_Tensor* q  = rcre_autograd_linear(tape, h1, m->txt_wq, m->txt_bq);
    RCRE_Tensor* k  = rcre_autograd_linear(tape, h1, m->txt_wk, m->txt_bk);
    RCRE_Tensor* v  = rcre_autograd_linear(tape, h1, m->txt_wv, m->txt_bv);
    RCRE_Tensor* a  = rcre_autograd_mhsa(tape, q, k, v, m->cfg.num_heads);
    a = rcre_autograd_linear(tape, a, m->txt_wo, m->txt_bo);
    h = rcre_autograd_add(tape, h, a);

    RCRE_Tensor* h2 = rcre_autograd_layernorm(tape, h, m->txt_ln2_g, m->txt_ln2_b, 1e-5f);
    RCRE_Tensor* mlp = rcre_autograd_linear(tape, h2, m->txt_fc1_w, m->txt_fc1_b);
    mlp = rcre_autograd_gelu(tape, mlp);
    mlp = rcre_autograd_linear(tape, mlp, m->txt_fc2_w, m->txt_fc2_b);
    h = rcre_autograd_add(tape, h, mlp);

    h = rcre_autograd_layernorm(tape, h, m->txt_ln_f_g, m->txt_ln_f_b, 1e-5f);
    RCRE_Tensor* pooled = rcre_autograd_mean_pool_seq(tape, h);
    RCRE_Tensor* proj = rcre_autograd_linear(tape, pooled, m->txt_proj1_w, m->txt_proj1_b);
    proj = rcre_autograd_silu(tape, proj);
    return rcre_autograd_linear(tape, proj, m->txt_proj2_w, m->txt_proj2_b);
}

RCRE_Tensor* rcre_textdit_forward_cond(
    const RCRE_TextDiT* m, RCRE_TensorTape* tape,
    RCRE_Tensor* x_t, const float* timesteps, RCRE_Tensor* txt_emb)
{
    if (!m || !tape || !x_t || !timesteps || !txt_emb ||
        x_t->ndim != 4 ||
        x_t->shape[1] != m->cfg.in_channels ||
        x_t->shape[2] != m->cfg.height ||
        x_t->shape[3] != m->cfg.width ||
        txt_emb->ndim != 2 ||
        txt_emb->shape[0] != x_t->shape[0] ||
        txt_emb->shape[1] != m->cfg.embed_dim) {
        return nullptr;
    }

    size_t N = x_t->shape[0];
    size_t C = m->cfg.embed_dim;

    /* 1. Patchify + linear projection + positional embedding */
    RCRE_Tensor* x = rcre_autograd_patchify(tape, x_t, m->cfg.patch_size);
    x = rcre_autograd_linear(tape, x, m->patch_w, m->patch_b);
    x = rcre_autograd_add_pos_emb_3d(tape, x, m->pos_emb);

    /* 2. Conditioning vector c = silu(time_mlp(sin(t)) + txt_emb) */
    RCRE_Tensor* t_emb = rcre_sinusoidal_timestep_embed(tape->arena, timesteps, N, C);
    t_emb = rcre_autograd_linear(tape, t_emb, m->time_fc1_w, m->time_fc1_b);
    t_emb = rcre_autograd_silu(tape, t_emb);
    t_emb = rcre_autograd_linear(tape, t_emb, m->time_fc2_w, m->time_fc2_b);

    RCRE_Tensor* c = rcre_autograd_add(tape, t_emb, txt_emb);
    RCRE_Tensor* c_act = rcre_autograd_silu(tape, c);

    /* 3. DiT Blocks with AdaLN-Zero modulation */
    for (size_t l = 0; l < m->cfg.num_layers; ++l) {
        const RCRE_DiTBlock* b = &m->blocks[l];
        RCRE_Tensor* mod       = rcre_autograd_linear(tape, c_act, b->ada_w, b->ada_b);
        RCRE_Tensor* shift_msa = rcre_autograd_slice_cols(tape, mod, 0U * C, C);
        RCRE_Tensor* scale_msa = rcre_autograd_slice_cols(tape, mod, 1U * C, C);
        RCRE_Tensor* gate_msa  = rcre_autograd_slice_cols(tape, mod, 2U * C, C);
        RCRE_Tensor* shift_mlp = rcre_autograd_slice_cols(tape, mod, 3U * C, C);
        RCRE_Tensor* scale_mlp = rcre_autograd_slice_cols(tape, mod, 4U * C, C);
        RCRE_Tensor* gate_mlp  = rcre_autograd_slice_cols(tape, mod, 5U * C, C);

        RCRE_Tensor* h1 = rcre_autograd_layernorm(tape, x, nullptr, nullptr, 1e-5f);
        h1 = rcre_autograd_adaln_3d(tape, h1, scale_msa, shift_msa);
        RCRE_Tensor* q = rcre_autograd_linear(tape, h1, b->wq, b->bq);
        RCRE_Tensor* k = rcre_autograd_linear(tape, h1, b->wk, b->bk);
        RCRE_Tensor* v = rcre_autograd_linear(tape, h1, b->wv, b->bv);
        RCRE_Tensor* a = rcre_autograd_mhsa(tape, q, k, v, m->cfg.num_heads);
        a = rcre_autograd_linear(tape, a, b->wo, b->bo);
        x = rcre_autograd_add(tape, x, rcre_autograd_gate_3d(tape, a, gate_msa));

        RCRE_Tensor* h2 = rcre_autograd_layernorm(tape, x, nullptr, nullptr, 1e-5f);
        h2 = rcre_autograd_adaln_3d(tape, h2, scale_mlp, shift_mlp);
        RCRE_Tensor* mlp = rcre_autograd_linear(tape, h2, b->fc1_w, b->fc1_b);
        mlp = rcre_autograd_gelu(tape, mlp);
        mlp = rcre_autograd_linear(tape, mlp, b->fc2_w, b->fc2_b);
        x = rcre_autograd_add(tape, x, rcre_autograd_gate_3d(tape, mlp, gate_mlp));
    }

    /* 4. Final AdaLN-Zero + unpatchify */
    RCRE_Tensor* fmod    = rcre_autograd_linear(tape, c_act, m->final_ada_w, m->final_ada_b);
    RCRE_Tensor* shift_f = rcre_autograd_slice_cols(tape, fmod, 0, C);
    RCRE_Tensor* scale_f = rcre_autograd_slice_cols(tape, fmod, C, C);

    RCRE_Tensor* hf = rcre_autograd_layernorm(tape, x, nullptr, nullptr, 1e-5f);
    hf = rcre_autograd_adaln_3d(tape, hf, scale_f, shift_f);
    RCRE_Tensor* patches = rcre_autograd_linear(tape, hf, m->final_w, m->final_b);
    return rcre_autograd_unpatchify(tape, patches, m->cfg.in_channels, m->cfg.height, m->cfg.width, m->cfg.patch_size);
}

RCRE_Tensor* rcre_textdit_forward(
    const RCRE_TextDiT* m, RCRE_TensorTape* tape,
    RCRE_Tensor* x_t, const float* timesteps, const size_t* token_ids)
{
    if (!m || !tape || !x_t || !timesteps || !token_ids) return nullptr;
    RCRE_Tensor* txt_emb = rcre_textdit_encode_text(m, tape, token_ids, x_t->shape[0]);
    if (!txt_emb) return nullptr;
    return rcre_textdit_forward_cond(m, tape, x_t, timesteps, txt_emb);
}

int rcre_textdit_ddim_init(
    RCRE_TextDiTDdimState* st,
    const RCRE_TextDiT* m,
    const RCRE_DiffSchedule* sched,
    RCRE_Arena* state_arena,
    RCRE_Arena* scratch,
    const size_t* prompt_tokens,
    size_t ddim_steps,
    float guidance_scale,
    float eta,
    float clip_limit,
    uint64_t seed)
{
    if (!st || !m || !sched || !state_arena || !scratch || !prompt_tokens ||
        ddim_steps == 0 || ddim_steps > sched->num_steps) {
        return RCRE_ERR_INVALID_ARG;
    }

    memset(st, 0, sizeof(*st));
    st->model          = m;
    st->sched          = sched;
    st->total_steps    = ddim_steps;
    st->cur_step       = 0;
    st->guidance_scale = guidance_scale;
    st->eta            = eta;
    st->clip_limit     = (clip_limit > 0.0f) ? clip_limit : 1.0f;
    st->rng_state      = (seed != 0) ? seed : 0x9E3779B97F4A7C15ULL;

    st->x = rcre_tensor_alloc_4d(state_arena, 1, m->cfg.in_channels, m->cfg.height, m->cfg.width);
    st->x0_pred = rcre_tensor_alloc_4d(state_arena, 1, m->cfg.in_channels, m->cfg.height, m->cfg.width);
    st->txt_cond = rcre_tensor_alloc_2d(state_arena, 1, m->cfg.embed_dim);
    st->txt_uncond = rcre_tensor_alloc_2d(state_arena, 1, m->cfg.embed_dim);
    if (!st->x || !st->x0_pred || !st->txt_cond || !st->txt_uncond) {
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    /* Initial Gaussian noise x_T ~ N(0, I) */
    rcre_tensor_fill_normal(st->x, 0.0f, 1.0f, &st->rng_state);
    memcpy(st->x0_pred->data, st->x->data, st->x->numel * sizeof(float));

    /* Precompute conditional & unconditional text embeddings ONCE */
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(scratch, 256);
    if (!tape) {
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    size_t L = m->cfg.max_tokens;
    size_t* null_tokens = (size_t*)rcre_arena_alloc(scratch, L * sizeof(size_t), alignof(size_t));
    if (!null_tokens) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    memset(null_tokens, 0, L * sizeof(size_t));

    RCRE_Tensor* tc = rcre_textdit_encode_text(m, tape, prompt_tokens, 1);
    if (!tc) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_INVALID_ARG;
    }
    memcpy(st->txt_cond->data, tc->data, m->cfg.embed_dim * sizeof(float));

    rcre_tensor_tape_reset(tape);
    RCRE_Tensor* tu = rcre_textdit_encode_text(m, tape, null_tokens, 1);
    if (!tu) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_INVALID_ARG;
    }
    memcpy(st->txt_uncond->data, tu->data, m->cfg.embed_dim * sizeof(float));

    rcre_tensor_tape_destroy(tape);
    rcre_arena_temp_end(tmp);
    return RCRE_OK;
}

int rcre_textdit_ddim_step(RCRE_TextDiTDdimState* st, RCRE_Arena* scratch) {
    if (!st || !st->model || !st->sched || !st->x || !scratch) return RCRE_ERR_INVALID_ARG;
    if (st->cur_step >= st->total_steps) return 0;

    const RCRE_TextDiT* m = st->model;
    const RCRE_DiffSchedule* sched = st->sched;
    size_t k = st->cur_step;
    size_t K = st->total_steps;
    size_t T = sched->num_steps;

    size_t t = (K == 1) ? (T - 1U) : ((T - 1U) * (K - 1U - k)) / (K - 1U);
    bool is_last = (k + 1U == K);
    size_t t_prev = is_last ? 0U : ((T - 1U) * (K - 2U - k)) / (K - 1U);

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(scratch, 2048);
    if (!tape) {
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    size_t numel = st->x->numel;
    float* eps_buf = (float*)rcre_arena_alloc(scratch, numel * sizeof(float), 64);
    if (!eps_buf) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    bool use_cfg = (fabsf(st->guidance_scale - 1.0f) > 1e-4f);
    if (!use_cfg) {
        float t_arr[1] = { (float)t };
        RCRE_Tensor* eps_c = rcre_textdit_forward_cond(m, tape, st->x, t_arr, st->txt_cond);
        if (!eps_c) {
            rcre_tensor_tape_destroy(tape);
            rcre_arena_temp_end(tmp);
            return RCRE_ERR_INVALID_ARG;
        }
        memcpy(eps_buf, eps_c->data, numel * sizeof(float));
    } else {
        /* Batched N=2 pass: [0] = unconditional, [1] = conditional */
        RCRE_Tensor* x2 = rcre_tensor_alloc_4d(scratch, 2, m->cfg.in_channels, m->cfg.height, m->cfg.width);
        RCRE_Tensor* c2 = rcre_tensor_alloc_2d(scratch, 2, m->cfg.embed_dim);
        if (!x2 || !c2) {
            rcre_tensor_tape_destroy(tape);
            rcre_arena_temp_end(tmp);
            return RCRE_ERR_OUT_OF_MEMORY;
        }
        float* x2d = rcre_tensor_f32_data(x2);
        memcpy(x2d,         st->x->data, numel * sizeof(float));
        memcpy(x2d + numel, st->x->data, numel * sizeof(float));

        float* c2d = rcre_tensor_f32_data(c2);
        memcpy(c2d,                     st->txt_uncond->data, m->cfg.embed_dim * sizeof(float));
        memcpy(c2d + m->cfg.embed_dim,  st->txt_cond->data,   m->cfg.embed_dim * sizeof(float));

        float t_arr[2] = { (float)t, (float)t };
        RCRE_Tensor* eps2 = rcre_textdit_forward_cond(m, tape, x2, t_arr, c2);
        if (!eps2) {
            rcre_tensor_tape_destroy(tape);
            rcre_arena_temp_end(tmp);
            return RCRE_ERR_INVALID_ARG;
        }
        const float* eu = rcre_tensor_f32_data(eps2);
        const float* ec = eu + numel;
        float gs = st->guidance_scale;
        for (size_t i = 0; i < numel; ++i) {
            eps_buf[i] = eu[i] + gs * (ec[i] - eu[i]);
        }
    }

    /* DDIM update */
    float ab_t    = sched->alpha_bar[t];
    float ab_prev = is_last ? 1.0f : sched->alpha_bar[t_prev];
    float sa_t    = sqrtf(ab_t);
    float som_t   = sqrtf(fmaxf(0.0f, 1.0f - ab_t));
    float sa_prev = sqrtf(ab_prev);

    float sigma = 0.0f;
    if (!is_last && st->eta > 0.0f) {
        float ratio = (1.0f - ab_prev) / fmaxf(1e-12f, 1.0f - ab_t);
        float inner = ratio * fmaxf(0.0f, 1.0f - ab_t / fmaxf(1e-12f, ab_prev));
        sigma = st->eta * sqrtf(fmaxf(0.0f, inner));
    }
    float dir_coeff = sqrtf(fmaxf(0.0f, 1.0f - ab_prev - sigma * sigma));
    float lim = st->clip_limit;

    float* xd  = rcre_tensor_f32_data(st->x);
    float* x0d = rcre_tensor_f32_data(st->x0_pred);
    for (size_t i = 0; i < numel; ++i) {
        float x0_hat = (xd[i] - som_t * eps_buf[i]) / fmaxf(1e-12f, sa_t);
        if (x0_hat < -lim) x0_hat = -lim;
        if (x0_hat >  lim) x0_hat =  lim;
        x0d[i] = x0_hat;
        float nxt = sa_prev * x0_hat + dir_coeff * eps_buf[i];
        if (sigma > 0.0f) nxt += sigma * rcre_rng_gaussian_f32(&st->rng_state, 0.0f, 1.0f);
        xd[i] = nxt;
    }

    rcre_tensor_tape_destroy(tape);
    rcre_arena_temp_end(tmp);

    st->cur_step++;
    return (st->cur_step < st->total_steps) ? 1 : 0;
}

int rcre_textdit_flow_init(
    RCRE_TextDiTDdimState* st,
    const RCRE_TextDiT* m,
    RCRE_Arena* state_arena,
    RCRE_Arena* scratch,
    const size_t* prompt_tokens,
    size_t flow_steps,
    float guidance_scale,
    float clip_limit,
    uint64_t seed)
{
    if (!st || !m || !state_arena || !scratch || !prompt_tokens || flow_steps == 0) {
        return RCRE_ERR_INVALID_ARG;
    }

    memset(st, 0, sizeof(*st));
    st->model          = m;
    st->sched          = nullptr;
    st->total_steps    = flow_steps;
    st->cur_step       = 0;
    st->guidance_scale = guidance_scale;
    st->eta            = 0.0f;
    st->clip_limit     = (clip_limit > 0.0f) ? clip_limit : 1.0f;
    st->rng_state      = (seed != 0) ? seed : 0x9E3779B97F4A7C15ULL;

    st->x          = rcre_tensor_alloc_4d(state_arena, 1, m->cfg.in_channels, m->cfg.height, m->cfg.width);
    st->x0_pred    = rcre_tensor_alloc_4d(state_arena, 1, m->cfg.in_channels, m->cfg.height, m->cfg.width);
    st->txt_cond   = rcre_tensor_alloc_2d(state_arena, 1, m->cfg.embed_dim);
    st->txt_uncond = rcre_tensor_alloc_2d(state_arena, 1, m->cfg.embed_dim);
    if (!st->x || !st->x0_pred || !st->txt_cond || !st->txt_uncond) {
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    rcre_tensor_fill_normal(st->x, 0.0f, 1.0f, &st->rng_state);
    memcpy(st->x0_pred->data, st->x->data, st->x->numel * sizeof(float));

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(scratch, 256);
    if (!tape) {
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    size_t L = m->cfg.max_tokens;
    size_t* null_tokens = (size_t*)rcre_arena_alloc(scratch, L * sizeof(size_t), alignof(size_t));
    if (!null_tokens) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    memset(null_tokens, 0, L * sizeof(size_t));

    RCRE_Tensor* tc = rcre_textdit_encode_text(m, tape, prompt_tokens, 1);
    if (!tc) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_INVALID_ARG;
    }
    memcpy(st->txt_cond->data, tc->data, m->cfg.embed_dim * sizeof(float));

    rcre_tensor_tape_reset(tape);
    RCRE_Tensor* tu = rcre_textdit_encode_text(m, tape, null_tokens, 1);
    if (!tu) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_INVALID_ARG;
    }
    memcpy(st->txt_uncond->data, tu->data, m->cfg.embed_dim * sizeof(float));

    rcre_tensor_tape_destroy(tape);
    rcre_arena_temp_end(tmp);
    return RCRE_OK;
}

int rcre_textdit_flow_step(RCRE_TextDiTDdimState* st, RCRE_Arena* scratch) {
    if (!st || !st->model || !st->x || !scratch) return RCRE_ERR_INVALID_ARG;
    if (st->cur_step >= st->total_steps) return 0;

    const RCRE_TextDiT* m = st->model;
    float dt = 1.0f / (float)st->total_steps;
    float t_val = 1.0f - (float)st->cur_step * dt;
    float t_emb_in = t_val * 100.0f;
    bool is_last = (st->cur_step + 1U == st->total_steps);

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    RCRE_TensorTape* tape = rcre_tensor_tape_create(scratch, 2048);
    if (!tape) {
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    size_t numel = st->x->numel;
    float* v_buf = (float*)rcre_arena_alloc(scratch, numel * sizeof(float), 64);
    if (!v_buf) {
        rcre_tensor_tape_destroy(tape);
        rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }

    bool use_cfg = (fabsf(st->guidance_scale - 1.0f) > 1e-4f);
    if (!use_cfg) {
        float t_arr[1] = { t_emb_in };
        RCRE_Tensor* vc = rcre_textdit_forward_cond(m, tape, st->x, t_arr, st->txt_cond);
        if (!vc) {
            rcre_tensor_tape_destroy(tape);
            rcre_arena_temp_end(tmp);
            return RCRE_ERR_INVALID_ARG;
        }
        memcpy(v_buf, vc->data, numel * sizeof(float));
    } else {
        RCRE_Tensor* x2 = rcre_tensor_alloc_4d(scratch, 2, m->cfg.in_channels, m->cfg.height, m->cfg.width);
        RCRE_Tensor* c2 = rcre_tensor_alloc_2d(scratch, 2, m->cfg.embed_dim);
        if (!x2 || !c2) {
            rcre_tensor_tape_destroy(tape);
            rcre_arena_temp_end(tmp);
            return RCRE_ERR_OUT_OF_MEMORY;
        }
        float* x2d = rcre_tensor_f32_data(x2);
        memcpy(x2d,         st->x->data, numel * sizeof(float));
        memcpy(x2d + numel, st->x->data, numel * sizeof(float));

        float* c2d = rcre_tensor_f32_data(c2);
        memcpy(c2d,                    st->txt_uncond->data, m->cfg.embed_dim * sizeof(float));
        memcpy(c2d + m->cfg.embed_dim, st->txt_cond->data,   m->cfg.embed_dim * sizeof(float));

        float t_arr[2] = { t_emb_in, t_emb_in };
        RCRE_Tensor* v2 = rcre_textdit_forward_cond(m, tape, x2, t_arr, c2);
        if (!v2) {
            rcre_tensor_tape_destroy(tape);
            rcre_arena_temp_end(tmp);
            return RCRE_ERR_INVALID_ARG;
        }
        const float* vu = rcre_tensor_f32_data(v2);
        const float* vc = vu + numel;
        float gs = st->guidance_scale;
        for (size_t i = 0; i < numel; ++i) {
            v_buf[i] = vu[i] + gs * (vc[i] - vu[i]);
        }
    }

    float lim = st->clip_limit;
    float* xd  = rcre_tensor_f32_data(st->x);
    float* x0d = rcre_tensor_f32_data(st->x0_pred);
    for (size_t i = 0; i < numel; ++i) {
        float x0_hat = xd[i] - t_val * v_buf[i];
        if (x0_hat < -lim) x0_hat = -lim;
        if (x0_hat >  lim) x0_hat =  lim;
        x0d[i] = x0_hat;

        float nxt = xd[i] - dt * v_buf[i];
        if (is_last) {
            if (nxt < -lim) nxt = -lim;
            if (nxt >  lim) nxt =  lim;
        }
        xd[i] = nxt;
    }

    rcre_tensor_tape_destroy(tape);
    rcre_arena_temp_end(tmp);

    st->cur_step++;
    return (st->cur_step < st->total_steps) ? 1 : 0;
}

/* ========================================================================= */
/* 2. Spatial Convolutional VAE (RCRE_SpatialVAE)                            */
/* ========================================================================= */

RCRE_SpatialVAE* rcre_spatialvae_create(RCRE_Arena* arena, RCRE_SpatialVAEConfig cfg, uint64_t* rng) {
    if (!arena || !rng || cfg.in_channels == 0 || cfg.base_channels == 0 ||
        cfg.latent_channels == 0 || cfg.height < 4 || cfg.width < 4 ||
        (cfg.height % 4U) != 0 || (cfg.width % 4U) != 0) {
        return nullptr;
    }

    RCRE_SpatialVAE* m = (RCRE_SpatialVAE*)rcre_arena_alloc(arena, sizeof(RCRE_SpatialVAE), alignof(RCRE_SpatialVAE));
    if (!m) return nullptr;
    memset(m, 0, sizeof(*m));

    if (cfg.latent_scale <= 0.0f) cfg.latent_scale = 1.0f;
    m->cfg      = cfg;
    m->latent_h = cfg.height / 4U;
    m->latent_w = cfg.width / 4U;

    size_t C  = cfg.base_channels;
    size_t C2 = cfg.base_channels * 2U;
    size_t Z  = cfg.latent_channels;
    size_t IC = cfg.in_channels;

    /* Encoder */
    m->enc_conv1_w = rcre_tensor_alloc_4d(arena, C,  IC, 3, 3);
    m->enc_conv1_b = rcre_tensor_alloc_1d(arena, C);
    m->enc_conv2_w = rcre_tensor_alloc_4d(arena, C2, C,  3, 3);
    m->enc_conv2_b = rcre_tensor_alloc_1d(arena, C2);
    m->enc_res1_w  = rcre_tensor_alloc_4d(arena, C2, C2, 3, 3);
    m->enc_res1_b  = rcre_tensor_alloc_1d(arena, C2);
    m->enc_mu_w    = rcre_tensor_alloc_4d(arena, Z,  C2, 3, 3);
    m->enc_mu_b    = rcre_tensor_alloc_1d(arena, Z);
    m->enc_lv_w    = rcre_tensor_alloc_4d(arena, Z,  C2, 3, 3);
    m->enc_lv_b    = rcre_tensor_alloc_1d(arena, Z);

    /* Decoder */
    m->dec_in_w    = rcre_tensor_alloc_4d(arena, C2, Z,  3, 3);
    m->dec_in_b    = rcre_tensor_alloc_1d(arena, C2);
    m->dec_res1_w  = rcre_tensor_alloc_4d(arena, C2, C2, 3, 3);
    m->dec_res1_b  = rcre_tensor_alloc_1d(arena, C2);
    m->dec_up1_w   = rcre_tensor_alloc_4d(arena, C,  C2, 3, 3);
    m->dec_up1_b   = rcre_tensor_alloc_1d(arena, C);
    m->dec_res2_w  = rcre_tensor_alloc_4d(arena, C,  C,  3, 3);
    m->dec_res2_b  = rcre_tensor_alloc_1d(arena, C);
    m->dec_up2_w   = rcre_tensor_alloc_4d(arena, C,  C,  3, 3);
    m->dec_up2_b   = rcre_tensor_alloc_1d(arena, C);
    m->dec_out_w   = rcre_tensor_alloc_4d(arena, IC, C,  3, 3);
    m->dec_out_b   = rcre_tensor_alloc_1d(arena, IC);

    if (!m->enc_conv1_w || !m->enc_conv1_b || !m->enc_conv2_w || !m->enc_conv2_b ||
        !m->enc_res1_w  || !m->enc_res1_b  || !m->enc_mu_w    || !m->enc_mu_b    ||
        !m->enc_lv_w    || !m->enc_lv_b    || !m->dec_in_w    || !m->dec_in_b    ||
        !m->dec_res1_w  || !m->dec_res1_b  || !m->dec_up1_w   || !m->dec_up1_b   ||
        !m->dec_res2_w  || !m->dec_res2_b  || !m->dec_up2_w   || !m->dec_up2_b   ||
        !m->dec_out_w   || !m->dec_out_b) {
        return nullptr;
    }

    rcre_tensor_init_he(m->enc_conv1_w, IC * 9U, rng);
    rcre_tensor_init_he(m->enc_conv2_w, C  * 9U, rng);
    rcre_tensor_init_he(m->enc_res1_w,  C2 * 9U, rng);
    rcre_tensor_init_xavier(m->enc_mu_w, C2 * 9U, Z, rng);
    rcre_tensor_fill_normal(m->enc_lv_w, 0.0f, 0.02f, rng);
    rcre_tensor_fill(m->enc_lv_b, -0.5f);

    rcre_tensor_init_he(m->dec_in_w,   Z  * 9U, rng);
    rcre_tensor_init_he(m->dec_res1_w, C2 * 9U, rng);
    rcre_tensor_init_he(m->dec_up1_w,  C2 * 9U, rng);
    rcre_tensor_init_he(m->dec_res2_w, C  * 9U, rng);
    rcre_tensor_init_he(m->dec_up2_w,  C  * 9U, rng);
    rcre_tensor_init_xavier(m->dec_out_w, C * 9U, IC, rng);

    m->enc_conv1_w->label = "svae.enc1.w"; m->enc_conv1_b->label = "svae.enc1.b";
    m->enc_conv2_w->label = "svae.enc2.w"; m->enc_conv2_b->label = "svae.enc2.b";
    m->enc_res1_w->label  = "svae.eres.w"; m->enc_res1_b->label  = "svae.eres.b";
    m->enc_mu_w->label    = "svae.mu.w";   m->enc_mu_b->label    = "svae.mu.b";
    m->enc_lv_w->label    = "svae.lv.w";   m->enc_lv_b->label    = "svae.lv.b";
    m->dec_in_w->label    = "svae.din.w";  m->dec_in_b->label    = "svae.din.b";
    m->dec_res1_w->label  = "svae.dres1.w";m->dec_res1_b->label  = "svae.dres1.b";
    m->dec_up1_w->label   = "svae.dup1.w"; m->dec_up1_b->label   = "svae.dup1.b";
    m->dec_res2_w->label  = "svae.dres2.w";m->dec_res2_b->label  = "svae.dres2.b";
    m->dec_up2_w->label   = "svae.dup2.w"; m->dec_up2_b->label   = "svae.dup2.b";
    m->dec_out_w->label   = "svae.dout.w"; m->dec_out_b->label   = "svae.dout.b";

    return m;
}

size_t rcre_spatialvae_params(const RCRE_SpatialVAE* m, RCRE_Tensor** out_params, size_t max_params) {
    if (!m || !out_params || max_params < RCRE_SPATIALVAE_NUM_PARAMS) return 0;
    size_t pos = 0;
    out_params[pos++] = m->enc_conv1_w; out_params[pos++] = m->enc_conv1_b;
    out_params[pos++] = m->enc_conv2_w; out_params[pos++] = m->enc_conv2_b;
    out_params[pos++] = m->enc_res1_w;  out_params[pos++] = m->enc_res1_b;
    out_params[pos++] = m->enc_mu_w;    out_params[pos++] = m->enc_mu_b;
    out_params[pos++] = m->enc_lv_w;    out_params[pos++] = m->enc_lv_b;
    out_params[pos++] = m->dec_in_w;    out_params[pos++] = m->dec_in_b;
    out_params[pos++] = m->dec_res1_w;  out_params[pos++] = m->dec_res1_b;
    out_params[pos++] = m->dec_up1_w;   out_params[pos++] = m->dec_up1_b;
    out_params[pos++] = m->dec_res2_w;  out_params[pos++] = m->dec_res2_b;
    out_params[pos++] = m->dec_up2_w;   out_params[pos++] = m->dec_up2_b;
    out_params[pos++] = m->dec_out_w;   out_params[pos++] = m->dec_out_b;
    return pos;
}

int rcre_spatialvae_encode(
    const RCRE_SpatialVAE* m, RCRE_TensorTape* tape, RCRE_Tensor* x,
    RCRE_Tensor** out_mu, RCRE_Tensor** out_logvar)
{
    if (!m || !tape || !x || !out_mu || !out_logvar || x->ndim != 4 ||
        x->shape[1] != m->cfg.in_channels ||
        x->shape[2] != m->cfg.height ||
        x->shape[3] != m->cfg.width) {
        return RCRE_ERR_INVALID_ARG;
    }

    RCRE_Tensor* h = rcre_autograd_conv2d(tape, x, m->enc_conv1_w, 2, 1);
    h = rcre_autograd_add_bias_4d(tape, h, m->enc_conv1_b);
    h = rcre_autograd_silu(tape, h);

    h = rcre_autograd_conv2d(tape, h, m->enc_conv2_w, 2, 1);
    h = rcre_autograd_add_bias_4d(tape, h, m->enc_conv2_b);
    h = rcre_autograd_silu(tape, h);

    RCRE_Tensor* r = rcre_autograd_conv2d(tape, h, m->enc_res1_w, 1, 1);
    r = rcre_autograd_add_bias_4d(tape, r, m->enc_res1_b);
    r = rcre_autograd_silu(tape, r);
    h = rcre_autograd_add(tape, h, r);

    RCRE_Tensor* mu = rcre_autograd_conv2d(tape, h, m->enc_mu_w, 1, 1);
    mu = rcre_autograd_add_bias_4d(tape, mu, m->enc_mu_b);
    RCRE_Tensor* lv = rcre_autograd_conv2d(tape, h, m->enc_lv_w, 1, 1);
    lv = rcre_autograd_add_bias_4d(tape, lv, m->enc_lv_b);
    if (!mu || !lv) return RCRE_ERR_OUT_OF_MEMORY;

    *out_mu     = mu;
    *out_logvar = lv;
    return RCRE_OK;
}

RCRE_Tensor* rcre_spatialvae_decode(
    const RCRE_SpatialVAE* m, RCRE_TensorTape* tape, RCRE_Tensor* z)
{
    if (!m || !tape || !z || z->ndim != 4 ||
        z->shape[1] != m->cfg.latent_channels ||
        z->shape[2] != m->latent_h ||
        z->shape[3] != m->latent_w) {
        return nullptr;
    }

    RCRE_Tensor* z_in = z;
    if (m->cfg.latent_scale > 0.0f && fabsf(m->cfg.latent_scale - 1.0f) > 1e-6f) {
        z_in = rcre_autograd_scale(tape, z, 1.0f / m->cfg.latent_scale);
    }

    RCRE_Tensor* h = rcre_autograd_conv2d(tape, z_in, m->dec_in_w, 1, 1);
    h = rcre_autograd_add_bias_4d(tape, h, m->dec_in_b);
    h = rcre_autograd_silu(tape, h);

    RCRE_Tensor* r1 = rcre_autograd_conv2d(tape, h, m->dec_res1_w, 1, 1);
    r1 = rcre_autograd_add_bias_4d(tape, r1, m->dec_res1_b);
    r1 = rcre_autograd_silu(tape, r1);
    h = rcre_autograd_add(tape, h, r1);

    h = rcre_autograd_upsample2d_nearest(tape, h, 2);
    h = rcre_autograd_conv2d(tape, h, m->dec_up1_w, 1, 1);
    h = rcre_autograd_add_bias_4d(tape, h, m->dec_up1_b);
    h = rcre_autograd_silu(tape, h);

    RCRE_Tensor* r2 = rcre_autograd_conv2d(tape, h, m->dec_res2_w, 1, 1);
    r2 = rcre_autograd_add_bias_4d(tape, r2, m->dec_res2_b);
    r2 = rcre_autograd_silu(tape, r2);
    h = rcre_autograd_add(tape, h, r2);

    h = rcre_autograd_upsample2d_nearest(tape, h, 2);
    h = rcre_autograd_conv2d(tape, h, m->dec_up2_w, 1, 1);
    h = rcre_autograd_add_bias_4d(tape, h, m->dec_up2_b);
    h = rcre_autograd_silu(tape, h);

    h = rcre_autograd_conv2d(tape, h, m->dec_out_w, 1, 1);
    h = rcre_autograd_add_bias_4d(tape, h, m->dec_out_b);
    return rcre_autograd_tanh(tape, h);
}
