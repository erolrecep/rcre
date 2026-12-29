/**
 * @file autograd_ir.c
 * @brief Primitive reverse-mode autograd & composite NN ops built purely on 26 UOps.
 */

#include "rcre_ir.h"
#include <math.h>
#include <string.h>

static constexpr double AGIR_LOG2E = 1.44269504088896340736;
static constexpr double AGIR_LN2   = 0.69314718055994530942;
static constexpr double AGIR_PI_2  = 1.57079632679489661923;

/* ========================================================================= */
/* Composite Math & NN Ops (zero bespoke backward rules!)                    */
/* ========================================================================= */

RCRE_NODISCARD int32_t rcre_ir_sub(RCRE_IRGraph* g, int32_t a, int32_t b) {
    int32_t nb = rcre_ir_unary(g, RCRE_UOP_NEG, b);
    return (nb < 0) ? -1 : rcre_ir_binary(g, RCRE_UOP_ADD, a, nb);
}

RCRE_NODISCARD int32_t rcre_ir_div(RCRE_IRGraph* g, int32_t a, int32_t b) {
    int32_t rb = rcre_ir_unary(g, RCRE_UOP_RECIP, b);
    return (rb < 0) ? -1 : rcre_ir_binary(g, RCRE_UOP_MUL, a, rb);
}

RCRE_NODISCARD int32_t rcre_ir_exp(RCRE_IRGraph* g, int32_t x) {
    int32_t c = rcre_ir_const_scalar(g, (float)AGIR_LOG2E);
    int32_t scaled = rcre_ir_binary(g, RCRE_UOP_MUL, x, c);
    return (scaled < 0) ? -1 : rcre_ir_unary(g, RCRE_UOP_EXP2, scaled);
}

RCRE_NODISCARD int32_t rcre_ir_log(RCRE_IRGraph* g, int32_t x) {
    int32_t l2 = rcre_ir_unary(g, RCRE_UOP_LOG2, x);
    int32_t c = rcre_ir_const_scalar(g, (float)AGIR_LN2);
    return (l2 < 0) ? -1 : rcre_ir_binary(g, RCRE_UOP_MUL, l2, c);
}

RCRE_NODISCARD int32_t rcre_ir_relu(RCRE_IRGraph* g, int32_t x) {
    int32_t z = rcre_ir_const_scalar(g, 0.0f);
    return rcre_ir_binary(g, RCRE_UOP_MAX, x, z);
}

RCRE_NODISCARD int32_t rcre_ir_sigmoid(RCRE_IRGraph* g, int32_t x) {
    int32_t nx = rcre_ir_unary(g, RCRE_UOP_NEG, x);
    int32_t e = rcre_ir_exp(g, nx);
    int32_t one = rcre_ir_const_scalar(g, 1.0f);
    int32_t den = rcre_ir_binary(g, RCRE_UOP_ADD, one, e);
    return rcre_ir_unary(g, RCRE_UOP_RECIP, den);
}

RCRE_NODISCARD int32_t rcre_ir_tanh(RCRE_IRGraph* g, int32_t x) {
    int32_t two = rcre_ir_const_scalar(g, 2.0f);
    int32_t one = rcre_ir_const_scalar(g, 1.0f);
    int32_t s = rcre_ir_sigmoid(g, rcre_ir_binary(g, RCRE_UOP_MUL, two, x));
    return rcre_ir_sub(g, rcre_ir_binary(g, RCRE_UOP_MUL, two, s), one);
}

RCRE_NODISCARD int32_t rcre_ir_silu(RCRE_IRGraph* g, int32_t x) {
    int32_t s = rcre_ir_sigmoid(g, x);
    return rcre_ir_binary(g, RCRE_UOP_MUL, x, s);
}

RCRE_NODISCARD int32_t rcre_ir_gelu(RCRE_IRGraph* g, int32_t x) {
    /* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
    int32_t x2 = rcre_ir_binary(g, RCRE_UOP_MUL, x, x);
    int32_t x3 = rcre_ir_binary(g, RCRE_UOP_MUL, x2, x);
    int32_t c1 = rcre_ir_const_scalar(g, 0.044715f);
    int32_t c2 = rcre_ir_const_scalar(g, 0.7978845608f);
    int32_t inner = rcre_ir_binary(g, RCRE_UOP_MUL, c2,
        rcre_ir_binary(g, RCRE_UOP_ADD, x, rcre_ir_binary(g, RCRE_UOP_MUL, c1, x3)));
    int32_t one = rcre_ir_const_scalar(g, 1.0f);
    int32_t half = rcre_ir_const_scalar(g, 0.5f);
    int32_t t = rcre_ir_binary(g, RCRE_UOP_ADD, one, rcre_ir_tanh(g, inner));
    return rcre_ir_binary(g, RCRE_UOP_MUL, rcre_ir_binary(g, RCRE_UOP_MUL, half, x), t);
}

RCRE_NODISCARD int32_t rcre_ir_mean(RCRE_IRGraph* g, int32_t x, uint8_t axis, bool keepdim) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn || axis >= rcre_st_ndim(&xn->st)) return -1;
    size_t len = rcre_st_shape(&xn->st)[axis];
    int32_t s = rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, x, axis, keepdim);
    int32_t inv = rcre_ir_const_scalar(g, 1.0f / (float)len);
    return rcre_ir_binary(g, RCRE_UOP_MUL, s, inv);
}

RCRE_NODISCARD int32_t rcre_ir_softmax(RCRE_IRGraph* g, int32_t x, uint8_t axis) {
    int32_t mx = rcre_ir_reduce(g, RCRE_UOP_REDUCE_MAX, x, axis, true);
    int32_t shifted = rcre_ir_sub(g, x, mx);
    int32_t e = rcre_ir_exp(g, shifted);
    int32_t s = rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, e, axis, true);
    return rcre_ir_div(g, e, s);
}

RCRE_NODISCARD int32_t rcre_ir_layernorm(RCRE_IRGraph* g, int32_t x, int32_t gamma,
                                         int32_t beta, float eps) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn) return -1;
    uint8_t last = (uint8_t)(rcre_st_ndim(&xn->st) - 1);
    int32_t mu = rcre_ir_mean(g, x, last, true);
    int32_t diff = rcre_ir_sub(g, x, mu);
    int32_t var = rcre_ir_mean(g, rcre_ir_binary(g, RCRE_UOP_MUL, diff, diff), last, true);
    int32_t ec = rcre_ir_const_scalar(g, eps);
    int32_t inv_std = rcre_ir_unary(g, RCRE_UOP_RECIP,
        rcre_ir_unary(g, RCRE_UOP_SQRT, rcre_ir_binary(g, RCRE_UOP_ADD, var, ec)));
    int32_t norm = rcre_ir_binary(g, RCRE_UOP_MUL, diff, inv_std);
    if (gamma >= 0) norm = rcre_ir_binary(g, RCRE_UOP_MUL, norm, gamma);
    if (beta >= 0)  norm = rcre_ir_binary(g, RCRE_UOP_ADD, norm, beta);
    return norm;
}

RCRE_NODISCARD int32_t rcre_ir_groupnorm(RCRE_IRGraph* g, int32_t x, int32_t gamma,
                                         int32_t beta, size_t num_groups, float eps) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn || rcre_st_ndim(&xn->st) != 4 || num_groups == 0) return -1;
    const size_t* s = rcre_st_shape(&xn->st);
    size_t N = s[0], C = s[1], H = s[2], W = s[3];
    if ((C % num_groups) != 0) return -1;
    size_t gs[3] = {N, num_groups, (C / num_groups) * H * W};
    int32_t xr = rcre_ir_reshape(g, x, gs, 3);
    int32_t mu = rcre_ir_mean(g, xr, 2, true);
    int32_t diff = rcre_ir_sub(g, xr, mu);
    int32_t var = rcre_ir_mean(g, rcre_ir_binary(g, RCRE_UOP_MUL, diff, diff), 2, true);
    int32_t inv_std = rcre_ir_unary(g, RCRE_UOP_RECIP,
        rcre_ir_unary(g, RCRE_UOP_SQRT, rcre_ir_binary(g, RCRE_UOP_ADD, var, rcre_ir_const_scalar(g, eps))));
    int32_t norm = rcre_ir_reshape(g, rcre_ir_binary(g, RCRE_UOP_MUL, diff, inv_std), s, 4);
    if (gamma >= 0) {
        size_t gsh[4] = {1, C, 1, 1};
        norm = rcre_ir_binary(g, RCRE_UOP_MUL, norm, rcre_ir_reshape(g, gamma, gsh, 4));
    }
    if (beta >= 0) {
        size_t bsh[4] = {1, C, 1, 1};
        norm = rcre_ir_binary(g, RCRE_UOP_ADD, norm, rcre_ir_reshape(g, beta, bsh, 4));
    }
    return norm;
}

RCRE_NODISCARD int32_t rcre_ir_film_4d(RCRE_IRGraph* g, int32_t x, int32_t scale, int32_t shift) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn || rcre_st_ndim(&xn->st) != 4) return -1;
    const size_t* s = rcre_st_shape(&xn->st);
    size_t ash[4] = {s[0], s[1], 1, 1};
    int32_t sc = rcre_ir_binary(g, RCRE_UOP_ADD, rcre_ir_const_scalar(g, 1.0f),
                                rcre_ir_reshape(g, scale, ash, 4));
    int32_t sh = rcre_ir_reshape(g, shift, ash, 4);
    return rcre_ir_binary(g, RCRE_UOP_ADD, rcre_ir_binary(g, RCRE_UOP_MUL, x, sc), sh);
}

RCRE_NODISCARD int32_t rcre_ir_adaln_3d(RCRE_IRGraph* g, int32_t x, int32_t scale, int32_t shift) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn || rcre_st_ndim(&xn->st) != 3) return -1;
    const size_t* s = rcre_st_shape(&xn->st);
    size_t ash[3] = {s[0], 1, s[2]};
    int32_t sc = rcre_ir_binary(g, RCRE_UOP_ADD, rcre_ir_const_scalar(g, 1.0f),
                                rcre_ir_reshape(g, scale, ash, 3));
    int32_t sh = rcre_ir_reshape(g, shift, ash, 3);
    return rcre_ir_binary(g, RCRE_UOP_ADD, rcre_ir_binary(g, RCRE_UOP_MUL, x, sc), sh);
}

RCRE_NODISCARD int32_t rcre_ir_matmul(RCRE_IRGraph* g, int32_t a, int32_t b) {
    const RCRE_UOp* an = rcre_ir_node(g, a);
    const RCRE_UOp* bn = rcre_ir_node(g, b);
    if (!an || !bn) return -1;
    uint8_t na = rcre_st_ndim(&an->st), nb = rcre_st_ndim(&bn->st);
    if (na < 2 || nb < 2 || na > RCRE_MAX_DIMS - 1 || nb > RCRE_MAX_DIMS - 1) return -1;
    const size_t* sa = rcre_st_shape(&an->st);
    const size_t* sb = rcre_st_shape(&bn->st);
    size_t M = sa[na - 2], K = sa[na - 1], Kb = sb[nb - 2], N = sb[nb - 1];
    if (K != Kb) return -1;

    /* Reshape A -> [..., M, 1, K], B -> [..., 1, N, K] via permute last two dims */
    uint8_t perm_b[RCRE_MAX_DIMS];
    for (uint8_t i = 0; i < nb; ++i) perm_b[i] = i;
    perm_b[nb - 2] = (uint8_t)(nb - 1);
    perm_b[nb - 1] = (uint8_t)(nb - 2);
    int32_t bt = rcre_ir_permute(g, b, perm_b);

    size_t sa3[RCRE_MAX_DIMS], sb3[RCRE_MAX_DIMS];
    for (uint8_t i = 0; i < na - 2; ++i) sa3[i] = sa[i];
    sa3[na - 2] = M; sa3[na - 1] = 1; sa3[na] = K;
    for (uint8_t i = 0; i < nb - 2; ++i) sb3[i] = sb[i];
    sb3[nb - 2] = 1; sb3[nb - 1] = N; sb3[nb] = K;

    int32_t ar = rcre_ir_reshape(g, a, sa3, (uint8_t)(na + 1));
    int32_t br = rcre_ir_reshape(g, bt, sb3, (uint8_t)(nb + 1));
    int32_t prod = rcre_ir_binary(g, RCRE_UOP_MUL, ar, br);
    uint8_t kaxis = (uint8_t)(rcre_st_ndim(&g->nodes[prod].st) - 1);
    return rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, prod, kaxis, false);
}

RCRE_NODISCARD int32_t rcre_ir_conv2d(RCRE_IRGraph* g, int32_t x, int32_t w,
                                      size_t stride, size_t pad) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    const RCRE_UOp* wn = rcre_ir_node(g, w);
    if (!xn || !wn || rcre_st_ndim(&xn->st) != 4 || rcre_st_ndim(&wn->st) != 4 || stride == 0) {
        return -1;
    }
    const size_t* xs = rcre_st_shape(&xn->st);
    const size_t* ws = rcre_st_shape(&wn->st);
    size_t N = xs[0], Ci = xs[1], H = xs[2], W = xs[3];
    size_t Co = ws[0], WCi = ws[1], kH = ws[2], kW = ws[3];
    if (Ci != WCi) return -1;
    size_t Hp = H + 2 * pad, Wp = W + 2 * pad;
    if (Hp < kH || Wp < kW) return -1;
    size_t oH = (Hp - kH) / stride + 1;
    size_t oW = (Wp - kW) / stride + 1;

    int32_t xp = x;
    if (pad > 0) {
        size_t pb[4] = {0, 0, pad, pad};
        size_t pa[4] = {0, 0, pad, pad};
        xp = rcre_ir_pad(g, x, pb, pa);
        if (xp < 0) return -1;
    }

    /* Sum over (ky, kx) shifted SHRINK windows -> pure movement + MUL + REDUCE_SUM.
     * Supports arbitrary stride via pad/shrink + subsampling and stays strictly inside
     * the 26 primitive UOps with full automatic dX and dW differentiation! */
    int32_t acc = -1;
    for (size_t ky = 0; ky < kH; ++ky) {
        for (size_t kx = 0; kx < kW; ++kx) {
            size_t st4[4] = {0, 0, ky, kx};
            size_t en4[4] = {N, Ci, ky + oH * stride, kx + oW * stride};
            int32_t win = rcre_ir_shrink(g, xp, st4, en4);
            if (stride > 1) {
                /* Reshape to [N, Ci, oH, stride, oW, stride] then shrink index 0 along stride dims */
                size_t sh6[6] = {N, Ci, oH, stride, oW, stride};
                size_t s6[6]  = {0, 0, 0, 0, 0, 0};
                size_t e6[6]  = {N, Ci, oH, 1, oW, 1};
                win = rcre_ir_shrink(g, rcre_ir_reshape(g, win, sh6, 6), s6, e6);
            }
            size_t w4s[4] = {0, 0, ky, kx};
            size_t w4e[4] = {Co, Ci, ky + 1, kx + 1};
            int32_t wk = rcre_ir_reshape(g, rcre_ir_shrink(g, w, w4s, w4e),
                                         (size_t[5]){1, Co, Ci, 1, 1}, 5);
            int32_t x5 = rcre_ir_reshape(g, win, (size_t[5]){N, 1, Ci, oH, oW}, 5);
            int32_t term = rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM,
                                          rcre_ir_binary(g, RCRE_UOP_MUL, x5, wk), 2, false);
            acc = (acc < 0) ? term : rcre_ir_binary(g, RCRE_UOP_ADD, acc, term);
        }
    }
    return acc;
}

RCRE_NODISCARD int32_t rcre_ir_attention(RCRE_IRGraph* g, int32_t q, int32_t k, int32_t v) {
    const RCRE_UOp* qn = rcre_ir_node(g, q);
    const RCRE_UOp* kn = rcre_ir_node(g, k);
    if (!qn || !kn) return -1;
    uint8_t nk = rcre_st_ndim(&kn->st);
    size_t dk = rcre_st_shape(&qn->st)[rcre_st_ndim(&qn->st) - 1];
    uint8_t perm[RCRE_MAX_DIMS];
    for (uint8_t i = 0; i < nk; ++i) perm[i] = i;
    perm[nk - 2] = (uint8_t)(nk - 1);
    perm[nk - 1] = (uint8_t)(nk - 2);
    int32_t kt = rcre_ir_permute(g, k, perm);
    int32_t scores = rcre_ir_matmul(g, q, kt);
    int32_t scaled = rcre_ir_binary(g, RCRE_UOP_MUL, scores,
                                    rcre_ir_const_scalar(g, 1.0f / sqrtf((float)dk)));
    int32_t probs = rcre_ir_softmax(g, scaled, (uint8_t)(rcre_st_ndim(&g->nodes[scaled].st) - 1));
    return rcre_ir_matmul(g, probs, v);
}

RCRE_NODISCARD int32_t rcre_ir_mse_loss(RCRE_IRGraph* g, int32_t pred, int32_t target) {
    const RCRE_UOp* pn = rcre_ir_node(g, pred);
    if (!pn) return -1;
    size_t n = rcre_st_numel(&pn->st);
    int32_t d = rcre_ir_sub(g, pred, target);
    int32_t sq = rcre_ir_binary(g, RCRE_UOP_MUL, d, d);
    size_t flat[1] = {n};
    int32_t s = rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, rcre_ir_reshape(g, sq, flat, 1), 0, true);
    return rcre_ir_binary(g, RCRE_UOP_MUL, s, rcre_ir_const_scalar(g, 1.0f / (float)n));
}

RCRE_NODISCARD int32_t rcre_ir_cross_entropy_loss(RCRE_IRGraph* g, int32_t logits,
                                                  int32_t onehot_targets) {
    const RCRE_UOp* ln = rcre_ir_node(g, logits);
    if (!ln || rcre_st_ndim(&ln->st) != 2) return -1;
    size_t B = rcre_st_shape(&ln->st)[0];
    int32_t mx = rcre_ir_reduce(g, RCRE_UOP_REDUCE_MAX, logits, 1, true);
    int32_t sh = rcre_ir_sub(g, logits, mx);
    int32_t lse = rcre_ir_log(g, rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, rcre_ir_exp(g, sh), 1, true));
    int32_t logp = rcre_ir_sub(g, sh, lse);
    int32_t nll = rcre_ir_unary(g, RCRE_UOP_NEG,
        rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM,
            rcre_ir_binary(g, RCRE_UOP_MUL, logp, onehot_targets), 1, false));
    return rcre_ir_binary(g, RCRE_UOP_MUL,
        rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, nll, 0, true),
        rcre_ir_const_scalar(g, 1.0f / (float)B));
}

/* ========================================================================= */
/* Primitive Reverse-Mode Autograd (lazy UOp backward pass)                  */
/* ========================================================================= */

static void agir_accum(RCRE_IRGraph* g, int32_t* grads, int32_t target, int32_t delta) {
    target = rcre_ir_resolve(g, target);
    if (target < 0 || delta < 0) return;
    if (grads[target] < 0) {
        grads[target] = delta;
    } else {
        grads[target] = rcre_ir_binary(g, RCRE_UOP_ADD, grads[target], delta);
    }
}

RCRE_NODISCARD int rcre_ir_backward(RCRE_IRGraph* g, int32_t loss_node,
                                    int32_t* out_grad_nodes, size_t max_nodes) {
    RCRE_CHECK_ARG(g && out_grad_nodes && max_nodes >= g->count);
    loss_node = rcre_ir_resolve(g, loss_node);
    RCRE_CHECK_ARG(loss_node >= 0);

    size_t fwd_count = g->count;
    for (size_t i = 0; i < max_nodes; ++i) out_grad_nodes[i] = -1;

    const RCRE_UOp* ln = &g->nodes[loss_node];
    out_grad_nodes[loss_node] = rcre_ir_const(g, 1.0, RCRE_DTYPE_F32,
                                              rcre_st_shape(&ln->st), rcre_st_ndim(&ln->st));
    if (out_grad_nodes[loss_node] < 0) return RCRE_ERR_OUT_OF_MEMORY;

    for (int i = (int)fwd_count - 1; i >= 0; --i) {
        int32_t dout = out_grad_nodes[i];
        if (dout < 0) continue;
        RCRE_UOp n = g->nodes[i];
        if (n.eliminated || n.alias_of >= 0) continue;
        if (n.op == RCRE_UOP_BUFFER || n.op == RCRE_UOP_CONST) continue;
        if (n.op == RCRE_UOP_CONTIGUOUS) {
            agir_accum(g, out_grad_nodes, n.src[0], dout);
            continue;
        }
        int32_t s0 = rcre_ir_resolve(g, n.src[0]);
        int32_t s1 = (n.num_src > 1) ? rcre_ir_resolve(g, n.src[1]) : -1;
        int32_t s2 = (n.num_src > 2) ? rcre_ir_resolve(g, n.src[2]) : -1;

        switch (n.op) {
        case RCRE_UOP_NEG:
            agir_accum(g, out_grad_nodes, s0, rcre_ir_unary(g, RCRE_UOP_NEG, dout));
            break;
        case RCRE_UOP_EXP2: {
            int32_t c = rcre_ir_const_scalar(g, (float)AGIR_LN2);
            agir_accum(g, out_grad_nodes, s0,
                rcre_ir_binary(g, RCRE_UOP_MUL, dout, rcre_ir_binary(g, RCRE_UOP_MUL, i, c)));
            break;
        }
        case RCRE_UOP_LOG2: {
            int32_t c = rcre_ir_const_scalar(g, (float)AGIR_LOG2E);
            agir_accum(g, out_grad_nodes, s0,
                rcre_ir_binary(g, RCRE_UOP_MUL, dout,
                    rcre_ir_binary(g, RCRE_UOP_MUL, rcre_ir_unary(g, RCRE_UOP_RECIP, s0), c)));
            break;
        }
        case RCRE_UOP_SIN: {
            int32_t cos_x = rcre_ir_unary(g, RCRE_UOP_SIN,
                rcre_ir_binary(g, RCRE_UOP_ADD, s0, rcre_ir_const_scalar(g, (float)AGIR_PI_2)));
            agir_accum(g, out_grad_nodes, s0, rcre_ir_binary(g, RCRE_UOP_MUL, dout, cos_x));
            break;
        }
        case RCRE_UOP_SQRT: {
            int32_t denom = rcre_ir_binary(g, RCRE_UOP_MUL, rcre_ir_const_scalar(g, 2.0f), i);
            agir_accum(g, out_grad_nodes, s0,
                rcre_ir_binary(g, RCRE_UOP_MUL, dout, rcre_ir_unary(g, RCRE_UOP_RECIP, denom)));
            break;
        }
        case RCRE_UOP_RECIP: {
            int32_t neg_sq = rcre_ir_unary(g, RCRE_UOP_NEG, rcre_ir_binary(g, RCRE_UOP_MUL, i, i));
            agir_accum(g, out_grad_nodes, s0, rcre_ir_binary(g, RCRE_UOP_MUL, dout, neg_sq));
            break;
        }
        case RCRE_UOP_ADD:
            agir_accum(g, out_grad_nodes, s0, dout);
            agir_accum(g, out_grad_nodes, s1, dout);
            break;
        case RCRE_UOP_MUL:
            agir_accum(g, out_grad_nodes, s0, rcre_ir_binary(g, RCRE_UOP_MUL, dout, s1));
            agir_accum(g, out_grad_nodes, s1, rcre_ir_binary(g, RCRE_UOP_MUL, dout, s0));
            break;
        case RCRE_UOP_MAX: {
            int32_t gt = rcre_ir_binary(g, RCRE_UOP_CMPLT, s1, s0);
            int32_t eq = rcre_ir_binary(g, RCRE_UOP_CMPEQ, s0, s1);
            int32_t h  = rcre_ir_const_scalar(g, 0.5f);
            int32_t w0 = rcre_ir_binary(g, RCRE_UOP_ADD, gt, rcre_ir_binary(g, RCRE_UOP_MUL, eq, h));
            int32_t w1 = rcre_ir_sub(g, rcre_ir_const_scalar(g, 1.0f), w0);
            agir_accum(g, out_grad_nodes, s0, rcre_ir_binary(g, RCRE_UOP_MUL, dout, w0));
            agir_accum(g, out_grad_nodes, s1, rcre_ir_binary(g, RCRE_UOP_MUL, dout, w1));
            break;
        }
        case RCRE_UOP_WHERE: {
            int32_t z = rcre_ir_const_scalar(g, 0.0f);
            agir_accum(g, out_grad_nodes, s1, rcre_ir_where(g, s0, dout, z));
            agir_accum(g, out_grad_nodes, s2, rcre_ir_where(g, s0, z, dout));
            break;
        }
        case RCRE_UOP_REDUCE_SUM: {
            const size_t* is = rcre_st_shape(&g->nodes[s0].st);
            uint8_t ind = rcre_st_ndim(&g->nodes[s0].st);
            size_t dsh[RCRE_MAX_DIMS];
            memcpy(dsh, is, ind * sizeof(size_t));
            dsh[n.reduce_axis] = 1;
            int32_t dr = rcre_ir_reshape(g, dout, dsh, ind);
            agir_accum(g, out_grad_nodes, s0, rcre_ir_expand(g, dr, is, ind));
            break;
        }
        case RCRE_UOP_REDUCE_MAX: {
            const size_t* is = rcre_st_shape(&g->nodes[s0].st);
            uint8_t ind = rcre_st_ndim(&g->nodes[s0].st);
            size_t dsh[RCRE_MAX_DIMS];
            memcpy(dsh, is, ind * sizeof(size_t));
            dsh[n.reduce_axis] = 1;
            int32_t m_exp = rcre_ir_expand(g, rcre_ir_reshape(g, i, dsh, ind), is, ind);
            int32_t mask = rcre_ir_binary(g, RCRE_UOP_CMPEQ, s0, m_exp);
            int32_t cnt = rcre_ir_expand(g, rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, mask, n.reduce_axis, true), is, ind);
            int32_t norm_m = rcre_ir_div(g, mask, cnt);
            int32_t dr = rcre_ir_expand(g, rcre_ir_reshape(g, dout, dsh, ind), is, ind);
            agir_accum(g, out_grad_nodes, s0, rcre_ir_binary(g, RCRE_UOP_MUL, dr, norm_m));
            break;
        }
        case RCRE_UOP_RESHAPE: {
            const size_t* is = rcre_st_shape(&g->nodes[s0].st);
            uint8_t ind = rcre_st_ndim(&g->nodes[s0].st);
            agir_accum(g, out_grad_nodes, s0, rcre_ir_reshape(g, dout, is, ind));
            break;
        }
        case RCRE_UOP_PERMUTE: {
            uint8_t nd = rcre_st_ndim(&n.st);
            uint8_t inv[RCRE_MAX_DIMS] = {0};
            for (uint8_t d = 0; d < nd; ++d) inv[n.perm_order[d]] = d;
            agir_accum(g, out_grad_nodes, s0, rcre_ir_permute(g, dout, inv));
            break;
        }
        case RCRE_UOP_EXPAND: {
            const size_t* is = rcre_st_shape(&g->nodes[s0].st);
            uint8_t ind = rcre_st_ndim(&g->nodes[s0].st);
            uint8_t ond = rcre_st_ndim(&n.st);
            uint8_t lead = (uint8_t)(ond - ind);
            int32_t cur = dout;
            for (uint8_t d = 0; d < lead; ++d) {
                cur = rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, cur, 0, false);
            }
            for (uint8_t d = 0; d < ind; ++d) {
                if (is[d] == 1 && rcre_st_shape(&g->nodes[cur].st)[d] > 1) {
                    cur = rcre_ir_reduce(g, RCRE_UOP_REDUCE_SUM, cur, d, true);
                }
            }
            agir_accum(g, out_grad_nodes, s0, cur);
            break;
        }
        case RCRE_UOP_PAD: {
            const size_t* is = rcre_st_shape(&g->nodes[s0].st);
            uint8_t ind = rcre_st_ndim(&g->nodes[s0].st);
            size_t en[RCRE_MAX_DIMS];
            for (uint8_t d = 0; d < ind; ++d) en[d] = n.pad_before[d] + is[d];
            agir_accum(g, out_grad_nodes, s0, rcre_ir_shrink(g, dout, n.pad_before, en));
            break;
        }
        case RCRE_UOP_SHRINK: {
            const size_t* is = rcre_st_shape(&g->nodes[s0].st);
            const size_t* os = rcre_st_shape(&n.st);
            uint8_t ind = rcre_st_ndim(&g->nodes[s0].st);
            size_t pa[RCRE_MAX_DIMS];
            for (uint8_t d = 0; d < ind; ++d) pa[d] = is[d] - n.shrink_start[d] - os[d];
            agir_accum(g, out_grad_nodes, s0, rcre_ir_pad(g, dout, n.shrink_start, pa));
            break;
        }
        case RCRE_UOP_FLIP:
            agir_accum(g, out_grad_nodes, s0, rcre_ir_flip(g, dout, n.flip_axes));
            break;
        default:
            break;
        }
    }
    return RCRE_OK;
}
