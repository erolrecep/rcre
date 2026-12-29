/**
 * @file uop.c
 * @brief Minimal 26-primitive RCRE_UOp IR graph & declarative pattern rewriter.
 */

#include "rcre_ir.h"
#include <math.h>
#include <string.h>

static const char* const s_uop_names[RCRE_UOP_COUNT] = {
    "CONST", "BUFFER", "CONTIGUOUS",
    "NEG", "EXP2", "LOG2", "SIN", "SQRT", "RECIP", "CAST",
    "ADD", "MUL", "IDIV", "MOD", "MAX", "CMPLT", "CMPEQ", "WHERE",
    "REDUCE_SUM", "REDUCE_MAX",
    "RESHAPE", "PERMUTE", "EXPAND", "PAD", "SHRINK", "FLIP"
};

RCRE_NODISCARD const char* rcre_uop_name(RCRE_UOpKind op) {
    return ((unsigned)op < (unsigned)RCRE_UOP_COUNT) ? s_uop_names[(unsigned)op] : "UNKNOWN";
}

RCRE_NODISCARD bool rcre_uop_is_unary(RCRE_UOpKind op) {
    return op >= RCRE_UOP_NEG && op <= RCRE_UOP_CAST;
}

RCRE_NODISCARD bool rcre_uop_is_binary(RCRE_UOpKind op) {
    return op >= RCRE_UOP_ADD && op <= RCRE_UOP_CMPEQ;
}

RCRE_NODISCARD bool rcre_uop_is_elementwise(RCRE_UOpKind op) {
    return op >= RCRE_UOP_NEG && op <= RCRE_UOP_WHERE;
}

RCRE_NODISCARD bool rcre_uop_is_reduce(RCRE_UOpKind op) {
    return op == RCRE_UOP_REDUCE_SUM || op == RCRE_UOP_REDUCE_MAX;
}

RCRE_NODISCARD bool rcre_uop_is_movement(RCRE_UOpKind op) {
    return op >= RCRE_UOP_RESHAPE && op <= RCRE_UOP_FLIP;
}

RCRE_NODISCARD RCRE_IRGraph* rcre_ir_graph_create(RCRE_Arena* arena, size_t capacity) {
    if (!arena || capacity == 0) return nullptr;
    RCRE_IRGraph* g = RCRE_ARENA_PUSH(arena, RCRE_IRGraph);
    if (!g) return nullptr;
    memset(g, 0, sizeof(*g));
    g->nodes = RCRE_ARENA_PUSH_ARRAY(arena, RCRE_UOp, capacity);
    if (!g->nodes) return nullptr;
    g->capacity = capacity;
    g->arena = arena;
    return g;
}

RCRE_NODISCARD int32_t rcre_ir_resolve(const RCRE_IRGraph* g, int32_t id) {
    if (!g || id < 0 || (size_t)id >= g->count) return -1;
    size_t guard = 0;
    while (g->nodes[id].alias_of >= 0 && guard < g->count) {
        id = g->nodes[id].alias_of;
        guard++;
    }
    return id;
}

RCRE_NODISCARD const RCRE_UOp* rcre_ir_node(const RCRE_IRGraph* g, int32_t id) {
    id = rcre_ir_resolve(g, id);
    return (id >= 0) ? &g->nodes[id] : nullptr;
}

RCRE_NODISCARD float* rcre_ir_data_f32(const RCRE_IRGraph* g, int32_t id) {
    const RCRE_UOp* n = rcre_ir_node(g, id);
    return (n && n->dtype == RCRE_DTYPE_F32) ? (float*)n->buf_data : nullptr;
}

static int32_t uop_alloc_node(RCRE_IRGraph* g, RCRE_UOpKind op, RCRE_DType dtype,
                              const RCRE_ShapeTracker* st) {
    if (!g || g->count >= g->capacity || !st) return -1;
    int32_t id = (int32_t)g->count++;
    RCRE_UOp* n = &g->nodes[id];
    memset(n, 0, sizeof(*n));
    n->id = id;
    n->op = op;
    n->dtype = dtype;
    n->src[0] = n->src[1] = n->src[2] = -1;
    n->alias_of = -1;
    n->st = *st;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_const(RCRE_IRGraph* g, double val, RCRE_DType dtype,
                                     const size_t* shape, uint8_t ndim) {
    RCRE_ShapeTracker st;
    if (rcre_st_from_shape(&st, shape, ndim) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_CONST, dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].const_val = val;
    g->nodes[id].realized = true;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_const_scalar(RCRE_IRGraph* g, float val) {
    size_t s1[1] = {1};
    return rcre_ir_const(g, (double)val, RCRE_DTYPE_F32, s1, 1);
}

RCRE_NODISCARD int32_t rcre_ir_buffer(RCRE_IRGraph* g, void* data, const size_t* shape,
                                      uint8_t ndim, RCRE_DType dtype, bool requires_grad,
                                      const char* name) {
    RCRE_ShapeTracker st;
    if (rcre_st_from_shape(&st, shape, ndim) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_BUFFER, dtype, &st);
    if (id < 0) return -1;
    RCRE_UOp* n = &g->nodes[id];
    n->buf_data = data;
    n->requires_grad = requires_grad;
    n->realized = (data != nullptr);
    n->name = name;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_buffer_from_tensor(RCRE_IRGraph* g, const RCRE_Tensor* t,
                                                  bool requires_grad) {
    if (!g || !t) return -1;
    RCRE_ShapeTracker st;
    if (rcre_st_from_tensor(&st, t) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_BUFFER, t->dtype, &st);
    if (id < 0) return -1;
    RCRE_UOp* n = &g->nodes[id];
    n->buf_data = t->data;
    n->grad_data = t->grad;
    n->requires_grad = requires_grad;
    n->realized = (t->data != nullptr);
    n->name = t->label;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_contiguous(RCRE_IRGraph* g, int32_t x) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn) return -1;
    RCRE_ShapeTracker st;
    if (rcre_st_from_shape(&st, rcre_st_shape(&xn->st), rcre_st_ndim(&xn->st)) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_CONTIGUOUS, xn->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = xn->id;
    g->nodes[id].num_src = 1;
    g->nodes[id].requires_grad = xn->requires_grad;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_unary(RCRE_IRGraph* g, RCRE_UOpKind op, int32_t x) {
    if (!rcre_uop_is_unary(op)) return -1;
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn) return -1;
    RCRE_ShapeTracker st;
    if (rcre_st_from_shape(&st, rcre_st_shape(&xn->st), rcre_st_ndim(&xn->st)) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, op, xn->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = xn->id;
    g->nodes[id].num_src = 1;
    g->nodes[id].requires_grad = xn->requires_grad && (op != RCRE_UOP_CAST);
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_cast(RCRE_IRGraph* g, int32_t x, RCRE_DType dst_dtype) {
    int32_t id = rcre_ir_unary(g, RCRE_UOP_CAST, x);
    if (id >= 0) g->nodes[id].dtype = dst_dtype;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_broadcast_pair(RCRE_IRGraph* g, int32_t a, int32_t b,
                                              int32_t* out_a, int32_t* out_b) {
    const RCRE_UOp* an = rcre_ir_node(g, a);
    const RCRE_UOp* bn = rcre_ir_node(g, b);
    if (!an || !bn || !out_a || !out_b) return RCRE_ERR_INVALID_ARG;
    const size_t* sa = rcre_st_shape(&an->st);
    const size_t* sb = rcre_st_shape(&bn->st);
    uint8_t na = rcre_st_ndim(&an->st);
    uint8_t nb = rcre_st_ndim(&bn->st);
    size_t bshape[RCRE_MAX_DIMS];
    uint8_t bndim = 0;
    int rc = rcre_tensor_broadcast_shape(sa, na, sb, nb, bshape, &bndim);
    if (rc != RCRE_OK) return rc;

    int32_t ra = an->id;
    int32_t rb = bn->id;
    bool same_a = (na == bndim && memcmp(sa, bshape, bndim * sizeof(size_t)) == 0);
    bool same_b = (nb == bndim && memcmp(sb, bshape, bndim * sizeof(size_t)) == 0);
    if (!same_a) {
        ra = rcre_ir_expand(g, ra, bshape, bndim);
        if (ra < 0) return RCRE_ERR_OUT_OF_MEMORY;
    }
    if (!same_b) {
        rb = rcre_ir_expand(g, rb, bshape, bndim);
        if (rb < 0) return RCRE_ERR_OUT_OF_MEMORY;
    }
    *out_a = ra;
    *out_b = rb;
    return RCRE_OK;
}

RCRE_NODISCARD int32_t rcre_ir_binary(RCRE_IRGraph* g, RCRE_UOpKind op, int32_t a, int32_t b) {
    if (!rcre_uop_is_binary(op)) return -1;
    int32_t ba = -1, bb = -1;
    if (rcre_ir_broadcast_pair(g, a, b, &ba, &bb) != RCRE_OK) return -1;
    const RCRE_UOp* an = &g->nodes[ba];
    const RCRE_UOp* bn = &g->nodes[bb];
    RCRE_ShapeTracker st;
    if (rcre_st_from_shape(&st, rcre_st_shape(&an->st), rcre_st_ndim(&an->st)) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, op, an->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = ba;
    g->nodes[id].src[1] = bb;
    g->nodes[id].num_src = 2;
    bool diff = (op == RCRE_UOP_ADD || op == RCRE_UOP_MUL || op == RCRE_UOP_MAX);
    g->nodes[id].requires_grad = diff && (an->requires_grad || bn->requires_grad);
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_where(RCRE_IRGraph* g, int32_t cond, int32_t a, int32_t b) {
    int32_t ba = -1, bb = -1, bc = -1, bd = -1;
    if (rcre_ir_broadcast_pair(g, a, b, &ba, &bb) != RCRE_OK) return -1;
    if (rcre_ir_broadcast_pair(g, cond, ba, &bc, &bd) != RCRE_OK) return -1;
    if (bd != ba) {
        if (rcre_ir_broadcast_pair(g, bd, bb, &ba, &bb) != RCRE_OK) return -1;
    }
    const RCRE_UOp* an = &g->nodes[ba];
    RCRE_ShapeTracker st;
    if (rcre_st_from_shape(&st, rcre_st_shape(&an->st), rcre_st_ndim(&an->st)) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_WHERE, an->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = bc;
    g->nodes[id].src[1] = ba;
    g->nodes[id].src[2] = bb;
    g->nodes[id].num_src = 3;
    g->nodes[id].requires_grad = g->nodes[ba].requires_grad || g->nodes[bb].requires_grad;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_reduce(RCRE_IRGraph* g, RCRE_UOpKind op, int32_t x,
                                      uint8_t axis, bool keepdim) {
    if (!rcre_uop_is_reduce(op)) return -1;
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn) return -1;
    uint8_t nd = rcre_st_ndim(&xn->st);
    if (axis >= nd) return -1;
    const size_t* xs = rcre_st_shape(&xn->st);
    size_t os[RCRE_MAX_DIMS];
    uint8_t ond = 0;
    for (uint8_t i = 0; i < nd; ++i) {
        if (i == axis) {
            if (keepdim) os[ond++] = 1;
        } else {
            os[ond++] = xs[i];
        }
    }
    if (ond == 0) { os[0] = 1; ond = 1; }
    RCRE_ShapeTracker st;
    if (rcre_st_from_shape(&st, os, ond) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, op, xn->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = xn->id;
    g->nodes[id].num_src = 1;
    g->nodes[id].reduce_axis = axis;
    g->nodes[id].requires_grad = xn->requires_grad;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_reshape(RCRE_IRGraph* g, int32_t x, const size_t* new_shape,
                                       uint8_t new_ndim) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn) return -1;
    RCRE_ShapeTracker st;
    int rc = rcre_st_reshape(&xn->st, new_shape, new_ndim, &st);
    if (rc == RCRE_ERR_UNSUPPORTED_OP) {
        int32_t c = rcre_ir_contiguous(g, xn->id);
        if (c < 0) return -1;
        xn = &g->nodes[c];
        rc = rcre_st_reshape(&xn->st, new_shape, new_ndim, &st);
    }
    if (rc != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_RESHAPE, xn->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = xn->id;
    g->nodes[id].num_src = 1;
    g->nodes[id].requires_grad = xn->requires_grad;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_permute(RCRE_IRGraph* g, int32_t x, const uint8_t* order) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn || !order) return -1;
    RCRE_ShapeTracker st;
    if (rcre_st_permute(&xn->st, order, &st) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_PERMUTE, xn->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = xn->id;
    g->nodes[id].num_src = 1;
    memcpy(g->nodes[id].perm_order, order, rcre_st_ndim(&xn->st));
    g->nodes[id].requires_grad = xn->requires_grad;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_expand(RCRE_IRGraph* g, int32_t x, const size_t* target_shape,
                                      uint8_t target_ndim) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn) return -1;
    RCRE_ShapeTracker st;
    if (rcre_st_expand(&xn->st, target_shape, target_ndim, &st) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_EXPAND, xn->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = xn->id;
    g->nodes[id].num_src = 1;
    g->nodes[id].requires_grad = xn->requires_grad;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_shrink(RCRE_IRGraph* g, int32_t x, const size_t* starts,
                                      const size_t* ends) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn || !starts || !ends) return -1;
    RCRE_ShapeTracker st;
    if (rcre_st_shrink(&xn->st, starts, ends, &st) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_SHRINK, xn->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = xn->id;
    g->nodes[id].num_src = 1;
    memcpy(g->nodes[id].shrink_start, starts, rcre_st_ndim(&xn->st) * sizeof(size_t));
    g->nodes[id].requires_grad = xn->requires_grad;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_pad(RCRE_IRGraph* g, int32_t x, const size_t* pad_before,
                                   const size_t* pad_after) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn || !pad_before || !pad_after) return -1;
    RCRE_ShapeTracker st;
    if (rcre_st_pad(&xn->st, pad_before, pad_after, &st) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_PAD, xn->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = xn->id;
    g->nodes[id].num_src = 1;
    memcpy(g->nodes[id].pad_before, pad_before, rcre_st_ndim(&xn->st) * sizeof(size_t));
    g->nodes[id].requires_grad = xn->requires_grad;
    return id;
}

RCRE_NODISCARD int32_t rcre_ir_flip(RCRE_IRGraph* g, int32_t x, const bool* axes) {
    const RCRE_UOp* xn = rcre_ir_node(g, x);
    if (!xn || !axes) return -1;
    RCRE_ShapeTracker st;
    if (rcre_st_flip(&xn->st, axes, &st) != RCRE_OK) return -1;
    int32_t id = uop_alloc_node(g, RCRE_UOP_FLIP, xn->dtype, &st);
    if (id < 0) return -1;
    g->nodes[id].src[0] = xn->id;
    g->nodes[id].num_src = 1;
    memcpy(g->nodes[id].flip_axes, axes, rcre_st_ndim(&xn->st) * sizeof(bool));
    g->nodes[id].requires_grad = xn->requires_grad;
    return id;
}

/* ========================================================================= */
/* Built-in Declarative Pattern Rewrite Rules                                */
/* ========================================================================= */

static bool uop_is_const(const RCRE_IRGraph* g, int32_t id, double* out_val) {
    const RCRE_UOp* n = rcre_ir_node(g, id);
    if (!n || n->op != RCRE_UOP_CONST) return false;
    if (out_val) *out_val = n->const_val;
    return true;
}

static bool uop_same_shape(const RCRE_IRGraph* g, int32_t a, int32_t b) {
    const RCRE_UOp* an = rcre_ir_node(g, a);
    const RCRE_UOp* bn = rcre_ir_node(g, b);
    if (!an || !bn) return false;
    uint8_t na = rcre_st_ndim(&an->st);
    if (na != rcre_st_ndim(&bn->st)) return false;
    return memcmp(rcre_st_shape(&an->st), rcre_st_shape(&bn->st), na * sizeof(size_t)) == 0;
}

static int32_t uop_rw_unary(RCRE_IRGraph* g, int32_t id, void* user) {
    (void)user;
    RCRE_UOp* n = &g->nodes[id];
    int32_t s0 = rcre_ir_resolve(g, n->src[0]);
    if (s0 < 0) return -1;
    double c = 0.0;
    if (uop_is_const(g, s0, &c)) {
        double v = c;
        switch (n->op) {
        case RCRE_UOP_NEG:   v = -c; break;
        case RCRE_UOP_EXP2:  v = exp2(c); break;
        case RCRE_UOP_LOG2:  v = log2(c); break;
        case RCRE_UOP_SIN:   v = sin(c); break;
        case RCRE_UOP_SQRT:  v = sqrt(c); break;
        case RCRE_UOP_RECIP: v = 1.0 / c; break;
        default: return -1;
        }
        return rcre_ir_const(g, v, n->dtype, rcre_st_shape(&n->st), rcre_st_ndim(&n->st));
    }
    const RCRE_UOp* sn = &g->nodes[s0];
    if (n->op == RCRE_UOP_NEG && sn->op == RCRE_UOP_NEG) return rcre_ir_resolve(g, sn->src[0]);
    if (n->op == RCRE_UOP_RECIP && sn->op == RCRE_UOP_RECIP) return rcre_ir_resolve(g, sn->src[0]);
    if (n->op == RCRE_UOP_EXP2 && sn->op == RCRE_UOP_LOG2) return rcre_ir_resolve(g, sn->src[0]);
    if (n->op == RCRE_UOP_LOG2 && sn->op == RCRE_UOP_EXP2) return rcre_ir_resolve(g, sn->src[0]);
    return -1;
}

static int32_t uop_rw_binary(RCRE_IRGraph* g, int32_t id, void* user) {
    (void)user;
    RCRE_UOp* n = &g->nodes[id];
    int32_t a = rcre_ir_resolve(g, n->src[0]);
    int32_t b = rcre_ir_resolve(g, n->src[1]);
    if (a < 0 || b < 0) return -1;
    double ca = 0.0, cb = 0.0;
    bool ha = uop_is_const(g, a, &ca);
    bool hb = uop_is_const(g, b, &cb);
    if (ha && hb) {
        double v = 0.0;
        switch (n->op) {
        case RCRE_UOP_ADD:   v = ca + cb; break;
        case RCRE_UOP_MUL:   v = ca * cb; break;
        case RCRE_UOP_IDIV:  v = (cb != 0.0) ? floor(ca / cb) : 0.0; break;
        case RCRE_UOP_MOD:   v = (cb != 0.0) ? fmod(ca, cb) : 0.0; break;
        case RCRE_UOP_MAX:   v = (ca > cb) ? ca : cb; break;
        case RCRE_UOP_CMPLT: v = (ca < cb) ? 1.0 : 0.0; break;
        case RCRE_UOP_CMPEQ: v = (ca == cb) ? 1.0 : 0.0; break;
        default: return -1;
        }
        return rcre_ir_const(g, v, n->dtype, rcre_st_shape(&n->st), rcre_st_ndim(&n->st));
    }
    if (n->op == RCRE_UOP_ADD) {
        if (ha && ca == 0.0 && uop_same_shape(g, b, id)) return b;
        if (hb && cb == 0.0 && uop_same_shape(g, a, id)) return a;
    } else if (n->op == RCRE_UOP_MUL) {
        if (ha && ca == 1.0 && uop_same_shape(g, b, id)) return b;
        if (hb && cb == 1.0 && uop_same_shape(g, a, id)) return a;
        if ((ha && ca == 0.0) || (hb && cb == 0.0)) {
            return rcre_ir_const(g, 0.0, n->dtype, rcre_st_shape(&n->st), rcre_st_ndim(&n->st));
        }
    }
    return -1;
}

static int32_t uop_rw_where(RCRE_IRGraph* g, int32_t id, void* user) {
    (void)user;
    RCRE_UOp* n = &g->nodes[id];
    int32_t c = rcre_ir_resolve(g, n->src[0]);
    int32_t a = rcre_ir_resolve(g, n->src[1]);
    int32_t b = rcre_ir_resolve(g, n->src[2]);
    if (a == b) return a;
    double cv = 0.0;
    if (uop_is_const(g, c, &cv)) return (cv != 0.0) ? a : b;
    return -1;
}

size_t rcre_ir_apply_patterns(RCRE_IRGraph* g, const RCRE_PatternRule* rules, size_t n_rules) {
    if (!g || !rules || n_rules == 0) return 0;
    size_t applied = 0;
    size_t orig_count = g->count;
    for (size_t i = 0; i < orig_count; ++i) {
        if (g->nodes[i].eliminated || g->nodes[i].alias_of >= 0) continue;
        /* Canonicalize src pointers to resolved ids */
        for (uint8_t s = 0; s < g->nodes[i].num_src; ++s) {
            g->nodes[i].src[s] = rcre_ir_resolve(g, g->nodes[i].src[s]);
        }
        for (size_t r = 0; r < n_rules; ++r) {
            if (g->nodes[i].op != rules[r].match_op) continue;
            int32_t rep = rules[r].rewrite(g, (int32_t)i, rules[r].user);
            if (rep >= 0 && rep != (int32_t)i) {
                g->nodes[i].alias_of = rcre_ir_resolve(g, rep);
                g->nodes[i].eliminated = true;
                g->stats.rewrites_applied++;
                g->stats.nodes_eliminated++;
                applied++;
                break;
            }
        }
    }
    return applied;
}

static size_t uop_collapse_views(RCRE_IRGraph* g) {
    size_t collapsed = 0;
    for (size_t i = 0; i < g->count; ++i) {
        RCRE_UOp* n = &g->nodes[i];
        if (n->eliminated || n->alias_of >= 0 || !rcre_uop_is_movement(n->op)) continue;
        int32_t s0 = rcre_ir_resolve(g, n->src[0]);
        if (s0 < 0) continue;
        RCRE_UOp* sn = &g->nodes[s0];
        if (rcre_uop_is_movement(sn->op)) {
            /* Bypass redundant intermediate movement op; n->st already carries full view stack */
            n->src[0] = rcre_ir_resolve(g, sn->src[0]);
            g->stats.views_collapsed++;
            collapsed++;
        }
    }
    return collapsed;
}

static bool uop_nodes_equiv(const RCRE_UOp* a, const RCRE_UOp* b) {
    if (a->op != b->op || a->dtype != b->dtype || a->num_src != b->num_src ||
        a->reduce_axis != b->reduce_axis) return false;
    if (a->op == RCRE_UOP_BUFFER) return false;
    if (a->op == RCRE_UOP_CONST && a->const_val != b->const_val) return false;
    for (uint8_t s = 0; s < a->num_src; ++s) {
        if (a->src[s] != b->src[s]) return false;
    }
    return rcre_st_equal(&a->st, &b->st);
}

size_t rcre_ir_optimize(RCRE_IRGraph* g) {
    if (!g) return 0;
    static const RCRE_PatternRule s_rules[] = {
        {"fold_neg",   RCRE_UOP_NEG,   uop_rw_unary,  nullptr},
        {"fold_exp2",  RCRE_UOP_EXP2,  uop_rw_unary,  nullptr},
        {"fold_log2",  RCRE_UOP_LOG2,  uop_rw_unary,  nullptr},
        {"fold_sin",   RCRE_UOP_SIN,   uop_rw_unary,  nullptr},
        {"fold_sqrt",  RCRE_UOP_SQRT,  uop_rw_unary,  nullptr},
        {"fold_recip", RCRE_UOP_RECIP, uop_rw_unary,  nullptr},
        {"fold_add",   RCRE_UOP_ADD,   uop_rw_binary, nullptr},
        {"fold_mul",   RCRE_UOP_MUL,   uop_rw_binary, nullptr},
        {"fold_idiv",  RCRE_UOP_IDIV,  uop_rw_binary, nullptr},
        {"fold_mod",   RCRE_UOP_MOD,   uop_rw_binary, nullptr},
        {"fold_max",   RCRE_UOP_MAX,   uop_rw_binary, nullptr},
        {"fold_cmplt", RCRE_UOP_CMPLT, uop_rw_binary, nullptr},
        {"fold_cmpeq", RCRE_UOP_CMPEQ, uop_rw_binary, nullptr},
        {"fold_where", RCRE_UOP_WHERE, uop_rw_where,  nullptr},
    };
    size_t total = 0;
    for (int pass = 0; pass < 4; ++pass) {
        size_t changed = rcre_ir_apply_patterns(g, s_rules, RCRE_ARRAY_LEN(s_rules));
        changed += uop_collapse_views(g);
        /* Common Subexpression Elimination (CSE) */
        for (size_t i = 0; i < g->count; ++i) {
            if (g->nodes[i].eliminated || g->nodes[i].alias_of >= 0 ||
                g->nodes[i].op == RCRE_UOP_BUFFER) continue;
            for (uint8_t s = 0; s < g->nodes[i].num_src; ++s) {
                g->nodes[i].src[s] = rcre_ir_resolve(g, g->nodes[i].src[s]);
            }
            for (size_t j = 0; j < i; ++j) {
                if (g->nodes[j].eliminated || g->nodes[j].alias_of >= 0) continue;
                if (uop_nodes_equiv(&g->nodes[i], &g->nodes[j])) {
                    g->nodes[i].alias_of = (int32_t)j;
                    g->nodes[i].eliminated = true;
                    g->stats.cse_hits++;
                    g->stats.nodes_eliminated++;
                    changed++;
                    break;
                }
            }
        }
        total += changed;
        if (changed == 0) break;
    }
    return total;
}
