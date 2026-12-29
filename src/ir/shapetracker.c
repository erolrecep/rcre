/**
 * @file shapetracker.c
 * @brief Multi-view algebraic ShapeTracker (up to RCRE_MAX_VIEWS chained views).
 */

#include "rcre_ir.h"
#include <string.h>

static void st_compute_contig_strides(const size_t* shape, uint8_t ndim, ptrdiff_t* strides) {
    if (ndim == 0) return;
    strides[ndim - 1] = 1;
    for (int i = (int)ndim - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * (ptrdiff_t)shape[i + 1];
    }
}

static size_t st_view_numel(const RCRE_View* v) {
    if (!v || v->ndim == 0) return 0;
    size_t n = 1;
    for (uint8_t i = 0; i < v->ndim; ++i) n *= v->shape[i];
    return n;
}

static bool st_view_check_contig(const RCRE_View* v) {
    if (!v || v->ndim == 0 || v->has_mask || v->offset != 0) return false;
    ptrdiff_t exp = 1;
    for (int i = (int)v->ndim - 1; i >= 0; --i) {
        if (v->shape[i] == 0) return true;
        if (v->shape[i] > 1) {
            if (v->strides[i] != exp) return false;
            exp *= (ptrdiff_t)v->shape[i];
        }
    }
    return true;
}

static void st_view_init_mask(RCRE_View* v) {
    for (uint8_t i = 0; i < v->ndim; ++i) {
        v->mask_start[i] = 0;
        v->mask_end[i] = v->shape[i];
    }
    v->has_mask = false;
}

static void st_view_refresh_mask(RCRE_View* v) {
    bool m = false;
    for (uint8_t i = 0; i < v->ndim; ++i) {
        if (v->mask_start[i] > 0 || v->mask_end[i] < v->shape[i]) {
            m = true;
            break;
        }
    }
    v->has_mask = m;
}

static bool st_views_equal(const RCRE_View* a, const RCRE_View* b) {
    if (a->ndim != b->ndim || a->offset != b->offset || a->has_mask != b->has_mask) return false;
    for (uint8_t i = 0; i < a->ndim; ++i) {
        if (a->shape[i] != b->shape[i] || a->strides[i] != b->strides[i]) return false;
        if (a->has_mask && (a->mask_start[i] != b->mask_start[i] || a->mask_end[i] != b->mask_end[i])) {
            return false;
        }
    }
    return true;
}

static void st_linear_to_coords(size_t linear, const size_t* shape, uint8_t ndim,
                                size_t coords[RCRE_MAX_DIMS]) {
    for (int i = (int)ndim - 1; i >= 0; --i) {
        size_t d = shape[i];
        if (d <= 1) {
            coords[i] = 0;
        } else {
            coords[i] = linear % d;
            linear /= d;
        }
    }
}

RCRE_NODISCARD int rcre_st_from_shape(RCRE_ShapeTracker* st, const size_t* shape, uint8_t ndim) {
    RCRE_CHECK_ARG(st && shape && ndim > 0 && ndim <= RCRE_MAX_DIMS);
    memset(st, 0, sizeof(*st));
    RCRE_View* v = &st->views[0];
    v->ndim = ndim;
    memcpy(v->shape, shape, ndim * sizeof(size_t));
    st_compute_contig_strides(shape, ndim, v->strides);
    v->offset = 0;
    st_view_init_mask(v);
    v->contiguous = true;
    st->num_views = 1;
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_st_from_tensor(RCRE_ShapeTracker* st, const RCRE_Tensor* t) {
    RCRE_CHECK_ARG(st && t && t->ndim > 0 && t->ndim <= RCRE_MAX_DIMS);
    memset(st, 0, sizeof(*st));
    RCRE_View* v = &st->views[0];
    v->ndim = t->ndim;
    memcpy(v->shape, t->shape, t->ndim * sizeof(size_t));
    memcpy(v->strides, t->strides, t->ndim * sizeof(ptrdiff_t));
    v->offset = 0;
    st_view_init_mask(v);
    v->contiguous = st_view_check_contig(v);
    st->num_views = 1;
    return RCRE_OK;
}

RCRE_NODISCARD uint8_t rcre_st_ndim(const RCRE_ShapeTracker* st) {
    return (st && st->num_views > 0) ? st->views[st->num_views - 1].ndim : 0;
}

RCRE_NODISCARD size_t rcre_st_numel(const RCRE_ShapeTracker* st) {
    return (st && st->num_views > 0) ? st_view_numel(&st->views[st->num_views - 1]) : 0;
}

RCRE_NODISCARD const size_t* rcre_st_shape(const RCRE_ShapeTracker* st) {
    return (st && st->num_views > 0) ? st->views[st->num_views - 1].shape : nullptr;
}

RCRE_NODISCARD bool rcre_st_is_contiguous(const RCRE_ShapeTracker* st) {
    if (!st || st->num_views == 0) return false;
    return st->num_views == 1 && st_view_check_contig(&st->views[0]);
}

RCRE_NODISCARD bool rcre_st_has_mask(const RCRE_ShapeTracker* st) {
    if (!st) return false;
    for (uint8_t i = 0; i < st->num_views; ++i) {
        if (st->views[i].has_mask) return true;
    }
    return false;
}

RCRE_NODISCARD bool rcre_st_equal(const RCRE_ShapeTracker* a, const RCRE_ShapeTracker* b) {
    if (!a || !b || a->num_views != b->num_views) return false;
    for (uint8_t i = 0; i < a->num_views; ++i) {
        if (!st_views_equal(&a->views[i], &b->views[i])) return false;
    }
    return true;
}

static bool st_try_merge_reshape(const RCRE_View* v, const size_t* new_shape, uint8_t new_ndim,
                                 RCRE_View* out) {
    if (v->has_mask) return false;
    if (st_view_check_contig(v)) {
        memset(out, 0, sizeof(*out));
        out->ndim = new_ndim;
        memcpy(out->shape, new_shape, new_ndim * sizeof(size_t));
        st_compute_contig_strides(new_shape, new_ndim, out->strides);
        out->offset = v->offset;
        st_view_init_mask(out);
        out->contiguous = (out->offset == 0);
        return true;
    }
    /* Try exact factor/merge matching ignoring size-1 dimensions */
    uint8_t oi = 0;
    size_t old_dim = 0, new_dim = 0;
    ptrdiff_t old_str = 0;
    uint8_t a = 0, b = 0;
    ptrdiff_t new_strides[RCRE_MAX_DIMS] = {0};
    while (b < new_ndim && new_shape[b] == 1) { new_strides[b++] = 0; }
    while (a < v->ndim && v->shape[a] == 1) { a++; }
    while (a < v->ndim && b < new_ndim) {
        if (old_dim == 0) { old_dim = v->shape[a]; old_str = v->strides[a]; }
        if (new_dim == 0) { new_dim = new_shape[b]; }
        if (old_dim == new_dim) {
            new_strides[b] = old_str;
            old_dim = 0; new_dim = 0;
            a++; b++;
            while (a < v->ndim && v->shape[a] == 1) a++;
            while (b < new_ndim && new_shape[b] == 1) new_strides[b++] = 0;
        } else if (new_dim < old_dim && (old_dim % new_dim) == 0) {
            /* Split one old dim into smaller new dims */
            ptrdiff_t rem = (ptrdiff_t)(old_dim / new_dim);
            new_strides[b] = old_str * rem;
            old_dim = (size_t)rem;
            new_dim = 0;
            b++;
            while (b < new_ndim && new_shape[b] == 1) new_strides[b++] = 0;
        } else if (old_dim < new_dim && (new_dim % old_dim) == 0) {
            /* Merge adjacent old dims if their strides are contiguous */
            uint8_t next_a = a + 1;
            while (next_a < v->ndim && v->shape[next_a] == 1) next_a++;
            if (next_a >= v->ndim) return false;
            if (old_str != v->strides[next_a] * (ptrdiff_t)v->shape[next_a]) return false;
            old_dim *= v->shape[next_a];
            old_str = v->strides[next_a];
            a = next_a;
        } else {
            return false;
        }
        (void)oi;
    }
    if (a != v->ndim || b != new_ndim || old_dim != 0 || new_dim != 0) return false;
    memset(out, 0, sizeof(*out));
    out->ndim = new_ndim;
    memcpy(out->shape, new_shape, new_ndim * sizeof(size_t));
    memcpy(out->strides, new_strides, new_ndim * sizeof(ptrdiff_t));
    out->offset = v->offset;
    st_view_init_mask(out);
    out->contiguous = st_view_check_contig(out);
    return true;
}

RCRE_NODISCARD int rcre_st_reshape(const RCRE_ShapeTracker* src, const size_t* new_shape,
                                   uint8_t new_ndim, RCRE_ShapeTracker* dst) {
    RCRE_CHECK_ARG(src && dst && new_shape && src->num_views > 0 &&
                   new_ndim > 0 && new_ndim <= RCRE_MAX_DIMS);
    size_t old_n = rcre_st_numel(src);
    size_t new_n = 1;
    for (uint8_t i = 0; i < new_ndim; ++i) {
        if (new_shape[i] == 0) return RCRE_ERR_INVALID_ARG;
        new_n *= new_shape[i];
    }
    if (old_n != new_n) return RCRE_ERR_SHAPE_MISMATCH;

    *dst = *src;
    RCRE_View merged;
    if (st_try_merge_reshape(&dst->views[dst->num_views - 1], new_shape, new_ndim, &merged)) {
        dst->views[dst->num_views - 1] = merged;
        rcre_st_simplify(dst);
        return RCRE_OK;
    }
    if (dst->num_views >= RCRE_MAX_VIEWS) return RCRE_ERR_UNSUPPORTED_OP;
    RCRE_View* nv = &dst->views[dst->num_views++];
    memset(nv, 0, sizeof(*nv));
    nv->ndim = new_ndim;
    memcpy(nv->shape, new_shape, new_ndim * sizeof(size_t));
    st_compute_contig_strides(new_shape, new_ndim, nv->strides);
    nv->offset = 0;
    st_view_init_mask(nv);
    nv->contiguous = true;
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_st_permute(const RCRE_ShapeTracker* src, const uint8_t* order,
                                   RCRE_ShapeTracker* dst) {
    RCRE_CHECK_ARG(src && dst && order && src->num_views > 0);
    const RCRE_View* sv = &src->views[src->num_views - 1];
    bool seen[RCRE_MAX_DIMS] = {false};
    for (uint8_t i = 0; i < sv->ndim; ++i) {
        if (order[i] >= sv->ndim || seen[order[i]]) return RCRE_ERR_INVALID_ARG;
        seen[order[i]] = true;
    }
    *dst = *src;
    RCRE_View* dv = &dst->views[dst->num_views - 1];
    RCRE_View copy = *sv;
    for (uint8_t i = 0; i < sv->ndim; ++i) {
        uint8_t p = order[i];
        dv->shape[i] = copy.shape[p];
        dv->strides[i] = copy.strides[p];
        dv->mask_start[i] = copy.mask_start[p];
        dv->mask_end[i] = copy.mask_end[p];
    }
    st_view_refresh_mask(dv);
    dv->contiguous = st_view_check_contig(dv);
    rcre_st_simplify(dst);
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_st_expand(const RCRE_ShapeTracker* src, const size_t* target_shape,
                                  uint8_t target_ndim, RCRE_ShapeTracker* dst) {
    RCRE_CHECK_ARG(src && dst && target_shape && src->num_views > 0 &&
                   target_ndim > 0 && target_ndim <= RCRE_MAX_DIMS);
    const RCRE_View* sv = &src->views[src->num_views - 1];
    if (target_ndim < sv->ndim) return RCRE_ERR_SHAPE_MISMATCH;
    uint8_t pad = (uint8_t)(target_ndim - sv->ndim);

    RCRE_View nv = {0};
    nv.ndim = target_ndim;
    nv.offset = sv->offset;
    for (uint8_t i = 0; i < target_ndim; ++i) {
        if (target_shape[i] == 0) return RCRE_ERR_INVALID_ARG;
        nv.shape[i] = target_shape[i];
        if (i < pad) {
            nv.strides[i] = 0;
            nv.mask_start[i] = 0;
            nv.mask_end[i] = target_shape[i];
        } else {
            uint8_t si = (uint8_t)(i - pad);
            if (sv->shape[si] == target_shape[i]) {
                nv.strides[i] = sv->strides[si];
                nv.mask_start[i] = sv->mask_start[si];
                nv.mask_end[i] = sv->mask_end[si];
            } else if (sv->shape[si] == 1) {
                nv.strides[i] = 0;
                if (sv->mask_start[si] == 0 && sv->mask_end[si] == 1) {
                    nv.mask_start[i] = 0;
                    nv.mask_end[i] = target_shape[i];
                } else {
                    /* Masked-out single element expands to fully masked out */
                    nv.mask_start[i] = target_shape[i];
                    nv.mask_end[i] = target_shape[i];
                }
            } else {
                return RCRE_ERR_SHAPE_MISMATCH;
            }
        }
    }
    st_view_refresh_mask(&nv);
    nv.contiguous = st_view_check_contig(&nv);
    *dst = *src;
    dst->views[dst->num_views - 1] = nv;
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_st_shrink(const RCRE_ShapeTracker* src, const size_t* starts,
                                  const size_t* ends, RCRE_ShapeTracker* dst) {
    RCRE_CHECK_ARG(src && dst && starts && ends && src->num_views > 0);
    *dst = *src;
    RCRE_View* dv = &dst->views[dst->num_views - 1];
    for (uint8_t i = 0; i < dv->ndim; ++i) {
        if (starts[i] >= ends[i] || ends[i] > dv->shape[i]) return RCRE_ERR_INVALID_ARG;
        dv->offset += (ptrdiff_t)starts[i] * dv->strides[i];
        size_t new_len = ends[i] - starts[i];
        size_t ms = (dv->mask_start[i] > starts[i]) ? (dv->mask_start[i] - starts[i]) : 0;
        size_t me = (dv->mask_end[i] > starts[i]) ? (dv->mask_end[i] - starts[i]) : 0;
        if (ms > new_len) ms = new_len;
        if (me > new_len) me = new_len;
        dv->mask_start[i] = ms;
        dv->mask_end[i] = me;
        dv->shape[i] = new_len;
    }
    st_view_refresh_mask(dv);
    dv->contiguous = st_view_check_contig(dv);
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_st_pad(const RCRE_ShapeTracker* src, const size_t* pad_before,
                               const size_t* pad_after, RCRE_ShapeTracker* dst) {
    RCRE_CHECK_ARG(src && dst && pad_before && pad_after && src->num_views > 0);
    *dst = *src;
    RCRE_View* dv = &dst->views[dst->num_views - 1];
    for (uint8_t i = 0; i < dv->ndim; ++i) {
        size_t pb = pad_before[i];
        size_t pa = pad_after[i];
        if (pb == 0 && pa == 0) continue;
        dv->offset -= (ptrdiff_t)pb * dv->strides[i];
        dv->mask_start[i] += pb;
        dv->mask_end[i] += pb;
        dv->shape[i] += pb + pa;
    }
    st_view_refresh_mask(dv);
    dv->contiguous = st_view_check_contig(dv);
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_st_flip(const RCRE_ShapeTracker* src, const bool* axes,
                                RCRE_ShapeTracker* dst) {
    RCRE_CHECK_ARG(src && dst && axes && src->num_views > 0);
    *dst = *src;
    RCRE_View* dv = &dst->views[dst->num_views - 1];
    for (uint8_t i = 0; i < dv->ndim; ++i) {
        if (!axes[i]) continue;
        size_t len = dv->shape[i];
        if (len > 1) {
            dv->offset += (ptrdiff_t)(len - 1) * dv->strides[i];
            dv->strides[i] = -dv->strides[i];
        }
        size_t ms = dv->mask_start[i];
        size_t me = dv->mask_end[i];
        dv->mask_start[i] = len - me;
        dv->mask_end[i] = len - ms;
    }
    st_view_refresh_mask(dv);
    dv->contiguous = st_view_check_contig(dv);
    return RCRE_OK;
}

void rcre_st_simplify(RCRE_ShapeTracker* st) {
    if (!st || st->num_views == 0) return;
    /* Collapse adjacent views if the outer view is contiguous with zero offset & no mask */
    uint8_t w = 0;
    for (uint8_t i = 0; i < st->num_views; ++i) {
        RCRE_View* v = &st->views[i];
        v->contiguous = st_view_check_contig(v);
        if (w > 0 && st_view_check_contig(&st->views[w - 1]) &&
            st_view_numel(&st->views[w - 1]) == st_view_numel(v)) {
            st->views[w - 1] = *v;
        } else {
            if (w != i) st->views[w] = *v;
            w++;
        }
    }
    st->num_views = w;
}

RCRE_NODISCARD bool rcre_st_eval_coords(const RCRE_ShapeTracker* st,
                                        const size_t coords[RCRE_MAX_DIMS],
                                        ptrdiff_t* out_idx) {
    if (!st || !coords || !out_idx || st->num_views == 0) return false;
    size_t cur[RCRE_MAX_DIMS];
    uint8_t top = (uint8_t)(st->num_views - 1);
    memcpy(cur, coords, st->views[top].ndim * sizeof(size_t));

    for (int vi = (int)top; vi >= 0; --vi) {
        const RCRE_View* v = &st->views[vi];
        ptrdiff_t lin = v->offset;
        for (uint8_t d = 0; d < v->ndim; ++d) {
            size_t c = cur[d];
            if (c >= v->shape[d]) return false;
            if (v->has_mask && (c < v->mask_start[d] || c >= v->mask_end[d])) return false;
            lin += (ptrdiff_t)c * v->strides[d];
        }
        if (vi == 0) {
            if (lin < 0) return false;
            *out_idx = lin;
            return true;
        }
        if (lin < 0) return false;
        st_linear_to_coords((size_t)lin, st->views[vi - 1].shape, st->views[vi - 1].ndim, cur);
    }
    return false;
}

RCRE_NODISCARD bool rcre_st_eval_index(const RCRE_ShapeTracker* st, size_t linear_idx,
                                       ptrdiff_t* out_idx) {
    if (!st || !out_idx || st->num_views == 0) return false;
    if (st->num_views == 1 && st->views[0].contiguous) {
        if (linear_idx >= st_view_numel(&st->views[0])) return false;
        *out_idx = (ptrdiff_t)linear_idx;
        return true;
    }
    const RCRE_View* vtop = &st->views[st->num_views - 1];
    size_t coords[RCRE_MAX_DIMS] = {0};
    st_linear_to_coords(linear_idx, vtop->shape, vtop->ndim, coords);
    return rcre_st_eval_coords(st, coords, out_idx);
}
