/**
 * @file schedule.c
 * @brief Lazy kernel scheduler, producer-consumer fusion & arena liveness planner.
 */

#include "rcre_ir.h"
#include <string.h>

static bool sched_contains_i32(const int32_t* arr, size_t len, int32_t val) {
    for (size_t i = 0; i < len; ++i) {
        if (arr[i] == val) return true;
    }
    return false;
}

static bool sched_is_root(const int32_t* roots, size_t n_roots, int32_t id) {
    return sched_contains_i32(roots, n_roots, id);
}

static void sched_dfs_topo(const RCRE_IRGraph* g, int32_t id, uint8_t* state,
                           int32_t* topo, size_t* topo_len) {
    id = rcre_ir_resolve(g, id);
    if (id < 0 || state[id] != 0) return;
    state[id] = 1;
    const RCRE_UOp* n = &g->nodes[id];
    for (uint8_t s = 0; s < n->num_src; ++s) {
        sched_dfs_topo(g, n->src[s], state, topo, topo_len);
    }
    state[id] = 2;
    topo[(*topo_len)++] = id;
}

static void sched_collect_fused(const RCRE_IRGraph* g, int32_t id,
                                const bool* is_boundary, bool* in_kern,
                                RCRE_Kernel* k, bool is_top) {
    id = rcre_ir_resolve(g, id);
    if (id < 0 || in_kern[id]) return;
    const RCRE_UOp* n = &g->nodes[id];

    /* External buffer or previously materialized boundary kernel becomes a kernel input.
     * CONST nodes are ALWAYS fused inline (they carry const_val, never buf_data). */
    if (!is_top && n->op != RCRE_UOP_CONST &&
        (n->op == RCRE_UOP_BUFFER || is_boundary[id] || n->realized)) {
        if (!sched_contains_i32(k->input_ids, k->num_inputs, id) &&
            k->num_inputs < RCRE_IR_MAX_INPUTS) {
            k->input_ids[k->num_inputs++] = id;
        }
        return;
    }
    if (n->op == RCRE_UOP_BUFFER) {
        if (!sched_contains_i32(k->input_ids, k->num_inputs, id) &&
            k->num_inputs < RCRE_IR_MAX_INPUTS) {
            k->input_ids[k->num_inputs++] = id;
        }
        return;
    }
    /* Recurse into inputs first so fused_ids is in topological order */
    for (uint8_t s = 0; s < n->num_src; ++s) {
        sched_collect_fused(g, n->src[s], is_boundary, in_kern, k, false);
    }
    in_kern[id] = true;
    if (k->num_fused < RCRE_IR_MAX_FUSED) {
        k->fused_ids[k->num_fused++] = id;
    }
}

static bool sched_detect_gemm_2d(const RCRE_IRGraph* g, int32_t root_id, RCRE_Kernel* k) {
    /* Match REDUCE_SUM(MUL(view_of_A, view_of_B), axis=2) on [M, N, K] even after view collapse */
    const RCRE_UOp* r = rcre_ir_node(g, root_id);
    if (!r || r->op != RCRE_UOP_REDUCE_SUM || r->reduce_axis != 2 || r->dtype != RCRE_DTYPE_F32) {
        return false;
    }
    const RCRE_UOp* mul = rcre_ir_node(g, r->src[0]);
    if (!mul || mul->op != RCRE_UOP_MUL || rcre_st_ndim(&mul->st) != 3) return false;
    const size_t* ms = rcre_st_shape(&mul->st);
    size_t M = ms[0], N = ms[1], K = ms[2];

    const RCRE_UOp* va = rcre_ir_node(g, mul->src[0]);
    const RCRE_UOp* vb = rcre_ir_node(g, mul->src[1]);
    if (!va || !vb || !rcre_uop_is_movement(va->op) || !rcre_uop_is_movement(vb->op)) return false;
    if (va->st.num_views != 1 || vb->st.num_views != 1) return false;
    const RCRE_View* a_v = &va->st.views[0];
    const RCRE_View* b_v = &vb->st.views[0];
    if (a_v->has_mask || b_v->has_mask || a_v->offset != 0 || b_v->offset != 0) return false;
    if (a_v->strides[0] != (ptrdiff_t)K || a_v->strides[1] != 0 || a_v->strides[2] != 1) return false;
    if (b_v->strides[0] != 0 || b_v->strides[1] != 1 || b_v->strides[2] != (ptrdiff_t)N) return false;

    const RCRE_UOp* a_base = rcre_ir_node(g, va->src[0]);
    const RCRE_UOp* b_base = rcre_ir_node(g, vb->src[0]);
    if (!a_base || !b_base) return false;
    if (a_base->op != RCRE_UOP_BUFFER || b_base->op != RCRE_UOP_BUFFER) return false;
    if (rcre_st_ndim(&a_base->st) != 2 || rcre_st_ndim(&b_base->st) != 2) return false;
    if (rcre_st_shape(&a_base->st)[0] != M || rcre_st_shape(&a_base->st)[1] != K) return false;
    if (rcre_st_shape(&b_base->st)[0] != K || rcre_st_shape(&b_base->st)[1] != N) return false;
    if (!rcre_st_is_contiguous(&a_base->st) || !rcre_st_is_contiguous(&b_base->st)) return false;

    k->kind = RCRE_KERN_GEMM_FASTPATH;
    k->gemm_m = M;
    k->gemm_n = N;
    k->gemm_k = K;
    k->gemm_a_id = a_base->id;
    k->gemm_b_id = b_base->id;
    k->num_inputs = 2;
    k->input_ids[0] = a_base->id;
    k->input_ids[1] = b_base->id;
    return true;
}

static size_t sched_node_bytes(const RCRE_UOp* n) {
    size_t sz = RCRE_DTYPE_SIZE(n->dtype);
    if (sz == 0) sz = 4;
    return rcre_st_numel(&n->st) * sz;
}

RCRE_NODISCARD int rcre_ir_schedule(RCRE_IRGraph* g, const int32_t* roots, size_t n_roots,
                                    RCRE_Arena* sched_arena, RCRE_Schedule* out_sched) {
    RCRE_CHECK_ARG(g && roots && n_roots > 0 && sched_arena && out_sched);
    memset(out_sched, 0, sizeof(*out_sched));

    rcre_ir_optimize(g);

    int32_t* resolved_roots = RCRE_ARENA_PUSH_ARRAY(sched_arena, int32_t, n_roots);
    RCRE_CHECK_OOM(resolved_roots);
    for (size_t i = 0; i < n_roots; ++i) {
        resolved_roots[i] = rcre_ir_resolve(g, roots[i]);
        RCRE_CHECK_ARG(resolved_roots[i] >= 0);
    }

    size_t N = g->count;
    uint8_t* state = RCRE_ARENA_PUSH_ARRAY(sched_arena, uint8_t, N);
    int32_t* topo = RCRE_ARENA_PUSH_ARRAY(sched_arena, int32_t, N);
    uint32_t* uses = RCRE_ARENA_PUSH_ARRAY(sched_arena, uint32_t, N);
    bool* is_boundary = RCRE_ARENA_PUSH_ARRAY(sched_arena, bool, N);
    bool* in_kern = RCRE_ARENA_PUSH_ARRAY(sched_arena, bool, N);
    RCRE_CHECK_OOM(state && topo && uses && is_boundary && in_kern);
    memset(state, 0, N);
    memset(uses, 0, N * sizeof(uint32_t));
    memset(is_boundary, 0, N * sizeof(bool));

    size_t topo_len = 0;
    for (size_t i = 0; i < n_roots; ++i) {
        sched_dfs_topo(g, resolved_roots[i], state, topo, &topo_len);
    }

    for (size_t ti = 0; ti < topo_len; ++ti) {
        const RCRE_UOp* n = &g->nodes[topo[ti]];
        for (uint8_t s = 0; s < n->num_src; ++s) {
            int32_t sid = rcre_ir_resolve(g, n->src[s]);
            if (sid >= 0) uses[sid]++;
        }
    }

    size_t eager_bytes = 0;
    size_t num_boundaries = 0;
    for (size_t ti = 0; ti < topo_len; ++ti) {
        int32_t id = topo[ti];
        const RCRE_UOp* n = &g->nodes[id];
        if (n->op != RCRE_UOP_BUFFER && n->op != RCRE_UOP_CONST && !rcre_uop_is_movement(n->op)) {
            eager_bytes += sched_node_bytes(n);
        }
        bool root = sched_is_root(resolved_roots, n_roots, id);
        if (n->op == RCRE_UOP_BUFFER) continue;
        if (n->op == RCRE_UOP_CONST && !root) continue;
        bool b = root ||
                 n->op == RCRE_UOP_CONTIGUOUS ||
                 rcre_uop_is_reduce(n->op);
        if (b) {
            is_boundary[id] = true;
            num_boundaries++;
        }
    }

    RCRE_Kernel* kernels = RCRE_ARENA_PUSH_ARRAY(sched_arena, RCRE_Kernel,
                                                 num_boundaries > 0 ? num_boundaries : 1);
    RCRE_CHECK_OOM(kernels);

    size_t ki_out = 0;
    size_t fused_ops = 0;
    for (size_t ti = 0; ti < topo_len; ++ti) {
        int32_t id = topo[ti];
        if (!is_boundary[id]) continue;
        RCRE_Kernel* k = &kernels[ki_out++];
        memset(k, 0, sizeof(*k));
        k->root_id = id;
        k->slot_id = -1;
        const RCRE_UOp* rn = &g->nodes[id];
        k->out_ndim = rcre_st_ndim(&rn->st);
        k->out_numel = rcre_st_numel(&rn->st);
        memcpy(k->out_shape, rcre_st_shape(&rn->st), k->out_ndim * sizeof(size_t));

        if (sched_detect_gemm_2d(g, id, k)) {
            fused_ops += 3;
            continue;
        }
        if (rcre_uop_is_reduce(rn->op)) {
            k->kind = RCRE_KERN_REDUCE;
            k->reduce_op = rn->op;
            k->reduce_axis = rn->reduce_axis;
            const RCRE_UOp* sn = rcre_ir_node(g, rn->src[0]);
            k->reduce_len = sn ? rcre_st_shape(&sn->st)[rn->reduce_axis] : 1;
        } else {
            k->kind = RCRE_KERN_ELEMENTWISE;
        }
        memset(in_kern, 0, N * sizeof(bool));
        sched_collect_fused(g, id, is_boundary, in_kern, k, true);
        if (k->num_fused > 1) fused_ops += (size_t)(k->num_fused - 1);
    }

    /* Arena liveness & slot reuse */
    size_t* last_use = RCRE_ARENA_PUSH_ARRAY(sched_arena, size_t, ki_out > 0 ? ki_out : 1);
    RCRE_CHECK_OOM(last_use);
    for (size_t i = 0; i < ki_out; ++i) {
        last_use[i] = i;
        if (sched_is_root(resolved_roots, n_roots, kernels[i].root_id)) {
            last_use[i] = ki_out; /* Keep root buffers live through schedule end */
        }
    }
    for (size_t i = 0; i < ki_out; ++i) {
        for (uint8_t j = 0; j < kernels[i].num_inputs; ++j) {
            int32_t inp = kernels[i].input_ids[j];
            for (size_t p = 0; p < i; ++p) {
                if (kernels[p].root_id == inp && last_use[p] < i) {
                    last_use[p] = i;
                }
            }
        }
    }

    size_t slot_last[64];
    memset(slot_last, 0, sizeof(slot_last));
    out_sched->mem.num_slots = 0;
    out_sched->mem.peak_bytes = 0;
    out_sched->mem.eager_bytes = eager_bytes;

    for (size_t i = 0; i < ki_out; ++i) {
        size_t need = sched_node_bytes(&g->nodes[kernels[i].root_id]);
        if (need == 0) need = 4;
        /* Align slot byte size to 64 bytes */
        need = (need + 63U) & ~((size_t)63U);
        int32_t chosen = -1;
        for (size_t s = 0; s < out_sched->mem.num_slots; ++s) {
            if (slot_last[s] < i && out_sched->mem.slot_bytes[s] >= need) {
                chosen = (int32_t)s;
                break;
            }
        }
        if (chosen < 0 && out_sched->mem.num_slots < 64) {
            chosen = (int32_t)out_sched->mem.num_slots++;
            out_sched->mem.slot_bytes[chosen] = need;
        }
        if (chosen >= 0) {
            kernels[i].slot_id = chosen;
            slot_last[chosen] = last_use[i];
        }
    }
    for (size_t s = 0; s < out_sched->mem.num_slots; ++s) {
        out_sched->mem.peak_bytes += out_sched->mem.slot_bytes[s];
    }

    out_sched->kernels = kernels;
    out_sched->num_kernels = ki_out;
    out_sched->fused_ops = fused_ops;
    return RCRE_OK;
}
