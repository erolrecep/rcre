/**
 * @file exec_cpu.c
 * @brief Zero-malloc fused SIMD loop executor for scheduled RCRE_UOp kernels.
 */

#include "rcre_ir.h"
#include <math.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define EXEC_CPU_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define EXEC_CPU_AVX2 1
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define EXEC_CPU_WASM 1
#endif

static int exec_cpu_find_fused_idx(const RCRE_Kernel* k, int32_t id) {
    for (uint8_t i = 0; i < k->num_fused; ++i) {
        if (k->fused_ids[i] == id) return (int)i;
    }
    return -1;
}

static int exec_cpu_find_input_idx(const RCRE_Kernel* k, int32_t id) {
    for (uint8_t i = 0; i < k->num_inputs; ++i) {
        if (k->input_ids[i] == id) return (int)i;
    }
    return -1;
}

static bool exec_cpu_is_scalar_const(const RCRE_IRGraph* g, int32_t id, float* out_val) {
    const RCRE_UOp* n = rcre_ir_node(g, id);
    if (!n) return false;
    while (n->op == RCRE_UOP_EXPAND || n->op == RCRE_UOP_RESHAPE) {
        n = rcre_ir_node(g, n->src[0]);
        if (!n) return false;
    }
    if (n->op == RCRE_UOP_CONST) {
        if (out_val) *out_val = (float)n->const_val;
        return true;
    }
    return false;
}

static bool exec_cpu_is_row_bcast(const RCRE_ShapeTracker* st, size_t out_numel,
                                  size_t* out_mod) {
    if (!st || st->num_views != 1) return false;
    const RCRE_View* v = &st->views[0];
    if (v->has_mask || v->offset != 0 || v->ndim != 2) return false;
    if (v->strides[0] != 0 || v->strides[1] != 1) return false;
    if (v->shape[1] == 0 || v->shape[0] * v->shape[1] != out_numel) return false;
    if (out_mod) *out_mod = v->shape[1];
    return true;
}

static void exec_cpu_load_bcast(const float* src, size_t mod, size_t base,
                                size_t blk, float* dst) {
    size_t off = base % mod;
    size_t rem = blk;
    while (rem > 0) {
        size_t chunk = (mod - off < rem) ? (mod - off) : rem;
        memcpy(dst, src + off, chunk * sizeof(float));
        dst += chunk;
        rem -= chunk;
        off = 0;
    }
}

static bool exec_cpu_all_inputs_contig(const RCRE_IRGraph* g, const RCRE_Kernel* k,
                                       size_t out_numel) {
    bool inp_is_bcast_ok[RCRE_IR_MAX_INPUTS] = {0};
    for (uint8_t i = 0; i < k->num_inputs; ++i) {
        const RCRE_UOp* inp = rcre_ir_node(g, k->input_ids[i]);
        if (!inp) return false;
        if (exec_cpu_is_scalar_const(g, inp->id, nullptr)) continue;
        if (!rcre_st_is_contiguous(&inp->st)) return false;
        if (rcre_st_numel(&inp->st) != out_numel) {
            inp_is_bcast_ok[i] = true;
        }
    }
    /* Ensure every movement op inside fused_ids is either contiguous matching out_numel,
     * a scalar CONST broadcast, or a 2D row-broadcast backed by a contiguous input. */
    for (uint8_t i = 0; i < k->num_fused; ++i) {
        const RCRE_UOp* n = &g->nodes[k->fused_ids[i]];
        if (rcre_uop_is_movement(n->op)) {
            if (exec_cpu_is_scalar_const(g, n->id, nullptr)) continue;
            if (rcre_st_is_contiguous(&n->st) && rcre_st_numel(&n->st) == out_numel) continue;
            size_t mod = 0;
            if (exec_cpu_is_row_bcast(&n->st, out_numel, &mod)) {
                int32_t base_id = rcre_ir_resolve(g, n->src[0]);
                while (base_id >= 0 && rcre_uop_is_movement(g->nodes[base_id].op)) {
                    base_id = rcre_ir_resolve(g, g->nodes[base_id].src[0]);
                }
                int bi = exec_cpu_find_input_idx(k, base_id);
                if (bi >= 0 && rcre_st_numel(&g->nodes[base_id].st) == mod) {
                    inp_is_bcast_ok[bi] = false;
                    continue;
                }
            }
            return false;
        }
    }
    for (uint8_t i = 0; i < k->num_inputs; ++i) {
        if (inp_is_bcast_ok[i]) return false;
    }
    return true;
}

static float exec_cpu_eval_scalar(const RCRE_IRGraph* g, const RCRE_Kernel* k,
                                  const float* const* in_ptrs, int32_t id,
                                  const size_t coords[RCRE_MAX_DIMS],
                                  bool is_base_coords,
                                  size_t linear_idx) {
    id = rcre_ir_resolve(g, id);
    const RCRE_UOp* n = &g->nodes[id];
    if (n->op == RCRE_UOP_CONST) return (float)n->const_val;

    /* Check if this node is a materialized input buffer to the kernel */
    int ii = exec_cpu_find_input_idx(k, id);
    if (ii >= 0 && id != k->root_id) {
        ptrdiff_t flat = 0;
        if (is_base_coords) {
            if (!rcre_st_eval_coords(&n->st, coords, &flat)) return 0.0f;
        } else {
            if (!rcre_st_eval_index(&n->st, linear_idx, &flat)) return 0.0f;
        }
        return in_ptrs[ii] ? in_ptrs[ii][flat] : 0.0f;
    }

    if (rcre_uop_is_movement(n->op)) {
        /* Map logical coordinates through movement node's full ShapeTracker to base buffer */
        ptrdiff_t flat = 0;
        if (is_base_coords) {
            if (!rcre_st_eval_coords(&n->st, coords, &flat)) return 0.0f;
        } else {
            if (!rcre_st_eval_index(&n->st, linear_idx, &flat)) return 0.0f;
        }
        /* Walk to underlying non-movement source */
        int32_t base_id = rcre_ir_resolve(g, n->src[0]);
        while (base_id >= 0 && rcre_uop_is_movement(g->nodes[base_id].op)) {
            base_id = rcre_ir_resolve(g, g->nodes[base_id].src[0]);
        }
        int bi = exec_cpu_find_input_idx(k, base_id);
        if (bi >= 0 && in_ptrs[bi]) {
            return in_ptrs[bi][flat];
        }
        /* Movement wraps an unfused elementwise node: evaluate at mapped linear index */
        return exec_cpu_eval_scalar(g, k, in_ptrs, base_id, coords, false, (size_t)flat);
    }

    if (n->op == RCRE_UOP_CONTIGUOUS) {
        return exec_cpu_eval_scalar(g, k, in_ptrs, n->src[0], coords, is_base_coords, linear_idx);
    }

    if (rcre_uop_is_unary(n->op)) {
        float x = exec_cpu_eval_scalar(g, k, in_ptrs, n->src[0], coords, is_base_coords, linear_idx);
        switch (n->op) {
        case RCRE_UOP_NEG:   return -x;
        case RCRE_UOP_EXP2:  return exp2f(x);
        case RCRE_UOP_LOG2:  return log2f(x);
        case RCRE_UOP_SIN:   return sinf(x);
        case RCRE_UOP_SQRT:  return sqrtf(x);
        case RCRE_UOP_RECIP: return 1.0f / x;
        case RCRE_UOP_CAST:  return x;
        default: return x;
        }
    }
    if (rcre_uop_is_binary(n->op)) {
        float a = exec_cpu_eval_scalar(g, k, in_ptrs, n->src[0], coords, is_base_coords, linear_idx);
        float b = exec_cpu_eval_scalar(g, k, in_ptrs, n->src[1], coords, is_base_coords, linear_idx);
        switch (n->op) {
        case RCRE_UOP_ADD:   return a + b;
        case RCRE_UOP_MUL:   return a * b;
        case RCRE_UOP_IDIV:  return (b != 0.0f) ? floorf(a / b) : 0.0f;
        case RCRE_UOP_MOD:   return (b != 0.0f) ? fmodf(a, b) : 0.0f;
        case RCRE_UOP_MAX:   return (a > b) ? a : b;
        case RCRE_UOP_CMPLT: return (a < b) ? 1.0f : 0.0f;
        case RCRE_UOP_CMPEQ: return (a == b) ? 1.0f : 0.0f;
        default: return 0.0f;
        }
    }
    if (n->op == RCRE_UOP_WHERE) {
        float c = exec_cpu_eval_scalar(g, k, in_ptrs, n->src[0], coords, is_base_coords, linear_idx);
        return (c != 0.0f)
            ? exec_cpu_eval_scalar(g, k, in_ptrs, n->src[1], coords, is_base_coords, linear_idx)
            : exec_cpu_eval_scalar(g, k, in_ptrs, n->src[2], coords, is_base_coords, linear_idx);
    }
    return 0.0f;
}

typedef struct ExecCpuPlanOp {
    RCRE_UOpKind op;
    uint8_t      src_kind[3]; /* 0=tile, 1=input, 2=const, 3=row_bcast_input */
    int32_t      src_idx[3];
    size_t       bcast_mod[3];
    float        const_val;
} ExecCpuPlanOp;

static void exec_cpu_ew_tile_fast(const RCRE_IRGraph* g, const RCRE_Kernel* k,
                                  const float* const* in_ptrs, float* out,
                                  size_t start, size_t count) {
    /* Pre-decode kernel op DAG once (zero per-tile lookups!) */
    ExecCpuPlanOp plan[RCRE_IR_MAX_FUSED];
    for (uint8_t fi = 0; fi < k->num_fused; ++fi) {
        const RCRE_UOp* n = &g->nodes[k->fused_ids[fi]];
        ExecCpuPlanOp* po = &plan[fi];
        memset(po, 0, sizeof(*po));
        po->op = n->op;
        float scv = 0.0f;
        if (n->op == RCRE_UOP_CONST || exec_cpu_is_scalar_const(g, n->id, &scv)) {
            po->op = RCRE_UOP_CONST;
            po->const_val = (n->op == RCRE_UOP_CONST) ? (float)n->const_val : scv;
            continue;
        }
        int ii = exec_cpu_find_input_idx(k, n->id);
        if ((n->op == RCRE_UOP_BUFFER || rcre_uop_is_movement(n->op) ||
             n->op == RCRE_UOP_CONTIGUOUS) && ii >= 0) {
            po->op = RCRE_UOP_BUFFER;
            po->src_kind[0] = 1;
            po->src_idx[0] = ii;
            continue;
        }
        size_t bmod = 0;
        if (rcre_uop_is_movement(n->op) && exec_cpu_is_row_bcast(&n->st, k->out_numel, &bmod)) {
            int32_t base_id = rcre_ir_resolve(g, n->src[0]);
            while (base_id >= 0 && rcre_uop_is_movement(g->nodes[base_id].op)) {
                base_id = rcre_ir_resolve(g, g->nodes[base_id].src[0]);
            }
            int bi = exec_cpu_find_input_idx(k, base_id);
            if (bi >= 0) {
                po->op = RCRE_UOP_BUFFER;
                po->src_kind[0] = 3;
                po->src_idx[0] = bi;
                po->bcast_mod[0] = bmod;
                continue;
            }
        }
        for (uint8_t s = 0; s < n->num_src && s < 3; ++s) {
            int32_t sid = rcre_ir_resolve(g, n->src[s]);
            int sf = exec_cpu_find_fused_idx(k, sid);
            if (sf >= 0) {
                po->src_kind[s] = 0;
                po->src_idx[s] = sf;
            } else {
                int si = exec_cpu_find_input_idx(k, sid);
                po->src_kind[s] = 1;
                po->src_idx[s] = si;
            }
        }
    }

    float tile[RCRE_IR_MAX_FUSED][64];
    for (size_t off = 0; off < count; off += 64) {
        size_t blk = (count - off < 64) ? (count - off) : 64;
        size_t base = start + off;
        for (uint8_t fi = 0; fi < k->num_fused; ++fi) {
            const ExecCpuPlanOp* po = &plan[fi];
            float* dst = tile[fi];
            if (po->op == RCRE_UOP_CONST) {
                float cv = po->const_val;
                for (size_t i = 0; i < blk; ++i) dst[i] = cv;
                continue;
            }
            if (po->op == RCRE_UOP_BUFFER || rcre_uop_is_movement(po->op) ||
                po->op == RCRE_UOP_CONTIGUOUS) {
                if (po->src_kind[0] == 3 && po->src_idx[0] >= 0 && in_ptrs[po->src_idx[0]]) {
                    exec_cpu_load_bcast(in_ptrs[po->src_idx[0]], po->bcast_mod[0], base, blk, dst);
                } else {
                    const float* sp = (po->src_kind[0] == 0)
                        ? tile[po->src_idx[0]]
                        : ((po->src_idx[0] >= 0) ? (in_ptrs[po->src_idx[0]] + base) : nullptr);
                    if (sp) memcpy(dst, sp, blk * sizeof(float));
                }
                continue;
            }
            const float* p0 = (po->src_kind[0] == 0)
                ? tile[po->src_idx[0]]
                : ((po->src_idx[0] >= 0) ? (in_ptrs[po->src_idx[0]] + base) : nullptr);
            if (!p0) continue;

            if (rcre_uop_is_unary(po->op)) {
                size_t i = 0;
#if defined(EXEC_CPU_NEON)
                if (po->op == RCRE_UOP_NEG) {
                    for (; i + 4 <= blk; i += 4) vst1q_f32(dst + i, vnegq_f32(vld1q_f32(p0 + i)));
                } else if (po->op == RCRE_UOP_SQRT) {
                    for (; i + 4 <= blk; i += 4) vst1q_f32(dst + i, vsqrtq_f32(vld1q_f32(p0 + i)));
                }
#if defined(__aarch64__)
                else if (po->op == RCRE_UOP_RECIP) {
                    float32x4_t ones = vdupq_n_f32(1.0f);
                    for (; i + 4 <= blk; i += 4) vst1q_f32(dst + i, vdivq_f32(ones, vld1q_f32(p0 + i)));
                }
#endif
#elif defined(EXEC_CPU_AVX2)
                if (po->op == RCRE_UOP_NEG) {
                    __m256 sign = _mm256_set1_ps(-0.0f);
                    for (; i + 8 <= blk; i += 8) _mm256_storeu_ps(dst + i, _mm256_xor_ps(_mm256_loadu_ps(p0 + i), sign));
                } else if (po->op == RCRE_UOP_SQRT) {
                    for (; i + 8 <= blk; i += 8) _mm256_storeu_ps(dst + i, _mm256_sqrt_ps(_mm256_loadu_ps(p0 + i)));
                }
#endif
                for (; i < blk; ++i) {
                    float x = p0[i];
                    switch (po->op) {
                    case RCRE_UOP_NEG:   dst[i] = -x; break;
                    case RCRE_UOP_EXP2:  dst[i] = exp2f(x); break;
                    case RCRE_UOP_LOG2:  dst[i] = log2f(x); break;
                    case RCRE_UOP_SIN:   dst[i] = sinf(x); break;
                    case RCRE_UOP_SQRT:  dst[i] = sqrtf(x); break;
                    case RCRE_UOP_RECIP: dst[i] = 1.0f / x; break;
                    default:             dst[i] = x; break;
                    }
                }
            } else if (rcre_uop_is_binary(po->op)) {
                const float* p1 = (po->src_kind[1] == 0)
                    ? tile[po->src_idx[1]]
                    : ((po->src_idx[1] >= 0) ? (in_ptrs[po->src_idx[1]] + base) : nullptr);
                if (!p1) continue;
                size_t i = 0;
#if defined(EXEC_CPU_NEON)
                if (po->op == RCRE_UOP_ADD) {
                    for (; i + 4 <= blk; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(p0 + i), vld1q_f32(p1 + i)));
                } else if (po->op == RCRE_UOP_MUL) {
                    for (; i + 4 <= blk; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(p0 + i), vld1q_f32(p1 + i)));
                } else if (po->op == RCRE_UOP_MAX) {
                    for (; i + 4 <= blk; i += 4) vst1q_f32(dst + i, vmaxq_f32(vld1q_f32(p0 + i), vld1q_f32(p1 + i)));
                } else if (po->op == RCRE_UOP_CMPLT) {
                    float32x4_t ones = vdupq_n_f32(1.0f), zeros = vdupq_n_f32(0.0f);
                    for (; i + 4 <= blk; i += 4) {
                        uint32x4_t m = vcltq_f32(vld1q_f32(p0 + i), vld1q_f32(p1 + i));
                        vst1q_f32(dst + i, vbslq_f32(m, ones, zeros));
                    }
                }
#elif defined(EXEC_CPU_AVX2)
                if (po->op == RCRE_UOP_ADD) {
                    for (; i + 8 <= blk; i += 8) _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(p0 + i), _mm256_loadu_ps(p1 + i)));
                } else if (po->op == RCRE_UOP_MUL) {
                    for (; i + 8 <= blk; i += 8) _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(p0 + i), _mm256_loadu_ps(p1 + i)));
                } else if (po->op == RCRE_UOP_MAX) {
                    for (; i + 8 <= blk; i += 8) _mm256_storeu_ps(dst + i, _mm256_max_ps(_mm256_loadu_ps(p0 + i), _mm256_loadu_ps(p1 + i)));
                }
#endif
                for (; i < blk; ++i) {
                    float a = p0[i], b = p1[i];
                    switch (po->op) {
                    case RCRE_UOP_ADD:   dst[i] = a + b; break;
                    case RCRE_UOP_MUL:   dst[i] = a * b; break;
                    case RCRE_UOP_IDIV:  dst[i] = (b != 0.0f) ? floorf(a / b) : 0.0f; break;
                    case RCRE_UOP_MOD:   dst[i] = (b != 0.0f) ? fmodf(a, b) : 0.0f; break;
                    case RCRE_UOP_MAX:   dst[i] = (a > b) ? a : b; break;
                    case RCRE_UOP_CMPLT: dst[i] = (a < b) ? 1.0f : 0.0f; break;
                    case RCRE_UOP_CMPEQ: dst[i] = (a == b) ? 1.0f : 0.0f; break;
                    default:             dst[i] = 0.0f; break;
                    }
                }
            } else if (po->op == RCRE_UOP_WHERE) {
                const float* p1 = (po->src_kind[1] == 0)
                    ? tile[po->src_idx[1]]
                    : ((po->src_idx[1] >= 0) ? (in_ptrs[po->src_idx[1]] + base) : nullptr);
                const float* p2 = (po->src_kind[2] == 0)
                    ? tile[po->src_idx[2]]
                    : ((po->src_idx[2] >= 0) ? (in_ptrs[po->src_idx[2]] + base) : nullptr);
                if (!p1 || !p2) continue;
                size_t i = 0;
#if defined(EXEC_CPU_NEON)
                float32x4_t zeros = vdupq_n_f32(0.0f);
                for (; i + 4 <= blk; i += 4) {
                    uint32x4_t m = vmvnq_u32(vceqq_f32(vld1q_f32(p0 + i), zeros));
                    vst1q_f32(dst + i, vbslq_f32(m, vld1q_f32(p1 + i), vld1q_f32(p2 + i)));
                }
#endif
                for (; i < blk; ++i) dst[i] = (p0[i] != 0.0f) ? p1[i] : p2[i];
            }
        }
        memcpy(out + base, tile[k->num_fused - 1], blk * sizeof(float));
    }
}

typedef struct ExecCpuTask {
    const RCRE_IRGraph* g;
    const RCRE_Kernel*  k;
    const float* const* in_ptrs;
    float*              out;
    size_t              total;
    bool                fast_contig;
} ExecCpuTask;

static void exec_cpu_ew_range(const ExecCpuTask* t, size_t lo, size_t hi) {
    if (t->fast_contig) {
        exec_cpu_ew_tile_fast(t->g, t->k, t->in_ptrs, t->out, lo, hi - lo);
        return;
    }
    /* Non-contiguous / broadcast fallback: evaluate fused_ids bottom-up with exact
     * ShapeTracker coordinate mapping (O(F) per element, zero recursion explosion). */
    const RCRE_IRGraph* g = t->g;
    const RCRE_Kernel* k = t->k;
    int32_t f_idx[RCRE_IR_MAX_FUSED][3];
    int32_t i_idx[RCRE_IR_MAX_FUSED][3];
    int32_t m_base[RCRE_IR_MAX_FUSED];
    for (uint8_t fi = 0; fi < k->num_fused; ++fi) {
        const RCRE_UOp* n = &g->nodes[k->fused_ids[fi]];
        m_base[fi] = exec_cpu_find_input_idx(k, n->id);
        for (uint8_t s = 0; s < 3; ++s) {
            if (s < n->num_src) {
                int32_t sid = rcre_ir_resolve(g, n->src[s]);
                f_idx[fi][s] = exec_cpu_find_fused_idx(k, sid);
                i_idx[fi][s] = exec_cpu_find_input_idx(k, sid);
            } else {
                f_idx[fi][s] = -1;
                i_idx[fi][s] = -1;
            }
        }
        if (rcre_uop_is_movement(n->op)) {
            int32_t base_id = rcre_ir_resolve(g, n->src[0]);
            while (base_id >= 0 && rcre_uop_is_movement(g->nodes[base_id].op)) {
                base_id = rcre_ir_resolve(g, g->nodes[base_id].src[0]);
            }
            m_base[fi] = exec_cpu_find_input_idx(k, base_id);
        }
    }

    float vals[RCRE_IR_MAX_FUSED];
    for (size_t i = lo; i < hi; ++i) {
        for (uint8_t fi = 0; fi < k->num_fused; ++fi) {
            const RCRE_UOp* n = &g->nodes[k->fused_ids[fi]];
            if (n->op == RCRE_UOP_CONST) {
                vals[fi] = (float)n->const_val;
            } else if (n->op == RCRE_UOP_BUFFER) {
                int ii = m_base[fi];
                ptrdiff_t flat = 0;
                vals[fi] = (ii >= 0 && t->in_ptrs[ii] && rcre_st_eval_index(&n->st, i, &flat))
                    ? t->in_ptrs[ii][flat] : 0.0f;
            } else if (rcre_uop_is_movement(n->op)) {
                ptrdiff_t flat = 0;
                if (!rcre_st_eval_index(&n->st, i, &flat)) {
                    vals[fi] = 0.0f;
                } else if (m_base[fi] >= 0 && t->in_ptrs[m_base[fi]]) {
                    vals[fi] = t->in_ptrs[m_base[fi]][flat];
                } else {
                    int32_t base_id = rcre_ir_resolve(g, n->src[0]);
                    while (base_id >= 0 && rcre_uop_is_movement(g->nodes[base_id].op)) {
                        base_id = rcre_ir_resolve(g, g->nodes[base_id].src[0]);
                    }
                    if (base_id >= 0 && g->nodes[base_id].op == RCRE_UOP_CONST) {
                        vals[fi] = (float)g->nodes[base_id].const_val;
                    } else {
                        size_t dummy[RCRE_MAX_DIMS] = {0};
                        vals[fi] = exec_cpu_eval_scalar(g, k, t->in_ptrs, base_id, dummy, false, (size_t)flat);
                    }
                }
            } else if (n->op == RCRE_UOP_CONTIGUOUS) {
                int f0 = f_idx[fi][0], i0 = i_idx[fi][0];
                vals[fi] = (f0 >= 0) ? vals[f0] : ((i0 >= 0 && t->in_ptrs[i0]) ? t->in_ptrs[i0][i] : 0.0f);
            } else if (rcre_uop_is_unary(n->op)) {
                int f0 = f_idx[fi][0], i0 = i_idx[fi][0];
                float x = (f0 >= 0) ? vals[f0] : ((i0 >= 0 && t->in_ptrs[i0]) ? t->in_ptrs[i0][i] : 0.0f);
                switch (n->op) {
                case RCRE_UOP_NEG:   vals[fi] = -x; break;
                case RCRE_UOP_EXP2:  vals[fi] = exp2f(x); break;
                case RCRE_UOP_LOG2:  vals[fi] = log2f(x); break;
                case RCRE_UOP_SIN:   vals[fi] = sinf(x); break;
                case RCRE_UOP_SQRT:  vals[fi] = sqrtf(x); break;
                case RCRE_UOP_RECIP: vals[fi] = 1.0f / x; break;
                default:             vals[fi] = x; break;
                }
            } else if (rcre_uop_is_binary(n->op)) {
                int f0 = f_idx[fi][0], i0 = i_idx[fi][0];
                int f1 = f_idx[fi][1], i1 = i_idx[fi][1];
                float a = (f0 >= 0) ? vals[f0] : ((i0 >= 0 && t->in_ptrs[i0]) ? t->in_ptrs[i0][i] : 0.0f);
                float b = (f1 >= 0) ? vals[f1] : ((i1 >= 0 && t->in_ptrs[i1]) ? t->in_ptrs[i1][i] : 0.0f);
                switch (n->op) {
                case RCRE_UOP_ADD:   vals[fi] = a + b; break;
                case RCRE_UOP_MUL:   vals[fi] = a * b; break;
                case RCRE_UOP_IDIV:  vals[fi] = (b != 0.0f) ? floorf(a / b) : 0.0f; break;
                case RCRE_UOP_MOD:   vals[fi] = (b != 0.0f) ? fmodf(a, b) : 0.0f; break;
                case RCRE_UOP_MAX:   vals[fi] = (a > b) ? a : b; break;
                case RCRE_UOP_CMPLT: vals[fi] = (a < b) ? 1.0f : 0.0f; break;
                case RCRE_UOP_CMPEQ: vals[fi] = (a == b) ? 1.0f : 0.0f; break;
                default:             vals[fi] = 0.0f; break;
                }
            } else if (n->op == RCRE_UOP_WHERE) {
                int f0 = f_idx[fi][0], i0 = i_idx[fi][0];
                int f1 = f_idx[fi][1], i1 = i_idx[fi][1];
                int f2 = f_idx[fi][2], i2 = i_idx[fi][2];
                float c = (f0 >= 0) ? vals[f0] : ((i0 >= 0 && t->in_ptrs[i0]) ? t->in_ptrs[i0][i] : 0.0f);
                float a = (f1 >= 0) ? vals[f1] : ((i1 >= 0 && t->in_ptrs[i1]) ? t->in_ptrs[i1][i] : 0.0f);
                float b = (f2 >= 0) ? vals[f2] : ((i2 >= 0 && t->in_ptrs[i2]) ? t->in_ptrs[i2][i] : 0.0f);
                vals[fi] = (c != 0.0f) ? a : b;
            } else {
                vals[fi] = 0.0f;
            }
        }
        t->out[i] = vals[k->num_fused - 1];
    }
}

static void exec_cpu_red_range(const ExecCpuTask* t, size_t lo, size_t hi) {
    const RCRE_IRGraph* g = t->g;
    const RCRE_Kernel* k = t->k;
    const RCRE_UOp* rn = &g->nodes[k->root_id];
    const RCRE_UOp* sn = rcre_ir_node(g, rn->src[0]);
    if (!sn) return;
    const size_t* in_shape = rcre_st_shape(&sn->st);
    uint8_t in_ndim = rcre_st_ndim(&sn->st);
    uint8_t axis = k->reduce_axis;
    size_t rlen = in_shape[axis];
    bool keepdim = (k->out_ndim == in_ndim);

    for (size_t oi = lo; oi < hi; ++oi) {
        size_t ocoords[RCRE_MAX_DIMS] = {0};
        size_t tmp = oi;
        for (int d = (int)k->out_ndim - 1; d >= 0; --d) {
            size_t dim = k->out_shape[d];
            ocoords[d] = (dim <= 1) ? 0 : (tmp % dim);
            if (dim > 1) tmp /= dim;
        }
        size_t icoords[RCRE_MAX_DIMS] = {0};
        uint8_t od = 0;
        for (uint8_t d = 0; d < in_ndim; ++d) {
            if (d == axis) {
                icoords[d] = 0;
                if (keepdim) od++;
            } else {
                icoords[d] = ocoords[od++];
            }
        }
        float acc = (k->reduce_op == RCRE_UOP_REDUCE_SUM) ? 0.0f : -INFINITY;
        for (size_t r = 0; r < rlen; ++r) {
            icoords[axis] = r;
            float v = exec_cpu_eval_scalar(g, k, t->in_ptrs, sn->id, icoords, true, 0);
            if (k->reduce_op == RCRE_UOP_REDUCE_SUM) {
                acc += v;
            } else if (v > acc) {
                acc = v;
            }
        }
        t->out[oi] = acc;
    }
}

typedef struct ExecCpuSlabCtx {
    const ExecCpuTask* task;
    size_t             chunk;
    bool               is_reduce;
} ExecCpuSlabCtx;

static void exec_cpu_slab_fn(void* arg, size_t task_id) {
    const ExecCpuSlabCtx* ctx = (const ExecCpuSlabCtx*)arg;
    size_t lo = task_id * ctx->chunk;
    if (lo >= ctx->task->total) return;
    size_t hi = (lo + ctx->chunk < ctx->task->total) ? (lo + ctx->chunk) : ctx->task->total;
    if (ctx->is_reduce) exec_cpu_red_range(ctx->task, lo, hi);
    else exec_cpu_ew_range(ctx->task, lo, hi);
}

int exec_cpu_run_kernel(RCRE_Device* dev, RCRE_IRGraph* g, const RCRE_Kernel* k, float* out) {
    if (!g || !k || !out) return RCRE_ERR_INVALID_ARG;
    if (!rcre_hal.gemm_f32) rcre_hal_init();

    RCRE_UOp* rn = &g->nodes[k->root_id];
    if (k->kind == RCRE_KERN_GEMM_FASTPATH) {
        const float* A = rcre_ir_data_f32(g, k->gemm_a_id);
        const float* B = rcre_ir_data_f32(g, k->gemm_b_id);
        if (!A || !B) return RCRE_ERR_INVALID_ARG;
        if (dev && dev->pool) {
            rcre_hal_gemm_f32_mt(dev->pool, k->gemm_m, k->gemm_n, k->gemm_k,
                                 1.0f, A, k->gemm_k, B, k->gemm_n, 0.0f, out, k->gemm_n);
        } else {
            rcre_hal.gemm_f32(k->gemm_m, k->gemm_n, k->gemm_k,
                              1.0f, A, k->gemm_k, B, k->gemm_n, 0.0f, out, k->gemm_n);
        }
        rn->buf_data = out;
        rn->realized = true;
        return RCRE_OK;
    }

    const float* in_ptrs[RCRE_IR_MAX_INPUTS] = {0};
    for (uint8_t i = 0; i < k->num_inputs; ++i) {
        in_ptrs[i] = rcre_ir_data_f32(g, k->input_ids[i]);
    }

    bool is_red = (k->kind == RCRE_KERN_REDUCE);
    ExecCpuTask task = {
        .g = g,
        .k = k,
        .in_ptrs = in_ptrs,
        .out = out,
        .total = k->out_numel,
        .fast_contig = (!is_red) && exec_cpu_all_inputs_contig(g, k, k->out_numel)
    };

    size_t min_par = is_red ? 64U : 4096U;
    size_t nw = (dev && dev->pool) ? rcre_threadpool_worker_count(dev->pool) : 1U;
    if (dev && dev->pool && nw > 1 && task.total >= min_par) {
        size_t nt = (nw > 32U) ? 32U : nw;
        size_t chunk = (task.total + nt - 1) / nt;
        size_t n_tasks = (task.total + chunk - 1) / chunk;
        ExecCpuSlabCtx ctx = { .task = &task, .chunk = chunk, .is_reduce = is_red };
        rcre_threadpool_parallel_for(dev->pool, n_tasks, exec_cpu_slab_fn, &ctx);
    } else {
        if (is_red) exec_cpu_red_range(&task, 0, task.total);
        else exec_cpu_ew_range(&task, 0, task.total);
    }
    rn->buf_data = out;
    rn->realized = true;
    return RCRE_OK;
}

int exec_cpu_run_schedule(RCRE_Device* dev, RCRE_IRGraph* g, const RCRE_Schedule* sched,
                          RCRE_Arena* exec_arena) {
    if (!g || !sched || !exec_arena) return RCRE_ERR_INVALID_ARG;
    if (!rcre_hal.gemm_f32) rcre_hal_init();

    float* slot_ptrs[64] = {0};
    for (size_t s = 0; s < sched->mem.num_slots; ++s) {
        slot_ptrs[s] = (float*)rcre_arena_alloc(exec_arena, sched->mem.slot_bytes[s], 64);
        if (!slot_ptrs[s]) return RCRE_ERR_OUT_OF_MEMORY;
    }

    for (size_t ki = 0; ki < sched->num_kernels; ++ki) {
        const RCRE_Kernel* k = &sched->kernels[ki];
        float* out = (k->slot_id >= 0) ? slot_ptrs[k->slot_id] : nullptr;
        if (!out) return RCRE_ERR_OUT_OF_MEMORY;
        int rc = exec_cpu_run_kernel(dev, g, k, out);
        if (rc != RCRE_OK) return rc;
    }
    return RCRE_OK;
}
