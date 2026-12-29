/**
 * @file tensor_autograd.c
 * @brief Dynamic Tensor Tape and Automatic Differentiation Engine for RCRE.
 *
 * Part of RCRE Unified Engine.
 *
 * Unified tensor model (v0.2.2): this file operates exclusively on
 * RCRE_Tensor (rcre.h). Training tensors are arena-owned RCRE_Tensor* with a
 * `grad` backprop buffer, produced by rcre_tensor_alloc*. All F32 element
 * access goes through rcre_tensor_f32_data(); operators validate dtype and
 * shape and return NULL (no tape node recorded) on any violation.
 */

#include "rcre_autograd.h"
#include "rcre_rng.h"
#include "extras/rcre_gpu.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <float.h>

#if defined(__APPLE__) && defined(RCRE_USE_BLAS)
#include <Accelerate/Accelerate.h>
#endif

/* ========================================================================= */
/* Thread-Local Autograd Execution Context (MT BLIS / Optional GPU Offload)  */
/* ========================================================================= */

static _Thread_local RCRE_AutogradExecCtx g_ag_exec_ctx = {0};
static _Thread_local RCRE_Arena* g_ag_backward_arena = nullptr;

void rcre_autograd_set_exec_ctx(const RCRE_AutogradExecCtx* ctx) {
    if (ctx) {
        g_ag_exec_ctx = *ctx;
    } else {
        memset(&g_ag_exec_ctx, 0, sizeof(g_ag_exec_ctx));
    }
}

RCRE_AutogradExecCtx rcre_autograd_get_exec_ctx(void) {
    return g_ag_exec_ctx;
}

/* ========================================================================= */
/* Internal General GEMM with Transpose Support                              */
/* ========================================================================= */

static void ag_gemm_f32(bool transA, bool transB, size_t M, size_t N, size_t K,
                        float alpha, const float* A, size_t lda,
                        const float* B, size_t ldb,
                        float beta, float* C, size_t ldc,
                        RCRE_Arena* scratch) {
    if (M == 0 || N == 0 || K == 0) return;
    if (!rcre_hal.gemm_f32 || !rcre_hal.gemm_f32_ex) {
        rcre_hal_init();
    }
    const uint64_t min_ops = (g_ag_exec_ctx.gpu_min_ops > 0)
                                 ? (uint64_t)g_ag_exec_ctx.gpu_min_ops
                                 : 2000000ULL;
    if (g_ag_exec_ctx.gpu_ctx != nullptr && !transA && !transB &&
        lda == K && ldb == N && ldc == N &&
        (uint64_t)M * (uint64_t)N * (uint64_t)K >= min_ops) {
        if (rcre_gpu_gemm_f32_host(g_ag_exec_ctx.gpu_ctx, M, N, K,
                                   alpha, A, lda, B, ldb,
                                   beta, C, ldc) == RCRE_OK) {
            return;
        }
    }
#if defined(__APPLE__) && defined(RCRE_USE_BLAS)
    cblas_sgemm(CblasRowMajor,
                transA ? CblasTrans : CblasNoTrans,
                transB ? CblasTrans : CblasNoTrans,
                (int)M, (int)N, (int)K,
                alpha, A, (int)lda,
                B, (int)ldb,
                beta, C, (int)ldc);
#else
    if (!transA && !transB) {
        if (g_ag_exec_ctx.pool != nullptr) {
            rcre_hal_gemm_f32_mt(g_ag_exec_ctx.pool, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        } else {
            rcre_hal.gemm_f32(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        }
    } else {
        rcre_hal.gemm_f32_ex(transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, scratch);
    }
#endif
}

static void rcre_ag_gemm(bool transA, bool transB, size_t M, size_t N, size_t K,
                         float alpha, const float* A, size_t lda,
                         const float* B, size_t ldb,
                         float beta, float* C, size_t ldc) {
    ag_gemm_f32(transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, g_ag_backward_arena);
}

/* ========================================================================= */
/* Training Tensor Allocation & Initialization (arena-owned RCRE_Tensor)     */
/* ========================================================================= */

static void compute_strides(const size_t* shape, uint8_t ndim, ptrdiff_t* strides) {
    if (ndim == 0) return;
    strides[ndim - 1] = 1;
    for (uint8_t i = ndim - 1; i > 0; --i) {
        strides[i - 1] = strides[i] * (ptrdiff_t)shape[i];
    }
}

static bool is_f32(const RCRE_Tensor* t) {
    return t != nullptr && t->data != nullptr && t->dtype == RCRE_DTYPE_F32 && t->ndim != 0;
}

RCRE_Tensor* rcre_tensor_alloc(RCRE_Arena* arena, const size_t* shape, uint8_t ndim) {
    if (arena == nullptr || ndim == 0 || ndim > RCRE_MAX_DIMS || shape == nullptr) return nullptr;

    RCRE_Tensor* t = (RCRE_Tensor*)rcre_arena_alloc(arena, sizeof(RCRE_Tensor), alignof(RCRE_Tensor));
    if (!t) return nullptr;

    /* Zero-initialize: fields beyond `ndim` must never read back
     * uninitialized memory (e.g. `y->shape[1]` on a 1-D tensor). */
    memset(t, 0, sizeof(RCRE_Tensor));

    t->ndim = ndim;
    t->dtype = RCRE_DTYPE_F32;
    t->layout = RCRE_LAYOUT_TABULAR;
    for (size_t i = 0; i < ndim; ++i) {
        t->shape[i] = shape[i];
    }
    t->numel = rcre_tensor_numel(t);
    compute_strides(t->shape, t->ndim, t->strides);
    t->is_view = false;
    t->label = nullptr;

    size_t byte_size = t->numel * sizeof(float);
    t->data = rcre_arena_alloc(arena, byte_size, 64);
    t->grad = (float*)rcre_arena_alloc(arena, byte_size, 64);
    if (!t->data || !t->grad) {
        return nullptr; /* arena space already consumed; rewind via temp checkpoint */
    }

    memset(t->data, 0, byte_size);
    memset(t->grad, 0, byte_size);
    return t;
}

RCRE_Tensor* rcre_tensor_alloc_1d(RCRE_Arena* arena, size_t d0) {
    size_t shape[1] = { d0 };
    return rcre_tensor_alloc(arena, shape, 1);
}

RCRE_Tensor* rcre_tensor_alloc_2d(RCRE_Arena* arena, size_t rows, size_t cols) {
    size_t shape[2] = { rows, cols };
    return rcre_tensor_alloc(arena, shape, 2);
}

RCRE_Tensor* rcre_tensor_alloc_3d(RCRE_Arena* arena, size_t d0, size_t d1, size_t d2) {
    size_t shape[3] = { d0, d1, d2 };
    return rcre_tensor_alloc(arena, shape, 3);
}

RCRE_Tensor* rcre_tensor_alloc_4d(RCRE_Arena* arena, size_t n, size_t c, size_t h, size_t w) {
    size_t shape[4] = { n, c, h, w };
    return rcre_tensor_alloc(arena, shape, 4);
}

void rcre_tensor_fill(RCRE_Tensor* t, float val) {
    if (!is_f32(t)) return;
    for (size_t i = 0; i < t->numel; ++i) {
        rcre_tensor_f32_data(t)[i] = val;
    }
}

void rcre_tensor_zeros(RCRE_Tensor* t) {
    rcre_tensor_fill(t, 0.0f);
}

void rcre_tensor_ones(RCRE_Tensor* t) {
    rcre_tensor_fill(t, 1.0f);
}

void rcre_tensor_fill_normal(RCRE_Tensor* t, float mean, float std, uint64_t* rng) {
    if (!is_f32(t) || !rng) return;
    float* td = rcre_tensor_f32_data(t);
    for (size_t i = 0; i < t->numel; ++i) {
        td[i] = rcre_rng_gaussian_f32(rng, mean, std);
    }
}

RCRE_Tensor* rcre_sinusoidal_timestep_embed(
    RCRE_Arena* arena, const float* timesteps, size_t batch_size, size_t embed_dim) {
    if (arena == nullptr || timesteps == nullptr || batch_size == 0 ||
        embed_dim < 2 || (embed_dim & 1U) != 0) {
        return nullptr;
    }
    RCRE_Tensor* out = rcre_tensor_alloc_2d(arena, batch_size, embed_dim);
    if (!out) return nullptr;

    float* od = rcre_tensor_f32_data(out);
    size_t half = embed_dim / 2U;
    const float log_max_period = logf(10000.0f);

    for (size_t k = 0; k < half; ++k) {
        float freq = expf(-log_max_period * (float)k / (float)half);
        for (size_t b = 0; b < batch_size; ++b) {
            float angle = timesteps[b] * freq;
            od[b * embed_dim + k]        = sinf(angle);
            od[b * embed_dim + half + k] = cosf(angle);
        }
    }
    return out;
}

void rcre_tensor_zero_grad(RCRE_Tensor* t) {
    if (t && t->grad) {
        memset(t->grad, 0, t->numel * sizeof(float));
    }
}

void rcre_tensor_init_xavier(RCRE_Tensor* t, size_t fan_in, size_t fan_out, uint64_t* rng) {
    if (!is_f32(t) || !rng || (fan_in + fan_out) == 0) return;
    float limit = sqrtf(6.0f / (float)(fan_in + fan_out));
    for (size_t i = 0; i < t->numel; ++i) {
        rcre_tensor_f32_data(t)[i] = rcre_rng_uniform_f32(rng, -limit, limit);
    }
}

void rcre_tensor_init_he(RCRE_Tensor* t, size_t fan_in, uint64_t* rng) {
    if (!is_f32(t) || !rng || fan_in == 0) return;
    float std = sqrtf(2.0f / (float)fan_in);
    for (size_t i = 0; i < t->numel; ++i) {
        rcre_tensor_f32_data(t)[i] = rcre_rng_gaussian_f32(rng, 0.0f, std);
    }
}

RCRE_Tensor* rcre_tensor_view(RCRE_Arena* arena, const RCRE_Tensor* src) {
    if (!src || arena == nullptr) return nullptr;
    RCRE_Tensor* v = (RCRE_Tensor*)rcre_arena_alloc(arena, sizeof(RCRE_Tensor), alignof(RCRE_Tensor));
    if (!v) return nullptr;
    *v = *src;
    v->grad = nullptr; /* parent grad is indexed in parent coordinates */
    v->is_view = true;
    return v;
}

RCRE_Tensor* rcre_tensor_reshape_view(RCRE_Arena* arena, const RCRE_Tensor* src, const size_t* new_shape, uint8_t new_ndim) {
    if (!src || new_ndim == 0 || new_ndim > RCRE_MAX_DIMS || !rcre_tensor_is_contiguous(src)) return nullptr;
    size_t new_numel = 1;
    for (size_t i = 0; i < new_ndim; ++i) {
        new_numel *= new_shape[i];
    }
    if (new_numel != rcre_tensor_numel(src)) return nullptr;

    RCRE_Tensor* v = rcre_tensor_view(arena, src);
    if (!v) return nullptr;
    v->ndim = new_ndim;
    for (size_t i = 0; i < new_ndim; ++i) {
        v->shape[i] = new_shape[i];
    }
    compute_strides(v->shape, v->ndim, v->strides);
    return v;
}

void rcre_tensor_print(const RCRE_Tensor* t, const char* name) {
    if (!t) return;
    printf("Tensor '%s' [ndim=%u, numel=%zu]:\n", name ? name : "unnamed", (unsigned)t->ndim, t->numel);
    if (t->ndim == 1) {
        printf("  [");
        for (size_t i = 0; i < t->numel && i < 10; ++i) {
            printf("%.4f%s", rcre_tensor_f32_data(t)[i], (i + 1 < t->numel) ? ", " : "");
        }
        if (t->numel > 10) printf("...");
        printf("]\n");
    } else if (t->ndim == 2) {
        for (size_t r = 0; r < t->shape[0] && r < 5; ++r) {
            printf("  [");
            for (size_t c = 0; c < t->shape[1] && c < 8; ++c) {
                printf("%.4f%s", rcre_tensor_f32_data(t)[r * (size_t)t->strides[0] + c], (c + 1 < t->shape[1]) ? ", " : "");
            }
            if (t->shape[1] > 8) printf("...");
            printf("]\n");
        }
        if (t->shape[0] > 5) printf("  ...\n");
    }
}

RCRE_Tensor* rcre_tensor_matmul(RCRE_Arena* arena, const RCRE_Tensor* a, const RCRE_Tensor* b) {
    if (!is_f32(a) || !is_f32(b) || a->ndim != 2 || b->ndim != 2 || a->shape[1] != b->shape[0]) return nullptr;
    size_t M = a->shape[0];
    size_t K = a->shape[1];
    size_t N = b->shape[1];

    RCRE_Tensor* c = rcre_tensor_alloc_2d(arena, M, N);
    if (!c) return nullptr;
    rcre_ag_gemm(false, false, M, N, K, 1.0f,
                 rcre_tensor_f32_data(a), (size_t)a->strides[0],
                 rcre_tensor_f32_data(b), (size_t)b->strides[0],
                 0.0f, rcre_tensor_f32_data(c), (size_t)c->strides[0]);
    return c;
}

void rcre_tensor_add_inplace(RCRE_Tensor* a, const RCRE_Tensor* b) {
    if (!is_f32(a) || !is_f32(b) || a->numel != b->numel) return;
    float* ad = rcre_tensor_f32_data(a);
    const float* bd = rcre_tensor_f32_data(b);
    for (size_t i = 0; i < a->numel; ++i) {
        ad[i] += bd[i];
    }
}

/* ========================================================================= */
/* Dynamic Tensor Tape Autograd Engine                                       */
/* ========================================================================= */

RCRE_TensorTape* rcre_tensor_tape_create(RCRE_Arena* arena, size_t initial_cap) {
    if (arena == nullptr) return nullptr;
    if (initial_cap < 8) initial_cap = 8;

    RCRE_TensorTape* tape = (RCRE_TensorTape*)rcre_arena_alloc(arena, sizeof(RCRE_TensorTape), alignof(RCRE_TensorTape));
    /* The node array is deliberately heap-owned (malloc/realloc), NOT arena
     * owned: callers may rewind the tape arena with rcre_arena_temp_end()
     * between batches, which would invalidate (and later clobber) any node
     * storage placed inside it. The tape struct itself lives in the arena.
     * NOTE: create the tape BEFORE taking your first temp checkpoint. */
    tape->nodes = (RCRE_TensorNode*)malloc(initial_cap * sizeof(RCRE_TensorNode));
    if (!tape || !tape->nodes) {
        if (tape->nodes) free(tape->nodes);
        return nullptr;
    }
    tape->count = 0;
    tape->capacity = initial_cap;
    tape->arena = arena;
    return tape;
}

void rcre_tensor_tape_destroy(RCRE_TensorTape* tape) {
    if (tape != nullptr && tape->nodes != nullptr) {
        free(tape->nodes);
        tape->nodes = nullptr;
        tape->capacity = 0;
        tape->count = 0;
    }
}

void rcre_tensor_tape_reset(RCRE_TensorTape* tape) {
    if (tape != nullptr) {
        tape->count = 0;
    }
}

static RCRE_TensorNode* tape_push_node(RCRE_TensorTape* tape) {
    if (tape->count >= tape->capacity) {
        size_t new_cap = tape->capacity * 2;
        /* Realloc via temporary pointer: on failure the old array is intact. */
        RCRE_TensorNode* new_nodes = (RCRE_TensorNode*)realloc(tape->nodes, new_cap * sizeof(RCRE_TensorNode));
        if (!new_nodes) return nullptr; /* OOM: node array unchanged, caller must handle NULL */
        tape->nodes = new_nodes;
        tape->capacity = new_cap;
    }
    RCRE_TensorNode* n = &tape->nodes[tape->count++];
    memset(n, 0, sizeof(*n));
    return n;
}

static void backward_matmul(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* a = node->inputs[0];
    RCRE_Tensor* b = node->inputs[1];

    size_t M = a->shape[0];
    size_t K = a->shape[1];
    size_t N = b->shape[1];

    /* dA += dC * B^T */
    if (a->grad != nullptr) {
        rcre_ag_gemm(false, true, M, K, N, 1.0f, out->grad, N,
                     rcre_tensor_f32_data(b), N, 1.0f, a->grad, K);
    }

    /* dB += A^T * dC */
    if (b->grad != nullptr) {
        rcre_ag_gemm(true, false, K, N, M, 1.0f, rcre_tensor_f32_data(a), K,
                     out->grad, N, 1.0f, b->grad, N);
    }
}

static void backward_add(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* a = node->inputs[0];
    RCRE_Tensor* b = node->inputs[1];

    for (size_t i = 0; i < out->numel; ++i) {
        if (a->grad != nullptr) a->grad[i] += out->grad[i];
        if (b->grad != nullptr) b->grad[i] += out->grad[i];
    }
}

static void backward_add_bias(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x = node->inputs[0];
    RCRE_Tensor* bias = node->inputs[1];

    size_t rows = out->shape[0];
    size_t cols = out->shape[1];

    for (size_t r = 0; r < rows; ++r) {
        const float* out_grad_row = out->grad + r * cols;
        float* x_grad_row = (x->grad != nullptr) ? (x->grad + r * cols) : nullptr;
        for (size_t c = 0; c < cols; ++c) {
            if (x_grad_row != nullptr) x_grad_row[c] += out_grad_row[c];
            if (bias->grad != nullptr) bias->grad[c] += out_grad_row[c];
        }
    }
}

static void backward_relu(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x = node->inputs[0];

    if (x->grad == nullptr) return;
    const float* xd = rcre_tensor_f32_data(x);
    const float* og = out->grad;
    float* xg = x->grad;
    for (size_t i = 0; i < out->numel; ++i) {
        if (xd[i] > 0.0f) {
            xg[i] += og[i];
        }
    }
}

static void backward_sigmoid(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x = node->inputs[0];

    if (x->grad == nullptr) return;
    const float* od = rcre_tensor_f32_data(out);
    const float* og = out->grad;
    float* xg = x->grad;
    for (size_t i = 0; i < out->numel; ++i) {
        float s = od[i];
        xg[i] += s * (1.0f - s) * og[i];
    }
}

void rcre_tensor_tape_backward(RCRE_TensorTape* tape) {
    if (!tape || tape->count == 0) return;
    RCRE_Arena* prev_arena = g_ag_backward_arena;
    g_ag_backward_arena = tape->arena;
    for (size_t i = tape->count; i > 0; --i) {
        RCRE_TensorNode* node = &tape->nodes[i - 1];
        if (node->backward != nullptr) {
            node->backward(node);
        }
    }
    g_ag_backward_arena = prev_arena;
}

RCRE_Tensor* rcre_autograd_matmul(RCRE_TensorTape* tape, RCRE_Tensor* a, RCRE_Tensor* b) {
    RCRE_Tensor* out = rcre_tensor_matmul(tape->arena, a, b);
    if (!out) return nullptr;

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out; /* OOM: forward result valid, but graph is incomplete */
    node->out = out;
    node->inputs[0] = a;
    node->inputs[1] = b;
    node->num_inputs = 2;
    node->backward = backward_matmul;
    return out;
}

RCRE_Tensor* rcre_autograd_add(RCRE_TensorTape* tape, RCRE_Tensor* a, RCRE_Tensor* b) {
    if (!is_f32(a) || !is_f32(b) || a->numel != b->numel) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, a->shape, a->ndim);
    if (!out) return nullptr;
    const float* ad = rcre_tensor_f32_data(a);
    const float* bd = rcre_tensor_f32_data(b);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) {
        od[i] = ad[i] + bd[i];
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out;
    node->inputs[0] = a;
    node->inputs[1] = b;
    node->num_inputs = 2;
    node->backward = backward_add;
    return out;
}

RCRE_Tensor* rcre_autograd_add_bias(RCRE_TensorTape* tape, RCRE_Tensor* x, RCRE_Tensor* bias) {
    if (!is_f32(x) || !is_f32(bias) || x->ndim != 2 || bias->ndim != 1 || bias->shape[0] != x->shape[1]) return nullptr;
    size_t rows = x->shape[0];
    size_t cols = x->shape[1];

    RCRE_Tensor* out = rcre_tensor_alloc_2d(tape->arena, rows, cols);
    if (!out) return nullptr;
    const float* xd = rcre_tensor_f32_data(x);
    const float* bd = rcre_tensor_f32_data(bias);
    float* od = rcre_tensor_f32_data(out);
    for (size_t r = 0; r < rows; ++r) {
        const float* x_row = xd + r * cols;
        float* out_row = od + r * cols;
        for (size_t c = 0; c < cols; ++c) {
            out_row[c] = x_row[c] + bd[c];
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out;
    node->inputs[0] = x;
    node->inputs[1] = bias;
    node->num_inputs = 2;
    node->backward = backward_add_bias;
    return out;
}

RCRE_Tensor* rcre_autograd_relu(RCRE_TensorTape* tape, RCRE_Tensor* x) {
    if (!is_f32(x)) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, x->ndim);
    if (!out) return nullptr;
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) {
        od[i] = (xd[i] > 0.0f) ? xd[i] : 0.0f;
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out;
    node->inputs[0] = x;
    node->num_inputs = 1;
    node->backward = backward_relu;
    return out;
}

RCRE_Tensor* rcre_autograd_sigmoid(RCRE_TensorTape* tape, RCRE_Tensor* x) {
    if (!is_f32(x)) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, x->ndim);
    if (!out) return nullptr;
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) {
        od[i] = 1.0f / (1.0f + expf(-xd[i]));
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out;
    node->inputs[0] = x;
    node->num_inputs = 1;
    node->backward = backward_sigmoid;
    return out;
}

/* ========================================================================= */
/* Zero-Malloc Strip-Chunked im2col / col2im + GEMM-Accelerated Conv2D       */
/* ========================================================================= */

static void ag_im2col_strip(
    const float* x_n, size_t C_in, size_t H, size_t W,
    size_t kH, size_t kW, size_t stride, size_t padding,
    size_t y0, size_t bh, size_t W_out, float* col)
{
    const size_t P = bh * W_out;
    const size_t HW = H * W;
    for (size_t ci = 0; ci < C_in; ++ci) {
        const float* x_c = x_n + ci * HW;
        for (size_t kh = 0; kh < kH; ++kh) {
            for (size_t kw = 0; kw < kW; ++kw) {
                const size_t k_row = (ci * kH + kh) * kW + kw;
                float* dst_row = col + k_row * P;
                for (size_t dy = 0; dy < bh; ++dy) {
                    const ptrdiff_t hi = (ptrdiff_t)((y0 + dy) * stride + kh) - (ptrdiff_t)padding;
                    float* dst_line = dst_row + dy * W_out;
                    if (hi < 0 || hi >= (ptrdiff_t)H) {
                        memset(dst_line, 0, W_out * sizeof(float));
                        continue;
                    }
                    const float* x_row = x_c + (size_t)hi * W;
                    if (stride == 1 && padding == 1 && kW == 3 && W == W_out) {
                        if (kw == 0) {
                            dst_line[0] = 0.0f;
                            if (W > 1) memcpy(dst_line + 1, x_row, (W - 1) * sizeof(float));
                        } else if (kw == 1) {
                            memcpy(dst_line, x_row, W * sizeof(float));
                        } else {
                            if (W > 1) memcpy(dst_line, x_row + 1, (W - 1) * sizeof(float));
                            dst_line[W - 1] = 0.0f;
                        }
                    } else {
                        for (size_t wo = 0; wo < W_out; ++wo) {
                            const ptrdiff_t wi = (ptrdiff_t)(wo * stride + kw) - (ptrdiff_t)padding;
                            dst_line[wo] = (wi >= 0 && wi < (ptrdiff_t)W) ? x_row[(size_t)wi] : 0.0f;
                        }
                    }
                }
            }
        }
    }
}

static void ag_col2im_strip_add(
    const float* col, size_t C_in, size_t H, size_t W,
    size_t kH, size_t kW, size_t stride, size_t padding,
    size_t y0, size_t bh, size_t W_out, float* dx_n)
{
    const size_t P = bh * W_out;
    const size_t HW = H * W;
    for (size_t ci = 0; ci < C_in; ++ci) {
        float* dx_c = dx_n + ci * HW;
        for (size_t kh = 0; kh < kH; ++kh) {
            for (size_t kw = 0; kw < kW; ++kw) {
                const size_t k_row = (ci * kH + kh) * kW + kw;
                const float* src_row = col + k_row * P;
                for (size_t dy = 0; dy < bh; ++dy) {
                    const ptrdiff_t hi = (ptrdiff_t)((y0 + dy) * stride + kh) - (ptrdiff_t)padding;
                    if (hi < 0 || hi >= (ptrdiff_t)H) continue;
                    const float* src_line = src_row + dy * W_out;
                    float* dx_row = dx_c + (size_t)hi * W;
                    if (stride == 1 && padding == 1 && kW == 3 && W == W_out) {
                        if (kw == 0) {
                            for (size_t x = 1; x < W; ++x) dx_row[x - 1] += src_line[x];
                        } else if (kw == 1) {
                            for (size_t x = 0; x < W; ++x) dx_row[x] += src_line[x];
                        } else {
                            for (size_t x = 0; x + 1 < W; ++x) dx_row[x + 1] += src_line[x];
                        }
                    } else {
                        for (size_t wo = 0; wo < W_out; ++wo) {
                            const ptrdiff_t wi = (ptrdiff_t)(wo * stride + kw) - (ptrdiff_t)padding;
                            if (wi >= 0 && wi < (ptrdiff_t)W) {
                                dx_row[(size_t)wi] += src_line[wo];
                            }
                        }
                    }
                }
            }
        }
    }
}

static size_t ag_choose_conv_chunk_h(RCRE_Arena* arena, size_t C_out, size_t K, size_t H_out, size_t W_out,
                                     bool need_pack_y, bool allow_full_for_gpu) {
    if (!arena || K == 0 || W_out == 0 || H_out == 0) return 0;
    const size_t headroom = 4096U;
    if (arena->capacity <= arena->offset + headroom) return 0;
    const size_t free_bytes = arena->capacity - arena->offset - headroom;
    /* Reserve at most 50% of free arena so subsequent ops / GEMM packing still have room */
    const size_t budget = free_bytes / 2U;
    size_t chunk_h = (allow_full_for_gpu || H_out <= 64U) ? H_out : 64U;
    while (chunk_h >= 1U) {
        size_t P = chunk_h * W_out;
        size_t col_bytes = K * P * sizeof(float) + 64U;
        size_t pack_bytes = (need_pack_y && chunk_h < H_out) ? (C_out * P * sizeof(float) + 64U) : 0U;
        if (col_bytes + pack_bytes <= budget) return chunk_h;
        if (chunk_h == 1U) break;
        chunk_h = (chunk_h + 1U) / 2U;
        if (chunk_h > H_out) chunk_h = H_out;
    }
    return 0;
}

static void ag_conv2d_scalar_fwd(const float* xd, const float* wd, float* od,
                                 size_t N, size_t C_in, size_t H, size_t W,
                                 size_t C_out, size_t kH, size_t kW,
                                 size_t stride, size_t padding, size_t H_out, size_t W_out) {
    for (size_t n = 0; n < N; ++n) {
        for (size_t co = 0; co < C_out; ++co) {
            for (size_t ho = 0; ho < H_out; ++ho) {
                for (size_t wo = 0; wo < W_out; ++wo) {
                    float acc = 0.0f;
                    for (size_t ci = 0; ci < C_in; ++ci) {
                        for (size_t kh = 0; kh < kH; ++kh) {
                            ptrdiff_t hi = (ptrdiff_t)(ho * stride + kh) - (ptrdiff_t)padding;
                            if (hi < 0 || hi >= (ptrdiff_t)H) continue;
                            for (size_t kw = 0; kw < kW; ++kw) {
                                ptrdiff_t wi = (ptrdiff_t)(wo * stride + kw) - (ptrdiff_t)padding;
                                if (wi < 0 || wi >= (ptrdiff_t)W) continue;
                                acc += xd[((n * C_in + ci) * H + (size_t)hi) * W + (size_t)wi] *
                                       wd[((co * C_in + ci) * kH + kh) * kW + kw];
                            }
                        }
                    }
                    od[((n * C_out + co) * H_out + ho) * W_out + wo] = acc;
                }
            }
        }
    }
}

static void ag_conv2d_scalar_bwd(const float* xd, const float* wd, const float* og,
                                 float* xg, float* wg,
                                 size_t N, size_t C_in, size_t H, size_t W,
                                 size_t C_out, size_t kH, size_t kW,
                                 size_t stride, size_t padding, size_t H_out, size_t W_out) {
    for (size_t n = 0; n < N; ++n) {
        for (size_t co = 0; co < C_out; ++co) {
            for (size_t ho = 0; ho < H_out; ++ho) {
                for (size_t wo = 0; wo < W_out; ++wo) {
                    float g = og[((n * C_out + co) * H_out + ho) * W_out + wo];
                    if (g == 0.0f) continue;
                    for (size_t ci = 0; ci < C_in; ++ci) {
                        for (size_t kh = 0; kh < kH; ++kh) {
                            ptrdiff_t hi = (ptrdiff_t)(ho * stride + kh) - (ptrdiff_t)padding;
                            if (hi < 0 || hi >= (ptrdiff_t)H) continue;
                            for (size_t kw = 0; kw < kW; ++kw) {
                                ptrdiff_t wi = (ptrdiff_t)(wo * stride + kw) - (ptrdiff_t)padding;
                                if (wi < 0 || wi >= (ptrdiff_t)W) continue;
                                size_t x_idx = ((n * C_in + ci) * H + (size_t)hi) * W + (size_t)wi;
                                size_t w_idx = ((co * C_in + ci) * kH + kh) * kW + kw;
                                if (xg) xg[x_idx] += g * wd[w_idx];
                                if (wg) wg[w_idx] += g * xd[x_idx];
                            }
                        }
                    }
                }
            }
        }
    }
}

static void backward_conv2d(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    RCRE_Tensor* w   = node->inputs[1];
    if (!x->grad && !w->grad) return;

    size_t stride  = node->aux[0];
    size_t padding = node->aux[1];

    size_t N = x->shape[0], C_in = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t C_out = w->shape[0], kH = w->shape[2], kW = w->shape[3];
    size_t H_out = out->shape[2], W_out = out->shape[3];
    size_t HW = H * W;
    size_t HW_out = H_out * W_out;
    size_t K = C_in * kH * kW;

    const float* xd = rcre_tensor_f32_data(x);
    const float* wd = rcre_tensor_f32_data(w);
    const float* og = out->grad;

    /* Fast path: 1x1 stride=1 pad=0 requires zero im2col workspace */
    if (kH == 1 && kW == 1 && stride == 1 && padding == 0) {
        for (size_t n = 0; n < N; ++n) {
            const float* x_n  = xd + n * C_in * HW;
            const float* og_n = og + n * C_out * HW;
            if (w->grad) {
                ag_gemm_f32(false, true, C_out, C_in, HW, 1.0f,
                            og_n, HW, x_n, HW, 1.0f, w->grad, C_in, g_ag_backward_arena);
            }
            if (x->grad) {
                float* xg_n = x->grad + n * C_in * HW;
                ag_gemm_f32(true, false, C_in, HW, C_out, 1.0f,
                            wd, C_in, og_n, HW, 1.0f, xg_n, HW, g_ag_backward_arena);
            }
        }
        return;
    }

    RCRE_Arena* scratch = g_ag_backward_arena;
    size_t chunk_h = ag_choose_conv_chunk_h(scratch, C_out, K, H_out, W_out, true, false);
    if (chunk_h == 0) {
        ag_conv2d_scalar_bwd(xd, wd, og, x->grad, w->grad,
                             N, C_in, H, W, C_out, kH, kW, stride, padding, H_out, W_out);
        return;
    }

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    const size_t max_P = chunk_h * W_out;
    float* col = (float*)rcre_arena_alloc(scratch, K * max_P * sizeof(float), 64);
    float* dy_pack = (chunk_h < H_out)
                         ? (float*)rcre_arena_alloc(scratch, C_out * max_P * sizeof(float), 64)
                         : nullptr;
    if (!col || (chunk_h < H_out && !dy_pack)) {
        rcre_arena_temp_end(tmp);
        ag_conv2d_scalar_bwd(xd, wd, og, x->grad, w->grad,
                             N, C_in, H, W, C_out, kH, kW, stride, padding, H_out, W_out);
        return;
    }

    for (size_t n = 0; n < N; ++n) {
        const float* x_n  = xd + n * C_in * HW;
        const float* og_n = og + n * C_out * HW_out;
        float* xg_n = x->grad ? (x->grad + n * C_in * HW) : nullptr;

        for (size_t y0 = 0; y0 < H_out; y0 += chunk_h) {
            const size_t bh = (y0 + chunk_h <= H_out) ? chunk_h : (H_out - y0);
            const size_t P = bh * W_out;
            const float* dy_ptr = og_n;
            if (bh < H_out) {
                for (size_t co = 0; co < C_out; ++co) {
                    memcpy(dy_pack + co * P, og_n + co * HW_out + y0 * W_out, P * sizeof(float));
                }
                dy_ptr = dy_pack;
            }
            if (w->grad) {
                ag_im2col_strip(x_n, C_in, H, W, kH, kW, stride, padding, y0, bh, W_out, col);
                ag_gemm_f32(false, true, C_out, K, P, 1.0f,
                            dy_ptr, P, col, P, 1.0f, w->grad, K, scratch);
            }
            if (xg_n) {
                ag_gemm_f32(true, false, K, P, C_out, 1.0f,
                            wd, K, dy_ptr, P, 0.0f, col, P, scratch);
                ag_col2im_strip_add(col, C_in, H, W, kH, kW, stride, padding, y0, bh, W_out, xg_n);
            }
        }
    }
    rcre_arena_temp_end(tmp);
}

RCRE_Tensor* rcre_autograd_conv2d(RCRE_TensorTape* tape, RCRE_Tensor* x, RCRE_Tensor* weight,
                                  size_t stride, size_t padding) {
    if (!tape || !is_f32(x) || !is_f32(weight) || x->ndim != 4 || weight->ndim != 4 ||
        stride == 0 || x->shape[1] != weight->shape[1]) {
        return nullptr;
    }
    size_t N = x->shape[0], C_in = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t C_out = weight->shape[0], kH = weight->shape[2], kW = weight->shape[3];
    if (H + 2U * padding < kH || W + 2U * padding < kW) return nullptr;
    size_t H_out = (H + 2U * padding - kH) / stride + 1U;
    size_t W_out = (W + 2U * padding - kW) / stride + 1U;
    size_t HW = H * W;
    size_t HW_out = H_out * W_out;
    size_t K = C_in * kH * kW;

    size_t out_shape[4] = { N, C_out, H_out, W_out };
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, out_shape, 4);
    if (!out) return nullptr;

    const float* xd = rcre_tensor_f32_data(x);
    const float* wd = rcre_tensor_f32_data(weight);
    float* od = rcre_tensor_f32_data(out);

    /* Fast path: 1x1 stride=1 pad=0 requires zero im2col workspace */
    if (kH == 1 && kW == 1 && stride == 1 && padding == 0) {
        for (size_t n = 0; n < N; ++n) {
            ag_gemm_f32(false, false, C_out, HW, C_in, 1.0f,
                        wd, C_in, xd + n * C_in * HW, HW,
                        0.0f, od + n * C_out * HW, HW, tape->arena);
        }
    } else {
        const bool want_gpu = (g_ag_exec_ctx.gpu_ctx != nullptr);
        size_t chunk_h = ag_choose_conv_chunk_h(tape->arena, C_out, K, H_out, W_out, want_gpu, want_gpu);
        if (chunk_h == 0) {
            ag_conv2d_scalar_fwd(xd, wd, od, N, C_in, H, W, C_out, kH, kW, stride, padding, H_out, W_out);
        } else {
            RCRE_ArenaTemp tmp = rcre_arena_temp_begin(tape->arena);
            const size_t max_P = chunk_h * W_out;
            float* col = (float*)rcre_arena_alloc(tape->arena, K * max_P * sizeof(float), 64);
            float* y_pack = (want_gpu && chunk_h < H_out)
                                ? (float*)rcre_arena_alloc(tape->arena, C_out * max_P * sizeof(float), 64)
                                : nullptr;
            if (!col || (want_gpu && chunk_h < H_out && !y_pack)) {
                rcre_arena_temp_end(tmp);
                ag_conv2d_scalar_fwd(xd, wd, od, N, C_in, H, W, C_out, kH, kW, stride, padding, H_out, W_out);
            } else {
                for (size_t n = 0; n < N; ++n) {
                    const float* x_n = xd + n * C_in * HW;
                    float* y_n = od + n * C_out * HW_out;
                    for (size_t y0 = 0; y0 < H_out; y0 += chunk_h) {
                        const size_t bh = (y0 + chunk_h <= H_out) ? chunk_h : (H_out - y0);
                        const size_t P = bh * W_out;
                        ag_im2col_strip(x_n, C_in, H, W, kH, kW, stride, padding, y0, bh, W_out, col);
                        if (bh < H_out && y_pack != nullptr) {
                            ag_gemm_f32(false, false, C_out, P, K, 1.0f,
                                        wd, K, col, P, 0.0f, y_pack, P, tape->arena);
                            for (size_t co = 0; co < C_out; ++co) {
                                memcpy(y_n + co * HW_out + y0 * W_out, y_pack + co * P, P * sizeof(float));
                            }
                        } else {
                            ag_gemm_f32(false, false, C_out, P, K, 1.0f,
                                        wd, K, col, P, 0.0f, y_n + y0 * W_out, HW_out, tape->arena);
                        }
                    }
                }
                rcre_arena_temp_end(tmp);
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out        = out;
    node->inputs[0]  = x;
    node->inputs[1]  = weight;
    node->num_inputs = 2;
    node->aux[0]     = stride;
    node->aux[1]     = padding;
    node->backward   = backward_conv2d;
    return out;
}

static void backward_attention(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* q   = node->inputs[0];
    RCRE_Tensor* k   = node->inputs[1];
    RCRE_Tensor* v   = node->inputs[2];

    size_t T = q->shape[0];
    size_t D = q->shape[1];
    float scale = 1.0f / sqrtf((float)D);
    const float* qd = rcre_tensor_f32_data(q);
    const float* kd = rcre_tensor_f32_data(k);
    const float* vd = rcre_tensor_f32_data(v);
    const float* og = out->grad;

    float* P = (float*)malloc(T * sizeof(float));
    float* dP = (float*)malloc(T * sizeof(float));
    if (!P || !dP) { free(P); free(dP); return; }

    for (size_t i = 0; i < T; ++i) {
        float mx = -1e30f;
        for (size_t j = 0; j < T; ++j) {
            float s = 0.0f;
            for (size_t d = 0; d < D; ++d) s += qd[i * D + d] * kd[j * D + d];
            P[j] = s * scale;
            if (P[j] > mx) mx = P[j];
        }
        float sum = 0.0f;
        for (size_t j = 0; j < T; ++j) { P[j] = expf(P[j] - mx); sum += P[j]; }
        for (size_t j = 0; j < T; ++j) P[j] /= sum;

        /* dV += P^T dO, dP[j] = dot(dO[i], V[j]) */
        float row_dot = 0.0f;
        for (size_t j = 0; j < T; ++j) {
            float dp_ij = 0.0f;
            for (size_t d = 0; d < D; ++d) {
                dp_ij += og[i * D + d] * vd[j * D + d];
                if (v->grad) v->grad[j * D + d] += P[j] * og[i * D + d];
            }
            dP[j] = dp_ij;
            row_dot += P[j] * dp_ij;
        }

        /* dS[j] = P[j] * (dP[j] - sum_k P[k]*dP[k]) */
        for (size_t j = 0; j < T; ++j) {
            float dS = P[j] * (dP[j] - row_dot) * scale;
            for (size_t d = 0; d < D; ++d) {
                if (q->grad) q->grad[i * D + d] += dS * kd[j * D + d];
                if (k->grad) k->grad[j * D + d] += dS * qd[i * D + d];
            }
        }
    }

    free(P);
    free(dP);
}

RCRE_Tensor* rcre_autograd_attention(RCRE_TensorTape* tape, RCRE_Tensor* q, RCRE_Tensor* k, RCRE_Tensor* v) {
    if (!tape || !is_f32(q) || !is_f32(k) || !is_f32(v) ||
        q->ndim != 2 || k->ndim != 2 || v->ndim != 2 ||
        q->shape[0] != k->shape[0] || q->shape[0] != v->shape[0] ||
        q->shape[1] != k->shape[1] || q->shape[1] != v->shape[1]) {
        return nullptr;
    }
    size_t T = q->shape[0], D = q->shape[1];
    RCRE_Tensor* out = rcre_tensor_alloc_2d(tape->arena, T, D);
    if (!out) return nullptr;

    float* P = (float*)malloc(T * sizeof(float));
    if (!P) return nullptr;

    const float* qd = rcre_tensor_f32_data(q);
    const float* kd = rcre_tensor_f32_data(k);
    const float* vd = rcre_tensor_f32_data(v);
    float* od = rcre_tensor_f32_data(out);
    float scale = 1.0f / sqrtf((float)D);

    for (size_t i = 0; i < T; ++i) {
        float mx = -1e30f;
        for (size_t j = 0; j < T; ++j) {
            float s = 0.0f;
            for (size_t d = 0; d < D; ++d) s += qd[i * D + d] * kd[j * D + d];
            P[j] = s * scale;
            if (P[j] > mx) mx = P[j];
        }
        float sum = 0.0f;
        for (size_t j = 0; j < T; ++j) { P[j] = expf(P[j] - mx); sum += P[j]; }
        for (size_t j = 0; j < T; ++j) P[j] /= sum;
        for (size_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (size_t j = 0; j < T; ++j) acc += P[j] * vd[j * D + d];
            od[i * D + d] = acc;
        }
    }
    free(P);

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out        = out;
    node->inputs[0]  = q;
    node->inputs[1]  = k;
    node->inputs[2]  = v;
    node->num_inputs = 3;
    node->backward   = backward_attention;
    return out;
}

/* ========================================================================= */
/* Phase 0 Generative & Vision Autograd Primitives                           */
/* ========================================================================= */

static inline bool ag_is_f32_contig(const RCRE_Tensor* t) {
    return is_f32(t) && rcre_tensor_is_contiguous(t);
}

static inline size_t ag_pack_f32(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return (size_t)bits;
}

static inline float ag_unpack_f32(size_t u) {
    uint32_t bits = (uint32_t)u;
    float v = 0.0f;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

/* --- Elementwise: sub, mul, scale, exp --- */

static void ag_backward_sub(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* a   = node->inputs[0];
    RCRE_Tensor* b   = node->inputs[1];
    const float* og  = out->grad;
    for (size_t i = 0; i < out->numel; ++i) {
        if (a->grad) a->grad[i] += og[i];
        if (b->grad) b->grad[i] -= og[i];
    }
}

RCRE_Tensor* rcre_autograd_sub(RCRE_TensorTape* tape, RCRE_Tensor* a, RCRE_Tensor* b) {
    if (!tape || !ag_is_f32_contig(a) || !ag_is_f32_contig(b) || a->numel != b->numel) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, a->shape, a->ndim);
    if (!out) return nullptr;
    const float* ad = rcre_tensor_f32_data(a);
    const float* bd = rcre_tensor_f32_data(b);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) od[i] = ad[i] - bd[i];

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = a; node->inputs[1] = b; node->num_inputs = 2;
    node->backward = ag_backward_sub;
    return out;
}

static void ag_backward_mul(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* a   = node->inputs[0];
    RCRE_Tensor* b   = node->inputs[1];
    const float* ad  = rcre_tensor_f32_data(a);
    const float* bd  = rcre_tensor_f32_data(b);
    const float* og  = out->grad;
    for (size_t i = 0; i < out->numel; ++i) {
        if (a->grad) a->grad[i] += bd[i] * og[i];
        if (b->grad) b->grad[i] += ad[i] * og[i];
    }
}

RCRE_Tensor* rcre_autograd_mul(RCRE_TensorTape* tape, RCRE_Tensor* a, RCRE_Tensor* b) {
    if (!tape || !ag_is_f32_contig(a) || !ag_is_f32_contig(b) || a->numel != b->numel) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, a->shape, a->ndim);
    if (!out) return nullptr;
    const float* ad = rcre_tensor_f32_data(a);
    const float* bd = rcre_tensor_f32_data(b);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) od[i] = ad[i] * bd[i];

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = a; node->inputs[1] = b; node->num_inputs = 2;
    node->backward = ag_backward_mul;
    return out;
}

static void ag_backward_scale(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    float s = ag_unpack_f32(node->aux[0]);
    const float* og = out->grad;
    float* xg = x->grad;
    for (size_t i = 0; i < out->numel; ++i) xg[i] += og[i] * s;
}

RCRE_Tensor* rcre_autograd_scale(RCRE_TensorTape* tape, RCRE_Tensor* x, float scalar) {
    if (!tape || !ag_is_f32_contig(x)) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, x->ndim);
    if (!out) return nullptr;
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) od[i] = xd[i] * scalar;

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->aux[0] = ag_pack_f32(scalar);
    node->backward = ag_backward_scale;
    return out;
}

static void ag_backward_exp(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    const float* od = rcre_tensor_f32_data(out);
    const float* og = out->grad;
    float* xg = x->grad;
    for (size_t i = 0; i < out->numel; ++i) xg[i] += od[i] * og[i];
}

RCRE_Tensor* rcre_autograd_exp(RCRE_TensorTape* tape, RCRE_Tensor* x) {
    if (!tape || !ag_is_f32_contig(x)) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, x->ndim);
    if (!out) return nullptr;
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) od[i] = expf(xd[i]);

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->backward = ag_backward_exp;
    return out;
}

/* --- 4D Channel Bias & General 2D/3D Linear --- */

static void ag_backward_add_bias_4d(RCRE_TensorNode* node) {
    RCRE_Tensor* out  = node->out;
    RCRE_Tensor* x    = node->inputs[0];
    RCRE_Tensor* bias = node->inputs[1];
    size_t N = out->shape[0], C = out->shape[1], HW = out->shape[2] * out->shape[3];
    const float* og = out->grad;

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            const float* g_ch = og + (n * C + c) * HW;
            float* x_ch = x->grad ? (x->grad + (n * C + c) * HW) : nullptr;
            float b_acc = 0.0f;
            for (size_t i = 0; i < HW; ++i) {
                if (x_ch) x_ch[i] += g_ch[i];
                b_acc += g_ch[i];
            }
            if (bias->grad) bias->grad[c] += b_acc;
        }
    }
}

RCRE_Tensor* rcre_autograd_add_bias_4d(RCRE_TensorTape* tape, RCRE_Tensor* x, RCRE_Tensor* bias) {
    if (!tape || !ag_is_f32_contig(x) || !ag_is_f32_contig(bias) ||
        x->ndim != 4 || bias->ndim != 1 || bias->shape[0] != x->shape[1]) {
        return nullptr;
    }
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, 4);
    if (!out) return nullptr;
    size_t N = x->shape[0], C = x->shape[1], HW = x->shape[2] * x->shape[3];
    const float* xd = rcre_tensor_f32_data(x);
    const float* bd = rcre_tensor_f32_data(bias);
    float* od = rcre_tensor_f32_data(out);

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            float bv = bd[c];
            const float* x_ch = xd + (n * C + c) * HW;
            float* o_ch = od + (n * C + c) * HW;
            for (size_t i = 0; i < HW; ++i) o_ch[i] = x_ch[i] + bv;
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->inputs[1] = bias; node->num_inputs = 2;
    node->backward = ag_backward_add_bias_4d;
    return out;
}

static void ag_backward_linear(RCRE_TensorNode* node) {
    RCRE_Tensor* out  = node->out;
    RCRE_Tensor* x    = node->inputs[0];
    RCRE_Tensor* w    = node->inputs[1];
    RCRE_Tensor* bias = node->inputs[2];

    size_t Din  = w->shape[0];
    size_t Dout = w->shape[1];
    size_t M    = x->numel / Din;

    if (x->grad) {
        rcre_ag_gemm(false, true, M, Din, Dout, 1.0f,
                     out->grad, Dout, rcre_tensor_f32_data(w), Dout, 1.0f, x->grad, Din);
    }
    if (w->grad) {
        rcre_ag_gemm(true, false, Din, Dout, M, 1.0f,
                     rcre_tensor_f32_data(x), Din, out->grad, Dout, 1.0f, w->grad, Dout);
    }
    if (bias && bias->grad) {
        const float* og = out->grad;
        for (size_t r = 0; r < M; ++r) {
            const float* row = og + r * Dout;
            for (size_t c = 0; c < Dout; ++c) bias->grad[c] += row[c];
        }
    }
}

RCRE_Tensor* rcre_autograd_linear(RCRE_TensorTape* tape, RCRE_Tensor* x, RCRE_Tensor* weight, RCRE_Tensor* bias) {
    if (!tape || !ag_is_f32_contig(x) || !ag_is_f32_contig(weight) ||
        (x->ndim != 2 && x->ndim != 3) || weight->ndim != 2) {
        return nullptr;
    }
    size_t Din  = weight->shape[0];
    size_t Dout = weight->shape[1];
    if (x->shape[x->ndim - 1] != Din) return nullptr;
    if (bias != nullptr) {
        if (!ag_is_f32_contig(bias) || bias->ndim != 1 || bias->shape[0] != Dout) return nullptr;
    }

    size_t out_shape[3] = {0, 0, 0};
    if (x->ndim == 2) {
        out_shape[0] = x->shape[0];
        out_shape[1] = Dout;
    } else {
        out_shape[0] = x->shape[0];
        out_shape[1] = x->shape[1];
        out_shape[2] = Dout;
    }
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, out_shape, x->ndim);
    if (!out) return nullptr;

    size_t M = x->numel / Din;
    float* od = rcre_tensor_f32_data(out);
    rcre_ag_gemm(false, false, M, Dout, Din, 1.0f,
                 rcre_tensor_f32_data(x), Din,
                 rcre_tensor_f32_data(weight), Dout,
                 0.0f, od, Dout);

    if (bias != nullptr) {
        const float* bd = rcre_tensor_f32_data(bias);
        for (size_t r = 0; r < M; ++r) {
            float* row = od + r * Dout;
            for (size_t c = 0; c < Dout; ++c) row[c] += bd[c];
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out;
    node->inputs[0] = x;
    node->inputs[1] = weight;
    node->inputs[2] = bias;
    node->num_inputs = bias ? 3 : 2;
    node->backward = ag_backward_linear;
    return out;
}

/* --- Activations: LeakyReLU, Tanh, SiLU, GELU --- */

static void ag_backward_leaky_relu(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    float slope = ag_unpack_f32(node->aux[0]);
    const float* xd = rcre_tensor_f32_data(x);
    const float* og = out->grad;
    float* xg = x->grad;
    for (size_t i = 0; i < out->numel; ++i) {
        xg[i] += (xd[i] > 0.0f ? 1.0f : slope) * og[i];
    }
}

RCRE_Tensor* rcre_autograd_leaky_relu(RCRE_TensorTape* tape, RCRE_Tensor* x, float neg_slope) {
    if (!tape || !ag_is_f32_contig(x)) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, x->ndim);
    if (!out) return nullptr;
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) {
        od[i] = (xd[i] > 0.0f) ? xd[i] : (neg_slope * xd[i]);
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->aux[0] = ag_pack_f32(neg_slope);
    node->backward = ag_backward_leaky_relu;
    return out;
}

static void ag_backward_tanh(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    const float* od = rcre_tensor_f32_data(out);
    const float* og = out->grad;
    float* xg = x->grad;
    for (size_t i = 0; i < out->numel; ++i) {
        float t = od[i];
        xg[i] += (1.0f - t * t) * og[i];
    }
}

RCRE_Tensor* rcre_autograd_tanh(RCRE_TensorTape* tape, RCRE_Tensor* x) {
    if (!tape || !ag_is_f32_contig(x)) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, x->ndim);
    if (!out) return nullptr;
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) od[i] = tanhf(xd[i]);

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->backward = ag_backward_tanh;
    return out;
}

static void ag_backward_silu(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    const float* xd = rcre_tensor_f32_data(x);
    const float* od = rcre_tensor_f32_data(out);
    const float* og = out->grad;
    float* xg = x->grad;
    for (size_t i = 0; i < out->numel; ++i) {
        float sig = 1.0f / (1.0f + expf(-xd[i]));
        float deriv = sig + od[i] * (1.0f - sig);
        xg[i] += deriv * og[i];
    }
}

RCRE_Tensor* rcre_autograd_silu(RCRE_TensorTape* tape, RCRE_Tensor* x) {
    if (!tape || !ag_is_f32_contig(x)) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, x->ndim);
    if (!out) return nullptr;
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t i = 0; i < out->numel; ++i) {
        float v = xd[i];
        od[i] = v / (1.0f + expf(-v));
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->backward = ag_backward_silu;
    return out;
}

static void ag_backward_gelu(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    const float* xd = rcre_tensor_f32_data(x);
    const float* og = out->grad;
    float* xg = x->grad;
    const float c = 0.7978845608028654f; /* sqrt(2 / pi) */
    const float k = 0.044715f;
    for (size_t i = 0; i < out->numel; ++i) {
        float v  = xd[i];
        float v2 = v * v;
        float u  = c * (v + k * v * v2);
        float t  = tanhf(u);
        float du = c * (1.0f + 3.0f * k * v2);
        float deriv = 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * du;
        xg[i] += deriv * og[i];
    }
}

RCRE_Tensor* rcre_autograd_gelu(RCRE_TensorTape* tape, RCRE_Tensor* x) {
    if (!tape || !ag_is_f32_contig(x)) return nullptr;
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, x->ndim);
    if (!out) return nullptr;
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    const float c = 0.7978845608028654f;
    const float k = 0.044715f;
    for (size_t i = 0; i < out->numel; ++i) {
        float v = xd[i];
        float u = c * (v + k * v * v * v);
        od[i] = 0.5f * v * (1.0f + tanhf(u));
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->backward = ag_backward_gelu;
    return out;
}

/* --- Normalization: LayerNorm & GroupNorm --- */

static void ag_backward_layernorm(RCRE_TensorNode* node) {
    RCRE_Tensor* out   = node->out;
    RCRE_Tensor* x     = node->inputs[0];
    RCRE_Tensor* gamma = node->inputs[1];
    RCRE_Tensor* beta  = node->inputs[2];
    float eps = ag_unpack_f32(node->aux[0]);

    size_t C = x->shape[x->ndim - 1];
    size_t M = x->numel / C;
    float inv_C = 1.0f / (float)C;

    const float* xd = rcre_tensor_f32_data(x);
    const float* gd = gamma ? rcre_tensor_f32_data(gamma) : nullptr;
    const float* og = out->grad;

    for (size_t r = 0; r < M; ++r) {
        const float* xr = xd + r * C;
        const float* or_ = og + r * C;

        float mean = 0.0f;
        for (size_t c = 0; c < C; ++c) mean += xr[c];
        mean *= inv_C;

        float var = 0.0f;
        for (size_t c = 0; c < C; ++c) {
            float d = xr[c] - mean;
            var += d * d;
        }
        var *= inv_C;
        float rstd = 1.0f / sqrtf(var + eps);

        float s1 = 0.0f;
        float s2 = 0.0f;
        for (size_t c = 0; c < C; ++c) {
            float xhat = (xr[c] - mean) * rstd;
            float dy = or_[c];
            if (gamma && gamma->grad) gamma->grad[c] += dy * xhat;
            if (beta  && beta->grad)  beta->grad[c]  += dy;
            float g_val = gd ? (dy * gd[c]) : dy;
            s1 += g_val;
            s2 += g_val * xhat;
        }
        s1 *= inv_C;
        s2 *= inv_C;

        if (x->grad) {
            float* xgr = x->grad + r * C;
            for (size_t c = 0; c < C; ++c) {
                float xhat = (xr[c] - mean) * rstd;
                float g_val = gd ? (or_[c] * gd[c]) : or_[c];
                xgr[c] += rstd * (g_val - s1 - xhat * s2);
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_layernorm(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                     RCRE_Tensor* gamma, RCRE_Tensor* beta, float eps) {
    if (!tape || !ag_is_f32_contig(x) || (x->ndim != 2 && x->ndim != 3) || !(eps > 0.0f)) {
        return nullptr;
    }
    size_t C = x->shape[x->ndim - 1];
    if (C == 0) return nullptr;
    if (gamma && (!ag_is_f32_contig(gamma) || gamma->ndim != 1 || gamma->shape[0] != C)) return nullptr;
    if (beta  && (!ag_is_f32_contig(beta)  || beta->ndim  != 1 || beta->shape[0]  != C)) return nullptr;

    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, x->ndim);
    if (!out) return nullptr;

    size_t M = x->numel / C;
    float inv_C = 1.0f / (float)C;
    const float* xd = rcre_tensor_f32_data(x);
    const float* gd = gamma ? rcre_tensor_f32_data(gamma) : nullptr;
    const float* bd = beta  ? rcre_tensor_f32_data(beta)  : nullptr;
    float* od = rcre_tensor_f32_data(out);

    for (size_t r = 0; r < M; ++r) {
        const float* xr = xd + r * C;
        float* or_ = od + r * C;

        float mean = 0.0f;
        for (size_t c = 0; c < C; ++c) mean += xr[c];
        mean *= inv_C;

        float var = 0.0f;
        for (size_t c = 0; c < C; ++c) {
            float d = xr[c] - mean;
            var += d * d;
        }
        var *= inv_C;
        float rstd = 1.0f / sqrtf(var + eps);

        for (size_t c = 0; c < C; ++c) {
            float v = (xr[c] - mean) * rstd;
            if (gd) v *= gd[c];
            if (bd) v += bd[c];
            or_[c] = v;
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out;
    node->inputs[0] = x;
    node->inputs[1] = gamma;
    node->inputs[2] = beta;
    node->num_inputs = 3;
    node->aux[0] = ag_pack_f32(eps);
    node->backward = ag_backward_layernorm;
    return out;
}

static void ag_backward_groupnorm(RCRE_TensorNode* node) {
    RCRE_Tensor* out   = node->out;
    RCRE_Tensor* x     = node->inputs[0];
    RCRE_Tensor* gamma = node->inputs[1];
    RCRE_Tensor* beta  = node->inputs[2];
    size_t G  = node->aux[0];
    float eps = ag_unpack_f32(node->aux[1]);

    size_t N = x->shape[0], C = x->shape[1], HW = x->shape[2] * x->shape[3];
    size_t cpg = C / G;
    size_t group_sz = cpg * HW;
    float inv_gsz = 1.0f / (float)group_sz;

    const float* xd = rcre_tensor_f32_data(x);
    const float* gd = gamma ? rcre_tensor_f32_data(gamma) : nullptr;
    const float* og = out->grad;

    for (size_t n = 0; n < N; ++n) {
        for (size_t g = 0; g < G; ++g) {
            size_t c0 = g * cpg;
            float mean = 0.0f;
            for (size_t ci = 0; ci < cpg; ++ci) {
                const float* ch = xd + (n * C + c0 + ci) * HW;
                for (size_t i = 0; i < HW; ++i) mean += ch[i];
            }
            mean *= inv_gsz;

            float var = 0.0f;
            for (size_t ci = 0; ci < cpg; ++ci) {
                const float* ch = xd + (n * C + c0 + ci) * HW;
                for (size_t i = 0; i < HW; ++i) {
                    float d = ch[i] - mean;
                    var += d * d;
                }
            }
            var *= inv_gsz;
            float rstd = 1.0f / sqrtf(var + eps);

            float s1 = 0.0f;
            float s2 = 0.0f;
            for (size_t ci = 0; ci < cpg; ++ci) {
                size_t c = c0 + ci;
                const float* xch = xd + (n * C + c) * HW;
                const float* gch = og + (n * C + c) * HW;
                float gscale = gd ? gd[c] : 1.0f;
                float dg_acc = 0.0f;
                float db_acc = 0.0f;
                for (size_t i = 0; i < HW; ++i) {
                    float xhat = (xch[i] - mean) * rstd;
                    float dy = gch[i];
                    dg_acc += dy * xhat;
                    db_acc += dy;
                    float dxhat = dy * gscale;
                    s1 += dxhat;
                    s2 += dxhat * xhat;
                }
                if (gamma && gamma->grad) gamma->grad[c] += dg_acc;
                if (beta  && beta->grad)  beta->grad[c]  += db_acc;
            }
            s1 *= inv_gsz;
            s2 *= inv_gsz;

            if (x->grad) {
                for (size_t ci = 0; ci < cpg; ++ci) {
                    size_t c = c0 + ci;
                    const float* xch = xd + (n * C + c) * HW;
                    const float* gch = og + (n * C + c) * HW;
                    float* dxch = x->grad + (n * C + c) * HW;
                    float gscale = gd ? gd[c] : 1.0f;
                    for (size_t i = 0; i < HW; ++i) {
                        float xhat = (xch[i] - mean) * rstd;
                        float dxhat = gch[i] * gscale;
                        dxch[i] += rstd * (dxhat - s1 - xhat * s2);
                    }
                }
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_groupnorm(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                     RCRE_Tensor* gamma, RCRE_Tensor* beta,
                                     size_t num_groups, float eps) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 4 || num_groups == 0 ||
        x->shape[1] == 0 || (x->shape[1] % num_groups) != 0 || !(eps > 0.0f)) {
        return nullptr;
    }
    size_t N = x->shape[0], C = x->shape[1], HW = x->shape[2] * x->shape[3];
    if (HW == 0) return nullptr;
    if (gamma && (!ag_is_f32_contig(gamma) || gamma->ndim != 1 || gamma->shape[0] != C)) return nullptr;
    if (beta  && (!ag_is_f32_contig(beta)  || beta->ndim  != 1 || beta->shape[0]  != C)) return nullptr;

    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, 4);
    if (!out) return nullptr;

    size_t cpg = C / num_groups;
    size_t group_sz = cpg * HW;
    float inv_gsz = 1.0f / (float)group_sz;

    const float* xd = rcre_tensor_f32_data(x);
    const float* gd = gamma ? rcre_tensor_f32_data(gamma) : nullptr;
    const float* bd = beta  ? rcre_tensor_f32_data(beta)  : nullptr;
    float* od = rcre_tensor_f32_data(out);

    for (size_t n = 0; n < N; ++n) {
        for (size_t g = 0; g < num_groups; ++g) {
            size_t c0 = g * cpg;
            float mean = 0.0f;
            for (size_t ci = 0; ci < cpg; ++ci) {
                const float* ch = xd + (n * C + c0 + ci) * HW;
                for (size_t i = 0; i < HW; ++i) mean += ch[i];
            }
            mean *= inv_gsz;

            float var = 0.0f;
            for (size_t ci = 0; ci < cpg; ++ci) {
                const float* ch = xd + (n * C + c0 + ci) * HW;
                for (size_t i = 0; i < HW; ++i) {
                    float d = ch[i] - mean;
                    var += d * d;
                }
            }
            var *= inv_gsz;
            float rstd = 1.0f / sqrtf(var + eps);

            for (size_t ci = 0; ci < cpg; ++ci) {
                size_t c = c0 + ci;
                const float* xch = xd + (n * C + c) * HW;
                float* och = od + (n * C + c) * HW;
                float gv = gd ? gd[c] : 1.0f;
                float bv = bd ? bd[c] : 0.0f;
                for (size_t i = 0; i < HW; ++i) {
                    och[i] = ((xch[i] - mean) * rstd) * gv + bv;
                }
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out;
    node->inputs[0] = x;
    node->inputs[1] = gamma;
    node->inputs[2] = beta;
    node->num_inputs = 3;
    node->aux[0] = num_groups;
    node->aux[1] = ag_pack_f32(eps);
    node->backward = ag_backward_groupnorm;
    return out;
}

/* --- Conditioning: FiLM 4D (UNet), AdaLN 3D & Gate 3D (DiT) --- */

static void ag_backward_film_4d(RCRE_TensorNode* node) {
    RCRE_Tensor* out   = node->out;
    RCRE_Tensor* x     = node->inputs[0];
    RCRE_Tensor* scale = node->inputs[1];
    RCRE_Tensor* shift = node->inputs[2];
    size_t N = x->shape[0], C = x->shape[1], HW = x->shape[2] * x->shape[3];

    const float* xd = rcre_tensor_f32_data(x);
    const float* sd = scale ? rcre_tensor_f32_data(scale) : nullptr;
    const float* og = out->grad;

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            size_t nc = n * C + c;
            float mult = 1.0f + (sd ? sd[nc] : 0.0f);
            const float* xch = xd + nc * HW;
            const float* gch = og + nc * HW;
            float* dxch = x->grad ? (x->grad + nc * HW) : nullptr;
            float ds = 0.0f, db = 0.0f;
            for (size_t i = 0; i < HW; ++i) {
                if (dxch) dxch[i] += gch[i] * mult;
                ds += gch[i] * xch[i];
                db += gch[i];
            }
            if (scale && scale->grad) scale->grad[nc] += ds;
            if (shift && shift->grad) shift->grad[nc] += db;
        }
    }
}

RCRE_Tensor* rcre_autograd_film_4d(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                   RCRE_Tensor* scale, RCRE_Tensor* shift) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 4) return nullptr;
    size_t N = x->shape[0], C = x->shape[1], HW = x->shape[2] * x->shape[3];
    if (scale && (!ag_is_f32_contig(scale) || scale->ndim != 2 || scale->shape[0] != N || scale->shape[1] != C)) return nullptr;
    if (shift && (!ag_is_f32_contig(shift) || shift->ndim != 2 || shift->shape[0] != N || shift->shape[1] != C)) return nullptr;

    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, 4);
    if (!out) return nullptr;

    const float* xd  = rcre_tensor_f32_data(x);
    const float* sd  = scale ? rcre_tensor_f32_data(scale) : nullptr;
    const float* shd = shift ? rcre_tensor_f32_data(shift) : nullptr;
    float* od = rcre_tensor_f32_data(out);

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            size_t nc = n * C + c;
            float mult = 1.0f + (sd ? sd[nc] : 0.0f);
            float add  = shd ? shd[nc] : 0.0f;
            const float* xch = xd + nc * HW;
            float* och = od + nc * HW;
            for (size_t i = 0; i < HW; ++i) och[i] = xch[i] * mult + add;
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->inputs[1] = scale; node->inputs[2] = shift;
    node->num_inputs = 3;
    node->backward = ag_backward_film_4d;
    return out;
}

static void ag_backward_adaln_3d(RCRE_TensorNode* node) {
    RCRE_Tensor* out   = node->out;
    RCRE_Tensor* x     = node->inputs[0];
    RCRE_Tensor* scale = node->inputs[1];
    RCRE_Tensor* shift = node->inputs[2];
    size_t B = x->shape[0], T = x->shape[1], C = x->shape[2];

    const float* xd = rcre_tensor_f32_data(x);
    const float* sd = scale ? rcre_tensor_f32_data(scale) : nullptr;
    const float* og = out->grad;

    for (size_t b = 0; b < B; ++b) {
        for (size_t t = 0; t < T; ++t) {
            size_t base = (b * T + t) * C;
            for (size_t c = 0; c < C; ++c) {
                size_t bc = b * C + c;
                float mult = 1.0f + (sd ? sd[bc] : 0.0f);
                float g = og[base + c];
                if (x->grad) x->grad[base + c] += g * mult;
                if (scale && scale->grad) scale->grad[bc] += g * xd[base + c];
                if (shift && shift->grad) shift->grad[bc] += g;
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_adaln_3d(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                    RCRE_Tensor* scale, RCRE_Tensor* shift) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 3) return nullptr;
    size_t B = x->shape[0], T = x->shape[1], C = x->shape[2];
    if (scale && (!ag_is_f32_contig(scale) || scale->ndim != 2 || scale->shape[0] != B || scale->shape[1] != C)) return nullptr;
    if (shift && (!ag_is_f32_contig(shift) || shift->ndim != 2 || shift->shape[0] != B || shift->shape[1] != C)) return nullptr;

    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, 3);
    if (!out) return nullptr;

    const float* xd  = rcre_tensor_f32_data(x);
    const float* sd  = scale ? rcre_tensor_f32_data(scale) : nullptr;
    const float* shd = shift ? rcre_tensor_f32_data(shift) : nullptr;
    float* od = rcre_tensor_f32_data(out);

    for (size_t b = 0; b < B; ++b) {
        for (size_t t = 0; t < T; ++t) {
            size_t base = (b * T + t) * C;
            for (size_t c = 0; c < C; ++c) {
                size_t bc = b * C + c;
                float mult = 1.0f + (sd ? sd[bc] : 0.0f);
                float add  = shd ? shd[bc] : 0.0f;
                od[base + c] = xd[base + c] * mult + add;
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->inputs[1] = scale; node->inputs[2] = shift;
    node->num_inputs = 3;
    node->backward = ag_backward_adaln_3d;
    return out;
}

static void ag_backward_gate_3d(RCRE_TensorNode* node) {
    RCRE_Tensor* out  = node->out;
    RCRE_Tensor* x    = node->inputs[0];
    RCRE_Tensor* gate = node->inputs[1];
    size_t B = x->shape[0], T = x->shape[1], C = x->shape[2];

    const float* xd = rcre_tensor_f32_data(x);
    const float* gd = rcre_tensor_f32_data(gate);
    const float* og = out->grad;

    for (size_t b = 0; b < B; ++b) {
        for (size_t t = 0; t < T; ++t) {
            size_t base = (b * T + t) * C;
            for (size_t c = 0; c < C; ++c) {
                size_t bc = b * C + c;
                float g = og[base + c];
                if (x->grad) x->grad[base + c] += g * gd[bc];
                if (gate->grad) gate->grad[bc] += g * xd[base + c];
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_gate_3d(RCRE_TensorTape* tape, RCRE_Tensor* x, RCRE_Tensor* gate) {
    if (!tape || !ag_is_f32_contig(x) || !ag_is_f32_contig(gate) ||
        x->ndim != 3 || gate->ndim != 2 ||
        gate->shape[0] != x->shape[0] || gate->shape[1] != x->shape[2]) {
        return nullptr;
    }
    size_t B = x->shape[0], T = x->shape[1], C = x->shape[2];
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, 3);
    if (!out) return nullptr;

    const float* xd = rcre_tensor_f32_data(x);
    const float* gd = rcre_tensor_f32_data(gate);
    float* od = rcre_tensor_f32_data(out);

    for (size_t b = 0; b < B; ++b) {
        for (size_t t = 0; t < T; ++t) {
            size_t base = (b * T + t) * C;
            for (size_t c = 0; c < C; ++c) {
                od[base + c] = xd[base + c] * gd[b * C + c];
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->inputs[1] = gate; node->num_inputs = 2;
    node->backward = ag_backward_gate_3d;
    return out;
}

/* --- Structural & Spatial: reshape, slice_cols, concat_channels, upsample2d, avgpool2d --- */

static void ag_backward_reshape(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    const float* og = out->grad;
    float* xg = x->grad;
    for (size_t i = 0; i < out->numel; ++i) xg[i] += og[i];
}

RCRE_Tensor* rcre_autograd_reshape(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                   const size_t* new_shape, uint8_t new_ndim) {
    if (!tape || !ag_is_f32_contig(x) || !new_shape || new_ndim == 0 || new_ndim > RCRE_MAX_DIMS) {
        return nullptr;
    }
    size_t new_numel = 1;
    for (uint8_t i = 0; i < new_ndim; ++i) {
        if (new_shape[i] == 0) return nullptr;
        new_numel *= new_shape[i];
    }
    if (new_numel != x->numel) return nullptr;

    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, new_shape, new_ndim);
    if (!out) return nullptr;
    memcpy(out->data, x->data, x->numel * sizeof(float));

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->backward = ag_backward_reshape;
    return out;
}

static void ag_backward_slice_cols(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    size_t col_start = node->aux[0];
    size_t col_width = node->aux[1];
    size_t rows = x->shape[0];
    size_t D    = x->shape[1];
    const float* og = out->grad;
    for (size_t r = 0; r < rows; ++r) {
        float* xr = x->grad + r * D + col_start;
        const float* or_ = og + r * col_width;
        for (size_t c = 0; c < col_width; ++c) xr[c] += or_[c];
    }
}

RCRE_Tensor* rcre_autograd_slice_cols(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                      size_t col_start, size_t col_width) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 2 ||
        col_width == 0 || col_start > x->shape[1] || col_width > x->shape[1] - col_start) {
        return nullptr;
    }
    size_t rows = x->shape[0];
    size_t D    = x->shape[1];
    RCRE_Tensor* out = rcre_tensor_alloc_2d(tape->arena, rows, col_width);
    if (!out) return nullptr;

    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t r = 0; r < rows; ++r) {
        memcpy(od + r * col_width, xd + r * D + col_start, col_width * sizeof(float));
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->aux[0] = col_start;
    node->aux[1] = col_width;
    node->backward = ag_backward_slice_cols;
    return out;
}

static void ag_backward_concat_channels(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* a   = node->inputs[0];
    RCRE_Tensor* b   = node->inputs[1];
    size_t N  = out->shape[0];
    size_t C1 = a->shape[1];
    size_t C2 = b->shape[1];
    size_t C  = C1 + C2;
    size_t HW = out->shape[2] * out->shape[3];
    const float* og = out->grad;

    for (size_t n = 0; n < N; ++n) {
        if (a->grad) {
            size_t len = C1 * HW;
            float* ag = a->grad + n * len;
            const float* go = og + (n * C) * HW;
            for (size_t i = 0; i < len; ++i) ag[i] += go[i];
        }
        if (b->grad) {
            size_t len = C2 * HW;
            float* bg = b->grad + n * len;
            const float* go = og + (n * C + C1) * HW;
            for (size_t i = 0; i < len; ++i) bg[i] += go[i];
        }
    }
}

RCRE_Tensor* rcre_autograd_concat_channels(RCRE_TensorTape* tape, RCRE_Tensor* a, RCRE_Tensor* b) {
    if (!tape || !ag_is_f32_contig(a) || !ag_is_f32_contig(b) ||
        a->ndim != 4 || b->ndim != 4 ||
        a->shape[0] != b->shape[0] || a->shape[2] != b->shape[2] || a->shape[3] != b->shape[3]) {
        return nullptr;
    }
    size_t N = a->shape[0], C1 = a->shape[1], C2 = b->shape[1];
    size_t H = a->shape[2], W  = a->shape[3], HW = H * W;
    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, N, C1 + C2, H, W);
    if (!out) return nullptr;

    const float* ad = rcre_tensor_f32_data(a);
    const float* bd = rcre_tensor_f32_data(b);
    float* od = rcre_tensor_f32_data(out);
    for (size_t n = 0; n < N; ++n) {
        memcpy(od + (n * (C1 + C2)) * HW,      ad + n * C1 * HW, C1 * HW * sizeof(float));
        memcpy(od + (n * (C1 + C2) + C1) * HW, bd + n * C2 * HW, C2 * HW * sizeof(float));
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = a; node->inputs[1] = b; node->num_inputs = 2;
    node->backward = ag_backward_concat_channels;
    return out;
}

static void ag_backward_upsample2d_nearest(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    size_t scale = node->aux[0];
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Ho = H * scale, Wo = W * scale;
    const float* og = out->grad;

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            float* xch = x->grad + (n * C + c) * H * W;
            const float* och = og + (n * C + c) * Ho * Wo;
            for (size_t h = 0; h < H; ++h) {
                for (size_t w = 0; w < W; ++w) {
                    float acc = 0.0f;
                    for (size_t dh = 0; dh < scale; ++dh) {
                        const float* row = och + (h * scale + dh) * Wo + w * scale;
                        for (size_t dw = 0; dw < scale; ++dw) acc += row[dw];
                    }
                    xch[h * W + w] += acc;
                }
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_upsample2d_nearest(RCRE_TensorTape* tape, RCRE_Tensor* x, size_t scale) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 4 || scale == 0) return nullptr;
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Ho = H * scale, Wo = W * scale;
    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, N, C, Ho, Wo);
    if (!out) return nullptr;

    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            const float* xch = xd + (n * C + c) * H * W;
            float* och = od + (n * C + c) * Ho * Wo;
            for (size_t h = 0; h < H; ++h) {
                for (size_t w = 0; w < W; ++w) {
                    float val = xch[h * W + w];
                    for (size_t dh = 0; dh < scale; ++dh) {
                        float* row = och + (h * scale + dh) * Wo + w * scale;
                        for (size_t dw = 0; dw < scale; ++dw) row[dw] = val;
                    }
                }
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->aux[0] = scale;
    node->backward = ag_backward_upsample2d_nearest;
    return out;
}

static void ag_backward_avgpool2d(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    size_t k = node->aux[0];
    size_t s = node->aux[1];
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Ho = out->shape[2], Wo = out->shape[3];
    float inv_k2 = 1.0f / (float)(k * k);
    const float* og = out->grad;

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            float* xch = x->grad + (n * C + c) * H * W;
            const float* och = og + (n * C + c) * Ho * Wo;
            for (size_t ho = 0; ho < Ho; ++ho) {
                for (size_t wo = 0; wo < Wo; ++wo) {
                    float g = och[ho * Wo + wo] * inv_k2;
                    for (size_t kh = 0; kh < k; ++kh) {
                        float* row = xch + (ho * s + kh) * W + wo * s;
                        for (size_t kw = 0; kw < k; ++kw) row[kw] += g;
                    }
                }
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_avgpool2d(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                     size_t kernel_size, size_t stride) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 4 || kernel_size == 0 || stride == 0) {
        return nullptr;
    }
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    if (H < kernel_size || W < kernel_size) return nullptr;
    size_t Ho = (H - kernel_size) / stride + 1U;
    size_t Wo = (W - kernel_size) / stride + 1U;
    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, N, C, Ho, Wo);
    if (!out) return nullptr;

    float inv_k2 = 1.0f / (float)(kernel_size * kernel_size);
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            const float* xch = xd + (n * C + c) * H * W;
            float* och = od + (n * C + c) * Ho * Wo;
            for (size_t ho = 0; ho < Ho; ++ho) {
                for (size_t wo = 0; wo < Wo; ++wo) {
                    float acc = 0.0f;
                    for (size_t kh = 0; kh < kernel_size; ++kh) {
                        const float* row = xch + (ho * stride + kh) * W + wo * stride;
                        for (size_t kw = 0; kw < kernel_size; ++kw) acc += row[kw];
                    }
                    och[ho * Wo + wo] = acc * inv_k2;
                }
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->aux[0] = kernel_size;
    node->aux[1] = stride;
    node->backward = ag_backward_avgpool2d;
    return out;
}

/* --- Vision Transformer / DiT: patchify, unpatchify, batched MHSA --- */

static void ag_backward_patchify(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* img = node->inputs[0];
    if (!img->grad) return;
    size_t P  = node->aux[0];
    size_t N  = img->shape[0], C = img->shape[1], H = img->shape[2], W = img->shape[3];
    size_t gh = H / P, gw = W / P, T = gh * gw, D = C * P * P;
    const float* og = out->grad;

    for (size_t n = 0; n < N; ++n) {
        for (size_t py = 0; py < gh; ++py) {
            for (size_t px = 0; px < gw; ++px) {
                size_t t = py * gw + px;
                const float* gtok = og + (n * T + t) * D;
                for (size_t c = 0; c < C; ++c) {
                    for (size_t dy = 0; dy < P; ++dy) {
                        for (size_t dx = 0; dx < P; ++dx) {
                            size_t img_idx = ((n * C + c) * H + (py * P + dy)) * W + (px * P + dx);
                            size_t tok_idx = (c * P + dy) * P + dx;
                            img->grad[img_idx] += gtok[tok_idx];
                        }
                    }
                }
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_patchify(RCRE_TensorTape* tape, RCRE_Tensor* img, size_t patch_size) {
    if (!tape || !ag_is_f32_contig(img) || img->ndim != 4 || patch_size == 0) return nullptr;
    size_t N = img->shape[0], C = img->shape[1], H = img->shape[2], W = img->shape[3];
    if (H == 0 || W == 0 || (H % patch_size) != 0 || (W % patch_size) != 0) return nullptr;
    size_t gh = H / patch_size, gw = W / patch_size;
    size_t T  = gh * gw;
    size_t D  = C * patch_size * patch_size;

    RCRE_Tensor* out = rcre_tensor_alloc_3d(tape->arena, N, T, D);
    if (!out) return nullptr;

    const float* id = rcre_tensor_f32_data(img);
    float* od = rcre_tensor_f32_data(out);
    for (size_t n = 0; n < N; ++n) {
        for (size_t py = 0; py < gh; ++py) {
            for (size_t px = 0; px < gw; ++px) {
                size_t t = py * gw + px;
                float* otok = od + (n * T + t) * D;
                for (size_t c = 0; c < C; ++c) {
                    for (size_t dy = 0; dy < patch_size; ++dy) {
                        for (size_t dx = 0; dx < patch_size; ++dx) {
                            size_t img_idx = ((n * C + c) * H + (py * patch_size + dy)) * W + (px * patch_size + dx);
                            otok[(c * patch_size + dy) * patch_size + dx] = id[img_idx];
                        }
                    }
                }
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = img; node->num_inputs = 1;
    node->aux[0] = patch_size;
    node->backward = ag_backward_patchify;
    return out;
}

static void ag_backward_unpatchify(RCRE_TensorNode* node) {
    RCRE_Tensor* out    = node->out;
    RCRE_Tensor* tokens = node->inputs[0];
    if (!tokens->grad) return;
    size_t P  = node->aux[0];
    size_t N  = out->shape[0], C = out->shape[1], H = out->shape[2], W = out->shape[3];
    size_t gh = H / P, gw = W / P, T = gh * gw, D = C * P * P;
    const float* og = out->grad;

    for (size_t n = 0; n < N; ++n) {
        for (size_t py = 0; py < gh; ++py) {
            for (size_t px = 0; px < gw; ++px) {
                size_t t = py * gw + px;
                float* gtok = tokens->grad + (n * T + t) * D;
                for (size_t c = 0; c < C; ++c) {
                    for (size_t dy = 0; dy < P; ++dy) {
                        for (size_t dx = 0; dx < P; ++dx) {
                            size_t img_idx = ((n * C + c) * H + (py * P + dy)) * W + (px * P + dx);
                            gtok[(c * P + dy) * P + dx] += og[img_idx];
                        }
                    }
                }
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_unpatchify(RCRE_TensorTape* tape, RCRE_Tensor* tokens,
                                      size_t channels, size_t height, size_t width, size_t patch_size) {
    if (!tape || !ag_is_f32_contig(tokens) || tokens->ndim != 3 ||
        channels == 0 || height == 0 || width == 0 || patch_size == 0 ||
        (height % patch_size) != 0 || (width % patch_size) != 0) {
        return nullptr;
    }
    size_t gh = height / patch_size, gw = width / patch_size;
    size_t T  = gh * gw;
    size_t D  = channels * patch_size * patch_size;
    if (tokens->shape[1] != T || tokens->shape[2] != D) return nullptr;

    size_t N = tokens->shape[0];
    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, N, channels, height, width);
    if (!out) return nullptr;

    const float* td = rcre_tensor_f32_data(tokens);
    float* od = rcre_tensor_f32_data(out);
    for (size_t n = 0; n < N; ++n) {
        for (size_t py = 0; py < gh; ++py) {
            for (size_t px = 0; px < gw; ++px) {
                size_t t = py * gw + px;
                const float* itok = td + (n * T + t) * D;
                for (size_t c = 0; c < channels; ++c) {
                    for (size_t dy = 0; dy < patch_size; ++dy) {
                        for (size_t dx = 0; dx < patch_size; ++dx) {
                            size_t img_idx = ((n * channels + c) * height + (py * patch_size + dy)) * width + (px * patch_size + dx);
                            od[img_idx] = itok[(c * patch_size + dy) * patch_size + dx];
                        }
                    }
                }
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = tokens; node->num_inputs = 1;
    node->aux[0] = patch_size;
    node->backward = ag_backward_unpatchify;
    return out;
}

static void ag_backward_mhsa(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* q   = node->inputs[0];
    RCRE_Tensor* k   = node->inputs[1];
    RCRE_Tensor* v   = node->inputs[2];
    size_t H = node->aux[0];
    float* workspace = (float*)(uintptr_t)node->aux[1];

    size_t B  = q->shape[0];
    size_t T  = q->shape[1];
    size_t C  = q->shape[2];
    size_t Dh = C / H;
    float scale = 1.0f / sqrtf((float)Dh);

    const float* qd = rcre_tensor_f32_data(q);
    const float* kd = rcre_tensor_f32_data(k);
    const float* vd = rcre_tensor_f32_data(v);
    const float* og = out->grad;

    float* probs = workspace;
    float* dP    = workspace + B * H * T * T;

    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            size_t h_off = h * Dh;
            const float* P_bh = probs + (b * H + h) * T * T;

            for (size_t i = 0; i < T; ++i) {
                const float* p_row = P_bh + i * T;
                const float* do_i  = og + (b * T + i) * C + h_off;
                const float* q_i   = qd + (b * T + i) * C + h_off;
                float* dq_i = q->grad ? (q->grad + (b * T + i) * C + h_off) : nullptr;

                float row_dot = 0.0f;
                for (size_t j = 0; j < T; ++j) {
                    const float* v_j = vd + (b * T + j) * C + h_off;
                    float* dv_j = v->grad ? (v->grad + (b * T + j) * C + h_off) : nullptr;
                    float pij = p_row[j];
                    float dp = 0.0f;
                    for (size_t d = 0; d < Dh; ++d) {
                        dp += do_i[d] * v_j[d];
                        if (dv_j) dv_j[d] += pij * do_i[d];
                    }
                    dP[j] = dp;
                    row_dot += pij * dp;
                }

                for (size_t j = 0; j < T; ++j) {
                    float dS = p_row[j] * (dP[j] - row_dot) * scale;
                    const float* k_j = kd + (b * T + j) * C + h_off;
                    float* dk_j = k->grad ? (k->grad + (b * T + j) * C + h_off) : nullptr;
                    for (size_t d = 0; d < Dh; ++d) {
                        if (dq_i) dq_i[d] += dS * k_j[d];
                        if (dk_j) dk_j[d] += dS * q_i[d];
                    }
                }
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_mhsa(RCRE_TensorTape* tape, RCRE_Tensor* q, RCRE_Tensor* k,
                                RCRE_Tensor* v, size_t num_heads) {
    if (!tape || !ag_is_f32_contig(q) || !ag_is_f32_contig(k) || !ag_is_f32_contig(v) ||
        q->ndim != 3 || k->ndim != 3 || v->ndim != 3 || num_heads == 0 ||
        q->shape[0] != k->shape[0] || q->shape[0] != v->shape[0] ||
        q->shape[1] != k->shape[1] || q->shape[1] != v->shape[1] ||
        q->shape[2] != k->shape[2] || q->shape[2] != v->shape[2] ||
        q->shape[2] == 0 || (q->shape[2] % num_heads) != 0) {
        return nullptr;
    }
    size_t B  = q->shape[0];
    size_t T  = q->shape[1];
    size_t C  = q->shape[2];
    size_t Dh = C / num_heads;
    float scale = 1.0f / sqrtf((float)Dh);

    RCRE_Tensor* out = rcre_tensor_alloc_3d(tape->arena, B, T, C);
    if (!out) return nullptr;

    /* Zero-malloc arena workspace: [B * H * T * T] attention weights + [T] backward dP buffer */
    size_t ws_elems = B * num_heads * T * T + T;
    float* workspace = (float*)rcre_arena_alloc(tape->arena, ws_elems * sizeof(float), 64);
    if (!workspace) return nullptr;

    const float* qd = rcre_tensor_f32_data(q);
    const float* kd = rcre_tensor_f32_data(k);
    const float* vd = rcre_tensor_f32_data(v);
    float* od = rcre_tensor_f32_data(out);

    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < num_heads; ++h) {
            size_t h_off = h * Dh;
            float* P_bh = workspace + (b * num_heads + h) * T * T;

            for (size_t i = 0; i < T; ++i) {
                const float* q_i = qd + (b * T + i) * C + h_off;
                float* p_row = P_bh + i * T;

                float mx = -1e30f;
                for (size_t j = 0; j < T; ++j) {
                    const float* k_j = kd + (b * T + j) * C + h_off;
                    float s = 0.0f;
                    for (size_t d = 0; d < Dh; ++d) s += q_i[d] * k_j[d];
                    s *= scale;
                    p_row[j] = s;
                    if (s > mx) mx = s;
                }

                float sum = 0.0f;
                for (size_t j = 0; j < T; ++j) {
                    p_row[j] = expf(p_row[j] - mx);
                    sum += p_row[j];
                }
                float inv_sum = 1.0f / sum;
                for (size_t j = 0; j < T; ++j) p_row[j] *= inv_sum;

                float* o_i = od + (b * T + i) * C + h_off;
                for (size_t d = 0; d < Dh; ++d) o_i[d] = 0.0f;
                for (size_t j = 0; j < T; ++j) {
                    float pij = p_row[j];
                    const float* v_j = vd + (b * T + j) * C + h_off;
                    for (size_t d = 0; d < Dh; ++d) o_i[d] += pij * v_j[d];
                }
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out        = out;
    node->inputs[0]  = q;
    node->inputs[1]  = k;
    node->inputs[2]  = v;
    node->num_inputs = 3;
    node->aux[0]     = num_heads;
    node->aux[1]     = (size_t)(uintptr_t)workspace;
    node->backward   = ag_backward_mhsa;
    return out;
}

/* --- VAE Reparameterization Trick: z = mu + eps * exp(0.5 * clamp(logvar, -20, 20)) --- */

static void ag_backward_reparameterize(RCRE_TensorNode* node) {
    RCRE_Tensor* out    = node->out;
    RCRE_Tensor* mu     = node->inputs[0];
    RCRE_Tensor* logvar = node->inputs[1];
    RCRE_Tensor* eps    = node->inputs[2];

    const float* lvd = rcre_tensor_f32_data(logvar);
    const float* epd = rcre_tensor_f32_data(eps);
    const float* og  = out->grad;

    for (size_t i = 0; i < out->numel; ++i) {
        float raw_lv = lvd[i];
        float lv = raw_lv;
        if (lv < -20.0f) lv = -20.0f;
        if (lv >  20.0f) lv =  20.0f;
        float std = expf(0.5f * lv);
        float g   = og[i];
        if (mu->grad) mu->grad[i] += g;
        if (logvar->grad && raw_lv > -20.0f && raw_lv < 20.0f) {
            logvar->grad[i] += g * epd[i] * 0.5f * std;
        }
        if (eps->grad) eps->grad[i] += g * std;
    }
}

RCRE_Tensor* rcre_autograd_reparameterize(RCRE_TensorTape* tape, RCRE_Tensor* mu,
                                          RCRE_Tensor* logvar, RCRE_Tensor* eps) {
    if (!tape || !ag_is_f32_contig(mu) || !ag_is_f32_contig(logvar) || !ag_is_f32_contig(eps) ||
        mu->numel != logvar->numel || mu->numel != eps->numel) {
        return nullptr;
    }
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, mu->shape, mu->ndim);
    if (!out) return nullptr;

    const float* md  = rcre_tensor_f32_data(mu);
    const float* lvd = rcre_tensor_f32_data(logvar);
    const float* epd = rcre_tensor_f32_data(eps);
    float* od = rcre_tensor_f32_data(out);

    for (size_t i = 0; i < out->numel; ++i) {
        float lv = lvd[i];
        if (lv < -20.0f) lv = -20.0f;
        if (lv >  20.0f) lv =  20.0f;
        od[i] = md[i] + epd[i] * expf(0.5f * lv);
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out;
    node->inputs[0] = mu;
    node->inputs[1] = logvar;
    node->inputs[2] = eps;
    node->num_inputs = 3;
    node->backward = ag_backward_reparameterize;
    return out;
}

/* --- ViT/DiT Helpers: add_pos_emb_3d, mean_pool_seq, embed_lookup --- */

static void ag_backward_add_pos_emb_3d(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    RCRE_Tensor* pos = node->inputs[1];
    size_t B = x->shape[0], TC = x->shape[1] * x->shape[2];
    const float* og = out->grad;

    for (size_t b = 0; b < B; ++b) {
        const float* gb = og + b * TC;
        float* xb = x->grad ? (x->grad + b * TC) : nullptr;
        for (size_t i = 0; i < TC; ++i) {
            if (xb) xb[i] += gb[i];
            if (pos->grad) pos->grad[i] += gb[i];
        }
    }
}

RCRE_Tensor* rcre_autograd_add_pos_emb_3d(RCRE_TensorTape* tape, RCRE_Tensor* x, RCRE_Tensor* pos_emb) {
    if (!tape || !ag_is_f32_contig(x) || !ag_is_f32_contig(pos_emb) ||
        x->ndim != 3 || pos_emb->ndim != 2 ||
        pos_emb->shape[0] != x->shape[1] || pos_emb->shape[1] != x->shape[2]) {
        return nullptr;
    }
    size_t B = x->shape[0], TC = x->shape[1] * x->shape[2];
    RCRE_Tensor* out = rcre_tensor_alloc(tape->arena, x->shape, 3);
    if (!out) return nullptr;

    const float* xd = rcre_tensor_f32_data(x);
    const float* pd = rcre_tensor_f32_data(pos_emb);
    float* od = rcre_tensor_f32_data(out);
    for (size_t b = 0; b < B; ++b) {
        const float* xb = xd + b * TC;
        float* ob = od + b * TC;
        for (size_t i = 0; i < TC; ++i) ob[i] = xb[i] + pd[i];
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->inputs[1] = pos_emb; node->num_inputs = 2;
    node->backward = ag_backward_add_pos_emb_3d;
    return out;
}

static void ag_backward_mean_pool_seq(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    size_t B = x->shape[0], T = x->shape[1], C = x->shape[2];
    float inv_T = 1.0f / (float)T;
    const float* og = out->grad;

    for (size_t b = 0; b < B; ++b) {
        const float* gb = og + b * C;
        for (size_t t = 0; t < T; ++t) {
            float* xbt = x->grad + (b * T + t) * C;
            for (size_t c = 0; c < C; ++c) xbt[c] += gb[c] * inv_T;
        }
    }
}

RCRE_Tensor* rcre_autograd_mean_pool_seq(RCRE_TensorTape* tape, RCRE_Tensor* x) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 3 || x->shape[1] == 0) return nullptr;
    size_t B = x->shape[0], T = x->shape[1], C = x->shape[2];
    RCRE_Tensor* out = rcre_tensor_alloc_2d(tape->arena, B, C);
    if (!out) return nullptr;

    float inv_T = 1.0f / (float)T;
    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t b = 0; b < B; ++b) {
        float* ob = od + b * C;
        for (size_t c = 0; c < C; ++c) ob[c] = 0.0f;
        for (size_t t = 0; t < T; ++t) {
            const float* xbt = xd + (b * T + t) * C;
            for (size_t c = 0; c < C; ++c) ob[c] += xbt[c];
        }
        for (size_t c = 0; c < C; ++c) ob[c] *= inv_T;
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = x; node->num_inputs = 1;
    node->backward = ag_backward_mean_pool_seq;
    return out;
}

static void ag_backward_embed_lookup(RCRE_TensorNode* node) {
    RCRE_Tensor* out   = node->out;
    RCRE_Tensor* table = node->inputs[0];
    if (!table->grad) return;
    size_t B = out->shape[0], D = out->shape[1];
    const size_t* idx_copy = (const size_t*)(uintptr_t)node->aux[0];
    const float* og = out->grad;

    for (size_t b = 0; b < B; ++b) {
        size_t row = idx_copy[b];
        float* tg = table->grad + row * D;
        const float* gb = og + b * D;
        for (size_t d = 0; d < D; ++d) tg[d] += gb[d];
    }
}

RCRE_Tensor* rcre_autograd_embed_lookup(RCRE_TensorTape* tape, RCRE_Tensor* table,
                                        const size_t* indices, size_t batch_size) {
    if (!tape || !ag_is_f32_contig(table) || table->ndim != 2 || !indices || batch_size == 0) {
        return nullptr;
    }
    size_t V = table->shape[0], D = table->shape[1];
    for (size_t b = 0; b < batch_size; ++b) {
        if (indices[b] >= V) return nullptr;
    }

    RCRE_Tensor* out = rcre_tensor_alloc_2d(tape->arena, batch_size, D);
    if (!out) return nullptr;

    size_t* idx_copy = (size_t*)rcre_arena_alloc(tape->arena, batch_size * sizeof(size_t), alignof(size_t));
    if (!idx_copy) return nullptr;
    memcpy(idx_copy, indices, batch_size * sizeof(size_t));

    const float* td = rcre_tensor_f32_data(table);
    float* od = rcre_tensor_f32_data(out);
    for (size_t b = 0; b < batch_size; ++b) {
        memcpy(od + b * D, td + indices[b] * D, D * sizeof(float));
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out = out; node->inputs[0] = table; node->num_inputs = 1;
    node->aux[0] = (size_t)(uintptr_t)idx_copy;
    node->backward = ag_backward_embed_lookup;
    return out;
}

/* ========================================================================= */
/* U-Net Primitives: MaxPool2d, Bilinear Upsample, Crop, Pad, ConvTranspose  */
/* ========================================================================= */

static void ag_backward_maxpool2d(RCRE_TensorNode* node) {
    RCRE_Tensor* out   = node->out;
    RCRE_Tensor* x     = node->inputs[0];
    RCRE_Tensor* idx_t = node->inputs[1];
    if (!x->grad || !idx_t || !idx_t->data) return;

    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Ho = out->shape[2], Wo = out->shape[3];
    size_t HW = H * W;
    size_t HWo = Ho * Wo;
    const uint32_t* argmax = (const uint32_t*)idx_t->data;
    const float* og = out->grad;

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            float* xg_ch = x->grad + (n * C + c) * HW;
            const float* og_ch = og + (n * C + c) * HWo;
            const uint32_t* idx_ch = argmax + (n * C + c) * HWo;
            for (size_t i = 0; i < HWo; ++i) {
                xg_ch[idx_ch[i]] += og_ch[i];
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_maxpool2d(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                     size_t kernel_size, size_t stride) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 4 || kernel_size == 0 || stride == 0) {
        return nullptr;
    }
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    if (H < kernel_size || W < kernel_size) return nullptr;
    size_t Ho = (H - kernel_size) / stride + 1U;
    size_t Wo = (W - kernel_size) / stride + 1U;

    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, N, C, Ho, Wo);
    if (!out) return nullptr;

    RCRE_Tensor* idx_t = (RCRE_Tensor*)rcre_arena_alloc(tape->arena, sizeof(RCRE_Tensor), alignof(RCRE_Tensor));
    if (!idx_t) return nullptr;
    memset(idx_t, 0, sizeof(*idx_t));
    size_t idx_shape[4] = { N, C, Ho, Wo };
    *idx_t = rcre_tensor_create(idx_shape, 4, RCRE_DTYPE_I32, RCRE_LAYOUT_CHW, tape->arena);
    if (!idx_t->data) return nullptr;

    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    uint32_t* argmax = (uint32_t*)idx_t->data;
    size_t HW = H * W;
    size_t HWo = Ho * Wo;

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            const float* x_ch = xd + (n * C + c) * HW;
            float* o_ch = od + (n * C + c) * HWo;
            uint32_t* idx_ch = argmax + (n * C + c) * HWo;
            for (size_t ho = 0; ho < Ho; ++ho) {
                for (size_t wo = 0; wo < Wo; ++wo) {
                    float best = -FLT_MAX;
                    uint32_t best_idx = (uint32_t)((ho * stride) * W + (wo * stride));
                    for (size_t kh = 0; kh < kernel_size; ++kh) {
                        size_t hi = ho * stride + kh;
                        for (size_t kw = 0; kw < kernel_size; ++kw) {
                            size_t wi = wo * stride + kw;
                            uint32_t pos = (uint32_t)(hi * W + wi);
                            float v = x_ch[pos];
                            if (v > best) {
                                best = v;
                                best_idx = pos;
                            }
                        }
                    }
                    o_ch[ho * Wo + wo] = best;
                    idx_ch[ho * Wo + wo] = best_idx;
                }
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out        = out;
    node->inputs[0]  = x;
    node->inputs[1]  = idx_t;
    node->num_inputs = 2;
    node->backward   = ag_backward_maxpool2d;
    return out;
}

static void ag_bilinear_coords(size_t out_idx, size_t in_size, size_t out_size, bool align_corners,
                               size_t* i0, size_t* i1, float* w0, float* w1) {
    if (in_size <= 1) {
        *i0 = 0; *i1 = 0; *w0 = 1.0f; *w1 = 0.0f;
        return;
    }
    float src;
    if (align_corners) {
        src = (out_size > 1) ? ((float)out_idx * (float)(in_size - 1U) / (float)(out_size - 1U)) : 0.0f;
    } else {
        src = ((float)out_idx + 0.5f) * ((float)in_size / (float)out_size) - 0.5f;
    }
    if (src < 0.0f) src = 0.0f;
    float max_src = (float)(in_size - 1U);
    if (src > max_src) src = max_src;
    size_t idx0 = (size_t)floorf(src);
    size_t idx1 = (idx0 + 1U < in_size) ? (idx0 + 1U) : idx0;
    float frac = src - (float)idx0;
    *i0 = idx0; *i1 = idx1;
    *w0 = 1.0f - frac;
    *w1 = frac;
}

static void ag_backward_upsample2d_bilinear(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    bool align_corners = (node->aux[2] != 0);
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Ho = out->shape[2], Wo = out->shape[3];
    size_t HW = H * W, HWo = Ho * Wo;
    const float* og = out->grad;

    for (size_t ho = 0; ho < Ho; ++ho) {
        size_t y0, y1; float wy0, wy1;
        ag_bilinear_coords(ho, H, Ho, align_corners, &y0, &y1, &wy0, &wy1);
        for (size_t wo = 0; wo < Wo; ++wo) {
            size_t x0, x1; float wx0, wx1;
            ag_bilinear_coords(wo, W, Wo, align_corners, &x0, &x1, &wx0, &wx1);
            float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
            size_t opos = ho * Wo + wo;
            for (size_t nc = 0; nc < N * C; ++nc) {
                float g = og[nc * HWo + opos];
                float* xch = x->grad + nc * HW;
                xch[y0 * W + x0] += g * w00;
                xch[y0 * W + x1] += g * w01;
                xch[y1 * W + x0] += g * w10;
                xch[y1 * W + x1] += g * w11;
            }
        }
    }
}

RCRE_Tensor* rcre_autograd_upsample2d_bilinear(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                               size_t scale_h, size_t scale_w, bool align_corners) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 4 || scale_h == 0 || scale_w == 0) {
        return nullptr;
    }
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Ho = H * scale_h, Wo = W * scale_w;
    size_t HW = H * W, HWo = Ho * Wo;

    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, N, C, Ho, Wo);
    if (!out) return nullptr;

    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);

    for (size_t ho = 0; ho < Ho; ++ho) {
        size_t y0, y1; float wy0, wy1;
        ag_bilinear_coords(ho, H, Ho, align_corners, &y0, &y1, &wy0, &wy1);
        for (size_t wo = 0; wo < Wo; ++wo) {
            size_t x0, x1; float wx0, wx1;
            ag_bilinear_coords(wo, W, Wo, align_corners, &x0, &x1, &wx0, &wx1);
            float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
            size_t opos = ho * Wo + wo;
            for (size_t nc = 0; nc < N * C; ++nc) {
                const float* xch = xd + nc * HW;
                od[nc * HWo + opos] = xch[y0 * W + x0] * w00 + xch[y0 * W + x1] * w01 +
                                      xch[y1 * W + x0] * w10 + xch[y1 * W + x1] * w11;
            }
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out        = out;
    node->inputs[0]  = x;
    node->num_inputs = 1;
    node->aux[0]     = scale_h;
    node->aux[1]     = scale_w;
    node->aux[2]     = align_corners ? 1U : 0U;
    node->backward   = ag_backward_upsample2d_bilinear;
    return out;
}

static void ag_backward_center_crop_4d(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    size_t y_off = node->aux[0];
    size_t x_off = node->aux[1];
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Ho = out->shape[2], Wo = out->shape[3];
    const float* og = out->grad;

    for (size_t nc = 0; nc < N * C; ++nc) {
        float* xch = x->grad + nc * H * W;
        const float* och = og + nc * Ho * Wo;
        for (size_t y = 0; y < Ho; ++y) {
            float* dst = xch + (y + y_off) * W + x_off;
            const float* src = och + y * Wo;
            for (size_t j = 0; j < Wo; ++j) dst[j] += src[j];
        }
    }
}

RCRE_Tensor* rcre_autograd_center_crop_4d(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                          size_t target_h, size_t target_w) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 4 ||
        target_h == 0 || target_w == 0 ||
        target_h > x->shape[2] || target_w > x->shape[3]) {
        return nullptr;
    }
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t y_off = (H - target_h) / 2U;
    size_t x_off = (W - target_w) / 2U;

    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, N, C, target_h, target_w);
    if (!out) return nullptr;

    const float* xd = rcre_tensor_f32_data(x);
    float* od = rcre_tensor_f32_data(out);
    for (size_t nc = 0; nc < N * C; ++nc) {
        const float* xch = xd + nc * H * W;
        float* och = od + nc * target_h * target_w;
        for (size_t y = 0; y < target_h; ++y) {
            memcpy(och + y * target_w, xch + (y + y_off) * W + x_off, target_w * sizeof(float));
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out        = out;
    node->inputs[0]  = x;
    node->num_inputs = 1;
    node->aux[0]     = y_off;
    node->aux[1]     = x_off;
    node->backward   = ag_backward_center_crop_4d;
    return out;
}

static void ag_backward_pad_4d(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    if (!x->grad) return;
    size_t pad_top  = node->aux[0];
    size_t pad_left = node->aux[2];
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Ho = out->shape[2], Wo = out->shape[3];
    const float* og = out->grad;

    for (size_t nc = 0; nc < N * C; ++nc) {
        float* xch = x->grad + nc * H * W;
        const float* och = og + nc * Ho * Wo;
        for (size_t y = 0; y < H; ++y) {
            const float* src = och + (y + pad_top) * Wo + pad_left;
            float* dst = xch + y * W;
            for (size_t j = 0; j < W; ++j) dst[j] += src[j];
        }
    }
}

RCRE_Tensor* rcre_autograd_pad_4d(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                  size_t pad_top, size_t pad_bottom,
                                  size_t pad_left, size_t pad_right, float value) {
    if (!tape || !ag_is_f32_contig(x) || x->ndim != 4) return nullptr;
    size_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Ho = H + pad_top + pad_bottom;
    size_t Wo = W + pad_left + pad_right;

    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, N, C, Ho, Wo);
    if (!out) return nullptr;

    float* od = rcre_tensor_f32_data(out);
    if (value != 0.0f) {
        for (size_t i = 0; i < out->numel; ++i) od[i] = value;
    }

    const float* xd = rcre_tensor_f32_data(x);
    for (size_t nc = 0; nc < N * C; ++nc) {
        const float* xch = xd + nc * H * W;
        float* och = od + nc * Ho * Wo;
        for (size_t y = 0; y < H; ++y) {
            memcpy(och + (y + pad_top) * Wo + pad_left, xch + y * W, W * sizeof(float));
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out        = out;
    node->inputs[0]  = x;
    node->num_inputs = 1;
    node->aux[0]     = pad_top;
    node->aux[1]     = pad_bottom;
    node->aux[2]     = pad_left;
    node->aux[3]     = pad_right;
    node->backward   = ag_backward_pad_4d;
    return out;
}

static void ag_conv_transpose2d_scalar_fwd(const float* xd, const float* wd, float* od,
                                           size_t N, size_t C_in, size_t H, size_t W,
                                           size_t C_out, size_t kH, size_t kW,
                                           size_t stride, size_t padding, size_t H_out, size_t W_out) {
    memset(od, 0, N * C_out * H_out * W_out * sizeof(float));
    for (size_t n = 0; n < N; ++n) {
        for (size_t ci = 0; ci < C_in; ++ci) {
            for (size_t hi = 0; hi < H; ++hi) {
                for (size_t wi = 0; wi < W; ++wi) {
                    float xv = xd[((n * C_in + ci) * H + hi) * W + wi];
                    if (xv == 0.0f) continue;
                    for (size_t co = 0; co < C_out; ++co) {
                        for (size_t kh = 0; kh < kH; ++kh) {
                            ptrdiff_t ho = (ptrdiff_t)(hi * stride + kh) - (ptrdiff_t)padding;
                            if (ho < 0 || ho >= (ptrdiff_t)H_out) continue;
                            for (size_t kw = 0; kw < kW; ++kw) {
                                ptrdiff_t wo = (ptrdiff_t)(wi * stride + kw) - (ptrdiff_t)padding;
                                if (wo < 0 || wo >= (ptrdiff_t)W_out) continue;
                                od[((n * C_out + co) * H_out + (size_t)ho) * W_out + (size_t)wo] +=
                                    xv * wd[((ci * C_out + co) * kH + kh) * kW + kw];
                            }
                        }
                    }
                }
            }
        }
    }
}

static void ag_conv_transpose2d_scalar_bwd(const float* xd, const float* wd, const float* og,
                                           float* xg, float* wg,
                                           size_t N, size_t C_in, size_t H, size_t W,
                                           size_t C_out, size_t kH, size_t kW,
                                           size_t stride, size_t padding, size_t H_out, size_t W_out) {
    for (size_t n = 0; n < N; ++n) {
        for (size_t ci = 0; ci < C_in; ++ci) {
            for (size_t hi = 0; hi < H; ++hi) {
                for (size_t wi = 0; wi < W; ++wi) {
                    size_t x_idx = ((n * C_in + ci) * H + hi) * W + wi;
                    float xv = xd[x_idx];
                    float gsum = 0.0f;
                    for (size_t co = 0; co < C_out; ++co) {
                        for (size_t kh = 0; kh < kH; ++kh) {
                            ptrdiff_t ho = (ptrdiff_t)(hi * stride + kh) - (ptrdiff_t)padding;
                            if (ho < 0 || ho >= (ptrdiff_t)H_out) continue;
                            for (size_t kw = 0; kw < kW; ++kw) {
                                ptrdiff_t wo = (ptrdiff_t)(wi * stride + kw) - (ptrdiff_t)padding;
                                if (wo < 0 || wo >= (ptrdiff_t)W_out) continue;
                                float g = og[((n * C_out + co) * H_out + (size_t)ho) * W_out + (size_t)wo];
                                size_t w_idx = ((ci * C_out + co) * kH + kh) * kW + kw;
                                if (xg) gsum += g * wd[w_idx];
                                if (wg) wg[w_idx] += g * xv;
                            }
                        }
                    }
                    if (xg) xg[x_idx] += gsum;
                }
            }
        }
    }
}

static void ag_backward_conv_transpose2d(RCRE_TensorNode* node) {
    RCRE_Tensor* out = node->out;
    RCRE_Tensor* x   = node->inputs[0];
    RCRE_Tensor* w   = node->inputs[1];
    if (!x->grad && !w->grad) return;

    size_t stride  = node->aux[0];
    size_t padding = node->aux[1];
    size_t N = x->shape[0], C_in = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t C_out = w->shape[1], kH = w->shape[2], kW = w->shape[3];
    size_t H_out = out->shape[2], W_out = out->shape[3];
    size_t HW = H * W, HW_out = H_out * W_out;
    size_t K = C_out * kH * kW;

    const float* xd = rcre_tensor_f32_data(x);
    const float* wd = rcre_tensor_f32_data(w);
    const float* og = out->grad;

    RCRE_Arena* scratch = g_ag_backward_arena;
    size_t chunk_h = ag_choose_conv_chunk_h(scratch, C_in, K, H, W, false, false);
    if (chunk_h < H) chunk_h = 0; /* Full-plane col needed for clean GEMM duality; fallback if tight */
    if (chunk_h == 0) {
        ag_conv_transpose2d_scalar_bwd(xd, wd, og, x->grad, w->grad,
                                       N, C_in, H, W, C_out, kH, kW, stride, padding, H_out, W_out);
        return;
    }

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    float* dcol = (float*)rcre_arena_alloc(scratch, K * HW * sizeof(float), 64);
    if (!dcol) {
        rcre_arena_temp_end(tmp);
        ag_conv_transpose2d_scalar_bwd(xd, wd, og, x->grad, w->grad,
                                       N, C_in, H, W, C_out, kH, kW, stride, padding, H_out, W_out);
        return;
    }

    for (size_t n = 0; n < N; ++n) {
        const float* x_n  = xd + n * C_in * HW;
        const float* og_n = og + n * C_out * HW_out;
        ag_im2col_strip(og_n, C_out, H_out, W_out, kH, kW, stride, padding, 0, H, W, dcol);
        if (x->grad) {
            float* xg_n = x->grad + n * C_in * HW;
            ag_gemm_f32(false, false, C_in, HW, K, 1.0f,
                        wd, K, dcol, HW, 1.0f, xg_n, HW, scratch);
        }
        if (w->grad) {
            ag_gemm_f32(false, true, C_in, K, HW, 1.0f,
                        x_n, HW, dcol, HW, 1.0f, w->grad, K, scratch);
        }
    }
    rcre_arena_temp_end(tmp);
}

/* Weight layout follows standard ONNX convention: [C_in, C_out, kH, kW] */
RCRE_Tensor* rcre_autograd_conv_transpose2d(RCRE_TensorTape* tape, RCRE_Tensor* x,
                                            RCRE_Tensor* weight, size_t stride,
                                            size_t padding, size_t output_padding) {
    if (!tape || !ag_is_f32_contig(x) || !ag_is_f32_contig(weight) ||
        x->ndim != 4 || weight->ndim != 4 || stride == 0 ||
        x->shape[1] != weight->shape[0]) {
        return nullptr;
    }
    size_t N = x->shape[0], C_in = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t C_out = weight->shape[1], kH = weight->shape[2], kW = weight->shape[3];
    ptrdiff_t ho_s = (ptrdiff_t)((H - 1U) * stride + kH + output_padding) - (ptrdiff_t)(2U * padding);
    ptrdiff_t wo_s = (ptrdiff_t)((W - 1U) * stride + kW + output_padding) - (ptrdiff_t)(2U * padding);
    if (ho_s <= 0 || wo_s <= 0) return nullptr;
    size_t H_out = (size_t)ho_s;
    size_t W_out = (size_t)wo_s;
    size_t HW = H * W, HW_out = H_out * W_out;
    size_t K = C_out * kH * kW;

    RCRE_Tensor* out = rcre_tensor_alloc_4d(tape->arena, N, C_out, H_out, W_out);
    if (!out) return nullptr;

    const float* xd = rcre_tensor_f32_data(x);
    const float* wd = rcre_tensor_f32_data(weight);
    float* od = rcre_tensor_f32_data(out);

    size_t chunk_h = ag_choose_conv_chunk_h(tape->arena, C_in, K, H, W, false, false);
    if (chunk_h < H) chunk_h = 0;
    if (chunk_h == 0) {
        ag_conv_transpose2d_scalar_fwd(xd, wd, od, N, C_in, H, W, C_out, kH, kW, stride, padding, H_out, W_out);
    } else {
        RCRE_ArenaTemp tmp = rcre_arena_temp_begin(tape->arena);
        float* col = (float*)rcre_arena_alloc(tape->arena, K * HW * sizeof(float), 64);
        if (!col) {
            rcre_arena_temp_end(tmp);
            ag_conv_transpose2d_scalar_fwd(xd, wd, od, N, C_in, H, W, C_out, kH, kW, stride, padding, H_out, W_out);
        } else {
            memset(od, 0, N * C_out * HW_out * sizeof(float));
            for (size_t n = 0; n < N; ++n) {
                ag_gemm_f32(true, false, K, HW, C_in, 1.0f,
                            wd, K, xd + n * C_in * HW, HW,
                            0.0f, col, HW, tape->arena);
                ag_col2im_strip_add(col, C_out, H_out, W_out, kH, kW, stride, padding, 0, H, W,
                                    od + n * C_out * HW_out);
            }
            rcre_arena_temp_end(tmp);
        }
    }

    RCRE_TensorNode* node = tape_push_node(tape);
    if (!node) return out;
    node->out        = out;
    node->inputs[0]  = x;
    node->inputs[1]  = weight;
    node->num_inputs = 2;
    node->aux[0]     = stride;
    node->aux[1]     = padding;
    node->aux[2]     = output_padding;
    node->backward   = ag_backward_conv_transpose2d;
    return out;
}
