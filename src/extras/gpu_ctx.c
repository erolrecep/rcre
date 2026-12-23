/* RCRE H6 — GPU bridge: context plumbing, async batch queue + CPU backend
 *
 * The context vtable isolates every backend (cuda/metal/cpu) behind one
 * C ABI (include/extras/rcre_gpu.h). This file is ALWAYS compiled:
 *
 *   - it owns the backend registry (backends self-register from a C
 *     constructor — the H5 hook lesson: no weak symbols, and the Makefile
 *     links the backend objects explicitly so their constructors run);
 *   - it provides reusable host-convenience staging buffers (zero per-op
 *     alloc/free churn) and explicit async command batching (RCRE_GpuBatch);
 *   - it implements the "cpu" backend: the conformance oracle. Its ops
 *     delegate to the SAME core/HAL functions the CPU solver paths use
 *     (rcre_linalg_gemm_*, rcre_spmv_*, rcre_linalg_axpy_*,
 *     rcre_linalg_dot_*, rcre_rng_philox4x32_fill), so CPU-backend
 *     results are BIT-IDENTICAL to the CPU reference by construction.
 *
 * Zero-dependency: no vendor headers here.
 */
#include "extras/rcre_gpu.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* vtable + registry                                                         */
/* ========================================================================= */

#define RCRE_GPU_MAX_BACKENDS 8
static RCRE_GpuBackend* g_backends[RCRE_GPU_MAX_BACKENDS];
static int g_nbackends = 0;

static RCRE_GpuBackend* gpu_ctx_backend_find(const char* name) {
    for (int i = 0; i < g_nbackends; ++i)
        if (strcmp(g_backends[i]->name, name) == 0) return g_backends[i];
    return NULL;
}

void rcre_gpu_register_backend(const char* name, RCRE_GpuBackend* be) {
    (void)name;
    if (g_nbackends < RCRE_GPU_MAX_BACKENDS && !gpu_ctx_backend_find(be->name))
        g_backends[g_nbackends++] = be;
}

/* ========================================================================= */
/* context API                                                               */
/* ========================================================================= */

int rcre_gpu_backend_available(const char* backend) {
    if (!backend) return 0;
    RCRE_GpuBackend* be = gpu_ctx_backend_find(backend);
    return (be && be->available()) ? 1 : 0;
}

RCRE_GpuCtx* rcre_gpu_open_named(const char* backend) {
    if (!backend) return NULL;
    RCRE_GpuBackend* be = gpu_ctx_backend_find(backend);
    if (!be || !be->available()) return NULL;
    RCRE_GpuCtx* ctx = (RCRE_GpuCtx*)calloc(1, sizeof(RCRE_GpuCtx));
    if (!ctx) return NULL;
    ctx->be = be;
    if (be->open_ctx) {
        if (be->open_ctx(ctx) != RCRE_OK) {
            free(ctx);
            return NULL;
        }
    }
    return ctx;
}

RCRE_GpuCtx* rcre_gpu_open(void) {
    static const char* order[2] = { "cuda", "metal" };
    for (int i = 0; i < 2; ++i) {
        RCRE_GpuCtx* c = rcre_gpu_open_named(order[i]);
        if (c) return c;
    }
    return rcre_gpu_open_named("cpu");
}

void rcre_gpu_close(RCRE_GpuCtx* ctx) {
    if (!ctx) return;
    for (int i = 0; i < 3; ++i) {
        if (ctx->host_scratch[i]) {
            rcre_gpu_free(ctx->host_scratch[i]);
            ctx->host_scratch[i] = NULL;
        }
    }
    if (ctx->be && ctx->be->close_ctx) {
        ctx->be->close_ctx(ctx);
    }
    free(ctx);
}

const char* rcre_gpu_backend_name(const RCRE_GpuCtx* ctx) {
    return ctx ? ctx->be->name : "none";
}

const char* rcre_gpu_device_desc(const RCRE_GpuCtx* ctx) {
    return (ctx && ctx->be->device_desc) ? ctx->be->device_desc() : "no device";
}

/* ========================================================================= */
/* buffer API (dispatch)                                                     */
/* ========================================================================= */

RCRE_GpuBuf* rcre_gpu_alloc(RCRE_GpuCtx* ctx, size_t bytes) {
    if (!ctx) return NULL;
    RCRE_GpuBuf* b = (RCRE_GpuBuf*)calloc(1, sizeof(RCRE_GpuBuf));
    if (!b) return NULL;
    b->ctx = ctx;
    b->bytes = bytes;
    b->native = ctx->be->alloc(ctx, bytes);
    if (!b->native) {
        free(b);
        return NULL;
    }
    return b;
}

void rcre_gpu_free(RCRE_GpuBuf* buf) {
    if (!buf) return;
    if (buf->native) buf->ctx->be->free_buf(buf);
    free(buf);
}

size_t rcre_gpu_bytes(const RCRE_GpuBuf* buf) {
    return buf ? buf->bytes : 0;
}

int rcre_gpu_h2d(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, const void* src, size_t bytes) {
    if (!ctx || !dst || (src && !dst->native)) return RCRE_ERR_INVALID_ARG;
    if (bytes > dst->bytes) return RCRE_ERR_INVALID_ARG;
    return ctx->be->h2d(ctx, dst, src, bytes);
}

int rcre_gpu_d2h(RCRE_GpuCtx* ctx, void* dst, RCRE_GpuBuf* src, size_t bytes) {
    if (!ctx || !src || !dst) return RCRE_ERR_INVALID_ARG;
    if (bytes > src->bytes) return RCRE_ERR_INVALID_ARG;
    return ctx->be->d2h(ctx, dst, src, bytes);
}

int rcre_gpu_h2d_async(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, const void* src, size_t bytes) {
    if (!ctx || !dst || (src && !dst->native)) return RCRE_ERR_INVALID_ARG;
    if (bytes > dst->bytes) return RCRE_ERR_INVALID_ARG;
    if (ctx->be->h2d_async) return ctx->be->h2d_async(ctx, dst, src, bytes);
    return ctx->be->h2d(ctx, dst, src, bytes);
}

int rcre_gpu_d2h_async(RCRE_GpuCtx* ctx, void* dst, RCRE_GpuBuf* src, size_t bytes) {
    if (!ctx || !src || !dst) return RCRE_ERR_INVALID_ARG;
    if (bytes > src->bytes) return RCRE_ERR_INVALID_ARG;
    if (ctx->be->d2h_async) return ctx->be->d2h_async(ctx, dst, src, bytes);
    return ctx->be->d2h(ctx, dst, src, bytes);
}

int rcre_gpu_d2d(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, RCRE_GpuBuf* src, size_t bytes) {
    if (!ctx || !dst || !src || dst->ctx != ctx || src->ctx != ctx)
        return RCRE_ERR_INVALID_ARG;
    if (bytes > dst->bytes || bytes > src->bytes) return RCRE_ERR_INVALID_ARG;
    if (!ctx->be->d2d) return RCRE_ERR_INVALID_ARG;
    return ctx->be->d2d(ctx, dst, src, bytes);
}

int rcre_gpu_synchronize(RCRE_GpuCtx* ctx) {
    if (!ctx) return RCRE_ERR_INVALID_ARG;
    return ctx->be->sync(ctx);
}

/* buffer sanity: b must exist, belong to ctx, and hold at least count*es */
static int gpu_ctx_buf_ok(const RCRE_GpuCtx* ctx, const RCRE_GpuBuf* b,
                          size_t count, size_t es) {
    if (!b || b->ctx != ctx) return 0;
    return b->bytes >= count * es;
}

static RCRE_GpuBuf* gpu_ctx_ensure_scratch(RCRE_GpuCtx* ctx, int slot, size_t bytes) {
    if (slot < 0 || slot >= 3) return NULL;
    RCRE_GpuBuf* cur = ctx->host_scratch[slot];
    if (cur && cur->bytes >= bytes) return cur;
    if (cur) {
        rcre_gpu_free(cur);
        ctx->host_scratch[slot] = NULL;
    }
    cur = rcre_gpu_alloc(ctx, bytes);
    ctx->host_scratch[slot] = cur;
    return cur;
}

/* ========================================================================= */
/* op dispatch (gemm/spmv/axpy/dot/xpby/mul/cg_update/philox)                */
/* ========================================================================= */

int rcre_gpu_gemm_f32_ctx(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                          float alpha, RCRE_GpuBuf* A, size_t lda,
                          RCRE_GpuBuf* B, size_t ldb, float beta,
                          RCRE_GpuBuf* C, size_t ldc) {
    if (!ctx || !A || !B || !C || m == 0 || n == 0 || k == 0)
        return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, A, m * k, 4) || !gpu_ctx_buf_ok(ctx, B, k * n, 4) ||
        !gpu_ctx_buf_ok(ctx, C, m * n, 4))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->gemm_f32(ctx, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

int rcre_gpu_gemm_f64_ctx(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                          double alpha, RCRE_GpuBuf* A, size_t lda,
                          RCRE_GpuBuf* B, size_t ldb, double beta,
                          RCRE_GpuBuf* C, size_t ldc) {
    if (!ctx || !A || !B || !C || m == 0 || n == 0 || k == 0)
        return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, A, m * k, 8) || !gpu_ctx_buf_ok(ctx, B, k * n, 8) ||
        !gpu_ctx_buf_ok(ctx, C, m * n, 8))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->gemm_f64(ctx, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

int rcre_gpu_spmv_f32_ctx(RCRE_GpuCtx* ctx, size_t rows, RCRE_GpuBuf* rp,
                          RCRE_GpuBuf* ci, RCRE_GpuBuf* val,
                          RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!ctx || !rp || !ci || !val || !x || !y) return RCRE_ERR_INVALID_ARG;
    size_t nnz = val->bytes / 4;
    if (!gpu_ctx_buf_ok(ctx, rp, rows + 1, sizeof(size_t)) ||
        !gpu_ctx_buf_ok(ctx, ci, nnz, sizeof(size_t)) ||
        !gpu_ctx_buf_ok(ctx, x, rows, 4) ||
        !gpu_ctx_buf_ok(ctx, y, rows, 4))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->spmv_f32(ctx, rows, rp, ci, val, x, y);
}

int rcre_gpu_spmv_f64_ctx(RCRE_GpuCtx* ctx, size_t rows, RCRE_GpuBuf* rp,
                          RCRE_GpuBuf* ci, RCRE_GpuBuf* val,
                          RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!ctx || !rp || !ci || !val || !x || !y) return RCRE_ERR_INVALID_ARG;
    size_t nnz = val->bytes / 8;
    if (!gpu_ctx_buf_ok(ctx, rp, rows + 1, sizeof(size_t)) ||
        !gpu_ctx_buf_ok(ctx, ci, nnz, sizeof(size_t)) ||
        !gpu_ctx_buf_ok(ctx, x, rows, 8) ||
        !gpu_ctx_buf_ok(ctx, y, rows, 8))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->spmv_f64(ctx, rows, rp, ci, val, x, y);
}

int rcre_gpu_axpy_f32_ctx(RCRE_GpuCtx* ctx, size_t n, float a,
                          RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!ctx || !x || !y) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, x, n, 4) || !gpu_ctx_buf_ok(ctx, y, n, 4))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->axpy_f32(ctx, n, a, x, y);
}

int rcre_gpu_axpy_f64_ctx(RCRE_GpuCtx* ctx, size_t n, double a,
                          RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!ctx || !x || !y) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, x, n, 8) || !gpu_ctx_buf_ok(ctx, y, n, 8))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->axpy_f64(ctx, n, a, x, y);
}

int rcre_gpu_dot_f32_ctx(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* x,
                         RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    if (!ctx || !x || !y || !out) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, x, n, 4) || !gpu_ctx_buf_ok(ctx, y, n, 4) ||
        !gpu_ctx_buf_ok(ctx, out, 1, 4))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->dot_f32(ctx, n, x, y, out);
}

int rcre_gpu_dot_f64_ctx(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* x,
                         RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    if (!ctx || !x || !y || !out) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, x, n, 8) || !gpu_ctx_buf_ok(ctx, y, n, 8) ||
        !gpu_ctx_buf_ok(ctx, out, 1, 8))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->dot_f64(ctx, n, x, y, out);
}

int rcre_gpu_xpby_f64_ctx(RCRE_GpuCtx* ctx, size_t n, double b,
                          RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!ctx || !x || !y || !ctx->be->xpby_f64) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, x, n, 8) || !gpu_ctx_buf_ok(ctx, y, n, 8))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->xpby_f64(ctx, n, b, x, y);
}

int rcre_gpu_mul_f64_ctx(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* a,
                         RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!ctx || !a || !x || !y || !ctx->be->mul_f64) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, a, n, 8) || !gpu_ctx_buf_ok(ctx, x, n, 8) ||
        !gpu_ctx_buf_ok(ctx, y, n, 8))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->mul_f64(ctx, n, a, x, y);
}

int rcre_gpu_cg_update_xr_f64_ctx(RCRE_GpuCtx* ctx, size_t n,
                                  RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_den,
                                  RCRE_GpuBuf* p, RCRE_GpuBuf* w,
                                  RCRE_GpuBuf* x, RCRE_GpuBuf* r) {
    if (!ctx || !ctx->be->cg_update_xr_f64) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, d_gam, 1, 8) || !gpu_ctx_buf_ok(ctx, d_den, 1, 8) ||
        !gpu_ctx_buf_ok(ctx, p, n, 8) || !gpu_ctx_buf_ok(ctx, w, n, 8) ||
        !gpu_ctx_buf_ok(ctx, x, n, 8) || !gpu_ctx_buf_ok(ctx, r, n, 8))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->cg_update_xr_f64(ctx, n, d_gam, d_den, p, w, x, r);
}

int rcre_gpu_cg_update_p_f64_ctx(RCRE_GpuCtx* ctx, size_t n,
                                 RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_gam_new,
                                 RCRE_GpuBuf* z, RCRE_GpuBuf* p) {
    if (!ctx || !ctx->be->cg_update_p_f64) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, d_gam, 1, 8) || !gpu_ctx_buf_ok(ctx, d_gam_new, 1, 8) ||
        !gpu_ctx_buf_ok(ctx, z, n, 8) || !gpu_ctx_buf_ok(ctx, p, n, 8))
        return RCRE_ERR_INVALID_ARG;
    return ctx->be->cg_update_p_f64(ctx, n, d_gam, d_gam_new, z, p);
}

int rcre_gpu_philox4x32_fill(RCRE_GpuCtx* ctx, size_t n, uint64_t counter0,
                             uint64_t key, RCRE_GpuBuf* out) {
    if (!ctx || !out) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(ctx, out, n, 4)) return RCRE_ERR_INVALID_ARG;
    return ctx->be->philox_fill(ctx, n, counter0, key, out);
}

/* ========================================================================= */
/* explicit async command batch                                              */
/* ========================================================================= */

typedef enum {
    GPU_CMD_H2D = 1,
    GPU_CMD_D2H,
    GPU_CMD_D2D,
    GPU_CMD_GEMM_F32,
    GPU_CMD_GEMM_F64,
    GPU_CMD_SPMV_F32,
    GPU_CMD_SPMV_F64,
    GPU_CMD_AXPY_F32,
    GPU_CMD_AXPY_F64,
    GPU_CMD_DOT_F32,
    GPU_CMD_DOT_F64,
    GPU_CMD_XPBY_F64,
    GPU_CMD_MUL_F64,
    GPU_CMD_CG_UPDATE_XR_F64,
    GPU_CMD_CG_UPDATE_P_F64,
    GPU_CMD_PHILOX
} RCRE_GpuCmdOp;

typedef struct {
    RCRE_GpuCmdOp op;
    size_t a, b, c, lda, ldb, ldc;
    double dscalar1, dscalar2;
    float  fscalar1, fscalar2;
    uint64_t u1, u2;
    const void* src_ptr;
    void* dst_ptr;
    RCRE_GpuBuf* bufs[6];
} RCRE_GpuCmd;

struct RCRE_GpuBatch {
    RCRE_GpuCtx* ctx;
    RCRE_GpuCmd* cmds;
    size_t count;
    size_t cap;
    void* ev;
    int submitted;
};

static int gpu_batch_push(RCRE_GpuBatch* batch, const RCRE_GpuCmd* cmd) {
    if (!batch || !batch->ctx) return RCRE_ERR_INVALID_ARG;
    if (batch->count == batch->cap) {
        size_t ncap = batch->cap ? batch->cap * 2 : 32;
        RCRE_GpuCmd* nc = (RCRE_GpuCmd*)realloc(batch->cmds, ncap * sizeof(RCRE_GpuCmd));
        if (!nc) return RCRE_ERR_OUT_OF_MEMORY;
        batch->cmds = nc;
        batch->cap = ncap;
    }
    batch->cmds[batch->count++] = *cmd;
    return RCRE_OK;
}

RCRE_GpuBatch* rcre_gpu_batch_begin(RCRE_GpuCtx* ctx) {
    if (!ctx) return NULL;
    RCRE_GpuBatch* b = (RCRE_GpuBatch*)calloc(1, sizeof(RCRE_GpuBatch));
    if (!b) return NULL;
    b->ctx = ctx;
    if (ctx->be->event_create) {
        b->ev = ctx->be->event_create(ctx);
    }
    return b;
}

void rcre_gpu_batch_reset(RCRE_GpuBatch* batch) {
    if (!batch) return;
    batch->count = 0;
    batch->submitted = 0;
}

size_t rcre_gpu_batch_len(const RCRE_GpuBatch* batch) {
    return batch ? batch->count : 0;
}

void rcre_gpu_batch_end(RCRE_GpuBatch* batch) {
    if (!batch) return;
    if (batch->ev && batch->ctx && batch->ctx->be->event_destroy) {
        batch->ctx->be->event_destroy(batch->ctx, batch->ev);
    }
    free(batch->cmds);
    free(batch);
}

int rcre_gpu_batch_h2d(RCRE_GpuBatch* batch, RCRE_GpuBuf* dst,
                       const void* src, size_t bytes) {
    if (!batch || !dst || dst->ctx != batch->ctx || bytes > dst->bytes)
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_H2D;
    cmd.a = bytes;
    cmd.bufs[0] = dst;
    cmd.src_ptr = src;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_d2h(RCRE_GpuBatch* batch, void* dst,
                       RCRE_GpuBuf* src, size_t bytes) {
    if (!batch || !dst || !src || src->ctx != batch->ctx || bytes > src->bytes)
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_D2H;
    cmd.a = bytes;
    cmd.bufs[0] = src;
    cmd.dst_ptr = dst;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_d2d(RCRE_GpuBatch* batch, RCRE_GpuBuf* dst,
                       RCRE_GpuBuf* src, size_t bytes) {
    if (!batch || !dst || !src || dst->ctx != batch->ctx || src->ctx != batch->ctx)
        return RCRE_ERR_INVALID_ARG;
    if (bytes > dst->bytes || bytes > src->bytes) return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_D2D;
    cmd.a = bytes;
    cmd.bufs[0] = dst;
    cmd.bufs[1] = src;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_gemm_f32(RCRE_GpuBatch* batch, size_t m, size_t n, size_t k,
                            float alpha, RCRE_GpuBuf* A, size_t lda,
                            RCRE_GpuBuf* B, size_t ldb, float beta,
                            RCRE_GpuBuf* C, size_t ldc) {
    if (!batch || m == 0 || n == 0 || k == 0) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(batch->ctx, A, m * k, 4) ||
        !gpu_ctx_buf_ok(batch->ctx, B, k * n, 4) ||
        !gpu_ctx_buf_ok(batch->ctx, C, m * n, 4))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_GEMM_F32;
    cmd.a = m; cmd.b = n; cmd.c = k;
    cmd.lda = lda; cmd.ldb = ldb; cmd.ldc = ldc;
    cmd.fscalar1 = alpha; cmd.fscalar2 = beta;
    cmd.bufs[0] = A; cmd.bufs[1] = B; cmd.bufs[2] = C;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_gemm_f64(RCRE_GpuBatch* batch, size_t m, size_t n, size_t k,
                            double alpha, RCRE_GpuBuf* A, size_t lda,
                            RCRE_GpuBuf* B, size_t ldb, double beta,
                            RCRE_GpuBuf* C, size_t ldc) {
    if (!batch || m == 0 || n == 0 || k == 0) return RCRE_ERR_INVALID_ARG;
    if (!gpu_ctx_buf_ok(batch->ctx, A, m * k, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, B, k * n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, C, m * n, 8))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_GEMM_F64;
    cmd.a = m; cmd.b = n; cmd.c = k;
    cmd.lda = lda; cmd.ldb = ldb; cmd.ldc = ldc;
    cmd.dscalar1 = alpha; cmd.dscalar2 = beta;
    cmd.bufs[0] = A; cmd.bufs[1] = B; cmd.bufs[2] = C;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_spmv_f32(RCRE_GpuBatch* batch, size_t rows,
                            RCRE_GpuBuf* rp, RCRE_GpuBuf* ci,
                            RCRE_GpuBuf* val, RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!batch || !rp || !ci || !val || !x || !y) return RCRE_ERR_INVALID_ARG;
    size_t nnz = val->bytes / 4;
    if (!gpu_ctx_buf_ok(batch->ctx, rp, rows + 1, sizeof(size_t)) ||
        !gpu_ctx_buf_ok(batch->ctx, ci, nnz, sizeof(size_t)) ||
        !gpu_ctx_buf_ok(batch->ctx, x, rows, 4) ||
        !gpu_ctx_buf_ok(batch->ctx, y, rows, 4))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_SPMV_F32;
    cmd.a = rows;
    cmd.bufs[0] = rp; cmd.bufs[1] = ci; cmd.bufs[2] = val;
    cmd.bufs[3] = x; cmd.bufs[4] = y;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_spmv_f64(RCRE_GpuBatch* batch, size_t rows,
                            RCRE_GpuBuf* rp, RCRE_GpuBuf* ci,
                            RCRE_GpuBuf* val, RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!batch || !rp || !ci || !val || !x || !y) return RCRE_ERR_INVALID_ARG;
    size_t nnz = val->bytes / 8;
    if (!gpu_ctx_buf_ok(batch->ctx, rp, rows + 1, sizeof(size_t)) ||
        !gpu_ctx_buf_ok(batch->ctx, ci, nnz, sizeof(size_t)) ||
        !gpu_ctx_buf_ok(batch->ctx, x, rows, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, y, rows, 8))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_SPMV_F64;
    cmd.a = rows;
    cmd.bufs[0] = rp; cmd.bufs[1] = ci; cmd.bufs[2] = val;
    cmd.bufs[3] = x; cmd.bufs[4] = y;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_axpy_f32(RCRE_GpuBatch* batch, size_t n, float a,
                            RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!batch || !gpu_ctx_buf_ok(batch->ctx, x, n, 4) ||
        !gpu_ctx_buf_ok(batch->ctx, y, n, 4))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_AXPY_F32;
    cmd.a = n; cmd.fscalar1 = a;
    cmd.bufs[0] = x; cmd.bufs[1] = y;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_axpy_f64(RCRE_GpuBatch* batch, size_t n, double a,
                            RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!batch || !gpu_ctx_buf_ok(batch->ctx, x, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, y, n, 8))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_AXPY_F64;
    cmd.a = n; cmd.dscalar1 = a;
    cmd.bufs[0] = x; cmd.bufs[1] = y;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_dot_f32(RCRE_GpuBatch* batch, size_t n,
                           RCRE_GpuBuf* x, RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    if (!batch || !gpu_ctx_buf_ok(batch->ctx, x, n, 4) ||
        !gpu_ctx_buf_ok(batch->ctx, y, n, 4) ||
        !gpu_ctx_buf_ok(batch->ctx, out, 1, 4))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_DOT_F32;
    cmd.a = n;
    cmd.bufs[0] = x; cmd.bufs[1] = y; cmd.bufs[2] = out;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_dot_f64(RCRE_GpuBatch* batch, size_t n,
                           RCRE_GpuBuf* x, RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    if (!batch || !gpu_ctx_buf_ok(batch->ctx, x, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, y, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, out, 1, 8))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_DOT_F64;
    cmd.a = n;
    cmd.bufs[0] = x; cmd.bufs[1] = y; cmd.bufs[2] = out;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_xpby_f64(RCRE_GpuBatch* batch, size_t n, double b,
                            RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!batch || !batch->ctx->be->xpby_f64 ||
        !gpu_ctx_buf_ok(batch->ctx, x, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, y, n, 8))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_XPBY_F64;
    cmd.a = n; cmd.dscalar1 = b;
    cmd.bufs[0] = x; cmd.bufs[1] = y;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_mul_f64(RCRE_GpuBatch* batch, size_t n,
                           RCRE_GpuBuf* a, RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (!batch || !batch->ctx->be->mul_f64 ||
        !gpu_ctx_buf_ok(batch->ctx, a, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, x, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, y, n, 8))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_MUL_F64;
    cmd.a = n;
    cmd.bufs[0] = a; cmd.bufs[1] = x; cmd.bufs[2] = y;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_cg_update_xr_f64(RCRE_GpuBatch* batch, size_t n,
                                    RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_den,
                                    RCRE_GpuBuf* p, RCRE_GpuBuf* w,
                                    RCRE_GpuBuf* x, RCRE_GpuBuf* r) {
    if (!batch || !batch->ctx->be->cg_update_xr_f64 ||
        !gpu_ctx_buf_ok(batch->ctx, d_gam, 1, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, d_den, 1, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, p, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, w, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, x, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, r, n, 8))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_CG_UPDATE_XR_F64;
    cmd.a = n;
    cmd.bufs[0] = d_gam; cmd.bufs[1] = d_den;
    cmd.bufs[2] = p; cmd.bufs[3] = w;
    cmd.bufs[4] = x; cmd.bufs[5] = r;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_cg_update_p_f64(RCRE_GpuBatch* batch, size_t n,
                                   RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_gam_new,
                                   RCRE_GpuBuf* z, RCRE_GpuBuf* p) {
    if (!batch || !batch->ctx->be->cg_update_p_f64 ||
        !gpu_ctx_buf_ok(batch->ctx, d_gam, 1, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, d_gam_new, 1, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, z, n, 8) ||
        !gpu_ctx_buf_ok(batch->ctx, p, n, 8))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_CG_UPDATE_P_F64;
    cmd.a = n;
    cmd.bufs[0] = d_gam; cmd.bufs[1] = d_gam_new;
    cmd.bufs[2] = z; cmd.bufs[3] = p;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_philox4x32_fill(RCRE_GpuBatch* batch, size_t n,
                                   uint64_t counter0, uint64_t key,
                                   RCRE_GpuBuf* out) {
    if (!batch || !gpu_ctx_buf_ok(batch->ctx, out, n, 4))
        return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCmd cmd = {0};
    cmd.op = GPU_CMD_PHILOX;
    cmd.a = n; cmd.u1 = counter0; cmd.u2 = key;
    cmd.bufs[0] = out;
    return gpu_batch_push(batch, &cmd);
}

int rcre_gpu_batch_submit(RCRE_GpuBatch* batch) {
    if (!batch || !batch->ctx) return RCRE_ERR_INVALID_ARG;
    RCRE_GpuCtx* ctx = batch->ctx;
    int rc = RCRE_OK;
    for (size_t i = 0; i < batch->count && rc == RCRE_OK; ++i) {
        const RCRE_GpuCmd* cmd = &batch->cmds[i];
        switch (cmd->op) {
            case GPU_CMD_H2D:
                rc = rcre_gpu_h2d_async(ctx, cmd->bufs[0], cmd->src_ptr, cmd->a);
                break;
            case GPU_CMD_D2H:
                rc = rcre_gpu_d2h_async(ctx, cmd->dst_ptr, cmd->bufs[0], cmd->a);
                break;
            case GPU_CMD_D2D:
                rc = rcre_gpu_d2d(ctx, cmd->bufs[0], cmd->bufs[1], cmd->a);
                break;
            case GPU_CMD_GEMM_F32:
                rc = ctx->be->gemm_f32(ctx, cmd->a, cmd->b, cmd->c,
                                       cmd->fscalar1, cmd->bufs[0], cmd->lda,
                                       cmd->bufs[1], cmd->ldb, cmd->fscalar2,
                                       cmd->bufs[2], cmd->ldc);
                break;
            case GPU_CMD_GEMM_F64:
                rc = ctx->be->gemm_f64(ctx, cmd->a, cmd->b, cmd->c,
                                       cmd->dscalar1, cmd->bufs[0], cmd->lda,
                                       cmd->bufs[1], cmd->ldb, cmd->dscalar2,
                                       cmd->bufs[2], cmd->ldc);
                break;
            case GPU_CMD_SPMV_F32:
                rc = ctx->be->spmv_f32(ctx, cmd->a, cmd->bufs[0], cmd->bufs[1],
                                       cmd->bufs[2], cmd->bufs[3], cmd->bufs[4]);
                break;
            case GPU_CMD_SPMV_F64:
                rc = ctx->be->spmv_f64(ctx, cmd->a, cmd->bufs[0], cmd->bufs[1],
                                       cmd->bufs[2], cmd->bufs[3], cmd->bufs[4]);
                break;
            case GPU_CMD_AXPY_F32:
                rc = ctx->be->axpy_f32(ctx, cmd->a, cmd->fscalar1,
                                       cmd->bufs[0], cmd->bufs[1]);
                break;
            case GPU_CMD_AXPY_F64:
                rc = ctx->be->axpy_f64(ctx, cmd->a, cmd->dscalar1,
                                       cmd->bufs[0], cmd->bufs[1]);
                break;
            case GPU_CMD_DOT_F32:
                rc = ctx->be->dot_f32(ctx, cmd->a, cmd->bufs[0],
                                      cmd->bufs[1], cmd->bufs[2]);
                break;
            case GPU_CMD_DOT_F64:
                rc = ctx->be->dot_f64(ctx, cmd->a, cmd->bufs[0],
                                      cmd->bufs[1], cmd->bufs[2]);
                break;
            case GPU_CMD_XPBY_F64:
                rc = ctx->be->xpby_f64(ctx, cmd->a, cmd->dscalar1,
                                       cmd->bufs[0], cmd->bufs[1]);
                break;
            case GPU_CMD_MUL_F64:
                rc = ctx->be->mul_f64(ctx, cmd->a, cmd->bufs[0],
                                      cmd->bufs[1], cmd->bufs[2]);
                break;
            case GPU_CMD_CG_UPDATE_XR_F64:
                rc = ctx->be->cg_update_xr_f64(ctx, cmd->a, cmd->bufs[0],
                                               cmd->bufs[1], cmd->bufs[2],
                                               cmd->bufs[3], cmd->bufs[4],
                                               cmd->bufs[5]);
                break;
            case GPU_CMD_CG_UPDATE_P_F64:
                rc = ctx->be->cg_update_p_f64(ctx, cmd->a, cmd->bufs[0],
                                              cmd->bufs[1], cmd->bufs[2],
                                              cmd->bufs[3]);
                break;
            case GPU_CMD_PHILOX:
                rc = ctx->be->philox_fill(ctx, cmd->a, cmd->u1, cmd->u2,
                                          cmd->bufs[0]);
                break;
            default:
                rc = RCRE_ERR_INVALID_ARG;
                break;
        }
    }
    if (rc == RCRE_OK && batch->ev && ctx->be->event_record) {
        rc = ctx->be->event_record(ctx, batch->ev);
    }
    if (rc == RCRE_OK) batch->submitted = 1;
    return rc;
}

int rcre_gpu_batch_wait(RCRE_GpuBatch* batch) {
    if (!batch || !batch->ctx) return RCRE_ERR_INVALID_ARG;
    if (!batch->submitted) return RCRE_OK;
    int rc = RCRE_OK;
    if (batch->ev && batch->ctx->be->event_wait) {
        rc = batch->ctx->be->event_wait(batch->ctx, batch->ev);
    } else {
        rc = rcre_gpu_synchronize(batch->ctx);
    }
    batch->submitted = 0;
    return rc;
}

/* ========================================================================= */
/* managed convenience (reusable grow-only scratch, async stream, beta=0 opt)*/
/* ========================================================================= */

int rcre_gpu_gemm_f32_host(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                           float alpha, const float* A, size_t lda,
                           const float* B, size_t ldb, float beta,
                           float* C, size_t ldc) {
    if (!ctx || !A || !B || !C || m == 0 || n == 0 || k == 0)
        return RCRE_ERR_INVALID_ARG;
    size_t a_bytes = ((lda > k) ? m * lda : m * k) * 4u;
    size_t b_bytes = ((ldb > n) ? k * ldb : k * n) * 4u;
    size_t c_bytes = ((ldc > n) ? m * ldc : m * n) * 4u;
    RCRE_GpuBuf* dA = gpu_ctx_ensure_scratch(ctx, 0, a_bytes);
    RCRE_GpuBuf* dB = gpu_ctx_ensure_scratch(ctx, 1, b_bytes);
    RCRE_GpuBuf* dC = gpu_ctx_ensure_scratch(ctx, 2, c_bytes);
    if (!dA || !dB || !dC) return RCRE_ERR_OUT_OF_MEMORY;

    int rc = rcre_gpu_h2d_async(ctx, dA, A, a_bytes);
    if (rc == RCRE_OK) rc = rcre_gpu_h2d_async(ctx, dB, B, b_bytes);
    if (rc == RCRE_OK && beta != 0.0f) rc = rcre_gpu_h2d_async(ctx, dC, C, c_bytes);
    if (rc == RCRE_OK)
        rc = rcre_gpu_gemm_f32_ctx(ctx, m, n, k, alpha, dA, lda, dB, ldb,
                                   beta, dC, ldc);
    if (rc == RCRE_OK) rc = rcre_gpu_d2h_async(ctx, C, dC, c_bytes);
    if (rc == RCRE_OK) rc = rcre_gpu_synchronize(ctx);
    return rc;
}

int rcre_gpu_gemm_f64_host(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                           double alpha, const double* A, size_t lda,
                           const double* B, size_t ldb, double beta,
                           double* C, size_t ldc) {
    if (!ctx || !A || !B || !C || m == 0 || n == 0 || k == 0)
        return RCRE_ERR_INVALID_ARG;
    size_t a_bytes = ((lda > k) ? m * lda : m * k) * 8u;
    size_t b_bytes = ((ldb > n) ? k * ldb : k * n) * 8u;
    size_t c_bytes = ((ldc > n) ? m * ldc : m * n) * 8u;
    RCRE_GpuBuf* dA = gpu_ctx_ensure_scratch(ctx, 0, a_bytes);
    RCRE_GpuBuf* dB = gpu_ctx_ensure_scratch(ctx, 1, b_bytes);
    RCRE_GpuBuf* dC = gpu_ctx_ensure_scratch(ctx, 2, c_bytes);
    if (!dA || !dB || !dC) return RCRE_ERR_OUT_OF_MEMORY;

    int rc = rcre_gpu_h2d_async(ctx, dA, A, a_bytes);
    if (rc == RCRE_OK) rc = rcre_gpu_h2d_async(ctx, dB, B, b_bytes);
    if (rc == RCRE_OK && beta != 0.0) rc = rcre_gpu_h2d_async(ctx, dC, C, c_bytes);
    if (rc == RCRE_OK)
        rc = rcre_gpu_gemm_f64_ctx(ctx, m, n, k, alpha, dA, lda, dB, ldb,
                                   beta, dC, ldc);
    if (rc == RCRE_OK) rc = rcre_gpu_d2h_async(ctx, C, dC, c_bytes);
    if (rc == RCRE_OK) rc = rcre_gpu_synchronize(ctx);
    return rc;
}

/* ========================================================================= */
/* CPU reference backend (the conformance oracle)                            */
/* ========================================================================= */

static int cpu_available(void) { return 1; }

static const char* cpu_desc(void) {
    return "CPU reference (core/HAL delegation, deterministic)";
}

static RCRE_GpuBuf* cpu_alloc(RCRE_GpuCtx* ctx, size_t bytes) {
    (void)ctx;
    return bytes ? calloc(1, bytes) : NULL;
}

static void cpu_free_buf(RCRE_GpuBuf* b) { free(b->native); }

static int cpu_h2d(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, const void* src,
                   size_t bytes) {
    (void)ctx;
    if (bytes && src) memcpy(dst->native, src, bytes);
    return RCRE_OK;
}

static int cpu_d2h(RCRE_GpuCtx* ctx, void* dst, RCRE_GpuBuf* src, size_t bytes) {
    (void)ctx;
    if (bytes) memcpy(dst, src->native, bytes);
    return RCRE_OK;
}

static int cpu_d2d(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, RCRE_GpuBuf* src,
                   size_t bytes) {
    (void)ctx;
    if (bytes) memmove(dst->native, src->native, bytes);
    return RCRE_OK;
}

static int cpu_sync(RCRE_GpuCtx* ctx) { (void)ctx; return RCRE_OK; }

static int cpu_gemm_f32(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                        float alpha, RCRE_GpuBuf* A, size_t lda,
                        RCRE_GpuBuf* B, size_t ldb, float beta,
                        RCRE_GpuBuf* C, size_t ldc) {
    (void)ctx;
    rcre_hal_init();
    rcre_linalg_gemm_f32(m, n, k, alpha, (const float*)A->native, lda,
                         (const float*)B->native, ldb, beta,
                         (float*)C->native, ldc);
    return RCRE_OK;
}

static int cpu_gemm_f64(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                        double alpha, RCRE_GpuBuf* A, size_t lda,
                        RCRE_GpuBuf* B, size_t ldb, double beta,
                        RCRE_GpuBuf* C, size_t ldc) {
    (void)ctx;
    rcre_hal_init();
    rcre_linalg_gemm_f64(m, n, k, alpha, (const double*)A->native, lda,
                         (const double*)B->native, ldb, beta,
                         (double*)C->native, ldc);
    return RCRE_OK;
}

static int cpu_spmv_f32(RCRE_GpuCtx* ctx, size_t rows, RCRE_GpuBuf* rp,
                        RCRE_GpuBuf* ci, RCRE_GpuBuf* val,
                        RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)ctx;
    RCRE_CSR_F32 A = { rows, rows, 0, NULL, NULL, NULL };
    A.row_ptr = (size_t*)rp->native;
    A.col_idx = (size_t*)ci->native;
    A.values = (float*)val->native;
    A.nnz = val->bytes / 4;
    rcre_spmv_f32(&A, (const float*)x->native, (float*)y->native);
    return RCRE_OK;
}

static int cpu_spmv_f64(RCRE_GpuCtx* ctx, size_t rows, RCRE_GpuBuf* rp,
                        RCRE_GpuBuf* ci, RCRE_GpuBuf* val,
                        RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)ctx;
    RCRE_CSR_F64 A = { rows, rows, 0, NULL, NULL, NULL };
    A.row_ptr = (size_t*)rp->native;
    A.col_idx = (size_t*)ci->native;
    A.values = (double*)val->native;
    A.nnz = val->bytes / 8;
    rcre_spmv_f64(&A, (const double*)x->native, (double*)y->native);
    return RCRE_OK;
}

static int cpu_axpy_f32(RCRE_GpuCtx* ctx, size_t n, float a,
                        RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)ctx;
    rcre_linalg_axpy_f32(n, a, (const float*)x->native, (float*)y->native);
    return RCRE_OK;
}

static int cpu_axpy_f64(RCRE_GpuCtx* ctx, size_t n, double a,
                        RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)ctx;
    rcre_linalg_axpy_f64(n, a, (const double*)x->native, (double*)y->native);
    return RCRE_OK;
}

static int cpu_dot_f32(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* x,
                       RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    (void)ctx;
    *(float*)out->native = rcre_linalg_dot_f32((const float*)x->native,
                                               (const float*)y->native, n);
    return RCRE_OK;
}

static int cpu_dot_f64(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* x,
                       RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    (void)ctx;
    *(double*)out->native = rcre_linalg_dot_f64((const double*)x->native,
                                                (const double*)y->native, n);
    return RCRE_OK;
}

static int cpu_xpby_f64(RCRE_GpuCtx* ctx, size_t n, double b,
                        RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)ctx;
    const double* xp = (const double*)x->native;
    double* yp = (double*)y->native;
    for (size_t i = 0; i < n; ++i) yp[i] = xp[i] + b * yp[i];
    return RCRE_OK;
}

static int cpu_mul_f64(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* a,
                       RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)ctx;
    const double* ap = (const double*)a->native;
    const double* xp = (const double*)x->native;
    double* yp = (double*)y->native;
    for (size_t i = 0; i < n; ++i) yp[i] = ap[i] * xp[i];
    return RCRE_OK;
}

static int cpu_cg_update_xr_f64(RCRE_GpuCtx* ctx, size_t n,
                                RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_den,
                                RCRE_GpuBuf* p, RCRE_GpuBuf* w,
                                RCRE_GpuBuf* x, RCRE_GpuBuf* r) {
    (void)ctx;
    double gam = *(const double*)d_gam->native;
    double den = *(const double*)d_den->native;
    double alpha = (fabs(den) > 1e-300 && gam > 0.0) ? (gam / den) : 0.0;
    const double* pp = (const double*)p->native;
    const double* wp = (const double*)w->native;
    double* xp = (double*)x->native;
    double* rp = (double*)r->native;
    for (size_t i = 0; i < n; ++i) {
        xp[i] += alpha * pp[i];
        rp[i] -= alpha * wp[i];
    }
    return RCRE_OK;
}

static int cpu_cg_update_p_f64(RCRE_GpuCtx* ctx, size_t n,
                               RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_gam_new,
                               RCRE_GpuBuf* z, RCRE_GpuBuf* p) {
    (void)ctx;
    double gam = *(const double*)d_gam->native;
    double gam_new = *(const double*)d_gam_new->native;
    double beta = (fabs(gam) > 1e-300) ? (gam_new / gam) : 0.0;
    const double* zp = (const double*)z->native;
    double* pp = (double*)p->native;
    for (size_t i = 0; i < n; ++i) {
        pp[i] = zp[i] + beta * pp[i];
    }
    return RCRE_OK;
}

static int cpu_philox_fill(RCRE_GpuCtx* ctx, size_t n, uint64_t c0,
                           uint64_t key, RCRE_GpuBuf* out) {
    (void)ctx;
    return rcre_rng_philox4x32_fill((uint32_t*)out->native, n, c0, key);
}

static void* cpu_event_create(RCRE_GpuCtx* ctx) { (void)ctx; return NULL; }
static void  cpu_event_destroy(RCRE_GpuCtx* ctx, void* ev) { (void)ctx; (void)ev; }
static int   cpu_event_record(RCRE_GpuCtx* ctx, void* ev) { (void)ctx; (void)ev; return RCRE_OK; }
static int   cpu_event_wait(RCRE_GpuCtx* ctx, void* ev) { (void)ctx; (void)ev; return RCRE_OK; }

static RCRE_GpuBackend g_cpu_be = {
    "cpu", cpu_available, cpu_desc,
    cpu_alloc, cpu_free_buf, cpu_h2d, cpu_d2h, cpu_sync,
    cpu_gemm_f32, cpu_gemm_f64,
    cpu_spmv_f32, cpu_spmv_f64,
    cpu_axpy_f32, cpu_axpy_f64,
    cpu_dot_f32, cpu_dot_f64,
    cpu_philox_fill,
    NULL, NULL,
    cpu_h2d, cpu_d2h, cpu_d2d,
    cpu_xpby_f64, cpu_mul_f64,
    cpu_cg_update_xr_f64, cpu_cg_update_p_f64,
    cpu_event_create, cpu_event_destroy,
    cpu_event_record, cpu_event_wait
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor))
#endif
static void gpu_ctx_register_cpu(void) {
    rcre_gpu_register_backend("cpu", &g_cpu_be);
}
