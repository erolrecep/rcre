/* RCRE H6 — CUDA backend host side (per-context stream + async batch events)
 *
 * Bridges the H6 context ABI (include/extras/rcre_gpu.h) to the CUDA
 * runtime. Compiled with the host compiler when the Makefile detects a
 * CUDA toolkit (RCRE_WITH_CUDA); the kernels live in gpu_kernels.cu (nvcc).
 */
#include "extras/rcre_gpu.h"
#include "rcre_ir.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    cudaStream_t stream;
} RCRE_CudaCtxPriv;

static inline cudaStream_t cuda_ctx_stream(RCRE_GpuCtx* ctx) {
    if (ctx && ctx->priv) return ((RCRE_CudaCtxPriv*)ctx->priv)->stream;
    return 0;
}

/* kernel host wrappers (gpu_kernels.cu) */
int rcre_gpu_cuda_gemm_f32(const float* A, size_t lda, const float* B,
                           size_t ldb, float* C, size_t ldc, size_t m,
                           size_t n, size_t k, float alpha, float beta,
                           void* stream);
int rcre_gpu_cuda_gemm_f64(const double* A, size_t lda, const double* B,
                           size_t ldb, double* C, size_t ldc, size_t m,
                           size_t n, size_t k, double alpha, double beta,
                           void* stream);
int rcre_gpu_cuda_spmv_f32(const size_t* rp, const size_t* ci,
                           const float* val, const float* x, float* y,
                           size_t rows, void* stream);
int rcre_gpu_cuda_spmv_f64(const size_t* rp, const size_t* ci,
                           const double* val, const double* x, double* y,
                           size_t rows, void* stream);
int rcre_gpu_cuda_axpy_f32(float a, const float* x, float* y, size_t n,
                           void* stream);
int rcre_gpu_cuda_axpy_f64(double a, const double* x, double* y, size_t n,
                           void* stream);
int rcre_gpu_cuda_dot_f32(const float* x, const float* y, float* out, size_t n,
                          void* stream);
int rcre_gpu_cuda_dot_f64(const double* x, const double* y, double* out,
                          size_t n, void* stream);
int rcre_gpu_cuda_xpby_f64(double b, const double* x, double* y, size_t n,
                           void* stream);
int rcre_gpu_cuda_mul_f64(const double* a, const double* x, double* y, size_t n,
                          void* stream);
int rcre_gpu_cuda_cg_update_xr_f64(const double* d_gam, const double* d_den,
                                   const double* p, const double* w,
                                   double* x, double* r, size_t n,
                                   void* stream);
int rcre_gpu_cuda_cg_update_p_f64(const double* d_gam, const double* d_gam_new,
                                  const double* z, double* p, size_t n,
                                  void* stream);
int rcre_gpu_cuda_philox_fill(uint32_t* out, size_t n, uint64_t c0,
                              uint64_t key, void* stream);

/* ========================================================================= */
/* vtable                                                                    */
/* ========================================================================= */

static char g_desc[512] = "NVIDIA CUDA device";

static int cuda_available(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count > 0;
}

static const char* cuda_desc(void) {
    if (g_desc[0] == '\0') return "NVIDIA CUDA device";
    return g_desc;
}

static int cuda_open_ctx(RCRE_GpuCtx* ctx) {
    RCRE_CudaCtxPriv* st = (RCRE_CudaCtxPriv*)calloc(1, sizeof(RCRE_CudaCtxPriv));
    if (!st) return RCRE_ERR_OUT_OF_MEMORY;
    if (cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) != cudaSuccess) {
        free(st);
        return RCRE_ERR_IO;
    }
    ctx->priv = st;
    return RCRE_OK;
}

static void cuda_close_ctx(RCRE_GpuCtx* ctx) {
    if (!ctx || !ctx->priv) return;
    RCRE_CudaCtxPriv* st = (RCRE_CudaCtxPriv*)ctx->priv;
    cudaStreamSynchronize(st->stream);
    cudaStreamDestroy(st->stream);
    free(st);
    ctx->priv = NULL;
}

static RCRE_GpuBuf* cuda_alloc(RCRE_GpuCtx* ctx, size_t bytes) {
    (void)ctx;
    void* p = NULL;
    if (!bytes) return NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return NULL;
    return (RCRE_GpuBuf*)p;
}

static void cuda_free_buf(RCRE_GpuBuf* b) {
    if (b->native) cudaFree(b->native);
}

static int cuda_h2d_async(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, const void* src,
                          size_t bytes) {
    if (!bytes) return RCRE_OK;
    return cudaMemcpyAsync(dst->native, src, bytes, cudaMemcpyHostToDevice,
                           cuda_ctx_stream(ctx)) == cudaSuccess
               ? RCRE_OK
               : RCRE_ERR_IO;
}

static int cuda_d2h_async(RCRE_GpuCtx* ctx, void* dst, RCRE_GpuBuf* src,
                          size_t bytes) {
    if (!bytes) return RCRE_OK;
    return cudaMemcpyAsync(dst, src->native, bytes, cudaMemcpyDeviceToHost,
                           cuda_ctx_stream(ctx)) == cudaSuccess
               ? RCRE_OK
               : RCRE_ERR_IO;
}

static int cuda_d2d(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, RCRE_GpuBuf* src,
                    size_t bytes) {
    if (!bytes) return RCRE_OK;
    return cudaMemcpyAsync(dst->native, src->native, bytes,
                           cudaMemcpyDeviceToDevice,
                           cuda_ctx_stream(ctx)) == cudaSuccess
               ? RCRE_OK
               : RCRE_ERR_IO;
}

static int cuda_sync(RCRE_GpuCtx* ctx) {
    return cudaStreamSynchronize(cuda_ctx_stream(ctx)) == cudaSuccess
               ? RCRE_OK
               : RCRE_ERR_IO;
}

static int cuda_h2d(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, const void* src,
                    size_t bytes) {
    int rc = cuda_h2d_async(ctx, dst, src, bytes);
    if (rc == RCRE_OK && bytes) rc = cuda_sync(ctx);
    return rc;
}

static int cuda_d2h(RCRE_GpuCtx* ctx, void* dst, RCRE_GpuBuf* src, size_t bytes) {
    int rc = cuda_d2h_async(ctx, dst, src, bytes);
    if (rc == RCRE_OK && bytes) rc = cuda_sync(ctx);
    return rc;
}

static int cuda_gemm_f32(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                         float alpha, RCRE_GpuBuf* A, size_t lda,
                         RCRE_GpuBuf* B, size_t ldb, float beta,
                         RCRE_GpuBuf* C, size_t ldc) {
    return rcre_gpu_cuda_gemm_f32((const float*)A->native, lda,
                                  (const float*)B->native, ldb,
                                  (float*)C->native, ldc, m, n, k, alpha,
                                  beta, (void*)cuda_ctx_stream(ctx));
}

static int cuda_gemm_f64(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                         double alpha, RCRE_GpuBuf* A, size_t lda,
                         RCRE_GpuBuf* B, size_t ldb, double beta,
                         RCRE_GpuBuf* C, size_t ldc) {
    return rcre_gpu_cuda_gemm_f64((const double*)A->native, lda,
                                  (const double*)B->native, ldb,
                                  (double*)C->native, ldc, m, n, k, alpha,
                                  beta, (void*)cuda_ctx_stream(ctx));
}

static int cuda_spmv_f32(RCRE_GpuCtx* ctx, size_t rows, RCRE_GpuBuf* rp,
                         RCRE_GpuBuf* ci, RCRE_GpuBuf* val, RCRE_GpuBuf* x,
                         RCRE_GpuBuf* y) {
    return rcre_gpu_cuda_spmv_f32((const size_t*)rp->native,
                                  (const size_t*)ci->native,
                                  (const float*)val->native,
                                  (const float*)x->native,
                                  (float*)y->native, rows,
                                  (void*)cuda_ctx_stream(ctx));
}

static int cuda_spmv_f64(RCRE_GpuCtx* ctx, size_t rows, RCRE_GpuBuf* rp,
                         RCRE_GpuBuf* ci, RCRE_GpuBuf* val, RCRE_GpuBuf* x,
                         RCRE_GpuBuf* y) {
    return rcre_gpu_cuda_spmv_f64((const size_t*)rp->native,
                                  (const size_t*)ci->native,
                                  (const double*)val->native,
                                  (const double*)x->native,
                                  (double*)y->native, rows,
                                  (void*)cuda_ctx_stream(ctx));
}

static int cuda_axpy_f32(RCRE_GpuCtx* ctx, size_t n, float a, RCRE_GpuBuf* x,
                         RCRE_GpuBuf* y) {
    return rcre_gpu_cuda_axpy_f32(a, (const float*)x->native,
                                  (float*)y->native, n,
                                  (void*)cuda_ctx_stream(ctx));
}

static int cuda_axpy_f64(RCRE_GpuCtx* ctx, size_t n, double a, RCRE_GpuBuf* x,
                         RCRE_GpuBuf* y) {
    return rcre_gpu_cuda_axpy_f64(a, (const double*)x->native,
                                  (double*)y->native, n,
                                  (void*)cuda_ctx_stream(ctx));
}

static int cuda_dot_f32(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* x,
                        RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    return rcre_gpu_cuda_dot_f32((const float*)x->native,
                                 (const float*)y->native,
                                 (float*)out->native, n,
                                 (void*)cuda_ctx_stream(ctx));
}

static int cuda_dot_f64(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* x,
                        RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    return rcre_gpu_cuda_dot_f64((const double*)x->native,
                                 (const double*)y->native,
                                 (double*)out->native, n,
                                 (void*)cuda_ctx_stream(ctx));
}

static int cuda_xpby_f64(RCRE_GpuCtx* ctx, size_t n, double b,
                         RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    return rcre_gpu_cuda_xpby_f64(b, (const double*)x->native,
                                  (double*)y->native, n,
                                  (void*)cuda_ctx_stream(ctx));
}

static int cuda_mul_f64(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* a,
                        RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    return rcre_gpu_cuda_mul_f64((const double*)a->native,
                                 (const double*)x->native,
                                 (double*)y->native, n,
                                 (void*)cuda_ctx_stream(ctx));
}

static int cuda_cg_update_xr_f64(RCRE_GpuCtx* ctx, size_t n,
                                 RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_den,
                                 RCRE_GpuBuf* p, RCRE_GpuBuf* w,
                                 RCRE_GpuBuf* x, RCRE_GpuBuf* r) {
    return rcre_gpu_cuda_cg_update_xr_f64((const double*)d_gam->native,
                                          (const double*)d_den->native,
                                          (const double*)p->native,
                                          (const double*)w->native,
                                          (double*)x->native,
                                          (double*)r->native, n,
                                          (void*)cuda_ctx_stream(ctx));
}

static int cuda_cg_update_p_f64(RCRE_GpuCtx* ctx, size_t n,
                                RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_gam_new,
                                RCRE_GpuBuf* z, RCRE_GpuBuf* p) {
    return rcre_gpu_cuda_cg_update_p_f64((const double*)d_gam->native,
                                         (const double*)d_gam_new->native,
                                         (const double*)z->native,
                                         (double*)p->native, n,
                                         (void*)cuda_ctx_stream(ctx));
}

static int cuda_philox_fill(RCRE_GpuCtx* ctx, size_t n, uint64_t c0,
                            uint64_t key, RCRE_GpuBuf* out) {
    return rcre_gpu_cuda_philox_fill((uint32_t*)out->native, n, c0, key,
                                     (void*)cuda_ctx_stream(ctx));
}

static void* cuda_event_create(RCRE_GpuCtx* ctx) {
    (void)ctx;
    cudaEvent_t* ev = (cudaEvent_t*)malloc(sizeof(cudaEvent_t));
    if (!ev) return NULL;
    if (cudaEventCreateWithFlags(ev, cudaEventDisableTiming) != cudaSuccess) {
        free(ev);
        return NULL;
    }
    return ev;
}

static void cuda_event_destroy(RCRE_GpuCtx* ctx, void* ev_ptr) {
    (void)ctx;
    if (!ev_ptr) return;
    cudaEvent_t* ev = (cudaEvent_t*)ev_ptr;
    cudaEventDestroy(*ev);
    free(ev);
}

static int cuda_event_record(RCRE_GpuCtx* ctx, void* ev_ptr) {
    if (!ev_ptr) return RCRE_ERR_INVALID_ARG;
    cudaEvent_t* ev = (cudaEvent_t*)ev_ptr;
    return cudaEventRecord(*ev, cuda_ctx_stream(ctx)) == cudaSuccess
               ? RCRE_OK
               : RCRE_ERR_IO;
}

static int cuda_event_wait(RCRE_GpuCtx* ctx, void* ev_ptr) {
    (void)ctx;
    if (!ev_ptr) return RCRE_ERR_INVALID_ARG;
    cudaEvent_t* ev = (cudaEvent_t*)ev_ptr;
    return cudaEventSynchronize(*ev) == cudaSuccess
               ? RCRE_OK
               : RCRE_ERR_IO;
}

static RCRE_GpuBackend g_cuda_be = {
    "cuda", cuda_available, cuda_desc,
    cuda_alloc, cuda_free_buf, cuda_h2d, cuda_d2h, cuda_sync,
    cuda_gemm_f32, cuda_gemm_f64,
    cuda_spmv_f32, cuda_spmv_f64,
    cuda_axpy_f32, cuda_axpy_f64,
    cuda_dot_f32, cuda_dot_f64,
    cuda_philox_fill,
    cuda_open_ctx, cuda_close_ctx,
    cuda_h2d_async, cuda_d2h_async, cuda_d2d,
    cuda_xpby_f64, cuda_mul_f64,
    cuda_cg_update_xr_f64, cuda_cg_update_p_f64,
    cuda_event_create, cuda_event_destroy,
    cuda_event_record, cuda_event_wait
};

/* ========================================================================= */
/* Phase 5: CUDA IR Driver Bridge (GEMM fast-path; graceful source fallback) */
/* ========================================================================= */

static float* g_cuda_ir_a = NULL; static size_t g_cuda_ir_a_cap = 0;
static float* g_cuda_ir_b = NULL; static size_t g_cuda_ir_b_cap = 0;
static float* g_cuda_ir_c = NULL; static size_t g_cuda_ir_c_cap = 0;

static int cuda_ir_ensure_buf(float** slot, size_t* cap, size_t need) {
    if (*slot && *cap >= need) return RCRE_OK;
    if (*slot) { cudaFree(*slot); *slot = NULL; *cap = 0; }
    if (cudaMalloc((void**)slot, need) != cudaSuccess) return RCRE_ERR_OUT_OF_MEMORY;
    *cap = need;
    return RCRE_OK;
}

static int cuda_ir_available(void) {
    return cuda_available();
}

static int cuda_ir_exec_gemm_f32(size_t m, size_t n, size_t k,
                                 const float* a, const float* b, float* c) {
    if (!a || !b || !c || !cuda_available()) return RCRE_ERR_UNSUPPORTED_OP;
    size_t ba = m * k * sizeof(float);
    size_t bb = k * n * sizeof(float);
    size_t bc = m * n * sizeof(float);
    if (cuda_ir_ensure_buf(&g_cuda_ir_a, &g_cuda_ir_a_cap, ba) != RCRE_OK ||
        cuda_ir_ensure_buf(&g_cuda_ir_b, &g_cuda_ir_b_cap, bb) != RCRE_OK ||
        cuda_ir_ensure_buf(&g_cuda_ir_c, &g_cuda_ir_c_cap, bc) != RCRE_OK) {
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    if (cudaMemcpy(g_cuda_ir_a, a, ba, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_cuda_ir_b, b, bb, cudaMemcpyHostToDevice) != cudaSuccess) {
        return RCRE_ERR_IO;
    }
    int rc = rcre_gpu_cuda_gemm_f32(g_cuda_ir_a, k, g_cuda_ir_b, n, g_cuda_ir_c, n,
                                    m, n, k, 1.0f, 0.0f, NULL);
    if (rc != RCRE_OK) return rc;
    if (cudaMemcpy(c, g_cuda_ir_c, bc, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return RCRE_ERR_IO;
    }
    return RCRE_OK;
}

static int cuda_ir_exec_source(uint64_t key_hash, const char* src, const char* entry_name,
                               float* out, size_t out_numel,
                               const float* const* ins, const size_t* in_numels,
                               uint8_t num_inputs) {
    /* Graceful per-kernel CPU fallback when runtime CUDA compiler (NVRTC) is not linked. */
    (void)key_hash; (void)src; (void)entry_name;
    (void)out; (void)out_numel; (void)ins; (void)in_numels; (void)num_inputs;
    return RCRE_ERR_UNSUPPORTED_OP;
}

static const RCRE_IRGpuDriver g_cuda_ir_driver = {
    .name = "CUDA-Live-GEMM",
    .available = cuda_ir_available,
    .exec_source = cuda_ir_exec_source,
    .exec_gemm_f32 = cuda_ir_exec_gemm_f32
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor))
#endif
static void gpu_cuda_register(void) {
    rcre_gpu_register_backend("cuda", &g_cuda_be);
    rcre_ir_register_gpu_driver(RCRE_DEV_CUDA, &g_cuda_ir_driver);
    struct cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        snprintf(g_desc, sizeof g_desc, "%s (sm_%d%d, %zu MiB)", prop.name,
                 prop.major, prop.minor, (size_t)(prop.totalGlobalMem >> 20));
    }
}
