/**
 * @file rcre_core.h
 * @brief RCRE Core: Version/ABI, Status, Arena, Slice, Tensor, ThreadPool, HAL & Arrow structs
 *
 * Standalone Layer 0 header — C99 / C11 / C23 / C++17 FFI-clean, zero external
 * dependencies, freestanding-compatible (-DRCRE_FREESTANDING), no <stdatomic.h>.
 *
 * The library and ABI versions are defined solely by the RCRE_VERSION_* and
 * RCRE_ABI_VERSION macros below (single source of truth).
 */

#ifndef RCRE_CORE_H
#define RCRE_CORE_H

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Version, Visibility & Portability Macros                                  */
/* ========================================================================= */

#define RCRE_VERSION_MAJOR 2
#define RCRE_VERSION_MINOR 7
#define RCRE_VERSION_PATCH 0

#ifndef RCRE_API
  #if defined(RCRE_BUILD_SHARED)
    #if defined(_WIN32)
      #define RCRE_API __declspec(dllexport)
    #elif defined(__GNUC__) || defined(__clang__)
      #define RCRE_API __attribute__((visibility("default")))
    #else
      #define RCRE_API
    #endif
  #elif defined(RCRE_USE_SHARED) && defined(_WIN32)
    #define RCRE_API __declspec(dllimport)
  #else
    #define RCRE_API
  #endif
#endif

#ifndef RCRE_NODISCARD
  #if defined(__cplusplus) && __cplusplus >= 201703L
    #define RCRE_NODISCARD [[nodiscard]]
  #elif !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L && defined(__has_c_attribute)
    #if __has_c_attribute(nodiscard)
      #define RCRE_NODISCARD [[nodiscard]]
    #endif
  #endif
  #ifndef RCRE_NODISCARD
    #if defined(__GNUC__) || defined(__clang__)
      #define RCRE_NODISCARD __attribute__((warn_unused_result))
    #else
      #define RCRE_NODISCARD
    #endif
  #endif
#endif

#define RCRE_ABI_VERSION 0x020000U
RCRE_API RCRE_NODISCARD uint32_t rcre_abi_version(void);

/**
 * @brief Returns a static human-readable string describing an RCRE_Status code.
 */
RCRE_API RCRE_NODISCARD const char* rcre_strerror(int status);

/* ========================================================================= */
/* Debug Hooks                                                               */
/* ========================================================================= */

/* Define RCRE_DEBUG before including rcre.h (or compile with -DDEBUG) to
 * enable loud diagnostics: out-of-range label indices in loss functions are
 * reported to stderr (and still clamped) instead of failing silently. */
#ifndef RCRE_DEBUG
  #if defined(DEBUG) || defined(_DEBUG)
    #define RCRE_DEBUG 1
  #endif
#endif

/* ========================================================================= */
/* Status & Error Codes                                                      */
/* ========================================================================= */

typedef enum {
    RCRE_OK                  =  0,
    RCRE_ERR_INVALID_ARG     = -1,
    RCRE_ERR_OUT_OF_MEMORY   = -2,
    RCRE_ERR_SHAPE_MISMATCH  = -3,
    RCRE_ERR_UNSUPPORTED_OP  = -4,
    RCRE_ERR_TIMEOUT         = -5,
    RCRE_ERR_IO              = -6
} RCRE_Status;

/* ========================================================================= */
/* Data Types & Layouts                                                      */
/* ========================================================================= */

typedef enum {
    RCRE_DTYPE_U8   = 0, /* 8-bit unsigned integer (image pixels, quantized bins) */
    RCRE_DTYPE_I32  = 1, /* 32-bit signed integer (class labels, indices)          */
    RCRE_DTYPE_I64  = 2, /* 64-bit signed integer (token IDs, Arrow/NumPy int64)   */
    RCRE_DTYPE_F32  = 3, /* 32-bit single precision float                         */
    RCRE_DTYPE_F16  = 4, /* 16-bit IEEE 754-2008 half precision float             */
    RCRE_DTYPE_BF16 = 5, /* 16-bit Google Brain bfloat16 format                   */
    RCRE_DTYPE_I8     = 6, /* 8-bit signed quantized integer                        */
    RCRE_DTYPE_F64    = 7, /* 64-bit IEEE-754 double precision (HPC scientific, H0) */
    RCRE_DTYPE_STR_ID = 8  /* 32-bit dictionary-encoded string ID (RCRE_StrPool)    */
} RCRE_DType;

typedef enum {
    RCRE_LAYOUT_UNKNOWN = 0,
    RCRE_LAYOUT_HWC     = 1, /* Interleaved (e.g., RGBRGB... used in OpenCV/Cameras) */
    RCRE_LAYOUT_CHW     = 2, /* Planar (e.g., RRR...GGG...BBB... used in NNs/HPC)   */
    RCRE_LAYOUT_TABULAR = 3  /* 2D Matrix [Samples, Features]                        */
} RCRE_Layout;

/* ========================================================================= */
/* Linear Arena Allocator (MEM-REQ-01 to MEM-REQ-04)                         */
/* ========================================================================= */

typedef struct RCRE_Arena {
    uint8_t* buffer;
    size_t   capacity;
    size_t   offset;
    /* --- profiling telemetry (appended at end; zero-initialized) --- */
    size_t   high_watermark; /* peak offset reached since creation */
    size_t   alloc_count;    /* sub-allocations served */
    size_t   rewind_count;   /* scoped rewinds (temp_end/reset) executed */
} RCRE_Arena;

typedef struct {
    RCRE_Arena* arena;
    size_t      saved_offset;
} RCRE_ArenaTemp;

typedef struct RCRE_GraphCtx {
    RCRE_Arena* persistent_arena; /* Model weights, persistent states */
    RCRE_Arena* tape_arena;       /* Ephemeral forward/backward computational graph tape */
} RCRE_GraphCtx;

/**
 * @brief Creates a contiguous linear memory arena.
 * @param capacity Maximum allocation capacity in bytes.
 * @return Pointer to newly initialized RCRE_Arena, or NULL on failure.
 */
RCRE_API RCRE_NODISCARD RCRE_Arena* rcre_arena_create(size_t capacity);

/**
 * @brief Initializes a stack/static RCRE_Arena over caller-supplied memory
 *        (zero heap allocations; ideal for freestanding/embedded targets).
 * @param arena Caller-owned RCRE_Arena struct to initialize.
 * @param backing_buffer Pre-allocated memory buffer (64-byte alignment recommended).
 * @param capacity Byte capacity of backing_buffer.
 * @return RCRE_OK on success, RCRE_ERR_INVALID_ARG on NULL/zero capacity.
 */
RCRE_API RCRE_NODISCARD int rcre_arena_from_buffer(RCRE_Arena* arena, void* backing_buffer, size_t capacity);

/**
 * @brief Allocates an aligned buffer from the linear scratchpad arena.
 * @param arena Active scratchpad arena.
 * @param size Number of bytes requested.
 * @param align Alignment boundary (must be power of two, defaults to 64).
 * @return Aligned memory pointer, or NULL if arena capacity exceeded.
 *
 * Note: the returned pointer is aligned UP to `align`, so the allocation
 * consumes `size + padding` (padding < align). Requesting exactly the free
 * remainder can therefore fail even though `size <= free_capacity`.
 */
RCRE_API RCRE_NODISCARD void* rcre_arena_alloc(RCRE_Arena* arena, size_t size, size_t align);

/**
 * @brief Resets the arena offset back to zero in O(1) time without freeing OS memory.
 */
RCRE_API void rcre_arena_reset(RCRE_Arena* arena);

/**
 * @brief Releases the arena memory buffer back to the operating system.
 */
RCRE_API void rcre_arena_destroy(RCRE_Arena* arena);

/**
 * @brief Saves current arena allocation offset for scoped scratchpad rewinding.
 */
RCRE_API RCRE_NODISCARD RCRE_ArenaTemp rcre_arena_temp_begin(RCRE_Arena* arena);

/**
 * @brief Restores arena offset back to the checkpoint saved in temp.
 */
RCRE_API void rcre_arena_temp_end(RCRE_ArenaTemp temp);

/**
 * @brief Creates a dual-arena execution context (persistent weights + ephemeral tape).
 */
RCRE_API RCRE_NODISCARD RCRE_GraphCtx* rcre_graph_ctx_create(size_t persistent_cap, size_t tape_cap);

/**
 * @brief Resets the ephemeral tape arena back to zero offset.
 */
RCRE_API void rcre_graph_ctx_reset_tape(RCRE_GraphCtx* ctx);

/**
 * @brief Destroys both arenas and frees the graph context.
 */
RCRE_API void rcre_graph_ctx_destroy(RCRE_GraphCtx* ctx);

/* ========================================================================= */
/* Zero-Copy Byte Slice & Arena String Builder (SLC-REQ-01 to SLC-REQ-03)    */
/* ========================================================================= */

#define RCRE_NPOS ((size_t)-1)

typedef struct RCRE_Slice {
    const uint8_t* data;
    size_t         len;
} RCRE_Slice;

typedef struct RCRE_SlicePair {
    RCRE_Slice head;
    RCRE_Slice tail;
    bool       found;
} RCRE_SlicePair;

typedef struct RCRE_StrBuilder {
    uint8_t*    buf;
    size_t      len;
    size_t      cap;
    RCRE_Arena* arena;
    bool        overflow;
} RCRE_StrBuilder;

RCRE_API RCRE_NODISCARD RCRE_Slice rcre_slice_empty(void);
RCRE_API RCRE_NODISCARD RCRE_Slice rcre_slice_from_parts(const void* data, size_t len);
RCRE_API RCRE_NODISCARD RCRE_Slice rcre_slice_from_cstr(const char* cstr);
RCRE_API RCRE_NODISCARD RCRE_Slice rcre_slice_sub(RCRE_Slice s, size_t start, size_t end);
RCRE_API RCRE_NODISCARD bool rcre_slice_eq(RCRE_Slice a, RCRE_Slice b);
RCRE_API RCRE_NODISCARD bool rcre_slice_eq_cstr(RCRE_Slice a, const char* cstr);
RCRE_API RCRE_NODISCARD bool rcre_slice_starts_with(RCRE_Slice s, RCRE_Slice prefix);
RCRE_API RCRE_NODISCARD bool rcre_slice_ends_with(RCRE_Slice s, RCRE_Slice suffix);
RCRE_API RCRE_NODISCARD RCRE_Slice rcre_slice_trim_ascii(RCRE_Slice s);
RCRE_API RCRE_NODISCARD size_t rcre_slice_find_byte(RCRE_Slice s, uint8_t needle);
RCRE_API RCRE_NODISCARD size_t rcre_slice_rfind_byte(RCRE_Slice s, uint8_t needle);
RCRE_API RCRE_NODISCARD size_t rcre_slice_count_byte(RCRE_Slice s, uint8_t needle);
RCRE_API RCRE_NODISCARD RCRE_SlicePair rcre_slice_split_once_byte(RCRE_Slice s, uint8_t delim);
RCRE_API RCRE_NODISCARD RCRE_SlicePair rcre_slice_split_once(RCRE_Slice s, RCRE_Slice delim);
RCRE_API RCRE_NODISCARD bool rcre_slice_parse_i64(RCRE_Slice s, int64_t* out_val);
RCRE_API RCRE_NODISCARD bool rcre_slice_parse_u64(RCRE_Slice s, uint64_t* out_val);
RCRE_API RCRE_NODISCARD char* rcre_arena_cstr_dup(RCRE_Arena* arena, RCRE_Slice s);

RCRE_API RCRE_NODISCARD RCRE_StrBuilder rcre_sb_init(RCRE_Arena* arena, size_t initial_cap);
RCRE_API bool rcre_sb_append_slice(RCRE_StrBuilder* sb, RCRE_Slice s);
RCRE_API bool rcre_sb_append_cstr(RCRE_StrBuilder* sb, const char* cstr);
RCRE_API bool rcre_sb_append_byte(RCRE_StrBuilder* sb, uint8_t b);
RCRE_API bool rcre_sb_append_u64(RCRE_StrBuilder* sb, uint64_t val);
RCRE_API bool rcre_sb_append_i64(RCRE_StrBuilder* sb, int64_t val);
RCRE_API RCRE_NODISCARD RCRE_Slice rcre_sb_to_slice(const RCRE_StrBuilder* sb);
RCRE_API RCRE_NODISCARD char* rcre_sb_to_cstr(RCRE_StrBuilder* sb);

/* ========================================================================= */
/* Tensor Abstraction & Zero-Copy Views (TNS-REQ-01 to TNS-REQ-05)           */
/* ========================================================================= */

#define RCRE_MAX_DIMS 8

typedef struct RCRE_Tensor {
    void*         data;                 /* Pointer to element (0, 0, ...)               */
    float*        grad;                 /* Backprop buffer (training); NULL otherwise   */
    size_t        shape[RCRE_MAX_DIMS]; /* Dimensions (rank 1 to 8)                     */
    ptrdiff_t     strides[RCRE_MAX_DIMS];/* Step in elements per dimension              */
    size_t        numel;                /* Cached element count (set at construction;   */
                                        /* shape/strides are immutable afterwards)      */
    uint8_t       ndim;                 /* Rank (1 to 8)                                */
    RCRE_DType    dtype;
    RCRE_Layout   layout;
    bool          is_view;              /* true: data owned elsewhere (slice/permute/…) */
    const char*   label;                /* Optional name (visualization/debug); NULL ok */
} RCRE_Tensor;

/**
 * @brief Typed accessor for F32 tensor data (single source of the float cast
 *        used by the autograd/nn training layer and user training code).
 */
RCRE_NODISCARD static inline float* rcre_tensor_f32_data(const RCRE_Tensor* t) {
    return (float*)t->data;
}

/**
 * @brief Allocates a new contiguous tensor inside caller-supplied arena.
 */
RCRE_API RCRE_NODISCARD RCRE_Tensor rcre_tensor_create(const size_t* shape, uint8_t ndim, 
                                             RCRE_DType dtype, RCRE_Layout layout, 
                                             RCRE_Arena* arena);

/**
 * @brief Wraps an existing external memory buffer into an RCRE_Tensor view.
 */
RCRE_API RCRE_NODISCARD RCRE_Tensor rcre_tensor_from_buffer(void* data, const size_t* shape, 
                                                 uint8_t ndim, RCRE_DType dtype, 
                                                 RCRE_Layout layout);

/**
 * @brief O(1) slicing view operation: updates offsets and shape without copying.
 */
RCRE_API RCRE_NODISCARD RCRE_Tensor rcre_tensor_slice(const RCRE_Tensor* src, 
                                            const size_t* starts, 
                                            const size_t* ends);

/**
 * @brief O(1) reshape view operation (requires contiguous source tensor).
 */
RCRE_API RCRE_NODISCARD RCRE_Tensor rcre_tensor_reshape(const RCRE_Tensor* src, 
                                              const size_t* new_shape, 
                                              uint8_t new_ndim);

/**
 * @brief O(1) axis permutation view operation.
 */
RCRE_API RCRE_NODISCARD RCRE_Tensor rcre_tensor_permute(const RCRE_Tensor* src, 
                                              const uint8_t* order);

/**
 * @brief O(1) two-axis transpose view operation.
 */
RCRE_API RCRE_NODISCARD RCRE_Tensor rcre_tensor_transpose(const RCRE_Tensor* src, 
                                                uint8_t dim0, uint8_t dim1);

/**
 * @brief Evaluates whether tensor memory is row-major contiguous.
 */
RCRE_API RCRE_NODISCARD bool rcre_tensor_is_contiguous(const RCRE_Tensor* t);

/**
 * @brief Computes total number of logical elements in the tensor.
 */
RCRE_API RCRE_NODISCARD size_t rcre_tensor_numel(const RCRE_Tensor* t);

/**
 * @brief Computes total size in bytes for contiguous representation.
 */
RCRE_API RCRE_NODISCARD size_t rcre_tensor_nbytes(const RCRE_Tensor* t);

/**
 * @brief Returns byte size of a given RCRE_DType.
 */
RCRE_API RCRE_NODISCARD size_t rcre_dtype_size(RCRE_DType dtype);

/**
 * @brief Computes NumPy-compatible broadcast output shape for two tensors.
 * @return RCRE_OK if shapes are broadcast-compatible, RCRE_ERR_SHAPE_MISMATCH otherwise.
 */
RCRE_API RCRE_NODISCARD int rcre_tensor_broadcast_shape(
    const size_t* shape_a, uint8_t ndim_a,
    const size_t* shape_b, uint8_t ndim_b,
    size_t out_shape[RCRE_MAX_DIMS], uint8_t* out_ndim
);

/**
 * @brief Creates a zero-copy strided broadcast view (0-stride along expanded axes).
 */
RCRE_API RCRE_NODISCARD RCRE_Tensor rcre_tensor_broadcast_to(
    const RCRE_Tensor* src,
    const size_t* target_shape,
    uint8_t target_ndim
);

/**
 * @brief Broadcasted elementwise addition: dst = a + b (F32).
 */
RCRE_API RCRE_NODISCARD int rcre_tensor_add_broadcast(
    const RCRE_Tensor* a, const RCRE_Tensor* b,
    RCRE_Arena* arena, RCRE_Tensor* dst
);

/**
 * @brief Broadcasted elementwise multiplication: dst = a * b (F32).
 */
RCRE_API RCRE_NODISCARD int rcre_tensor_mul_broadcast(
    const RCRE_Tensor* a, const RCRE_Tensor* b,
    RCRE_Arena* arena, RCRE_Tensor* dst
);

/* ========================================================================= */
/* Input Recognition & Adaptation Pipeline (ADP-REQ-01 to ADP-REQ-03)        */
/* ========================================================================= */

typedef struct RCRE_PreprocessSpec {
    size_t      target_shape[4]; /* e.g., [1, 3, 224, 224]                          */
    RCRE_Layout target_layout;   /* HWC or CHW                                      */
    RCRE_DType  target_dtype;    /* U8, F32                                         */
    float       mean[4];         /* Channel-wise normalization: (x - mean) / std    */
    float       std[4];
    bool        preserve_aspect; /* If true, applies letterboxing                   */
    float       pad_value;       /* Padding fill value (e.g., 0.0f or 114.0f)       */
} RCRE_PreprocessSpec;

/**
 * @brief Explicit, deterministic input preprocessing and layout standardization.
 */
RCRE_API RCRE_NODISCARD int rcre_tensor_adapt(const RCRE_Tensor* src, 
                                    const RCRE_PreprocessSpec* spec, 
                                    RCRE_Arena* arena, 
                                    RCRE_Tensor* dst);

/* ========================================================================= */
/* Concurrency & Threadpool Engine (THR-REQ-01 to THR-REQ-03)                */
/* Architectural Design: Unix Philosophy (Keep Kernel Primitives Pure &      */
/* Single-Threaded). RCRE kernel operators (CV filters, FFT, CNN, ML) are    */
/* strictly deterministic, re-entrant, and single-threaded for universal    */
/* portability across bare-metal, embedded microcontrollers, and WASM.       */
/* The threadpool is an opt-in pipeline concurrency engine for orchestrating */
/* outer batch loops, multi-stream camera feeds, or tile partitioning.       */
/* ========================================================================= */

typedef struct RCRE_ThreadPool RCRE_ThreadPool;

typedef enum {
    RCRE_QOS_DEFAULT    = 0, /* Inherit caller OS scheduling class                */
    RCRE_QOS_PERF       = 1, /* Steer onto Performance (P) cores / high priority  */
    RCRE_QOS_EFFICIENCY = 2, /* Steer onto Efficiency (E) cores / utility class   */
    RCRE_QOS_BACKGROUND = 3  /* Lowest background thermal/power scheduling class  */
} RCRE_QoSClass;

typedef void (*rcre_task_fn)(void* arg, size_t task_id);
typedef void (*rcre_task_indexed_fn)(void* arg, size_t task_id, size_t worker_id);
typedef void (*rcre_tile_fn)(void* arg, size_t y_start, size_t y_end, size_t x_start, size_t x_end);

/**
 * @brief Creates a C23 / POSIX work-stealing threadpool with persistent workers.
 * @param num_threads Number of worker threads (0 = auto-detect effective quota/concurrency).
 */
RCRE_API RCRE_NODISCARD RCRE_ThreadPool* rcre_threadpool_create(size_t num_threads);

/**
 * @brief Creates a work-stealing threadpool with explicit OS Quality-of-Service / core steering.
 * @param num_threads Number of worker threads (0 = auto-detect matching QoS tier or quota).
 * @param qos OS scheduling / asymmetric core steering hint.
 */
RCRE_API RCRE_NODISCARD RCRE_ThreadPool* rcre_threadpool_create_ex(size_t num_threads, RCRE_QoSClass qos);

/**
 * @brief Returns total concurrent participant slots for rcre_threadpool_parallel_for_indexed.
 *        When pool is NULL or single-threaded, returns 1 (main thread = worker_id 0).
 *        Otherwise returns pool->num_threads + 1 (workers 0..N-1 + participating main thread N).
 */
RCRE_API RCRE_NODISCARD size_t rcre_threadpool_worker_count(const RCRE_ThreadPool* pool);

/**
 * @brief Executes a 1D parallel-for loop across threadpool workers.
 */
RCRE_API void rcre_threadpool_parallel_for(RCRE_ThreadPool* pool, size_t count, rcre_task_fn task, void* arg);

/**
 * @brief Executes a 1D work-stealing parallel-for loop supplying each participant a
 *        deterministic worker_id in [0, rcre_threadpool_worker_count(pool)).
 *        Ideal for lock-free thread-local reductions (GroupBy, histograms, k-means).
 */
RCRE_API void rcre_threadpool_parallel_for_indexed(RCRE_ThreadPool* pool, size_t count,
                                          rcre_task_indexed_fn task, void* arg);

/**
 * @brief Partitions 2D spatial dimensions into cache-friendly rectangular tiles.
 */
RCRE_API void rcre_threadpool_parallel_for_2d(RCRE_ThreadPool* pool, size_t height, size_t width, 
                                     size_t tile_h, size_t tile_w, 
                                     rcre_tile_fn tile_fn, void* arg);

/**
 * @brief Shuts down worker threads and destroys the threadpool.
 */
RCRE_API void rcre_threadpool_destroy(RCRE_ThreadPool* pool);

/* ========================================================================= */
/* Hardware Abstraction Layer & SIMD Dispatch (HAL-REQ-01 to HAL-REQ-04)     */
/* ========================================================================= */

typedef enum {
    RCRE_CPU_FEAT_SCALAR      = (1 << 0),
    RCRE_CPU_FEAT_NEON        = (1 << 1),
    RCRE_CPU_FEAT_AVX2        = (1 << 2),
    RCRE_CPU_FEAT_FMA         = (1 << 3),
    RCRE_CPU_FEAT_AVX512F     = (1 << 4),
    RCRE_CPU_FEAT_WASM_SIMD   = (1 << 5),
    RCRE_CPU_FEAT_ARM_SVE2    = (1 << 6),
    RCRE_CPU_FEAT_ARM_DOTPROD = (1 << 7)
} RCRE_CpuFeatures;

typedef void (*rcre_gemm_fn)(size_t M, size_t N, size_t K, float alpha, 
                             const float* A, size_t lda, 
                             const float* B, size_t ldb, 
                             float beta, float* C, size_t ldc);

typedef void (*rcre_gemv_fn)(size_t M, size_t K, float alpha,
                             const float* A, size_t lda,
                             const float* x, float beta, float* y);

typedef float (*rcre_dot_fn)(const float* x, const float* y, size_t n);

typedef int32_t (*rcre_dot_i8_fn)(const int8_t* x, const int8_t* y, size_t n);

typedef void (*rcre_gemm_i8_fn)(size_t M, size_t N, size_t K,
                                const int8_t* A, size_t lda,
                                const int8_t* B, size_t ldb,
                                int32_t* C, size_t ldc);

typedef void (*rcre_gemm_bf16_fn)(size_t M, size_t N, size_t K, float alpha,
                                  const uint16_t* A, size_t lda,
                                  const uint16_t* B, size_t ldb,
                                  float beta, float* C, size_t ldc);

typedef void (*rcre_axpy_fn)(size_t n, float alpha, const float* x, float* y);

/* ---- H0 (2.1.0): 64-bit doubles + the HPC op matrix ---------------------
 * F64 is the scientific substrate: every algorithm that needs double
 * precision calls the dispatched f64 op and transparently gets scalar /
 * NEON (4-wide) / AVX2 (4-wide) / AVX-512 (8-wide) on the host. f32 gets
 * the same gemv/scale/sum cells so the op matrix is complete. */
typedef void (*rcre_gemm_f64_fn)(size_t M, size_t N, size_t K, double alpha,
                                 const double* A, size_t lda,
                                 const double* B, size_t ldb,
                                 double beta, double* C, size_t ldc);
typedef double (*rcre_dot_f64_fn)(const double* x, const double* y, size_t n);
typedef void (*rcre_axpy_f64_fn)(size_t n, double alpha, const double* x, double* y);
typedef void (*rcre_gemv_f64_fn)(size_t M, size_t N, double alpha,
                                 const double* A, size_t lda, const double* x,
                                 double beta, double* y);
typedef void (*rcre_scale_f32_fn)(size_t n, float alpha, float* x);
typedef void (*rcre_scale_f64_fn)(size_t n, double alpha, double* x);
typedef float (*rcre_sum_f32_fn)(const float* x, size_t n);
typedef double (*rcre_sum_f64_fn)(const double* x, size_t n);

typedef void (*rcre_rgb_to_gray_u8_fn)(const uint8_t* rgb, uint8_t* gray, size_t num_pixels);

typedef size_t (*rcre_find_byte_fn)(const uint8_t* hay, size_t len, uint8_t needle);

typedef size_t (*rcre_count_byte_fn)(const uint8_t* hay, size_t len, uint8_t needle);

/* STR-REQ-05: SIMD-accelerated string & UTF-8 micro-kernels */
typedef bool (*rcre_utf8_validate_fn)(const uint8_t* data, size_t len);
typedef size_t (*rcre_find_substr_fn)(const uint8_t* hay, size_t hay_len,
                                      const uint8_t* needle, size_t needle_len);
typedef void (*rcre_ascii_case_fn)(const uint8_t* src, uint8_t* dst, size_t len);

typedef struct RCRE_CpuTopology {
    uint32_t logical_cores;         /* Host total online logical processors            */
    uint32_t perf_cores;            /* Asymmetric Performance (P) cores (Apple/hybrid) */
    uint32_t eff_cores;             /* Asymmetric Efficiency (E) cores (Apple/hybrid)  */
    uint32_t effective_quota_cores; /* Effective cgroup v2 / scheduler allowed cores   */
    uint64_t total_ram_bytes;       /* Total physical/unified memory in bytes          */
} RCRE_CpuTopology;

typedef struct RCRE_HalDispatch {
    const char*            backend_name;
    uint32_t               cpu_features;
    rcre_gemm_fn           gemm_f32;
    rcre_gemv_fn           gemv_f32;
    rcre_dot_fn            dot_f32;
    rcre_dot_i8_fn         dot_i8;
    rcre_gemm_i8_fn        gemm_i8;
    rcre_gemm_bf16_fn      gemm_bf16;
    rcre_axpy_fn           axpy_f32;
    rcre_rgb_to_gray_u8_fn rgb_to_gray_u8;
    rcre_find_byte_fn      find_byte;
    rcre_count_byte_fn     count_byte;
    /* H0 (2.1.0): HPC op matrix — f64 substrate + f32 completeness.
     * (gemv_f32 reuses main's v2.0 cell above — identical signature.) */
    rcre_gemm_f64_fn       gemm_f64;
    rcre_dot_f64_fn        dot_f64;
    rcre_axpy_f64_fn       axpy_f64;
    rcre_gemv_f64_fn       gemv_f64;
    rcre_scale_f32_fn      scale_f32;
    rcre_scale_f64_fn      scale_f64;
    rcre_sum_f32_fn        sum_f32;
    rcre_sum_f64_fn        sum_f64;
    /* STR-REQ-05: SIMD string & UTF-8 kernels */
    rcre_utf8_validate_fn  utf8_validate;
    rcre_find_substr_fn    find_substr;
    rcre_ascii_case_fn     ascii_to_lower;
    rcre_ascii_case_fn     ascii_to_upper;
} RCRE_HalDispatch;

RCRE_API extern RCRE_HalDispatch rcre_hal;

/**
 * @brief Opt-in parallel SGEMM partitioned over RCRE_ThreadPool row slabs.
 *        Falls back to single-threaded rcre_hal.gemm_f32 when pool is NULL or small.
 */
RCRE_API void rcre_hal_gemm_f32_mt(RCRE_ThreadPool* pool,
                          size_t M, size_t N, size_t K, float alpha,
                          const float* A, size_t lda,
                          const float* B, size_t ldb,
                          float beta, float* C, size_t ldc);

/**
 * @brief Probes host hardware and initializes dynamic SIMD dispatch table.
 */
RCRE_API void rcre_hal_init(void);

/**
 * @brief Returns bitmask of detected CPU SIMD features.
 */
RCRE_API uint32_t rcre_cpu_get_features(void);

/**
 * @brief Returns human-readable CPU brand/model string.
 */
RCRE_API const char* rcre_cpu_get_brand(void);

/**
 * @brief Returns probed asymmetric core counts, cgroup CPU quota, and physical RAM.
 */
RCRE_API RCRE_CpuTopology rcre_cpu_get_topology(void);

/**
 * @brief Queries current OS memory pressure level (0 = normal, 1 = warn, 2 = critical).
 */
RCRE_API int rcre_cpu_get_memory_pressure(void);

/* ========================================================================= */
/* Apache Arrow C Data Interface (Standard Interoperability Structs)         */
/* ========================================================================= */

typedef struct RCRE_ArrowSchema {
    const char*                format;      /* "f" = F32, "i" = I32, "C" = U8 */
    const char*                name;
    const char*                metadata;
    int64_t                    flags;
    int64_t                    n_children;
    struct RCRE_ArrowSchema**  children;
    struct RCRE_ArrowSchema*   dictionary;
    void (*release)(struct RCRE_ArrowSchema*);
    void*                      private_data;
} RCRE_ArrowSchema;

typedef struct RCRE_ArrowArray {
    int64_t                   length;
    int64_t                   null_count;
    int64_t                   offset;
    int64_t                   n_buffers;
    int64_t                   n_children;
    const void**              buffers;     /* buffers[0]=validity, buffers[1]=data */
    struct RCRE_ArrowArray**  children;
    struct RCRE_ArrowArray*   dictionary;
    void (*release)(struct RCRE_ArrowArray*);
    void*                     private_data;
} RCRE_ArrowArray;

#ifdef __cplusplus
}
#endif

#endif /* RCRE_CORE_H */
