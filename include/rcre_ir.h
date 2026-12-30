/**
 * @file rcre_ir.h
 * @brief RCRE Minimal IR, Multi-View ShapeTracker, Lazy Fusion & Unified Device
 *
 * Strict ISO C23 compliant, zero external dependencies, zero malloc in hot paths.
 *
 * Composes 4 cohesive subsystems:
 *   1. Multi-view RCRE_ShapeTracker (up to RCRE_MAX_VIEWS chained views with masks)
 *   2. Minimal 26-primitive RCRE_UOp IR & declarative pattern rewriter
 *   3. Primitive reverse-mode autograd & composite NN ops built purely on the 26 UOps
 *   4. Lazy kernel scheduler, arena liveness planner, 4-target renderer & RCRE_Device
 */

#ifndef RCRE_IR_H
#define RCRE_IR_H

#include "rcre.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* 1. Multi-View ShapeTracker                                                */
/* ========================================================================= */

#define RCRE_MAX_VIEWS 4U
#define RCRE_IR_MAX_FUSED 128U
#define RCRE_IR_MAX_INPUTS 16U

typedef struct RCRE_View {
    size_t    shape[RCRE_MAX_DIMS];
    ptrdiff_t strides[RCRE_MAX_DIMS];
    ptrdiff_t offset;
    size_t    mask_start[RCRE_MAX_DIMS];
    size_t    mask_end[RCRE_MAX_DIMS];
    uint8_t   ndim;
    bool      has_mask;
    bool      contiguous;
} RCRE_View;

typedef struct RCRE_ShapeTracker {
    RCRE_View views[RCRE_MAX_VIEWS];
    uint8_t   num_views;
} RCRE_ShapeTracker;

RCRE_NODISCARD int    rcre_st_from_shape(RCRE_ShapeTracker* st, const size_t* shape, uint8_t ndim);
RCRE_NODISCARD int    rcre_st_from_tensor(RCRE_ShapeTracker* st, const RCRE_Tensor* t);
RCRE_NODISCARD uint8_t rcre_st_ndim(const RCRE_ShapeTracker* st);
RCRE_NODISCARD size_t rcre_st_numel(const RCRE_ShapeTracker* st);
RCRE_NODISCARD const size_t* rcre_st_shape(const RCRE_ShapeTracker* st);
RCRE_NODISCARD bool   rcre_st_is_contiguous(const RCRE_ShapeTracker* st);
RCRE_NODISCARD bool   rcre_st_has_mask(const RCRE_ShapeTracker* st);
RCRE_NODISCARD bool   rcre_st_equal(const RCRE_ShapeTracker* a, const RCRE_ShapeTracker* b);

RCRE_NODISCARD int rcre_st_reshape(const RCRE_ShapeTracker* src, const size_t* new_shape,
                                   uint8_t new_ndim, RCRE_ShapeTracker* dst);
RCRE_NODISCARD int rcre_st_permute(const RCRE_ShapeTracker* src, const uint8_t* order,
                                   RCRE_ShapeTracker* dst);
RCRE_NODISCARD int rcre_st_expand(const RCRE_ShapeTracker* src, const size_t* target_shape,
                                  uint8_t target_ndim, RCRE_ShapeTracker* dst);
RCRE_NODISCARD int rcre_st_shrink(const RCRE_ShapeTracker* src, const size_t* starts,
                                  const size_t* ends, RCRE_ShapeTracker* dst);
RCRE_NODISCARD int rcre_st_pad(const RCRE_ShapeTracker* src, const size_t* pad_before,
                               const size_t* pad_after, RCRE_ShapeTracker* dst);
RCRE_NODISCARD int rcre_st_flip(const RCRE_ShapeTracker* src, const bool* axes,
                                RCRE_ShapeTracker* dst);
void rcre_st_simplify(RCRE_ShapeTracker* st);

/** Maps logical coordinates to flat buffer index; returns false if masked out (value 0). */
RCRE_NODISCARD bool rcre_st_eval_coords(const RCRE_ShapeTracker* st,
                                        const size_t coords[RCRE_MAX_DIMS],
                                        ptrdiff_t* out_idx);
/** Maps linear logical index [0, numel) to flat buffer index; returns false if masked out. */
RCRE_NODISCARD bool rcre_st_eval_index(const RCRE_ShapeTracker* st, size_t linear_idx,
                                       ptrdiff_t* out_idx);

/* ========================================================================= */
/* 2. Minimal 26-Primitive RCRE_UOp IR & Declarative Pattern Rewriter        */
/* ========================================================================= */

typedef enum : uint8_t {
    /* Leaf / Boundary (3) */
    RCRE_UOP_CONST = 0,
    RCRE_UOP_BUFFER,
    RCRE_UOP_CONTIGUOUS,
    /* Unary (7) */
    RCRE_UOP_NEG,
    RCRE_UOP_EXP2,
    RCRE_UOP_LOG2,
    RCRE_UOP_SIN,
    RCRE_UOP_SQRT,
    RCRE_UOP_RECIP,
    RCRE_UOP_CAST,
    /* Binary / Ternary (8) */
    RCRE_UOP_ADD,
    RCRE_UOP_MUL,
    RCRE_UOP_IDIV,
    RCRE_UOP_MOD,
    RCRE_UOP_MAX,
    RCRE_UOP_CMPLT,
    RCRE_UOP_CMPEQ,
    RCRE_UOP_WHERE,
    /* Reduce (2) */
    RCRE_UOP_REDUCE_SUM,
    RCRE_UOP_REDUCE_MAX,
    /* Movement (6) */
    RCRE_UOP_RESHAPE,
    RCRE_UOP_PERMUTE,
    RCRE_UOP_EXPAND,
    RCRE_UOP_PAD,
    RCRE_UOP_SHRINK,
    RCRE_UOP_FLIP,
    RCRE_UOP_COUNT
} RCRE_UOpKind;

typedef struct RCRE_UOp {
    int32_t           id;
    RCRE_UOpKind      op;
    RCRE_DType        dtype;
    uint8_t           num_src;
    uint8_t           reduce_axis;
    int32_t           src[3];
    size_t            pad_before[RCRE_MAX_DIMS];
    size_t            shrink_start[RCRE_MAX_DIMS];
    uint8_t           perm_order[RCRE_MAX_DIMS];
    bool              flip_axes[RCRE_MAX_DIMS];
    double            const_val;
    RCRE_ShapeTracker st;
    void*             buf_data;
    float*            grad_data;
    bool              requires_grad;
    bool              realized;
    bool              eliminated;
    int32_t           alias_of; /* >= 0 if rewritten/folded to another node */
    const char*       name;
} RCRE_UOp;

typedef struct RCRE_IROptStats {
    size_t rewrites_applied;
    size_t nodes_eliminated;
    size_t cse_hits;
    size_t views_collapsed;
} RCRE_IROptStats;

typedef struct RCRE_IRGraph {
    RCRE_UOp*       nodes;
    size_t          count;
    size_t          capacity;
    RCRE_Arena*     arena;
    RCRE_IROptStats stats;
} RCRE_IRGraph;

/** Declarative rewrite hook: return replacement node id >= 0 if matched, else -1. */
typedef int32_t (*RCRE_RewriteFn)(RCRE_IRGraph* g, int32_t node_id, void* user);

typedef struct RCRE_PatternRule {
    const char*    name;
    RCRE_UOpKind   match_op;
    RCRE_RewriteFn rewrite;
    void*          user;
} RCRE_PatternRule;

RCRE_NODISCARD RCRE_IRGraph* rcre_ir_graph_create(RCRE_Arena* arena, size_t capacity);
RCRE_NODISCARD int32_t       rcre_ir_resolve(const RCRE_IRGraph* g, int32_t id);
RCRE_NODISCARD const RCRE_UOp* rcre_ir_node(const RCRE_IRGraph* g, int32_t id);
RCRE_NODISCARD float*        rcre_ir_data_f32(const RCRE_IRGraph* g, int32_t id);
RCRE_NODISCARD const char*   rcre_uop_name(RCRE_UOpKind op);
RCRE_NODISCARD bool          rcre_uop_is_unary(RCRE_UOpKind op);
RCRE_NODISCARD bool          rcre_uop_is_binary(RCRE_UOpKind op);
RCRE_NODISCARD bool          rcre_uop_is_elementwise(RCRE_UOpKind op);
RCRE_NODISCARD bool          rcre_uop_is_reduce(RCRE_UOpKind op);
RCRE_NODISCARD bool          rcre_uop_is_movement(RCRE_UOpKind op);

/* Primitive Constructors (return node id >= 0, or -1 on error) */
RCRE_NODISCARD int32_t rcre_ir_const(RCRE_IRGraph* g, double val, RCRE_DType dtype,
                                     const size_t* shape, uint8_t ndim);
RCRE_NODISCARD int32_t rcre_ir_const_scalar(RCRE_IRGraph* g, float val);
RCRE_NODISCARD int32_t rcre_ir_buffer(RCRE_IRGraph* g, void* data, const size_t* shape,
                                      uint8_t ndim, RCRE_DType dtype, bool requires_grad,
                                      const char* name);
RCRE_NODISCARD int32_t rcre_ir_buffer_from_tensor(RCRE_IRGraph* g, const RCRE_Tensor* t,
                                                  bool requires_grad);
RCRE_NODISCARD int32_t rcre_ir_contiguous(RCRE_IRGraph* g, int32_t x);
RCRE_NODISCARD int32_t rcre_ir_unary(RCRE_IRGraph* g, RCRE_UOpKind op, int32_t x);
RCRE_NODISCARD int32_t rcre_ir_cast(RCRE_IRGraph* g, int32_t x, RCRE_DType dst_dtype);
RCRE_NODISCARD int32_t rcre_ir_broadcast_pair(RCRE_IRGraph* g, int32_t a, int32_t b,
                                              int32_t* out_a, int32_t* out_b);
RCRE_NODISCARD int32_t rcre_ir_binary(RCRE_IRGraph* g, RCRE_UOpKind op, int32_t a, int32_t b);
RCRE_NODISCARD int32_t rcre_ir_where(RCRE_IRGraph* g, int32_t cond, int32_t a, int32_t b);
RCRE_NODISCARD int32_t rcre_ir_reduce(RCRE_IRGraph* g, RCRE_UOpKind op, int32_t x,
                                      uint8_t axis, bool keepdim);
RCRE_NODISCARD int32_t rcre_ir_reshape(RCRE_IRGraph* g, int32_t x, const size_t* new_shape,
                                       uint8_t new_ndim);
RCRE_NODISCARD int32_t rcre_ir_permute(RCRE_IRGraph* g, int32_t x, const uint8_t* order);
RCRE_NODISCARD int32_t rcre_ir_expand(RCRE_IRGraph* g, int32_t x, const size_t* target_shape,
                                      uint8_t target_ndim);
RCRE_NODISCARD int32_t rcre_ir_shrink(RCRE_IRGraph* g, int32_t x, const size_t* starts,
                                      const size_t* ends);
RCRE_NODISCARD int32_t rcre_ir_pad(RCRE_IRGraph* g, int32_t x, const size_t* pad_before,
                                   const size_t* pad_after);
RCRE_NODISCARD int32_t rcre_ir_flip(RCRE_IRGraph* g, int32_t x, const bool* axes);

/* Pattern Rewriter & Optimizer */
size_t rcre_ir_apply_patterns(RCRE_IRGraph* g, const RCRE_PatternRule* rules, size_t n_rules);
size_t rcre_ir_optimize(RCRE_IRGraph* g);

/* ========================================================================= */
/* 3. Primitive Reverse-Mode Autograd & Composite NN Ops                     */
/* ========================================================================= */

/** Appends backward pass for `loss_node` purely as lazy RCRE_UOp nodes.
 *  out_grad_nodes[i] receives the gradient node id for graph node i (or -1). */
RCRE_NODISCARD int rcre_ir_backward(RCRE_IRGraph* g, int32_t loss_node,
                                    int32_t* out_grad_nodes, size_t max_nodes);

/* Composite Math & NN Ops (all lowered directly to the 26 primitive UOps) */
RCRE_NODISCARD int32_t rcre_ir_sub(RCRE_IRGraph* g, int32_t a, int32_t b);
RCRE_NODISCARD int32_t rcre_ir_div(RCRE_IRGraph* g, int32_t a, int32_t b);
RCRE_NODISCARD int32_t rcre_ir_exp(RCRE_IRGraph* g, int32_t x);
RCRE_NODISCARD int32_t rcre_ir_log(RCRE_IRGraph* g, int32_t x);
RCRE_NODISCARD int32_t rcre_ir_relu(RCRE_IRGraph* g, int32_t x);
RCRE_NODISCARD int32_t rcre_ir_sigmoid(RCRE_IRGraph* g, int32_t x);
RCRE_NODISCARD int32_t rcre_ir_tanh(RCRE_IRGraph* g, int32_t x);
RCRE_NODISCARD int32_t rcre_ir_silu(RCRE_IRGraph* g, int32_t x);
RCRE_NODISCARD int32_t rcre_ir_gelu(RCRE_IRGraph* g, int32_t x);
RCRE_NODISCARD int32_t rcre_ir_mean(RCRE_IRGraph* g, int32_t x, uint8_t axis, bool keepdim);
RCRE_NODISCARD int32_t rcre_ir_softmax(RCRE_IRGraph* g, int32_t x, uint8_t axis);
RCRE_NODISCARD int32_t rcre_ir_layernorm(RCRE_IRGraph* g, int32_t x, int32_t gamma,
                                         int32_t beta, float eps);
RCRE_NODISCARD int32_t rcre_ir_groupnorm(RCRE_IRGraph* g, int32_t x, int32_t gamma,
                                         int32_t beta, size_t num_groups, float eps);
RCRE_NODISCARD int32_t rcre_ir_film_4d(RCRE_IRGraph* g, int32_t x, int32_t scale, int32_t shift);
RCRE_NODISCARD int32_t rcre_ir_adaln_3d(RCRE_IRGraph* g, int32_t x, int32_t scale, int32_t shift);
RCRE_NODISCARD int32_t rcre_ir_matmul(RCRE_IRGraph* g, int32_t a, int32_t b);
RCRE_NODISCARD int32_t rcre_ir_conv2d(RCRE_IRGraph* g, int32_t x, int32_t w,
                                      size_t stride, size_t pad);
RCRE_NODISCARD int32_t rcre_ir_attention(RCRE_IRGraph* g, int32_t q, int32_t k, int32_t v);
RCRE_NODISCARD int32_t rcre_ir_mse_loss(RCRE_IRGraph* g, int32_t pred, int32_t target);
RCRE_NODISCARD int32_t rcre_ir_cross_entropy_loss(RCRE_IRGraph* g, int32_t logits,
                                                  int32_t onehot_targets);

/* ========================================================================= */
/* 4. Lazy Scheduler, Source Renderer & Unified RCRE_Device                  */
/* ========================================================================= */

typedef enum : uint8_t {
    RCRE_KERN_ELEMENTWISE = 0,
    RCRE_KERN_REDUCE,
    RCRE_KERN_GEMM_FASTPATH
} RCRE_KernelKind;

typedef struct RCRE_Kernel {
    RCRE_KernelKind kind;
    int32_t         root_id;
    int32_t         fused_ids[RCRE_IR_MAX_FUSED];
    uint8_t         num_fused;
    int32_t         input_ids[RCRE_IR_MAX_INPUTS];
    uint8_t         num_inputs;
    size_t          out_shape[RCRE_MAX_DIMS];
    uint8_t         out_ndim;
    size_t          out_numel;
    uint8_t         reduce_axis;
    size_t          reduce_len;
    RCRE_UOpKind    reduce_op;
    int32_t         slot_id;
    /* GEMM fast-path metadata: C[M,N] = A[M,K] * B[K,N] */
    size_t          gemm_m;
    size_t          gemm_n;
    size_t          gemm_k;
    int32_t         gemm_a_id;
    int32_t         gemm_b_id;
} RCRE_Kernel;

typedef struct RCRE_MemPlan {
    size_t num_slots;
    size_t slot_bytes[64];
    size_t peak_bytes;
    size_t eager_bytes;
} RCRE_MemPlan;

typedef struct RCRE_Schedule {
    RCRE_Kernel* kernels;
    size_t       num_kernels;
    size_t       fused_ops;
    RCRE_MemPlan mem;
} RCRE_Schedule;

RCRE_NODISCARD int rcre_ir_schedule(RCRE_IRGraph* g, const int32_t* roots, size_t n_roots,
                                    RCRE_Arena* sched_arena, RCRE_Schedule* out_sched);

typedef enum : uint8_t {
    RCRE_TARGET_C = 0,
    RCRE_TARGET_MSL,
    RCRE_TARGET_CUDA,
    RCRE_TARGET_WGSL
} RCRE_RenderTarget;

RCRE_NODISCARD int rcre_ir_render_kernel(const RCRE_IRGraph* g, const RCRE_Kernel* k,
                                         RCRE_RenderTarget target,
                                         char* out_buf, size_t cap, size_t* out_len);

typedef enum : uint8_t {
    RCRE_DEV_CPU_SIMD = 0,
    RCRE_DEV_CPU_C_JIT,
    RCRE_DEV_METAL,
    RCRE_DEV_CUDA,
    RCRE_DEV_WGSL
} RCRE_DeviceKind;

typedef struct RCRE_Device {
    RCRE_DeviceKind  kind;
    const char*      name;
    RCRE_ThreadPool* pool;
    void*            jit_cache;
} RCRE_Device;

typedef struct RCRE_RealizeStats {
    size_t num_kernels;
    size_t fused_ops;
    size_t peak_arena_bytes;
    size_t eager_equiv_bytes;
    double elapsed_ms;
    size_t jit_cache_hits;
    size_t gpu_kernels;
} RCRE_RealizeStats;

/** Optional live GPU driver bridge registered by extras TUs (Metal/CUDA).
 *  Core stays 100% OS/vendor-header free; when unregistered, falls back to CPU. */
typedef struct RCRE_IRGpuDriver {
    const char* name;
    int (*available)(void);
    int (*exec_source)(uint64_t key_hash, const char* src, const char* entry_name,
                       float* out, size_t out_numel,
                       const float* const* ins, const size_t* in_numels, uint8_t num_inputs);
    int (*exec_gemm_f32)(size_t m, size_t n, size_t k,
                         const float* a, const float* b, float* c);
} RCRE_IRGpuDriver;

void                rcre_ir_register_gpu_driver(RCRE_DeviceKind kind,
                                                const RCRE_IRGpuDriver* drv);
RCRE_NODISCARD bool rcre_ir_gpu_driver_available(RCRE_DeviceKind kind);

RCRE_NODISCARD int         rcre_device_open(RCRE_Device* dev, RCRE_DeviceKind kind,
                                            RCRE_ThreadPool* pool);
void                       rcre_device_close(RCRE_Device* dev);
RCRE_NODISCARD const char* rcre_device_name(const RCRE_Device* dev);

RCRE_NODISCARD int rcre_ir_exec_schedule(RCRE_Device* dev, RCRE_IRGraph* g,
                                         const RCRE_Schedule* sched,
                                         RCRE_Arena* exec_arena,
                                         RCRE_RealizeStats* out_stats);

RCRE_NODISCARD int rcre_ir_realize(RCRE_Device* dev, RCRE_IRGraph* g,
                                   const int32_t* roots, size_t n_roots,
                                   RCRE_Arena* exec_arena, RCRE_RealizeStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_IR_H */
