/**
 * @file device.c
 * @brief Unified RCRE_Device execution facade over fused SIMD & C-JIT backends.
 */

#include "rcre_ir.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

extern int      exec_cpu_run_kernel(RCRE_Device* dev, RCRE_IRGraph* g,
                                    const RCRE_Kernel* k, float* out);
extern int      exec_cpu_run_schedule(RCRE_Device* dev, RCRE_IRGraph* g,
                                      const RCRE_Schedule* sched, RCRE_Arena* exec_arena);
extern int      rend_exec_c_jit_cached(RCRE_Device* dev, const RCRE_IRGraph* g,
                                       const RCRE_Kernel* k, float* out,
                                       const float* const* ins, size_t n,
                                       bool* out_cache_hit);
extern void     rend_jit_cache_destroy(void* cache_ptr);
extern uint64_t rend_hash_source(const char* s, size_t len);

static const RCRE_IRGpuDriver* g_dev_gpu_drivers[8] = {0};

void rcre_ir_register_gpu_driver(RCRE_DeviceKind kind, const RCRE_IRGpuDriver* drv) {
    if ((size_t)kind < 8U) {
        g_dev_gpu_drivers[(size_t)kind] = drv;
    }
}

RCRE_NODISCARD bool rcre_ir_gpu_driver_available(RCRE_DeviceKind kind) {
    if ((size_t)kind >= 8U) return false;
    const RCRE_IRGpuDriver* drv = g_dev_gpu_drivers[(size_t)kind];
    return drv && drv->available && drv->available() != 0;
}

static double dev_now_ms(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
#else
    return (double)clock() * 1e3 / (double)CLOCKS_PER_SEC;
#endif
}

RCRE_NODISCARD int rcre_device_open(RCRE_Device* dev, RCRE_DeviceKind kind,
                                    RCRE_ThreadPool* pool) {
    RCRE_CHECK_ARG(dev);
    memset(dev, 0, sizeof(*dev));
    dev->kind = kind;
    dev->pool = pool;
    switch (kind) {
    case RCRE_DEV_CPU_SIMD:  dev->name = "CPU-SIMD-Fused"; break;
    case RCRE_DEV_CPU_C_JIT: dev->name = "CPU-C-JIT";      break;
    case RCRE_DEV_METAL:
        dev->name = rcre_ir_gpu_driver_available(kind)
            ? g_dev_gpu_drivers[kind]->name : "Metal-Renderer";
        break;
    case RCRE_DEV_CUDA:
        dev->name = rcre_ir_gpu_driver_available(kind)
            ? g_dev_gpu_drivers[kind]->name : "CUDA-Renderer";
        break;
    case RCRE_DEV_WGSL:      dev->name = "WGSL-Renderer";  break;
    default:                 return RCRE_ERR_INVALID_ARG;
    }
    return RCRE_OK;
}

void rcre_device_close(RCRE_Device* dev) {
    if (!dev) return;
    rend_jit_cache_destroy(dev->jit_cache);
    dev->jit_cache = nullptr;
    dev->pool = nullptr;
}

RCRE_NODISCARD const char* rcre_device_name(const RCRE_Device* dev) {
    return (dev && dev->name) ? dev->name : "none";
}

static bool dev_is_row_bcast(const RCRE_ShapeTracker* st, size_t out_numel, size_t* out_mod) {
    if (!st || st->num_views != 1) return false;
    const RCRE_View* v = &st->views[0];
    if (v->has_mask || v->offset != 0 || v->ndim != 2) return false;
    if (v->strides[0] != 0 || v->strides[1] != 1) return false;
    if (v->shape[1] == 0 || v->shape[0] * v->shape[1] != out_numel) return false;
    if (out_mod) *out_mod = v->shape[1];
    return true;
}

static bool dev_is_scalar_const(const RCRE_IRGraph* g, int32_t id) {
    const RCRE_UOp* n = rcre_ir_node(g, id);
    while (n && (n->op == RCRE_UOP_EXPAND || n->op == RCRE_UOP_RESHAPE)) {
        n = rcre_ir_node(g, n->src[0]);
    }
    return n && n->op == RCRE_UOP_CONST;
}

static bool dev_can_render_kernel(const RCRE_IRGraph* g, const RCRE_Kernel* k, bool allow_reduce) {
    if (k->kind == RCRE_KERN_GEMM_FASTPATH) return false;
    if (k->kind == RCRE_KERN_REDUCE && !allow_reduce) return false;

    size_t expected = k->out_numel;
    if (k->kind == RCRE_KERN_REDUCE) {
        const RCRE_UOp* rn = &g->nodes[k->root_id];
        const RCRE_UOp* sn = rcre_ir_node(g, rn->src[0]);
        if (!sn || k->reduce_axis != (uint8_t)(rcre_st_ndim(&sn->st) - 1)) return false;
        expected = rcre_st_numel(&sn->st);
    }

    bool inp_needs_bcast[RCRE_IR_MAX_INPUTS] = {0};
    for (uint8_t i = 0; i < k->num_inputs; ++i) {
        const RCRE_UOp* inp = rcre_ir_node(g, k->input_ids[i]);
        if (!inp) return false;
        if (dev_is_scalar_const(g, inp->id)) continue;
        if (!rcre_st_is_contiguous(&inp->st)) return false;
        if (rcre_st_numel(&inp->st) != expected) {
            if (k->kind == RCRE_KERN_REDUCE) return false;
            inp_needs_bcast[i] = true;
        }
    }
    for (uint8_t i = 0; i < k->num_fused; ++i) {
        const RCRE_UOp* n = &g->nodes[k->fused_ids[i]];
        if (!rcre_uop_is_movement(n->op)) continue;
        if (dev_is_scalar_const(g, n->id)) continue;
        if (rcre_st_is_contiguous(&n->st) && rcre_st_numel(&n->st) == expected) continue;
        size_t mod = 0;
        if (k->kind == RCRE_KERN_ELEMENTWISE && dev_is_row_bcast(&n->st, expected, &mod)) {
            int32_t base_id = rcre_ir_resolve(g, n->src[0]);
            while (base_id >= 0 && rcre_uop_is_movement(g->nodes[base_id].op)) {
                base_id = rcre_ir_resolve(g, g->nodes[base_id].src[0]);
            }
            for (uint8_t j = 0; j < k->num_inputs; ++j) {
                if (k->input_ids[j] == base_id &&
                    rcre_st_numel(&g->nodes[base_id].st) == mod) {
                    inp_needs_bcast[j] = false;
                    break;
                }
            }
            continue;
        }
        return false;
    }
    for (uint8_t i = 0; i < k->num_inputs; ++i) {
        if (inp_needs_bcast[i]) return false;
    }
    return true;
}

RCRE_NODISCARD int rcre_ir_exec_schedule(RCRE_Device* dev, RCRE_IRGraph* g,
                                         const RCRE_Schedule* sched,
                                         RCRE_Arena* exec_arena,
                                         RCRE_RealizeStats* out_stats) {
    RCRE_CHECK_ARG(g && sched && exec_arena);
    double t0 = dev_now_ms();
    size_t jit_hits = 0;
    size_t gpu_kernels = 0;
    int rc = RCRE_OK;

    bool is_jit = (dev && dev->kind == RCRE_DEV_CPU_C_JIT);
    bool is_gpu = (dev && (dev->kind == RCRE_DEV_METAL || dev->kind == RCRE_DEV_CUDA) &&
                   rcre_ir_gpu_driver_available(dev->kind));

    if (!is_jit && !is_gpu) {
        rc = exec_cpu_run_schedule(dev, g, sched, exec_arena);
    } else {
        float* slot_ptrs[64] = {0};
        for (size_t s = 0; s < sched->mem.num_slots; ++s) {
            slot_ptrs[s] = (float*)rcre_arena_alloc(exec_arena, sched->mem.slot_bytes[s], 64);
            if (!slot_ptrs[s]) return RCRE_ERR_OUT_OF_MEMORY;
        }

        const RCRE_IRGpuDriver* drv = is_gpu ? g_dev_gpu_drivers[dev->kind] : nullptr;
        RCRE_RenderTarget target = (dev->kind == RCRE_DEV_CUDA) ? RCRE_TARGET_CUDA : RCRE_TARGET_MSL;

        for (size_t ki = 0; ki < sched->num_kernels; ++ki) {
            const RCRE_Kernel* k = &sched->kernels[ki];
            float* out = (k->slot_id >= 0) ? slot_ptrs[k->slot_id] : nullptr;
            if (!out) return RCRE_ERR_OUT_OF_MEMORY;

            if (is_gpu && drv) {
                if (k->kind == RCRE_KERN_GEMM_FASTPATH && drv->exec_gemm_f32) {
                    const float* A = rcre_ir_data_f32(g, k->gemm_a_id);
                    const float* B = rcre_ir_data_f32(g, k->gemm_b_id);
                    if (A && B && drv->exec_gemm_f32(k->gemm_m, k->gemm_n, k->gemm_k, A, B, out) == RCRE_OK) {
                        g->nodes[k->root_id].buf_data = out;
                        g->nodes[k->root_id].realized = true;
                        gpu_kernels++;
                        continue;
                    }
                } else if (drv->exec_source && dev_can_render_kernel(g, k, false)) {
                    char src[16384];
                    size_t src_len = 0;
                    if (rcre_ir_render_kernel(g, k, target, src, sizeof(src), &src_len) == RCRE_OK) {
                        const float* in_ptrs[RCRE_IR_MAX_INPUTS] = {0};
                        size_t in_numels[RCRE_IR_MAX_INPUTS] = {0};
                        for (uint8_t i = 0; i < k->num_inputs; ++i) {
                            in_ptrs[i] = rcre_ir_data_f32(g, k->input_ids[i]);
                            in_numels[i] = rcre_st_numel(&g->nodes[k->input_ids[i]].st);
                        }
                        char sym[64];
                        snprintf(sym, sizeof(sym), "rcre_k_%d", k->root_id);
                        uint64_t h = rend_hash_source(src, src_len);
                        if (drv->exec_source(h, src, sym, out, k->out_numel,
                                             in_ptrs, in_numels, k->num_inputs) == RCRE_OK) {
                            g->nodes[k->root_id].buf_data = out;
                            g->nodes[k->root_id].realized = true;
                            gpu_kernels++;
                            continue;
                        }
                    }
                }
            } else if (is_jit && dev_can_render_kernel(g, k, true)) {
                const float* in_ptrs[RCRE_IR_MAX_INPUTS] = {0};
                for (uint8_t i = 0; i < k->num_inputs; ++i) {
                    in_ptrs[i] = rcre_ir_data_f32(g, k->input_ids[i]);
                }
                bool hit = false;
                if (rend_exec_c_jit_cached(dev, g, k, out, in_ptrs, k->out_numel, &hit) == RCRE_OK) {
                    if (hit) jit_hits++;
                    g->nodes[k->root_id].buf_data = out;
                    g->nodes[k->root_id].realized = true;
                    continue;
                }
            }

            rc = exec_cpu_run_kernel(dev, g, k, out);
            if (rc != RCRE_OK) break;
        }
    }

    if (out_stats) {
        out_stats->num_kernels = sched->num_kernels;
        out_stats->fused_ops = sched->fused_ops;
        out_stats->peak_arena_bytes = sched->mem.peak_bytes;
        out_stats->eager_equiv_bytes = sched->mem.eager_bytes;
        out_stats->elapsed_ms = dev_now_ms() - t0;
        out_stats->jit_cache_hits = jit_hits;
        out_stats->gpu_kernels = gpu_kernels;
    }
    return rc;
}

RCRE_NODISCARD int rcre_ir_realize(RCRE_Device* dev, RCRE_IRGraph* g,
                                   const int32_t* roots, size_t n_roots,
                                   RCRE_Arena* exec_arena, RCRE_RealizeStats* out_stats) {
    RCRE_CHECK_ARG(g && roots && n_roots > 0 && exec_arena);
    double t0 = dev_now_ms();

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(exec_arena);
    RCRE_Schedule sched;
    int rc = rcre_ir_schedule(g, roots, n_roots, exec_arena, &sched);
    if (rc != RCRE_OK) {
        rcre_arena_temp_end(tmp);
        return rc;
    }

    rc = rcre_ir_exec_schedule(dev, g, &sched, exec_arena, out_stats);
    if (out_stats) {
        out_stats->elapsed_ms = dev_now_ms() - t0;
    }
    return rc;
}
