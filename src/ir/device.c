/**
 * @file device.c
 * @brief Unified RCRE_Device execution facade over fused SIMD & C-JIT backends.
 */

#include "rcre_ir.h"
#include <string.h>
#include <time.h>

extern int exec_cpu_run_schedule(RCRE_Device* dev, RCRE_IRGraph* g,
                                 const RCRE_Schedule* sched, RCRE_Arena* exec_arena);
extern int rend_exec_c_jit(const RCRE_IRGraph* g, const RCRE_Kernel* k,
                           float* out, const float* const* ins, size_t n);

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
    case RCRE_DEV_METAL:     dev->name = "Metal-Renderer"; break;
    case RCRE_DEV_CUDA:      dev->name = "CUDA-Renderer";  break;
    case RCRE_DEV_WGSL:      dev->name = "WGSL-Renderer";  break;
    default:                 return RCRE_ERR_INVALID_ARG;
    }
    return RCRE_OK;
}

void rcre_device_close(RCRE_Device* dev) {
    if (!dev) return;
    dev->jit_cache = nullptr;
    dev->pool = nullptr;
}

RCRE_NODISCARD const char* rcre_device_name(const RCRE_Device* dev) {
    return (dev && dev->name) ? dev->name : "none";
}

static bool dev_can_jit_kernel(const RCRE_IRGraph* g, const RCRE_Kernel* k) {
    if (k->kind == RCRE_KERN_GEMM_FASTPATH) return false;
    for (uint8_t i = 0; i < k->num_fused; ++i) {
        const RCRE_UOp* n = &g->nodes[k->fused_ids[i]];
        if (rcre_uop_is_movement(n->op) && !rcre_st_is_contiguous(&n->st)) return false;
    }
    if (k->kind == RCRE_KERN_REDUCE) {
        const RCRE_UOp* rn = &g->nodes[k->root_id];
        const RCRE_UOp* sn = rcre_ir_node(g, rn->src[0]);
        if (!sn || k->reduce_axis != (uint8_t)(rcre_st_ndim(&sn->st) - 1)) return false;
        size_t total = rcre_st_numel(&sn->st);
        for (uint8_t i = 0; i < k->num_inputs; ++i) {
            const RCRE_UOp* inp = rcre_ir_node(g, k->input_ids[i]);
            if (!inp || !rcre_st_is_contiguous(&inp->st) || rcre_st_numel(&inp->st) != total) {
                return false;
            }
        }
        return true;
    }
    for (uint8_t i = 0; i < k->num_inputs; ++i) {
        const RCRE_UOp* inp = rcre_ir_node(g, k->input_ids[i]);
        if (!inp || !rcre_st_is_contiguous(&inp->st) || rcre_st_numel(&inp->st) != k->out_numel) {
            return false;
        }
    }
    return true;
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

    if (dev && dev->kind == RCRE_DEV_CPU_C_JIT) {
        float* slot_ptrs[64] = {0};
        for (size_t s = 0; s < sched.mem.num_slots; ++s) {
            slot_ptrs[s] = (float*)rcre_arena_alloc(exec_arena, sched.mem.slot_bytes[s], 64);
            if (!slot_ptrs[s]) return RCRE_ERR_OUT_OF_MEMORY;
        }
        bool all_jit_ok = true;
        for (size_t ki = 0; ki < sched.num_kernels; ++ki) {
            const RCRE_Kernel* k = &sched.kernels[ki];
            if (!dev_can_jit_kernel(g, k)) { all_jit_ok = false; break; }
            const float* in_ptrs[RCRE_IR_MAX_INPUTS] = {0};
            for (uint8_t i = 0; i < k->num_inputs; ++i) {
                in_ptrs[i] = rcre_ir_data_f32(g, k->input_ids[i]);
            }
            float* out = slot_ptrs[k->slot_id];
            if (rend_exec_c_jit(g, k, out, in_ptrs, k->out_numel) != RCRE_OK) {
                all_jit_ok = false;
                break;
            }
            g->nodes[k->root_id].buf_data = out;
            g->nodes[k->root_id].realized = true;
        }
        if (!all_jit_ok) {
            rc = exec_cpu_run_schedule(dev, g, &sched, exec_arena);
        }
    } else {
        rc = exec_cpu_run_schedule(dev, g, &sched, exec_arena);
    }

    if (out_stats) {
        out_stats->num_kernels = sched.num_kernels;
        out_stats->fused_ops = sched.fused_ops;
        out_stats->peak_arena_bytes = sched.mem.peak_bytes;
        out_stats->eager_equiv_bytes = sched.mem.eager_bytes;
        out_stats->elapsed_ms = dev_now_ms() - t0;
    }
    return rc;
}
