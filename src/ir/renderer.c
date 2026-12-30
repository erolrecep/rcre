/**
 * @file renderer.c
 * @brief Multi-target kernel source renderer (C, MSL, CUDA, WGSL) & POSIX C-JIT.
 */

#include "rcre_ir.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(RCRE_FREESTANDING) && (defined(__APPLE__) || defined(__linux__))
#include <dlfcn.h>
#include <unistd.h>
#define REND_HAS_POSIX_JIT 1
#endif

typedef struct RendBuf {
    char*  data;
    size_t cap;
    size_t len;
    bool   overflow;
} RendBuf;

static void rend_printf(RendBuf* b, const char* fmt, ...) {
    if (b->overflow || b->len >= b->cap) { b->overflow = true; return; }
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= b->cap - b->len) {
        b->overflow = true;
    } else {
        b->len += (size_t)n;
    }
}

static int rend_find_input(const RCRE_Kernel* k, int32_t id) {
    for (uint8_t i = 0; i < k->num_inputs; ++i) {
        if (k->input_ids[i] == id) return (int)i;
    }
    return -1;
}

static bool rend_is_row_bcast(const RCRE_ShapeTracker* st, size_t* out_mod) {
    if (!st || st->num_views != 1) return false;
    const RCRE_View* v = &st->views[0];
    if (v->has_mask || v->offset != 0 || v->ndim != 2) return false;
    if (v->strides[0] != 0 || v->strides[1] != 1 || v->shape[1] == 0) return false;
    if (out_mod) *out_mod = v->shape[1];
    return true;
}

static void rend_emit_expr(const RCRE_IRGraph* g, const RCRE_Kernel* k,
                           RCRE_RenderTarget target, int32_t id,
                           const char* idx_var, RendBuf* out) {
    id = rcre_ir_resolve(g, id);
    const RCRE_UOp* n = &g->nodes[id];
    if (n->op == RCRE_UOP_CONST) {
        char num[64];
        snprintf(num, sizeof(num), "%.9g", n->const_val);
        bool has_dot_or_exp = (strchr(num, '.') != nullptr ||
                               strchr(num, 'e') != nullptr ||
                               strchr(num, 'E') != nullptr ||
                               strchr(num, 'n') != nullptr ||
                               strchr(num, 'i') != nullptr);
        if (target == RCRE_TARGET_WGSL) {
            rend_printf(out, "f32(%s%s)", num, has_dot_or_exp ? "" : ".0");
        } else {
            rend_printf(out, "%s%sf", num, has_dot_or_exp ? "" : ".0");
        }
        return;
    }
    int ii = rend_find_input(k, id);
    if (ii >= 0 && id != k->root_id) {
        if (target == RCRE_TARGET_C) rend_printf(out, "ins[%d][%s]", ii, idx_var);
        else rend_printf(out, "in%d[%s]", ii, idx_var);
        return;
    }
    if (rcre_uop_is_movement(n->op)) {
        size_t bmod = 0;
        if (rend_is_row_bcast(&n->st, &bmod)) {
            int32_t base_id = rcre_ir_resolve(g, n->src[0]);
            while (base_id >= 0 && rcre_uop_is_movement(g->nodes[base_id].op)) {
                base_id = rcre_ir_resolve(g, g->nodes[base_id].src[0]);
            }
            int bi = rend_find_input(k, base_id);
            if (bi >= 0 && base_id != k->root_id) {
                if (target == RCRE_TARGET_C) {
                    rend_printf(out, "ins[%d][((%s) %% %zu)]", bi, idx_var, bmod);
                } else {
                    rend_printf(out, "in%d[((%s) %% %zuu)]", bi, idx_var, bmod);
                }
                return;
            }
        }
        rend_emit_expr(g, k, target, n->src[0], idx_var, out);
        return;
    }
    if (n->op == RCRE_UOP_CONTIGUOUS) {
        rend_emit_expr(g, k, target, n->src[0], idx_var, out);
        return;
    }
    bool no_f_suffix = (target == RCRE_TARGET_WGSL || target == RCRE_TARGET_MSL);
    bool wgsl = (target == RCRE_TARGET_WGSL);
    if (rcre_uop_is_unary(n->op)) {
        switch (n->op) {
        case RCRE_UOP_NEG:   rend_printf(out, "(-("); break;
        case RCRE_UOP_EXP2:  rend_printf(out, no_f_suffix ? "exp2(" : "exp2f("); break;
        case RCRE_UOP_LOG2:  rend_printf(out, no_f_suffix ? "log2(" : "log2f("); break;
        case RCRE_UOP_SIN:   rend_printf(out, no_f_suffix ? "sin(" : "sinf("); break;
        case RCRE_UOP_SQRT:  rend_printf(out, no_f_suffix ? "sqrt(" : "sqrtf("); break;
        case RCRE_UOP_RECIP: rend_printf(out, "(1.0f/("); break;
        default:             rend_printf(out, "("); break;
        }
        rend_emit_expr(g, k, target, n->src[0], idx_var, out);
        if (n->op == RCRE_UOP_NEG || n->op == RCRE_UOP_RECIP) rend_printf(out, "))");
        else rend_printf(out, ")");
        return;
    }
    if (rcre_uop_is_binary(n->op)) {
        if (n->op == RCRE_UOP_MAX) {
            rend_printf(out, wgsl ? "max(" : (no_f_suffix ? "fmax(" : "fmaxf("));
            rend_emit_expr(g, k, target, n->src[0], idx_var, out);
            rend_printf(out, ", ");
            rend_emit_expr(g, k, target, n->src[1], idx_var, out);
            rend_printf(out, ")");
            return;
        }
        if (n->op == RCRE_UOP_MOD) {
            rend_printf(out, wgsl ? "(" : (no_f_suffix ? "fmod(" : "fmodf("));
            rend_emit_expr(g, k, target, n->src[0], idx_var, out);
            rend_printf(out, wgsl ? " %% " : ", ");
            rend_emit_expr(g, k, target, n->src[1], idx_var, out);
            rend_printf(out, ")");
            return;
        }
        const char* op_s = "+";
        if (n->op == RCRE_UOP_MUL) op_s = "*";
        else if (n->op == RCRE_UOP_IDIV) op_s = "/";
        else if (n->op == RCRE_UOP_CMPLT) op_s = "<";
        else if (n->op == RCRE_UOP_CMPEQ) op_s = "==";
        if (wgsl && (n->op == RCRE_UOP_CMPLT || n->op == RCRE_UOP_CMPEQ)) {
            rend_printf(out, "select(0.0, 1.0, (");
            rend_emit_expr(g, k, target, n->src[0], idx_var, out);
            rend_printf(out, " %s ", op_s);
            rend_emit_expr(g, k, target, n->src[1], idx_var, out);
            rend_printf(out, "))");
            return;
        }
        rend_printf(out, "(");
        rend_emit_expr(g, k, target, n->src[0], idx_var, out);
        rend_printf(out, " %s ", op_s);
        rend_emit_expr(g, k, target, n->src[1], idx_var, out);
        rend_printf(out, ")");
        return;
    }
    if (n->op == RCRE_UOP_WHERE) {
        if (wgsl) {
            rend_printf(out, "select(");
            rend_emit_expr(g, k, target, n->src[2], idx_var, out);
            rend_printf(out, ", ");
            rend_emit_expr(g, k, target, n->src[1], idx_var, out);
            rend_printf(out, ", (");
            rend_emit_expr(g, k, target, n->src[0], idx_var, out);
            rend_printf(out, " != 0.0))");
        } else {
            rend_printf(out, "((");
            rend_emit_expr(g, k, target, n->src[0], idx_var, out);
            rend_printf(out, " != 0.0f) ? ");
            rend_emit_expr(g, k, target, n->src[1], idx_var, out);
            rend_printf(out, " : ");
            rend_emit_expr(g, k, target, n->src[2], idx_var, out);
            rend_printf(out, ")");
        }
        return;
    }
    rend_printf(out, "0.0");
}

RCRE_NODISCARD int rcre_ir_render_kernel(const RCRE_IRGraph* g, const RCRE_Kernel* k,
                                         RCRE_RenderTarget target,
                                         char* out_buf, size_t cap, size_t* out_len) {
    RCRE_CHECK_ARG(g && k && out_buf && cap > 0);
    RendBuf b = {out_buf, cap, 0, false};
    int32_t body_id = (k->kind == RCRE_KERN_REDUCE)
        ? rcre_ir_resolve(g, g->nodes[k->root_id].src[0])
        : k->root_id;

    switch (target) {
    case RCRE_TARGET_C:
        rend_printf(&b, "#include <math.h>\n#include <stddef.h>\n");
        rend_printf(&b, "void rcre_k_%d(float* restrict out, const float* const* restrict ins, size_t n) {\n",
                    k->root_id);
        if (k->kind == RCRE_KERN_REDUCE) {
            rend_printf(&b, "  size_t rlen = %zu;\n", k->reduce_len);
            rend_printf(&b, "  for (size_t i = 0; i < n; ++i) {\n");
            rend_printf(&b, "    float acc = %s;\n",
                        (k->reduce_op == RCRE_UOP_REDUCE_SUM) ? "0.0f" : "-__builtin_inff()");
            rend_printf(&b, "    for (size_t r = 0; r < rlen; ++r) {\n");
            rend_printf(&b, "      size_t idx = i * rlen + r;\n");
            rend_printf(&b, "      float v = ");
            rend_emit_expr(g, k, target, body_id, "idx", &b);
            rend_printf(&b, ";\n      %s\n    }\n    out[i] = acc;\n  }\n}\n",
                        (k->reduce_op == RCRE_UOP_REDUCE_SUM)
                            ? "acc += v;" : "if (v > acc) acc = v;");
        } else {
            rend_printf(&b, "  for (size_t i = 0; i < n; ++i) {\n    out[i] = ");
            rend_emit_expr(g, k, target, body_id, "i", &b);
            rend_printf(&b, ";\n  }\n}\n");
        }
        break;
    case RCRE_TARGET_MSL:
        rend_printf(&b, "#include <metal_stdlib>\nusing namespace metal;\n");
        rend_printf(&b, "kernel void rcre_k_%d(device float* out [[buffer(0)]]", k->root_id);
        for (uint8_t i = 0; i < k->num_inputs; ++i) {
            rend_printf(&b, ", device const float* in%u [[buffer(%u)]]", (unsigned)i, (unsigned)(i + 1));
        }
        rend_printf(&b, ", constant uint& n [[buffer(%u)]], uint i [[thread_position_in_grid]]) {\n",
                    (unsigned)(k->num_inputs + 1));
        rend_printf(&b, "  if (i >= n) return;\n  out[i] = ");
        rend_emit_expr(g, k, target, body_id, "i", &b);
        rend_printf(&b, ";\n}\n");
        break;
    case RCRE_TARGET_CUDA:
        rend_printf(&b, "#include <math.h>\n");
        rend_printf(&b, "extern \"C\" __global__ void rcre_k_%d(float* __restrict__ out", k->root_id);
        for (uint8_t i = 0; i < k->num_inputs; ++i) {
            rend_printf(&b, ", const float* __restrict__ in%u", (unsigned)i);
        }
        rend_printf(&b, ", size_t n) {\n  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;\n");
        rend_printf(&b, "  if (i >= n) return;\n  out[i] = ");
        rend_emit_expr(g, k, target, body_id, "i", &b);
        rend_printf(&b, ";\n}\n");
        break;
    case RCRE_TARGET_WGSL:
        rend_printf(&b, "@group(0) @binding(0) var<storage, read_write> out: array<f32>;\n");
        for (uint8_t i = 0; i < k->num_inputs; ++i) {
            rend_printf(&b, "@group(0) @binding(%u) var<storage, read> in%u: array<f32>;\n",
                        (unsigned)(i + 1), (unsigned)i);
        }
        rend_printf(&b, "@compute @workgroup_size(64)\nfn rcre_k_%d(@builtin(global_invocation_id) gid: vec3<u32>) {\n",
                    k->root_id);
        rend_printf(&b, "  let i = gid.x;\n  if (i >= arrayLength(&out)) { return; }\n  out[i] = ");
        rend_emit_expr(g, k, target, body_id, "i", &b);
        rend_printf(&b, ";\n}\n");
        break;
    default:
        return RCRE_ERR_INVALID_ARG;
    }
    if (b.overflow) return RCRE_ERR_OUT_OF_MEMORY;
    if (out_len) *out_len = b.len;
    return RCRE_OK;
}

uint64_t rend_hash_source(const char* s, size_t len) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

typedef void (*RendKernelFn)(float* restrict out, const float* const* restrict ins, size_t n);

#define REND_JIT_CACHE_CAP 64U

typedef struct RendJitEntry {
    uint64_t     hash;
    void*        dl_handle;
    RendKernelFn fn;
} RendJitEntry;

typedef struct RendJitCache {
    RendJitEntry entries[REND_JIT_CACHE_CAP];
    size_t       count;
} RendJitCache;

void rend_jit_cache_destroy(void* cache_ptr) {
#if defined(REND_HAS_POSIX_JIT)
    if (!cache_ptr) return;
    RendJitCache* c = (RendJitCache*)cache_ptr;
    for (size_t i = 0; i < c->count; ++i) {
        if (c->entries[i].dl_handle) dlclose(c->entries[i].dl_handle);
    }
    free(c);
#else
    (void)cache_ptr;
#endif
}

int rend_exec_c_jit_cached(RCRE_Device* dev, const RCRE_IRGraph* g, const RCRE_Kernel* k,
                           float* out, const float* const* ins, size_t n,
                           bool* out_cache_hit) {
    if (out_cache_hit) *out_cache_hit = false;
#if !defined(REND_HAS_POSIX_JIT)
    (void)dev; (void)g; (void)k; (void)out; (void)ins; (void)n;
    return RCRE_ERR_UNSUPPORTED_OP;
#else
    char src[16384];
    size_t src_len = 0;
    int rc = rcre_ir_render_kernel(g, k, RCRE_TARGET_C, src, sizeof(src), &src_len);
    if (rc != RCRE_OK) return rc;

    uint64_t h = rend_hash_source(src, src_len);

    if (dev) {
        if (!dev->jit_cache) {
            dev->jit_cache = calloc(1, sizeof(RendJitCache));
        }
        RendJitCache* cache = (RendJitCache*)dev->jit_cache;
        if (cache) {
            for (size_t i = 0; i < cache->count; ++i) {
                if (cache->entries[i].hash == h && cache->entries[i].fn) {
                    if (out_cache_hit) *out_cache_hit = true;
                    cache->entries[i].fn(out, ins, n);
                    return RCRE_OK;
                }
            }
        }
    }

    char c_path[128], so_path[128], sym[64], cmd[512];
    snprintf(c_path, sizeof(c_path), "/tmp/rcre_jit_%016llx.c", (unsigned long long)h);
    snprintf(so_path, sizeof(so_path), "/tmp/rcre_jit_%016llx.so", (unsigned long long)h);
    snprintf(sym, sizeof(sym), "rcre_k_%d", k->root_id);

    if (access(so_path, R_OK) != 0) {
        FILE* fp = fopen(c_path, "wb");
        if (!fp) return RCRE_ERR_IO;
        fwrite(src, 1, src_len, fp);
        fclose(fp);
        snprintf(cmd, sizeof(cmd),
                 "cc -O3 -ffp-contract=off -shared -fPIC %s -lm -o %s >/dev/null 2>&1",
                 c_path, so_path);
        if (system(cmd) != 0) return RCRE_ERR_UNSUPPORTED_OP;
    }
    void* handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) return RCRE_ERR_UNSUPPORTED_OP;
    void* raw_sym = dlsym(handle, sym);
    if (!raw_sym) { dlclose(handle); return RCRE_ERR_UNSUPPORTED_OP; }
    RendKernelFn fn = nullptr;
    memcpy(&fn, &raw_sym, sizeof(fn));

    if (dev && dev->jit_cache) {
        RendJitCache* cache = (RendJitCache*)dev->jit_cache;
        if (cache->count < REND_JIT_CACHE_CAP) {
            cache->entries[cache->count++] = (RendJitEntry){
                .hash = h, .dl_handle = handle, .fn = fn
            };
            fn(out, ins, n);
            return RCRE_OK;
        }
    }
    fn(out, ins, n);
    dlclose(handle);
    return RCRE_OK;
#endif
}

int rend_exec_c_jit(const RCRE_IRGraph* g, const RCRE_Kernel* k,
                    float* out, const float* const* ins, size_t n) {
    return rend_exec_c_jit_cached(nullptr, g, k, out, ins, n, nullptr);
}
