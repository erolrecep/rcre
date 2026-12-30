/**
 * @file gpu_metal.m
 * @brief Apple Metal + MetalPerformanceShaders (MPS) Compute Offload Backend
 *        Provides hardware-accelerated FP32/FP16 GEMM and fused GPU Q4_0/Q8_0/F16/BF16
 *        linear projections for large generative models (FLUX.1-schnell, LLMs, VAEs).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "extras/rcre_gpu.h"
#include "rcre_ir.h"
#include "rcre_llm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static id<MTLDevice> g_mtl_device = nil;
static id<MTLCommandQueue> g_mtl_queue = nil;
static id<MTLComputePipelineState> g_gemm_pso = nil;
static id<MTLComputePipelineState> g_f32_to_f16_pso = nil;
static id<MTLComputePipelineState> g_bf16_to_f16_pso = nil;
static id<MTLComputePipelineState> g_q4_0_to_f16_pso = nil;
static id<MTLComputePipelineState> g_q8_0_to_f16_pso = nil;
static id<MTLComputePipelineState> g_add_bias_pso = nil;
static id<MTLComputePipelineState> g_flash_attn_pso = nil;
static id<MTLComputePipelineState> g_h6_spmv_f32_pso = nil;
static id<MTLComputePipelineState> g_h6_axpy_f32_pso = nil;
static id<MTLComputePipelineState> g_h6_dot_f32_pso = nil;
static id<MTLComputePipelineState> g_h6_philox_pso = nil;

/* Persistent shared unified-memory scratch buffers (grown on demand, zero per-call allocs) */
static id<MTLBuffer> g_buf_x_f32 = nil;   static size_t g_cap_x_f32 = 0;
static id<MTLBuffer> g_buf_x_f16 = nil;   static size_t g_cap_x_f16 = 0;
static id<MTLBuffer> g_buf_w_raw = nil;   static size_t g_cap_w_raw = 0;
static id<MTLBuffer> g_buf_w_f16 = nil;   static size_t g_cap_w_f16 = 0;
static id<MTLBuffer> g_buf_y_f32 = nil;   static size_t g_cap_y_f32 = 0;
static id<MTLBuffer> g_buf_bias  = nil;   static size_t g_cap_bias  = 0;
static id<MTLBuffer> g_buf_q     = nil;   static size_t g_cap_q     = 0;
static id<MTLBuffer> g_buf_k     = nil;   static size_t g_cap_k     = 0;
static id<MTLBuffer> g_buf_v     = nil;   static size_t g_cap_v     = 0;
static id<MTLBuffer> g_buf_o     = nil;   static size_t g_cap_o     = 0;

/* Zero-copy unified-memory MTLBuffer table for mmap'd GGUF files */
#define RCRE_MAX_MMAP_REGIONS 16
typedef struct {
    const uint8_t* base;
    size_t         len;
    id<MTLBuffer>  buf;
} MetalMmapRegion;
static MetalMmapRegion g_mmap_regions[RCRE_MAX_MMAP_REGIONS];

static char g_gpu_name[128] = "CPU HAL Fallback";
static bool g_mtl_inited = false;

static const char* g_metal_shaders_src =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct Params { uint M; uint N; uint K; uint lda; uint ldb; uint ldc; float alpha; float beta; };\n"
    "kernel void rcre_sgemm(\n"
    "    device const float* A [[buffer(0)]],\n"
    "    device const float* B [[buffer(1)]],\n"
    "    device float* C       [[buffer(2)]],\n"
    "    constant Params& p    [[buffer(3)]],\n"
    "    uint2 gid             [[thread_position_in_grid]])\n"
    "{\n"
    "    uint row = gid.y; uint col = gid.x;\n"
    "    if (row >= p.M || col >= p.N) return;\n"
    "    float acc = 0.0f;\n"
    "    for (uint k = 0; k < p.K; ++k) acc += A[row * p.lda + k] * B[k * p.ldb + col];\n"
    "    float prev = (p.beta != 0.0f) ? C[row * p.ldc + col] * p.beta : 0.0f;\n"
    "    C[row * p.ldc + col] = p.alpha * acc + prev;\n"
    "}\n"
    "\n"
    "kernel void rcre_f32_to_f16(\n"
    "    device const float* src [[buffer(0)]],\n"
    "    device half* dst        [[buffer(1)]],\n"
    "    constant uint& n        [[buffer(2)]],\n"
    "    uint gid                [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid < n) dst[gid] = half(src[gid]);\n"
    "}\n"
    "\n"
    "kernel void rcre_bf16_to_f16(\n"
    "    device const ushort* src [[buffer(0)]],\n"
    "    device half* dst         [[buffer(1)]],\n"
    "    constant uint& n         [[buffer(2)]],\n"
    "    uint gid                 [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid < n) {\n"
    "        uint bits = uint(src[gid]) << 16;\n"
    "        dst[gid] = half(as_type<float>(bits));\n"
    "    }\n"
    "}\n"
    "\n"
    "struct BlockQ4_0 {\n"
    "    half  d;\n"
    "    uchar qs[16];\n"
    "};\n"
    "kernel void rcre_q4_0_to_f16(\n"
    "    device const BlockQ4_0* src [[buffer(0)]],\n"
    "    device half* dst            [[buffer(1)]],\n"
    "    constant uint& n_blocks     [[buffer(2)]],\n"
    "    uint bid                    [[thread_position_in_grid]])\n"
    "{\n"
    "    if (bid >= n_blocks) return;\n"
    "    half d = src[bid].d;\n"
    "    uint base = bid * 32u;\n"
    "    for (uint j = 0; j < 16u; ++j) {\n"
    "        uchar b = src[bid].qs[j];\n"
    "        half q0 = half(int(b & 0x0Fu) - 8);\n"
    "        half q1 = half(int(b >> 4u) - 8);\n"
    "        dst[base + j]       = d * q0;\n"
    "        dst[base + j + 16u] = d * q1;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct BlockQ8_0 {\n"
    "    half d;\n"
    "    char qs[32];\n"
    "};\n"
    "kernel void rcre_q8_0_to_f16(\n"
    "    device const BlockQ8_0* src [[buffer(0)]],\n"
    "    device half* dst            [[buffer(1)]],\n"
    "    constant uint& n_blocks     [[buffer(2)]],\n"
    "    uint bid                    [[thread_position_in_grid]])\n"
    "{\n"
    "    if (bid >= n_blocks) return;\n"
    "    half d = src[bid].d;\n"
    "    uint base = bid * 32u;\n"
    "    for (uint j = 0; j < 32u; ++j) {\n"
    "        dst[base + j] = d * half(int(src[bid].qs[j]));\n"
    "    }\n"
    "}\n"
    "\n"
    "struct BiasParams { uint M; uint N; };\n"
    "kernel void rcre_add_bias_f32(\n"
    "    device float* Y            [[buffer(0)]],\n"
    "    device const float* bias   [[buffer(1)]],\n"
    "    constant BiasParams& p     [[buffer(2)]],\n"
    "    uint2 gid                  [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.y < p.M && gid.x < p.N) {\n"
    "        Y[gid.y * p.N + gid.x] += bias[gid.x];\n"
    "    }\n"
    "}\n";

static const char* g_metal_attn_src =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct AttnParams { uint L; uint H; uint D; float scale; uint causal; };\n"
    "kernel void rcre_flash_attn_f32(\n"
    "    device const float* Q [[buffer(0)]],\n"
    "    device const float* K [[buffer(1)]],\n"
    "    device const float* V [[buffer(2)]],\n"
    "    device float* O       [[buffer(3)]],\n"
    "    constant AttnParams& p [[buffer(4)]],\n"
    "    uint2 tg_id           [[threadgroup_position_in_grid]],\n"
    "    uint tid              [[thread_index_in_threadgroup]],\n"
    "    uint tg_size          [[threads_per_threadgroup]])\n"
    "{\n"
    "    uint qi = tg_id.x;\n"
    "    uint h  = tg_id.y;\n"
    "    if (qi >= p.L || h >= p.H) return;\n"
    "    uint C = p.H * p.D;\n"
    "    uint k_end = p.causal ? (qi + 1u) : p.L;\n"
    "    device const float* q_ptr = Q + qi * C + h * p.D;\n"
    "    device float* o_ptr       = O + qi * C + h * p.D;\n"
    "    threadgroup float s_q[512];\n"
    "    threadgroup float s_o[512];\n"
    "    threadgroup float s_red[256];\n"
    "    for (uint d = tid; d < p.D; d += tg_size) {\n"
    "        s_q[d] = q_ptr[d];\n"
    "        s_o[d] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float m = -1e30f;\n"
    "    float l_sum = 0.0f;\n"
    "    for (uint ki = 0; ki < k_end; ++ki) {\n"
    "        device const float* k_ptr = K + ki * C + h * p.D;\n"
    "        float part = 0.0f;\n"
    "        for (uint d = tid; d < p.D; d += tg_size) part += s_q[d] * k_ptr[d];\n"
    "        s_red[tid] = part;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n"
    "            if (tid < s) s_red[tid] += s_red[tid + s];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        float score = s_red[0] * p.scale;\n"
    "        float m_new = max(m, score);\n"
    "        float exp_old = exp(m - m_new);\n"
    "        float w = exp(score - m_new);\n"
    "        l_sum = l_sum * exp_old + w;\n"
    "        device const float* v_ptr = V + ki * C + h * p.D;\n"
    "        for (uint d = tid; d < p.D; d += tg_size) {\n"
    "            s_o[d] = s_o[d] * exp_old + w * v_ptr[d];\n"
    "        }\n"
    "        m = m_new;\n"
    "    }\n"
    "    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;\n"
    "    for (uint d = tid; d < p.D; d += tg_size) o_ptr[d] = s_o[d] * inv_l;\n"
    "}\n";

static const char* g_metal_h6_src =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "kernel void rcre_h6_spmv_f32(\n"
    "    device const ulong* rp [[buffer(0)]],\n"
    "    device const ulong* ci [[buffer(1)]],\n"
    "    device const float* val [[buffer(2)]],\n"
    "    device const float* x  [[buffer(3)]],\n"
    "    device float* y        [[buffer(4)]],\n"
    "    constant uint& rows    [[buffer(5)]],\n"
    "    uint r                 [[thread_position_in_grid]])\n"
    "{\n"
    "    if (r >= rows) return;\n"
    "    float acc = 0.0f;\n"
    "    ulong s = rp[r];\n"
    "    ulong e = rp[r + 1ul];\n"
    "    for (ulong k = s; k < e; ++k) {\n"
    "        acc += val[k] * x[ci[k]];\n"
    "    }\n"
    "    y[r] = acc;\n"
    "}\n"
    "\n"
    "kernel void rcre_h6_axpy_f32(\n"
    "    device const float* x [[buffer(0)]],\n"
    "    device float* y       [[buffer(1)]],\n"
    "    constant float& a     [[buffer(2)]],\n"
    "    constant uint& n      [[buffer(3)]],\n"
    "    uint i                [[thread_position_in_grid]])\n"
    "{\n"
    "    if (i < n) y[i] = a * x[i] + y[i];\n"
    "}\n"
    "\n"
    "kernel void rcre_h6_dot_f32(\n"
    "    device const float* x [[buffer(0)]],\n"
    "    device const float* y [[buffer(1)]],\n"
    "    device float* out     [[buffer(2)]],\n"
    "    constant uint& n      [[buffer(3)]],\n"
    "    uint tid              [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float s[256];\n"
    "    float acc = 0.0f;\n"
    "    for (uint i = tid; i < n; i += 256u) acc += x[i] * y[i];\n"
    "    s[tid] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint stride = 128u; stride > 0u; stride >>= 1) {\n"
    "        if (tid < stride) s[tid] += s[tid + stride];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) out[0] = s[0];\n"
    "}\n"
    "\n"
    "struct PhiloxParams {\n"
    "    uint  n;\n"
    "    uint  _pad;\n"
    "    ulong counter0;\n"
    "    ulong key;\n"
    "};\n"
    "kernel void rcre_h6_philox4x32_fill(\n"
    "    device uint* out           [[buffer(0)]],\n"
    "    constant PhiloxParams& p   [[buffer(1)]],\n"
    "    uint w4                    [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong base = (ulong)w4 * 4ul;\n"
    "    if (base >= (ulong)p.n) return;\n"
    "    ulong ctr = p.counter0 + (ulong)w4;\n"
    "    uint4 c = uint4((uint)(ctr & 0xFFFFFFFFul), (uint)(ctr >> 32), 0u, 0u);\n"
    "    uint2 k = uint2((uint)(p.key & 0xFFFFFFFFul), (uint)(p.key >> 32));\n"
    "    const uint W0 = 0x9E3779B9u;\n"
    "    const uint W1 = 0xBB67AE85u;\n"
    "    const uint M0 = 0xD2511F53u;\n"
    "    const uint M1 = 0xCD9E8D57u;\n"
    "    for (int r = 0; r < 10; ++r) {\n"
    "        uint lo0 = M0 * c.x;\n"
    "        uint hi0 = mulhi(M0, c.x);\n"
    "        uint lo1 = M1 * c.z;\n"
    "        uint hi1 = mulhi(M1, c.z);\n"
    "        uint4 nc;\n"
    "        nc.x = hi1 ^ c.y ^ k.x;\n"
    "        nc.y = lo1;\n"
    "        nc.z = hi0 ^ c.w ^ k.y;\n"
    "        nc.w = lo0;\n"
    "        c = nc;\n"
    "        k.x += W0;\n"
    "        k.y += W1;\n"
    "    }\n"
    "    if (base + 0ul < (ulong)p.n) out[base + 0ul] = c.x;\n"
    "    if (base + 1ul < (ulong)p.n) out[base + 1ul] = c.y;\n"
    "    if (base + 2ul < (ulong)p.n) out[base + 2ul] = c.z;\n"
    "    if (base + 3ul < (ulong)p.n) out[base + 3ul] = c.w;\n"
    "}\n";

static id<MTLBuffer> ensure_shared_buf(id<MTLBuffer> __strong * slot, size_t* cap, size_t need) {
    if (need == 0) need = 64;
    if (*slot && *cap >= need) return *slot;
    size_t alloc_sz = (need + 4095U) & ~(size_t)4095U;
    if (*cap > 0 && alloc_sz < (*cap) * 2U && (*cap) * 2U <= 512ULL * 1024ULL * 1024ULL) {
        alloc_sz = (*cap) * 2U;
    }
    id<MTLBuffer> b = [g_mtl_device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
    if (!b) return nil;
    *slot = b;
    *cap = alloc_sz;
    return b;
}

static bool find_mmap_mtlbuf(const void* ptr, size_t bytes, id<MTLBuffer> __autoreleasing * out_buf, size_t* out_off) {
    const uint8_t* p = (const uint8_t*)ptr;
    for (int i = 0; i < RCRE_MAX_MMAP_REGIONS; ++i) {
        if (g_mmap_regions[i].buf && p >= g_mmap_regions[i].base) {
            size_t off = (size_t)(p - g_mmap_regions[i].base);
            if (off <= g_mmap_regions[i].len && bytes <= g_mmap_regions[i].len - off) {
                *out_buf = g_mmap_regions[i].buf;
                *out_off = off;
                return true;
            }
        }
    }
    return false;
}

static void rcre_metal_ensure_init(void) {
    if (g_mtl_inited) return;
    g_mtl_inited = true;

    @autoreleasepool {
        g_mtl_device = MTLCreateSystemDefaultDevice();
        if (!g_mtl_device) return;
        g_mtl_queue = [g_mtl_device newCommandQueue];
        if (!g_mtl_queue) { g_mtl_device = nil; return; }

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:g_metal_shaders_src];
        id<MTLLibrary> lib = [g_mtl_device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            if (err) fprintf(stderr, "[RCRE Metal] Shader compile error: %s\n", [[err localizedDescription] UTF8String]);
            g_mtl_device = nil;
            return;
        }

        auto make_pso = ^id<MTLComputePipelineState>(NSString* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return (id<MTLComputePipelineState>)nil;
            NSError* perr = nil;
            return [g_mtl_device newComputePipelineStateWithFunction:fn error:&perr];
        };

        g_gemm_pso        = make_pso(@"rcre_sgemm");
        g_f32_to_f16_pso  = make_pso(@"rcre_f32_to_f16");
        g_bf16_to_f16_pso = make_pso(@"rcre_bf16_to_f16");
        g_q4_0_to_f16_pso = make_pso(@"rcre_q4_0_to_f16");
        g_q8_0_to_f16_pso = make_pso(@"rcre_q8_0_to_f16");
        g_add_bias_pso    = make_pso(@"rcre_add_bias_f32");

        NSString* asrc = [NSString stringWithUTF8String:g_metal_attn_src];
        id<MTLLibrary> alib = [g_mtl_device newLibraryWithSource:asrc options:nil error:&err];
        if (alib) {
            id<MTLFunction> afn = [alib newFunctionWithName:@"rcre_flash_attn_f32"];
            if (afn) g_flash_attn_pso = [g_mtl_device newComputePipelineStateWithFunction:afn error:&err];
        }

        NSString* h6src = [NSString stringWithUTF8String:g_metal_h6_src];
        NSError* h6err = nil;
        id<MTLLibrary> h6lib = [g_mtl_device newLibraryWithSource:h6src options:nil error:&h6err];
        if (h6lib) {
            id<MTLFunction> f_spmv = [h6lib newFunctionWithName:@"rcre_h6_spmv_f32"];
            id<MTLFunction> f_axpy = [h6lib newFunctionWithName:@"rcre_h6_axpy_f32"];
            id<MTLFunction> f_dot  = [h6lib newFunctionWithName:@"rcre_h6_dot_f32"];
            id<MTLFunction> f_phil = [h6lib newFunctionWithName:@"rcre_h6_philox4x32_fill"];
            if (f_spmv) g_h6_spmv_f32_pso = [g_mtl_device newComputePipelineStateWithFunction:f_spmv error:&h6err];
            if (f_axpy) g_h6_axpy_f32_pso = [g_mtl_device newComputePipelineStateWithFunction:f_axpy error:&h6err];
            if (f_dot)  g_h6_dot_f32_pso  = [g_mtl_device newComputePipelineStateWithFunction:f_dot error:&h6err];
            if (f_phil) g_h6_philox_pso   = [g_mtl_device newComputePipelineStateWithFunction:f_phil error:&h6err];
        } else if (h6err) {
            fprintf(stderr, "[RCRE Metal] H6 shader compile error: %s\n", [[h6err localizedDescription] UTF8String]);
        }

        if (!g_gemm_pso || !g_f32_to_f16_pso || !g_q4_0_to_f16_pso || !g_q8_0_to_f16_pso || !g_add_bias_pso) {
            g_mtl_device = nil;
            return;
        }

        snprintf(g_gpu_name, sizeof(g_gpu_name), "%s (Metal + MPS)", [[g_mtl_device name] UTF8String]);
    }
}

RCRE_NODISCARD bool rcre_gpu_is_available(void) {
    rcre_metal_ensure_init();
    return g_mtl_device != nil && g_gemm_pso != nil;
}

RCRE_NODISCARD const char* rcre_gpu_device_name(void) {
    rcre_metal_ensure_init();
    return g_gpu_name;
}

RCRE_NODISCARD int rcre_gpu_gemm_f32(
    size_t M, size_t N, size_t K,
    float alpha,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float beta,
    float* C, size_t ldc
) {
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    rcre_metal_ensure_init();

    if (!g_mtl_device || !g_gemm_pso || M * N < 4096) {
        rcre_hal_init();
        rcre_hal.gemm_f32(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return RCRE_OK;
    }

    @autoreleasepool {
        size_t bytesA = M * lda * sizeof(float);
        size_t bytesB = K * ldb * sizeof(float);
        size_t bytesC = M * ldc * sizeof(float);

        id<MTLBuffer> bufA = [g_mtl_device newBufferWithBytes:A length:bytesA options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [g_mtl_device newBufferWithBytes:B length:bytesB options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [g_mtl_device newBufferWithBytes:C length:bytesC options:MTLResourceStorageModeShared];
        if (!bufA || !bufB || !bufC) {
            rcre_hal_init();
            rcre_hal.gemm_f32(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return RCRE_OK;
        }

        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:lda * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:ldb * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:ldc * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:dC];

        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_mtl_device
            transposeLeft:NO transposeRight:NO
            resultRows:M resultColumns:N interiorColumns:K
            alpha:(double)alpha beta:(double)beta];

        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        [cmd commit];
        [cmd waitUntilCompleted];
        memcpy(C, [bufC contents], bytesC);
    }
    return RCRE_OK;
}

static size_t quant_weight_byte_size(uint32_t wtype, size_t numel) {
    switch (wtype) {
        case RCRE_QTYPE_F32:  return numel * 4U;
        case RCRE_QTYPE_F16:
        case RCRE_QTYPE_BF16: return numel * 2U;
        case RCRE_QTYPE_Q4_0: return ((numel + 31U) / 32U) * sizeof(RCRE_BlockQ4_0);
        case RCRE_QTYPE_Q8_0: return ((numel + 31U) / 32U) * sizeof(RCRE_BlockQ8_0);
        default: return 0;
    }
}

static void cpu_linear_quant_fallback(
    size_t M, size_t N, size_t K,
    const float* X, const void* W_raw, uint32_t wtype,
    const float* bias, float* Y)
{
    /* Dequantize W to temporary F32 row-by-row or block, then use HAL GEMM / dot */
    float* w_f32 = (float*)malloc(N * K * sizeof(float));
    if (!w_f32) return;
    size_t numel = N * K;
    if (wtype == RCRE_QTYPE_F32) {
        memcpy(w_f32, W_raw, numel * sizeof(float));
    } else if (wtype == RCRE_QTYPE_F16) {
        rcre_f16_to_f32(W_raw, w_f32, numel);
    } else if (wtype == RCRE_QTYPE_BF16) {
        rcre_bf16_to_f32(W_raw, w_f32, numel);
    } else if (wtype == RCRE_QTYPE_Q4_0) {
        rcre_dequantize_q4_0(W_raw, w_f32, numel);
    } else if (wtype == RCRE_QTYPE_Q8_0) {
        rcre_dequantize_q8_0(W_raw, w_f32, numel);
    } else {
        free(w_f32);
        return;
    }

    rcre_hal_init();
    for (size_t m = 0; m < M; ++m) {
        const float* xm = X + m * K;
        float* ym = Y + m * N;
        for (size_t n = 0; n < N; ++n) {
            float acc = rcre_hal.dot_f32(xm, w_f32 + n * K, K);
            if (bias) acc += bias[n];
            ym[n] = acc;
        }
    }
    free(w_f32);
}

RCRE_NODISCARD int rcre_gpu_linear_quant(
    size_t M, size_t N, size_t K,
    const float* X,
    const void* W_raw,
    uint32_t qtype,
    const float* bias,
    float* Y
) {
    if (!X || !W_raw || !Y || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    size_t w_numel = N * K;
    size_t w_bytes = quant_weight_byte_size(qtype, w_numel);
    if (w_bytes == 0) return RCRE_ERR_INVALID_ARG;

    rcre_metal_ensure_init();
    /* For tiny ops or non-aligned quantized shapes, use CPU fallback */
    bool quant_ok = (qtype == RCRE_QTYPE_F32 ||
                     qtype == RCRE_QTYPE_F16 ||
                     qtype == RCRE_QTYPE_BF16 ||
                     ((qtype == RCRE_QTYPE_Q4_0 || qtype == RCRE_QTYPE_Q8_0) && (w_numel % 32U) == 0));

    if (!g_mtl_device || !quant_ok || (M * N * K) < 65536ULL) {
        cpu_linear_quant_fallback(M, N, K, X, W_raw, qtype, bias, Y);
        return RCRE_OK;
    }

    @autoreleasepool {
        size_t x_numel = M * K;
        size_t y_numel = M * N;

        id<MTLBuffer> bX32 = ensure_shared_buf(&g_buf_x_f32, &g_cap_x_f32, x_numel * sizeof(float));
        id<MTLBuffer> bX16 = ensure_shared_buf(&g_buf_x_f16, &g_cap_x_f16, x_numel * sizeof(uint16_t));
        id<MTLBuffer> bWraw = nil;
        size_t w_off = 0;
        bool zero_copy_w = find_mmap_mtlbuf(W_raw, w_bytes, &bWraw, &w_off);
        if (!zero_copy_w) {
            bWraw = ensure_shared_buf(&g_buf_w_raw, &g_cap_w_raw, w_bytes);
            w_off = 0;
        }
        id<MTLBuffer> bW16 = (qtype == RCRE_QTYPE_F16 && !zero_copy_w)
                                 ? bWraw
                                 : ((qtype == RCRE_QTYPE_F16 && zero_copy_w && (w_off % 16U) == 0)
                                        ? bWraw
                                        : ensure_shared_buf(&g_buf_w_f16, &g_cap_w_f16, w_numel * sizeof(uint16_t)));
        size_t w16_off = (bW16 == bWraw) ? w_off : 0;
        id<MTLBuffer> bY32 = ensure_shared_buf(&g_buf_y_f32, &g_cap_y_f32, y_numel * sizeof(float));
        id<MTLBuffer> bBias = bias ? ensure_shared_buf(&g_buf_bias, &g_cap_bias, N * sizeof(float)) : nil;

        if (!bX32 || !bX16 || !bWraw || !bW16 || !bY32 || (bias && !bBias)) {
            cpu_linear_quant_fallback(M, N, K, X, W_raw, qtype, bias, Y);
            return RCRE_OK;
        }

        memcpy([bX32 contents], X, x_numel * sizeof(float));
        if (!zero_copy_w) memcpy([bWraw contents], W_raw, w_bytes);
        if (qtype == RCRE_QTYPE_F16 && bW16 != bWraw) {
            memcpy([bW16 contents], W_raw, w_bytes);
        }
        if (bias) memcpy([bBias contents], bias, N * sizeof(float));

        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];

        /* 1. Cast X (F32 -> F16) and dequantize W (-> F16) in one compute encoder */
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        {
            uint32_t xn = (uint32_t)x_numel;
            [enc setComputePipelineState:g_f32_to_f16_pso];
            [enc setBuffer:bX32 offset:0 atIndex:0];
            [enc setBuffer:bX16 offset:0 atIndex:1];
            [enc setBytes:&xn length:sizeof(xn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(xn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (qtype == RCRE_QTYPE_F32) {
            uint32_t wn = (uint32_t)w_numel;
            [enc setComputePipelineState:g_f32_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&wn length:sizeof(wn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (qtype == RCRE_QTYPE_BF16) {
            uint32_t wn = (uint32_t)w_numel;
            [enc setComputePipelineState:g_bf16_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&wn length:sizeof(wn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (qtype == RCRE_QTYPE_Q4_0) {
            uint32_t nb = (uint32_t)(w_numel / 32U);
            [enc setComputePipelineState:g_q4_0_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&nb length:sizeof(nb) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (qtype == RCRE_QTYPE_Q8_0) {
            uint32_t nb = (uint32_t)(w_numel / 32U);
            [enc setComputePipelineState:g_q8_0_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&nb length:sizeof(nb) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];

        /* 2. Hardware MPSMatrixMultiplication: Y_f32[M, N] = X_f16[M, K] @ W_f16[N, K]^T */
        MPSMatrixDescriptor* dX = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:K * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix* mX = [[MPSMatrix alloc] initWithBuffer:bX16 descriptor:dX];
        MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:bW16 offset:w16_off descriptor:dW];
        MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:bY32 descriptor:dY];

        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_mtl_device
            transposeLeft:NO transposeRight:YES
            resultRows:M resultColumns:N interiorColumns:K
            alpha:1.0 beta:0.0];
        [mm encodeToCommandBuffer:cmd leftMatrix:mX rightMatrix:mW resultMatrix:mY];

        /* 3. Optional bias epilogue */
        if (bias) {
            id<MTLComputeCommandEncoder> benc = [cmd computeCommandEncoder];
            struct { uint32_t M; uint32_t N; } bp = { (uint32_t)M, (uint32_t)N };
            [benc setComputePipelineState:g_add_bias_pso];
            [benc setBuffer:bY32 offset:0 atIndex:0];
            [benc setBuffer:bBias offset:0 atIndex:1];
            [benc setBytes:&bp length:sizeof(bp) atIndex:2];
            [benc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [benc endEncoding];
        }

        [cmd commit];
        [cmd waitUntilCompleted];
        memcpy(Y, [bY32 contents], y_numel * sizeof(float));
    }
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_gpu_gemm_nt_f32(
    size_t M, size_t N, size_t K,
    const float* A,
    const float* B,
    const float* bias,
    float* C
) {
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    rcre_metal_ensure_init();
    if (!g_mtl_device || (M * N * K) < 65536ULL) {
        cpu_linear_quant_fallback(M, N, K, A, B, RCRE_QTYPE_F32, bias, C);
        return RCRE_OK;
    }

    @autoreleasepool {
        size_t a_bytes = M * K * sizeof(float);
        size_t b_bytes = N * K * sizeof(float);
        size_t c_bytes = M * N * sizeof(float);

        id<MTLBuffer> bA = ensure_shared_buf(&g_buf_x_f32, &g_cap_x_f32, a_bytes);
        id<MTLBuffer> bB = ensure_shared_buf(&g_buf_w_raw, &g_cap_w_raw, b_bytes);
        id<MTLBuffer> bC = ensure_shared_buf(&g_buf_y_f32, &g_cap_y_f32, c_bytes);
        id<MTLBuffer> bBias = bias ? ensure_shared_buf(&g_buf_bias, &g_cap_bias, N * sizeof(float)) : nil;
        if (!bA || !bB || !bC || (bias && !bBias)) {
            cpu_linear_quant_fallback(M, N, K, A, B, RCRE_QTYPE_F32, bias, C);
            return RCRE_OK;
        }

        memcpy([bA contents], A, a_bytes);
        memcpy([bB contents], B, b_bytes);
        if (bias) memcpy([bBias contents], bias, N * sizeof(float));

        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:K * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC descriptor:dC];

        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_mtl_device
            transposeLeft:NO transposeRight:YES
            resultRows:M resultColumns:N interiorColumns:K
            alpha:1.0 beta:0.0];

        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        if (bias) {
            id<MTLComputeCommandEncoder> benc = [cmd computeCommandEncoder];
            struct { uint32_t M; uint32_t N; } bp = { (uint32_t)M, (uint32_t)N };
            [benc setComputePipelineState:g_add_bias_pso];
            [benc setBuffer:bC offset:0 atIndex:0];
            [benc setBuffer:bBias offset:0 atIndex:1];
            [benc setBytes:&bp length:sizeof(bp) atIndex:2];
            [benc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [benc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        memcpy(C, [bC contents], c_bytes);
    }
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_gpu_flash_attention(
    float* out,
    const float* Q, const float* K, const float* V,
    size_t L, size_t n_heads, size_t head_dim,
    float scale, bool causal)
{
    if (!out || !Q || !K || !V || L == 0 || n_heads == 0 || head_dim == 0 || head_dim > 512) {
        return RCRE_ERR_INVALID_ARG;
    }
    rcre_metal_ensure_init();
    if (!g_mtl_device || !g_flash_attn_pso || (L * L * n_heads < 16384ULL)) {
        return RCRE_ERR_UNSUPPORTED_OP;
    }

    @autoreleasepool {
        size_t bytes = L * n_heads * head_dim * sizeof(float);
        id<MTLBuffer> bQ = ensure_shared_buf(&g_buf_q, &g_cap_q, bytes);
        id<MTLBuffer> bK = ensure_shared_buf(&g_buf_k, &g_cap_k, bytes);
        id<MTLBuffer> bV = ensure_shared_buf(&g_buf_v, &g_cap_v, bytes);
        id<MTLBuffer> bO = ensure_shared_buf(&g_buf_o, &g_cap_o, bytes);
        if (!bQ || !bK || !bV || !bO) return RCRE_ERR_OUT_OF_MEMORY;

        memcpy([bQ contents], Q, bytes);
        memcpy([bK contents], K, bytes);
        memcpy([bV contents], V, bytes);

        struct { uint32_t L, H, D; float scale; uint32_t causal; } ap = {
            (uint32_t)L, (uint32_t)n_heads, (uint32_t)head_dim, scale, causal ? 1U : 0U
        };

        uint32_t tg_sz = (head_dim <= 64) ? 64U : ((head_dim <= 128) ? 128U : 256U);
        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_flash_attn_pso];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bO offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(L, n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        memcpy(out, [bO contents], bytes);
    }
    return RCRE_OK;
}

void rcre_gpu_register_mmap_region(const void* base, size_t length) {
    if (!base || length == 0) return;
    rcre_metal_ensure_init();
    if (!g_mtl_device) return;
    /* Must be page-aligned (mmap always returns page-aligned base) */
    size_t ps = (size_t)getpagesize();
    if (((uintptr_t)base % ps) != 0) return;
    size_t aligned_len = (length + ps - 1U) & ~(ps - 1U);
    @autoreleasepool {
        for (int i = 0; i < RCRE_MAX_MMAP_REGIONS; ++i) {
            if (g_mmap_regions[i].base == (const uint8_t*)base) return;
        }
        for (int i = 0; i < RCRE_MAX_MMAP_REGIONS; ++i) {
            if (!g_mmap_regions[i].buf) {
                id<MTLBuffer> b = [g_mtl_device newBufferWithBytesNoCopy:(void*)base
                                                                  length:aligned_len
                                                                 options:MTLResourceStorageModeShared
                                                             deallocator:nil];
                if (b) {
                    g_mmap_regions[i].base = (const uint8_t*)base;
                    g_mmap_regions[i].len  = length;
                    g_mmap_regions[i].buf  = b;
                }
                return;
            }
        }
    }
}

void rcre_gpu_unregister_mmap_region(const void* base) {
    if (!base) return;
    @autoreleasepool {
        for (int i = 0; i < RCRE_MAX_MMAP_REGIONS; ++i) {
            if (g_mmap_regions[i].base == (const uint8_t*)base) {
                g_mmap_regions[i].buf  = nil;
                g_mmap_regions[i].base = nullptr;
                g_mmap_regions[i].len  = 0;
                return;
            }
        }
    }
}

RCRE_NODISCARD int rcre_gpu_linear_quant_backward_x(
    size_t M, size_t N, size_t K,
    const float* dY,
    const void* W_raw,
    uint32_t qtype,
    float* dX)
{
    if (!dY || !W_raw || !dX || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    size_t w_numel = N * K;
    size_t w_bytes = quant_weight_byte_size(qtype, w_numel);
    if (w_bytes == 0) return RCRE_ERR_INVALID_ARG;

    rcre_metal_ensure_init();
    bool quant_ok = (qtype == RCRE_QTYPE_F32 ||
                     qtype == RCRE_QTYPE_F16 ||
                     qtype == RCRE_QTYPE_BF16 ||
                     ((qtype == RCRE_QTYPE_Q4_0 || qtype == RCRE_QTYPE_Q8_0) && (w_numel % 32U) == 0));

    if (!g_mtl_device || !quant_ok || (M * N * K) < 65536ULL) {
        float* w_f32 = (float*)malloc(w_numel * sizeof(float));
        if (!w_f32) return RCRE_ERR_OUT_OF_MEMORY;
        if (qtype == RCRE_QTYPE_F32)       memcpy(w_f32, W_raw, w_numel * sizeof(float));
        else if (qtype == RCRE_QTYPE_F16)  rcre_f16_to_f32(W_raw, w_f32, w_numel);
        else if (qtype == RCRE_QTYPE_BF16) rcre_bf16_to_f32(W_raw, w_f32, w_numel);
        else if (qtype == RCRE_QTYPE_Q4_0) rcre_dequantize_q4_0(W_raw, w_f32, w_numel);
        else                                        rcre_dequantize_q8_0(W_raw, w_f32, w_numel);
        rcre_hal_init();
        rcre_hal.gemm_f32(M, K, N, 1.0f, dY, N, w_f32, K, 0.0f, dX, K);
        free(w_f32);
        return RCRE_OK;
    }

    @autoreleasepool {
        size_t dy_numel = M * N;
        size_t dx_numel = M * K;

        id<MTLBuffer> bDY32 = ensure_shared_buf(&g_buf_x_f32, &g_cap_x_f32, dy_numel * sizeof(float));
        id<MTLBuffer> bDY16 = ensure_shared_buf(&g_buf_x_f16, &g_cap_x_f16, dy_numel * sizeof(uint16_t));
        id<MTLBuffer> bWraw = nil;
        size_t w_off = 0;
        bool zero_copy_w = find_mmap_mtlbuf(W_raw, w_bytes, &bWraw, &w_off);
        if (!zero_copy_w) {
            bWraw = ensure_shared_buf(&g_buf_w_raw, &g_cap_w_raw, w_bytes);
            w_off = 0;
        }
        id<MTLBuffer> bW16 = (qtype == RCRE_QTYPE_F16 && (!zero_copy_w || (w_off % 16U) == 0))
                                 ? bWraw
                                 : ensure_shared_buf(&g_buf_w_f16, &g_cap_w_f16, w_numel * sizeof(uint16_t));
        size_t w16_off = (bW16 == bWraw) ? w_off : 0;
        id<MTLBuffer> bDX32 = ensure_shared_buf(&g_buf_y_f32, &g_cap_y_f32, dx_numel * sizeof(float));
        if (!bDY32 || !bDY16 || !bWraw || !bW16 || !bDX32) return RCRE_ERR_OUT_OF_MEMORY;

        memcpy([bDY32 contents], dY, dy_numel * sizeof(float));
        if (!zero_copy_w) memcpy([bWraw contents], W_raw, w_bytes);
        if (qtype == RCRE_QTYPE_F16 && bW16 != bWraw) memcpy([bW16 contents], W_raw, w_bytes);

        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        {
            uint32_t n = (uint32_t)dy_numel;
            [enc setComputePipelineState:g_f32_to_f16_pso];
            [enc setBuffer:bDY32 offset:0 atIndex:0];
            [enc setBuffer:bDY16 offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (qtype == RCRE_QTYPE_F32) {
            uint32_t wn = (uint32_t)w_numel;
            [enc setComputePipelineState:g_f32_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&wn length:sizeof(wn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (qtype == RCRE_QTYPE_BF16) {
            uint32_t wn = (uint32_t)w_numel;
            [enc setComputePipelineState:g_bf16_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&wn length:sizeof(wn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (qtype == RCRE_QTYPE_Q4_0) {
            uint32_t nb = (uint32_t)(w_numel / 32U);
            [enc setComputePipelineState:g_q4_0_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&nb length:sizeof(nb) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (qtype == RCRE_QTYPE_Q8_0) {
            uint32_t nb = (uint32_t)(w_numel / 32U);
            [enc setComputePipelineState:g_q8_0_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&nb length:sizeof(nb) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];

        /* dX_f32[M, K] = dY_f16[M, N] @ W_f16[N, K] (transposeRight = NO) */
        MPSMatrixDescriptor* dDY = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dW  = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:K * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dDX = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix* mDY = [[MPSMatrix alloc] initWithBuffer:bDY16 descriptor:dDY];
        MPSMatrix* mW  = [[MPSMatrix alloc] initWithBuffer:bW16 offset:w16_off descriptor:dW];
        MPSMatrix* mDX = [[MPSMatrix alloc] initWithBuffer:bDX32 descriptor:dDX];

        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_mtl_device
            transposeLeft:NO transposeRight:NO
            resultRows:M resultColumns:K interiorColumns:N
            alpha:1.0 beta:0.0];
        [mm encodeToCommandBuffer:cmd leftMatrix:mDY rightMatrix:mW resultMatrix:mDX];
        [cmd commit];
        [cmd waitUntilCompleted];
        memcpy(dX, [bDX32 contents], dx_numel * sizeof(float));
    }
    return RCRE_OK;
}

static int metal_gemm_f32_ex(
    bool transA, bool transB,
    size_t M, size_t N, size_t K,
    float alpha, const float* A, const float* B, float beta, float* C)
{
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    rcre_metal_ensure_init();

    if (!g_mtl_device || (M * N * K) < 65536ULL) {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                double acc = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    float a = transA ? A[k * M + i] : A[i * K + k];
                    float b = transB ? B[j * K + k] : B[k * N + j];
                    acc += (double)a * (double)b;
                }
                C[i * N + j] = alpha * (float)acc + (beta != 0.0f ? beta * C[i * N + j] : 0.0f);
            }
        }
        return RCRE_OK;
    }

    @autoreleasepool {
        size_t a_rows = transA ? K : M, a_cols = transA ? M : K;
        size_t b_rows = transB ? N : K, b_cols = transB ? K : N;
        size_t a_bytes = a_rows * a_cols * sizeof(float);
        size_t b_bytes = b_rows * b_cols * sizeof(float);
        size_t c_bytes = M * N * sizeof(float);

        id<MTLBuffer> bA = ensure_shared_buf(&g_buf_x_f32, &g_cap_x_f32, a_bytes);
        id<MTLBuffer> bB = ensure_shared_buf(&g_buf_w_raw, &g_cap_w_raw, b_bytes);
        id<MTLBuffer> bC = ensure_shared_buf(&g_buf_y_f32, &g_cap_y_f32, c_bytes);
        if (!bA || !bB || !bC) return RCRE_ERR_OUT_OF_MEMORY;

        memcpy([bA contents], A, a_bytes);
        memcpy([bB contents], B, b_bytes);
        if (beta != 0.0f) memcpy([bC contents], C, c_bytes);

        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols rowBytes:a_cols * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols rowBytes:b_cols * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC descriptor:dC];

        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_mtl_device
            transposeLeft:(transA ? YES : NO) transposeRight:(transB ? YES : NO)
            resultRows:M resultColumns:N interiorColumns:K
            alpha:(double)alpha beta:(double)beta];

        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        [cmd commit];
        [cmd waitUntilCompleted];
        memcpy(C, [bC contents], c_bytes);
    }
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_gpu_gemm_tn_f32(
    size_t M, size_t N, size_t K,
    float alpha, const float* A, const float* B, float beta, float* C)
{
    return metal_gemm_f32_ex(true, false, M, N, K, alpha, A, B, beta, C);
}

RCRE_NODISCARD int rcre_gpu_gemm_nn_f32(
    size_t M, size_t N, size_t K,
    float alpha, const float* A, const float* B, float beta, float* C)
{
    return metal_gemm_f32_ex(false, false, M, N, K, alpha, A, B, beta, C);
}

/* ========================================================================= */
/* H6 Unified GPU Backend Registration ("metal")                             */
/* ========================================================================= */

typedef struct {
    CFTypeRef queue;
    CFTypeRef last_cmd;
} RCRE_MetalCtxPriv;

typedef struct {
    CFTypeRef cmd;
} RCRE_MetalEvent;

typedef struct {
    uint32_t M, N, K, lda, ldb, ldc;
    float alpha, beta;
} RCRE_MetalGemmParams;

typedef struct {
    uint32_t n;
    uint32_t _pad;
    uint64_t counter0;
    uint64_t key;
} RCRE_MetalPhiloxParams;

static inline void metal_ctx_set_last_cmd(RCRE_MetalCtxPriv* st, id<MTLCommandBuffer> cmd) {
    if (st->last_cmd) {
        CFRelease(st->last_cmd);
        st->last_cmd = NULL;
    }
    if (cmd) {
        st->last_cmd = CFBridgingRetain(cmd);
    }
}

static inline id<MTLCommandQueue> metal_ctx_queue(RCRE_GpuCtx* ctx) {
    if (ctx && ctx->priv) {
        return (__bridge id<MTLCommandQueue>)((RCRE_MetalCtxPriv*)ctx->priv)->queue;
    }
    return g_mtl_queue;
}

static int metal_be_available(void) {
    rcre_metal_ensure_init();
    return (g_mtl_device != nil &&
            g_gemm_pso != nil &&
            g_h6_spmv_f32_pso != nil &&
            g_h6_axpy_f32_pso != nil &&
            g_h6_dot_f32_pso != nil &&
            g_h6_philox_pso != nil) ? 1 : 0;
}

static const char* metal_be_desc(void) {
    return rcre_gpu_device_name();
}

static int metal_be_open_ctx(RCRE_GpuCtx* ctx) {
    rcre_metal_ensure_init();
    if (!g_mtl_device) return RCRE_ERR_IO;
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)calloc(1, sizeof(RCRE_MetalCtxPriv));
    if (!st) return RCRE_ERR_OUT_OF_MEMORY;
    @autoreleasepool {
        id<MTLCommandQueue> q = [g_mtl_device newCommandQueue];
        if (!q) {
            free(st);
            return RCRE_ERR_IO;
        }
        st->queue = CFBridgingRetain(q);
        st->last_cmd = NULL;
    }
    ctx->priv = st;
    return RCRE_OK;
}

static int metal_be_sync(RCRE_GpuCtx* ctx) {
    if (!ctx || !ctx->priv) return RCRE_OK;
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)ctx->priv;
    if (st->last_cmd) {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)st->last_cmd;
            [cmd waitUntilCompleted];
        }
        CFRelease(st->last_cmd);
        st->last_cmd = NULL;
    }
    return RCRE_OK;
}

static void metal_be_close_ctx(RCRE_GpuCtx* ctx) {
    if (!ctx || !ctx->priv) return;
    (void)metal_be_sync(ctx);
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)ctx->priv;
    if (st->last_cmd) {
        CFRelease(st->last_cmd);
        st->last_cmd = NULL;
    }
    if (st->queue) {
        CFRelease(st->queue);
        st->queue = NULL;
    }
    free(st);
    ctx->priv = NULL;
}

static RCRE_GpuBuf* metal_be_alloc(RCRE_GpuCtx* ctx, size_t bytes) {
    (void)ctx;
    if (bytes == 0) return NULL;
    rcre_metal_ensure_init();
    if (!g_mtl_device) return NULL;
    @autoreleasepool {
        id<MTLBuffer> buf = [g_mtl_device newBufferWithLength:bytes
                                                      options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        return (RCRE_GpuBuf*)CFBridgingRetain(buf);
    }
}

static void metal_be_free_buf(RCRE_GpuBuf* buf) {
    if (buf && buf->native) {
        CFRelease(buf->native);
        buf->native = NULL;
    }
}

static int metal_be_h2d(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, const void* src, size_t bytes) {
    if (bytes == 0 || !src) return RCRE_OK;
    (void)metal_be_sync(ctx);
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)dst->native;
        memcpy([b contents], src, bytes);
    }
    return RCRE_OK;
}

static int metal_be_d2h(RCRE_GpuCtx* ctx, void* dst, RCRE_GpuBuf* src, size_t bytes) {
    if (bytes == 0 || !dst) return RCRE_OK;
    (void)metal_be_sync(ctx);
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)src->native;
        memcpy(dst, [b contents], bytes);
    }
    return RCRE_OK;
}

static int metal_be_d2d(RCRE_GpuCtx* ctx, RCRE_GpuBuf* dst, RCRE_GpuBuf* src, size_t bytes) {
    if (bytes == 0) return RCRE_OK;
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)ctx->priv;
    if (!st || !st->queue) return RCRE_ERR_INVALID_ARG;
    @autoreleasepool {
        id<MTLCommandQueue> q = metal_ctx_queue(ctx);
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)src->native;
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)dst->native;
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromBuffer:bs sourceOffset:0 toBuffer:bd destinationOffset:0 size:bytes];
        [blit endEncoding];
        [cmd commit];
        metal_ctx_set_last_cmd(st, cmd);
    }
    return RCRE_OK;
}

static int metal_be_gemm_f32(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                             float alpha, RCRE_GpuBuf* A, size_t lda,
                             RCRE_GpuBuf* B, size_t ldb, float beta,
                             RCRE_GpuBuf* C, size_t ldc) {
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)ctx->priv;
    if (!st || !st->queue) return RCRE_ERR_INVALID_ARG;
    @autoreleasepool {
        id<MTLCommandQueue> q = metal_ctx_queue(ctx);
        id<MTLBuffer> bA = (__bridge id<MTLBuffer>)A->native;
        id<MTLBuffer> bB = (__bridge id<MTLBuffer>)B->native;
        id<MTLBuffer> bC = (__bridge id<MTLBuffer>)C->native;
        id<MTLCommandBuffer> cmd = [q commandBuffer];

        bool used_mps = false;
        if (lda >= k && ldb >= n && ldc >= n &&
            (m * lda * sizeof(float) <= A->bytes) &&
            (k * ldb * sizeof(float) <= B->bytes) &&
            (m * ldc * sizeof(float) <= C->bytes)) {
            MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                                            columns:k
                                                                           rowBytes:lda * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:k
                                                                            columns:n
                                                                           rowBytes:ldb * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                                            columns:n
                                                                           rowBytes:ldc * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrix* mA = dA ? [[MPSMatrix alloc] initWithBuffer:bA descriptor:dA] : nil;
            MPSMatrix* mB = dB ? [[MPSMatrix alloc] initWithBuffer:bB descriptor:dB] : nil;
            MPSMatrix* mC = dC ? [[MPSMatrix alloc] initWithBuffer:bC descriptor:dC] : nil;
            MPSMatrixMultiplication* mm = (mA && mB && mC)
                ? [[MPSMatrixMultiplication alloc] initWithDevice:g_mtl_device
                                                    transposeLeft:NO
                                                   transposeRight:NO
                                                       resultRows:m
                                                    resultColumns:n
                                                  interiorColumns:k
                                                            alpha:(double)alpha
                                                             beta:(double)beta]
                : nil;
            if (mm) {
                [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
                used_mps = true;
            }
        }

        if (!used_mps) {
            RCRE_MetalGemmParams p = {
                (uint32_t)m, (uint32_t)n, (uint32_t)k,
                (uint32_t)lda, (uint32_t)ldb, (uint32_t)ldc,
                alpha, beta
            };
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_gemm_pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            MTLSize tg = MTLSizeMake(16, 16, 1);
            MTLSize grid = MTLSizeMake(n, m, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
        }

        [cmd commit];
        metal_ctx_set_last_cmd(st, cmd);
    }
    return RCRE_OK;
}

static int metal_be_spmv_f32(RCRE_GpuCtx* ctx, size_t rows, RCRE_GpuBuf* rp,
                             RCRE_GpuBuf* ci, RCRE_GpuBuf* val,
                             RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (rows == 0) return RCRE_OK;
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)ctx->priv;
    if (!st || !st->queue) return RCRE_ERR_INVALID_ARG;
    @autoreleasepool {
        id<MTLCommandQueue> q = metal_ctx_queue(ctx);
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        uint32_t rcount = (uint32_t)rows;
        [enc setComputePipelineState:g_h6_spmv_f32_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)rp->native offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ci->native offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)val->native offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)x->native offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)y->native offset:0 atIndex:4];
        [enc setBytes:&rcount length:sizeof(rcount) atIndex:5];
        NSUInteger tpb = (rows < 256U) ? rows : 256U;
        [enc dispatchThreads:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tpb, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        metal_ctx_set_last_cmd(st, cmd);
    }
    return RCRE_OK;
}

static int metal_be_axpy_f32(RCRE_GpuCtx* ctx, size_t n, float a,
                             RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    if (n == 0) return RCRE_OK;
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)ctx->priv;
    if (!st || !st->queue) return RCRE_ERR_INVALID_ARG;
    @autoreleasepool {
        id<MTLCommandQueue> q = metal_ctx_queue(ctx);
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        uint32_t nu = (uint32_t)n;
        [enc setComputePipelineState:g_h6_axpy_f32_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)x->native offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)y->native offset:0 atIndex:1];
        [enc setBytes:&a length:sizeof(a) atIndex:2];
        [enc setBytes:&nu length:sizeof(nu) atIndex:3];
        NSUInteger tpb = (n < 256U) ? n : 256U;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tpb, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        metal_ctx_set_last_cmd(st, cmd);
    }
    return RCRE_OK;
}

static int metal_be_dot_f32(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* x,
                            RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)ctx->priv;
    if (!st || !st->queue) return RCRE_ERR_INVALID_ARG;
    @autoreleasepool {
        id<MTLCommandQueue> q = metal_ctx_queue(ctx);
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        uint32_t nu = (uint32_t)n;
        [enc setComputePipelineState:g_h6_dot_f32_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)x->native offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)y->native offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)out->native offset:0 atIndex:2];
        [enc setBytes:&nu length:sizeof(nu) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        metal_ctx_set_last_cmd(st, cmd);
    }
    return RCRE_OK;
}

static int metal_be_philox_fill(RCRE_GpuCtx* ctx, size_t n, uint64_t c0,
                                uint64_t key, RCRE_GpuBuf* out) {
    if (n == 0) return RCRE_OK;
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)ctx->priv;
    if (!st || !st->queue) return RCRE_ERR_INVALID_ARG;
    size_t n4 = (n + 3U) / 4U;
    @autoreleasepool {
        id<MTLCommandQueue> q = metal_ctx_queue(ctx);
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        RCRE_MetalPhiloxParams p = { (uint32_t)n, 0U, c0, key };
        [enc setComputePipelineState:g_h6_philox_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)out->native offset:0 atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        NSUInteger tpb = (n4 < 256U) ? n4 : 256U;
        [enc dispatchThreads:MTLSizeMake(n4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tpb, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        metal_ctx_set_last_cmd(st, cmd);
    }
    return RCRE_OK;
}

/* F64 ops: MSL has no native IEEE-754 double, so sync and execute zero-copy
 * directly on Apple Silicon unified-memory MTLBuffer contents. */
static inline void* metal_buf_ptr(RCRE_GpuBuf* b) {
    return [(__bridge id<MTLBuffer>)b->native contents];
}

static int metal_be_gemm_f64(RCRE_GpuCtx* ctx, size_t m, size_t n, size_t k,
                             double alpha, RCRE_GpuBuf* A, size_t lda,
                             RCRE_GpuBuf* B, size_t ldb, double beta,
                             RCRE_GpuBuf* C, size_t ldc) {
    (void)metal_be_sync(ctx);
    rcre_hal_init();
    rcre_linalg_gemm_f64(m, n, k, alpha,
                         (const double*)metal_buf_ptr(A), lda,
                         (const double*)metal_buf_ptr(B), ldb,
                         beta,
                         (double*)metal_buf_ptr(C), ldc);
    return RCRE_OK;
}

static int metal_be_spmv_f64(RCRE_GpuCtx* ctx, size_t rows, RCRE_GpuBuf* rp,
                             RCRE_GpuBuf* ci, RCRE_GpuBuf* val,
                             RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)metal_be_sync(ctx);
    RCRE_CSR_F64 A = {
        rows, rows, val->bytes / 8U,
        (size_t*)metal_buf_ptr(rp),
        (size_t*)metal_buf_ptr(ci),
        (double*)metal_buf_ptr(val)
    };
    rcre_spmv_f64(&A, (const double*)metal_buf_ptr(x), (double*)metal_buf_ptr(y));
    return RCRE_OK;
}

static int metal_be_axpy_f64(RCRE_GpuCtx* ctx, size_t n, double a,
                             RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)metal_be_sync(ctx);
    rcre_linalg_axpy_f64(n, a,
                         (const double*)metal_buf_ptr(x),
                         (double*)metal_buf_ptr(y));
    return RCRE_OK;
}

static int metal_be_dot_f64(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* x,
                            RCRE_GpuBuf* y, RCRE_GpuBuf* out) {
    (void)metal_be_sync(ctx);
    *(double*)metal_buf_ptr(out) = rcre_linalg_dot_f64(
        (const double*)metal_buf_ptr(x),
        (const double*)metal_buf_ptr(y), n);
    return RCRE_OK;
}

static int metal_be_xpby_f64(RCRE_GpuCtx* ctx, size_t n, double b,
                             RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)metal_be_sync(ctx);
    const double* xp = (const double*)metal_buf_ptr(x);
    double* yp = (double*)metal_buf_ptr(y);
    for (size_t i = 0; i < n; ++i) yp[i] = xp[i] + b * yp[i];
    return RCRE_OK;
}

static int metal_be_mul_f64(RCRE_GpuCtx* ctx, size_t n, RCRE_GpuBuf* a,
                            RCRE_GpuBuf* x, RCRE_GpuBuf* y) {
    (void)metal_be_sync(ctx);
    const double* ap = (const double*)metal_buf_ptr(a);
    const double* xp = (const double*)metal_buf_ptr(x);
    double* yp = (double*)metal_buf_ptr(y);
    for (size_t i = 0; i < n; ++i) yp[i] = ap[i] * xp[i];
    return RCRE_OK;
}

static int metal_be_cg_update_xr_f64(RCRE_GpuCtx* ctx, size_t n,
                                     RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_den,
                                     RCRE_GpuBuf* p, RCRE_GpuBuf* w,
                                     RCRE_GpuBuf* x, RCRE_GpuBuf* r) {
    (void)metal_be_sync(ctx);
    double gam = *(const double*)metal_buf_ptr(d_gam);
    double den = *(const double*)metal_buf_ptr(d_den);
    double alpha = (fabs(den) > 1e-300 && gam > 0.0) ? (gam / den) : 0.0;
    const double* pp = (const double*)metal_buf_ptr(p);
    const double* wp = (const double*)metal_buf_ptr(w);
    double* xp = (double*)metal_buf_ptr(x);
    double* rp = (double*)metal_buf_ptr(r);
    for (size_t i = 0; i < n; ++i) {
        xp[i] += alpha * pp[i];
        rp[i] -= alpha * wp[i];
    }
    return RCRE_OK;
}

static int metal_be_cg_update_p_f64(RCRE_GpuCtx* ctx, size_t n,
                                    RCRE_GpuBuf* d_gam, RCRE_GpuBuf* d_gam_new,
                                    RCRE_GpuBuf* z, RCRE_GpuBuf* p) {
    (void)metal_be_sync(ctx);
    double gam = *(const double*)metal_buf_ptr(d_gam);
    double gam_new = *(const double*)metal_buf_ptr(d_gam_new);
    double beta = (fabs(gam) > 1e-300) ? (gam_new / gam) : 0.0;
    const double* zp = (const double*)metal_buf_ptr(z);
    double* pp = (double*)metal_buf_ptr(p);
    for (size_t i = 0; i < n; ++i) {
        pp[i] = zp[i] + beta * pp[i];
    }
    return RCRE_OK;
}

static void* metal_be_event_create(RCRE_GpuCtx* ctx) {
    (void)ctx;
    return calloc(1, sizeof(RCRE_MetalEvent));
}

static void metal_be_event_destroy(RCRE_GpuCtx* ctx, void* ev) {
    (void)ctx;
    if (!ev) return;
    RCRE_MetalEvent* mev = (RCRE_MetalEvent*)ev;
    if (mev->cmd) {
        CFRelease(mev->cmd);
        mev->cmd = NULL;
    }
    free(mev);
}

static int metal_be_event_record(RCRE_GpuCtx* ctx, void* ev) {
    if (!ctx || !ctx->priv || !ev) return RCRE_ERR_INVALID_ARG;
    RCRE_MetalCtxPriv* st = (RCRE_MetalCtxPriv*)ctx->priv;
    RCRE_MetalEvent* mev = (RCRE_MetalEvent*)ev;
    if (mev->cmd) {
        CFRelease(mev->cmd);
        mev->cmd = NULL;
    }
    if (st->last_cmd) {
        mev->cmd = CFRetain(st->last_cmd);
    }
    return RCRE_OK;
}

static int metal_be_event_wait(RCRE_GpuCtx* ctx, void* ev) {
    (void)ctx;
    if (!ev) return RCRE_OK;
    RCRE_MetalEvent* mev = (RCRE_MetalEvent*)ev;
    if (mev->cmd) {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mev->cmd;
            [cmd waitUntilCompleted];
        }
        CFRelease(mev->cmd);
        mev->cmd = NULL;
    }
    return RCRE_OK;
}

static RCRE_GpuBackend g_metal_be = {
    "metal", metal_be_available, metal_be_desc,
    metal_be_alloc, metal_be_free_buf,
    metal_be_h2d, metal_be_d2h, metal_be_sync,
    metal_be_gemm_f32, metal_be_gemm_f64,
    metal_be_spmv_f32, metal_be_spmv_f64,
    metal_be_axpy_f32, metal_be_axpy_f64,
    metal_be_dot_f32, metal_be_dot_f64,
    metal_be_philox_fill,
    metal_be_open_ctx, metal_be_close_ctx,
    metal_be_h2d, metal_be_d2h, metal_be_d2d,
    metal_be_xpby_f64, metal_be_mul_f64,
    metal_be_cg_update_xr_f64, metal_be_cg_update_p_f64,
    metal_be_event_create, metal_be_event_destroy,
    metal_be_event_record, metal_be_event_wait
};

/* ========================================================================= */
/* Phase 5: Live Metal IR Driver Bridge (PSO cache + reusable shared bufs)   */
/* ========================================================================= */

#define RCRE_METAL_IR_PSO_CAP 64

typedef struct {
    uint64_t hash;
    id<MTLComputePipelineState> __strong pso;
} MetalIrPsoEntry;

static MetalIrPsoEntry g_ir_pso_cache[RCRE_METAL_IR_PSO_CAP];
static size_t g_ir_pso_count = 0;
static id<MTLBuffer> g_ir_out_buf = nil;
static size_t g_ir_out_cap = 0;
static id<MTLBuffer> g_ir_in_bufs[RCRE_IR_MAX_INPUTS];
static size_t g_ir_in_caps[RCRE_IR_MAX_INPUTS];

static int metal_ir_available(void) {
    rcre_metal_ensure_init();
    return (g_mtl_device != nil && g_mtl_queue != nil) ? 1 : 0;
}

static int metal_ir_exec_gemm_f32(size_t m, size_t n, size_t k,
                                  const float* a, const float* b, float* c) {
    if (!metal_ir_available()) return RCRE_ERR_UNSUPPORTED_OP;
    return rcre_gpu_gemm_nn_f32(m, n, k, 1.0f, a, b, 0.0f, c);
}

static int metal_ir_exec_source(uint64_t key_hash, const char* src, const char* entry_name,
                                float* out, size_t out_numel,
                                const float* const* ins, const size_t* in_numels,
                                uint8_t num_inputs) {
    if (!src || !entry_name || !out || num_inputs > RCRE_IR_MAX_INPUTS) {
        return RCRE_ERR_INVALID_ARG;
    }
    if (out_numel == 0) return RCRE_OK;
    if (!metal_ir_available()) return RCRE_ERR_UNSUPPORTED_OP;

    @autoreleasepool {
        id<MTLComputePipelineState> pso = nil;
        for (size_t i = 0; i < g_ir_pso_count; ++i) {
            if (g_ir_pso_cache[i].hash == key_hash && g_ir_pso_cache[i].pso) {
                pso = g_ir_pso_cache[i].pso;
                break;
            }
        }
        if (!pso) {
            NSError* err = nil;
            NSString* nssrc = [NSString stringWithUTF8String:src];
            id<MTLLibrary> lib = [g_mtl_device newLibraryWithSource:nssrc options:nil error:&err];
            if (!lib) {
                return RCRE_ERR_UNSUPPORTED_OP;
            }
            NSString* nsentry = [NSString stringWithUTF8String:entry_name];
            id<MTLFunction> fn = [lib newFunctionWithName:nsentry];
            if (!fn) return RCRE_ERR_UNSUPPORTED_OP;
            pso = [g_mtl_device newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) return RCRE_ERR_UNSUPPORTED_OP;
            if (g_ir_pso_count < RCRE_METAL_IR_PSO_CAP) {
                g_ir_pso_cache[g_ir_pso_count].hash = key_hash;
                g_ir_pso_cache[g_ir_pso_count].pso = pso;
                g_ir_pso_count++;
            }
        }

        size_t out_bytes = out_numel * sizeof(float);
        id<MTLBuffer> out_buf = ensure_shared_buf(&g_ir_out_buf, &g_ir_out_cap, out_bytes);
        if (!out_buf) return RCRE_ERR_OUT_OF_MEMORY;

        id<MTLBuffer> in_bufs[RCRE_IR_MAX_INPUTS];
        for (uint8_t i = 0; i < num_inputs; ++i) {
            size_t nb = in_numels[i] * sizeof(float);
            if (!ins[i] || nb == 0) return RCRE_ERR_INVALID_ARG;
            in_bufs[i] = ensure_shared_buf(&g_ir_in_bufs[i], &g_ir_in_caps[i], nb);
            if (!in_bufs[i]) return RCRE_ERR_OUT_OF_MEMORY;
            memcpy([in_bufs[i] contents], ins[i], nb);
        }

        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:out_buf offset:0 atIndex:0];
        for (uint8_t i = 0; i < num_inputs; ++i) {
            [enc setBuffer:in_bufs[i] offset:0 atIndex:(NSUInteger)(i + 1)];
        }
        uint32_t n_u32 = (uint32_t)out_numel;
        [enc setBytes:&n_u32 length:sizeof(n_u32) atIndex:(NSUInteger)(num_inputs + 1)];

        NSUInteger tg_max = pso.maxTotalThreadsPerThreadgroup;
        NSUInteger tg_w = (tg_max >= 256) ? 256 : (tg_max > 0 ? tg_max : 64);
        NSUInteger grid_w = ((NSUInteger)out_numel + tg_w - 1) / tg_w * tg_w;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)out_numel, 1, 1)
       threadsPerThreadgroup:MTLSizeMake((grid_w < tg_w) ? grid_w : tg_w, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status == MTLCommandBufferStatusError) {
            return RCRE_ERR_IO;
        }
        memcpy(out, [out_buf contents], out_bytes);
    }
    return RCRE_OK;
}

static const RCRE_IRGpuDriver g_metal_ir_driver = {
    .name = "Metal-Live-JIT",
    .available = metal_ir_available,
    .exec_source = metal_ir_exec_source,
    .exec_gemm_f32 = metal_ir_exec_gemm_f32
};

__attribute__((constructor))
static void rcre_gpu_metal_register(void) {
    rcre_gpu_register_backend("metal", &g_metal_be);
    rcre_ir_register_gpu_driver(RCRE_DEV_METAL, &g_metal_ir_driver);
}
