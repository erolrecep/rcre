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

static size_t ggml_weight_byte_size(uint32_t wtype, size_t numel) {
    switch (wtype) {
        case RCRE_GGML_TYPE_F32:  return numel * 4U;
        case RCRE_GGML_TYPE_F16:
        case RCRE_GGML_TYPE_BF16: return numel * 2U;
        case RCRE_GGML_TYPE_Q4_0: return ((numel + 31U) / 32U) * sizeof(RCRE_BlockQ4_0);
        case RCRE_GGML_TYPE_Q8_0: return ((numel + 31U) / 32U) * sizeof(RCRE_BlockQ8_0);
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
    if (wtype == RCRE_GGML_TYPE_F32) {
        memcpy(w_f32, W_raw, numel * sizeof(float));
    } else if (wtype == RCRE_GGML_TYPE_F16) {
        rcre_f16_to_f32(W_raw, w_f32, numel);
    } else if (wtype == RCRE_GGML_TYPE_BF16) {
        rcre_bf16_to_f32(W_raw, w_f32, numel);
    } else if (wtype == RCRE_GGML_TYPE_Q4_0) {
        rcre_dequantize_q4_0(W_raw, w_f32, numel);
    } else if (wtype == RCRE_GGML_TYPE_Q8_0) {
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
    uint32_t ggml_wtype,
    const float* bias,
    float* Y
) {
    if (!X || !W_raw || !Y || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    size_t w_numel = N * K;
    size_t w_bytes = ggml_weight_byte_size(ggml_wtype, w_numel);
    if (w_bytes == 0) return RCRE_ERR_INVALID_ARG;

    rcre_metal_ensure_init();
    /* For tiny ops or non-aligned quantized shapes, use CPU fallback */
    bool quant_ok = (ggml_wtype == RCRE_GGML_TYPE_F32 ||
                     ggml_wtype == RCRE_GGML_TYPE_F16 ||
                     ggml_wtype == RCRE_GGML_TYPE_BF16 ||
                     ((ggml_wtype == RCRE_GGML_TYPE_Q4_0 || ggml_wtype == RCRE_GGML_TYPE_Q8_0) && (w_numel % 32U) == 0));

    if (!g_mtl_device || !quant_ok || (M * N * K) < 65536ULL) {
        cpu_linear_quant_fallback(M, N, K, X, W_raw, ggml_wtype, bias, Y);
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
        id<MTLBuffer> bW16 = (ggml_wtype == RCRE_GGML_TYPE_F16 && !zero_copy_w)
                                 ? bWraw
                                 : ((ggml_wtype == RCRE_GGML_TYPE_F16 && zero_copy_w && (w_off % 16U) == 0)
                                        ? bWraw
                                        : ensure_shared_buf(&g_buf_w_f16, &g_cap_w_f16, w_numel * sizeof(uint16_t)));
        size_t w16_off = (bW16 == bWraw) ? w_off : 0;
        id<MTLBuffer> bY32 = ensure_shared_buf(&g_buf_y_f32, &g_cap_y_f32, y_numel * sizeof(float));
        id<MTLBuffer> bBias = bias ? ensure_shared_buf(&g_buf_bias, &g_cap_bias, N * sizeof(float)) : nil;

        if (!bX32 || !bX16 || !bWraw || !bW16 || !bY32 || (bias && !bBias)) {
            cpu_linear_quant_fallback(M, N, K, X, W_raw, ggml_wtype, bias, Y);
            return RCRE_OK;
        }

        memcpy([bX32 contents], X, x_numel * sizeof(float));
        if (!zero_copy_w) memcpy([bWraw contents], W_raw, w_bytes);
        if (ggml_wtype == RCRE_GGML_TYPE_F16 && bW16 != bWraw) {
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
        if (ggml_wtype == RCRE_GGML_TYPE_F32) {
            uint32_t wn = (uint32_t)w_numel;
            [enc setComputePipelineState:g_f32_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&wn length:sizeof(wn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (ggml_wtype == RCRE_GGML_TYPE_BF16) {
            uint32_t wn = (uint32_t)w_numel;
            [enc setComputePipelineState:g_bf16_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&wn length:sizeof(wn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (ggml_wtype == RCRE_GGML_TYPE_Q4_0) {
            uint32_t nb = (uint32_t)(w_numel / 32U);
            [enc setComputePipelineState:g_q4_0_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&nb length:sizeof(nb) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (ggml_wtype == RCRE_GGML_TYPE_Q8_0) {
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
        cpu_linear_quant_fallback(M, N, K, A, B, RCRE_GGML_TYPE_F32, bias, C);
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
            cpu_linear_quant_fallback(M, N, K, A, B, RCRE_GGML_TYPE_F32, bias, C);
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
    uint32_t ggml_wtype,
    float* dX)
{
    if (!dY || !W_raw || !dX || M == 0 || N == 0 || K == 0) return RCRE_ERR_INVALID_ARG;
    size_t w_numel = N * K;
    size_t w_bytes = ggml_weight_byte_size(ggml_wtype, w_numel);
    if (w_bytes == 0) return RCRE_ERR_INVALID_ARG;

    rcre_metal_ensure_init();
    bool quant_ok = (ggml_wtype == RCRE_GGML_TYPE_F32 ||
                     ggml_wtype == RCRE_GGML_TYPE_F16 ||
                     ggml_wtype == RCRE_GGML_TYPE_BF16 ||
                     ((ggml_wtype == RCRE_GGML_TYPE_Q4_0 || ggml_wtype == RCRE_GGML_TYPE_Q8_0) && (w_numel % 32U) == 0));

    if (!g_mtl_device || !quant_ok || (M * N * K) < 65536ULL) {
        float* w_f32 = (float*)malloc(w_numel * sizeof(float));
        if (!w_f32) return RCRE_ERR_OUT_OF_MEMORY;
        if (ggml_wtype == RCRE_GGML_TYPE_F32)       memcpy(w_f32, W_raw, w_numel * sizeof(float));
        else if (ggml_wtype == RCRE_GGML_TYPE_F16)  rcre_f16_to_f32(W_raw, w_f32, w_numel);
        else if (ggml_wtype == RCRE_GGML_TYPE_BF16) rcre_bf16_to_f32(W_raw, w_f32, w_numel);
        else if (ggml_wtype == RCRE_GGML_TYPE_Q4_0) rcre_dequantize_q4_0(W_raw, w_f32, w_numel);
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
        id<MTLBuffer> bW16 = (ggml_wtype == RCRE_GGML_TYPE_F16 && (!zero_copy_w || (w_off % 16U) == 0))
                                 ? bWraw
                                 : ensure_shared_buf(&g_buf_w_f16, &g_cap_w_f16, w_numel * sizeof(uint16_t));
        size_t w16_off = (bW16 == bWraw) ? w_off : 0;
        id<MTLBuffer> bDX32 = ensure_shared_buf(&g_buf_y_f32, &g_cap_y_f32, dx_numel * sizeof(float));
        if (!bDY32 || !bDY16 || !bWraw || !bW16 || !bDX32) return RCRE_ERR_OUT_OF_MEMORY;

        memcpy([bDY32 contents], dY, dy_numel * sizeof(float));
        if (!zero_copy_w) memcpy([bWraw contents], W_raw, w_bytes);
        if (ggml_wtype == RCRE_GGML_TYPE_F16 && bW16 != bWraw) memcpy([bW16 contents], W_raw, w_bytes);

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
        if (ggml_wtype == RCRE_GGML_TYPE_F32) {
            uint32_t wn = (uint32_t)w_numel;
            [enc setComputePipelineState:g_f32_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&wn length:sizeof(wn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (ggml_wtype == RCRE_GGML_TYPE_BF16) {
            uint32_t wn = (uint32_t)w_numel;
            [enc setComputePipelineState:g_bf16_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&wn length:sizeof(wn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (ggml_wtype == RCRE_GGML_TYPE_Q4_0) {
            uint32_t nb = (uint32_t)(w_numel / 32U);
            [enc setComputePipelineState:g_q4_0_to_f16_pso];
            [enc setBuffer:bWraw offset:w_off atIndex:0];
            [enc setBuffer:bW16 offset:0 atIndex:1];
            [enc setBytes:&nb length:sizeof(nb) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (ggml_wtype == RCRE_GGML_TYPE_Q8_0) {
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
