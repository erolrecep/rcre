/**
 * @file qwen4_metal.m
 * @brief Resident Zero-Sync Apple Metal Inference Engine for Qwen4-35B-A3B-MLX-4bit.
 *
 * Key Systems Innovations:
 *   - All 7 SafeTensors shards wrapped zero-copy via newBufferWithBytesNoCopy.
 *   - 11.5 GB 20B PLE/Engram table stays OUT of RAM via F_NOCACHE parallel pread().
 *   - Entire 40-layer forward pass + final HC mixer + 248K LM Head encoded in ONE
 *     MTLCommandBuffer per step (zero CPU-GPU stalls between layers!).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_engine.h"
#include "qwen4_shaders.h"
#include "safetensors_loader.h"
#include "rcre_llm.h"

#include <mach/mach.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define Q4_N_LAYERS  40U
#define Q4_HIDDEN    2048U
#define Q4_HC_DIM    8192U
#define Q4_HC_LR     256U
#define Q4_VOCAB     248320U
#define Q4_MAX_BATCH 512U

static double q4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

double qwen4_engine_rss_mb(void) {
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
        return (double)vm_info.phys_footprint / (1024.0 * 1024.0);
    }
    struct mach_task_basic_info info;
    mach_msg_type_number_t bcount = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &bcount) == KERN_SUCCESS) {
        return (double)info.resident_size / (1024.0 * 1024.0);
    }
    return 0.0;
}

/* Metal tensor reference inside zero-copy shard buffer (or aligned auxiliary copy) */
typedef struct {
    id<MTLBuffer> buf;
    NSUInteger    off;
} MtlRef;

typedef struct {
    MtlRef   W, S, B;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t bits;
    uint32_t w_stride;
    uint32_t s_stride;
} MtlQWeight;

typedef struct {
    MtlRef     hc_norm;
    MtlQWeight down;
    MtlQWeight up;
    MtlQWeight inject;
    bool       has_inject;
} MtlHC;

typedef struct {
    bool          is_linear;
    bool          has_ple;
    MtlHC         attn_hc;
    MtlHC         mlp_hc;

    /* Layer 1 PLE (Engram) weights + rolling conv state [9, 8192] */
    MtlQWeight    ple_key_proj;
    MtlQWeight    ple_val_proj;
    MtlRef        ple_norm_key;
    MtlRef        ple_norm_query;
    MtlRef        ple_norm_conv;
    MtlRef        ple_conv1d_w;
    id<MTLBuffer> ple_conv_state;

    /* Linear Attention (Gated DeltaNet) */
    MtlQWeight    lin_qkv;
    MtlQWeight    lin_z;
    MtlQWeight    lin_a;
    MtlQWeight    lin_b;
    MtlQWeight    lin_out;
    MtlRef        lin_conv1d_w;
    MtlRef        lin_A_log;
    MtlRef        lin_dt_bias;
    MtlRef        lin_norm_w;
    id<MTLBuffer> lin_conv_state; /* [3, 8192] F32 */
    id<MTLBuffer> lin_ssm_state;  /* [32, 128, 128] F32 */

    /* Full Attention (QSA) */
    MtlQWeight    fa_q;
    MtlQWeight    fa_k;
    MtlQWeight    fa_v;
    MtlQWeight    fa_o;
    MtlRef        fa_q_norm;
    MtlRef        fa_k_norm;
    id<MTLBuffer> fa_k_cache;     /* [2, max_seq, 256] F16 */
    id<MTLBuffer> fa_v_cache;     /* [2, max_seq, 256] F16 */

    /* 256-Expert MoE + Shared Expert */
    MtlQWeight    moe_gate;       /* 8-bit [256, 2048] */
    MtlQWeight    moe_w_gate;     /* 4-bit [256, 512, 2048] */
    MtlQWeight    moe_w_up;       /* 4-bit [256, 512, 2048] */
    MtlQWeight    moe_w_down;     /* 4-bit [256, 2048, 512] */
    MtlQWeight    sh_gate;        /* 4-bit [512, 2048] */
    MtlQWeight    sh_up;          /* 4-bit [512, 2048] */
    MtlQWeight    sh_down;        /* 4-bit [2048, 512] */
    MtlQWeight    sh_scalar_gate; /* 8-bit [1, 2048] */
} Qwen4Layer;

struct Qwen4Engine {
    ST_Model        st;
    ST_EngramTable  engram;
    Qwen4Tokenizer* tok;
    uint32_t        max_seq;
    uint32_t        cur_pos;
    char            gpu_name[128];

    id<MTLDevice>       dev;
    id<MTLCommandQueue> queue;
    NSMutableArray<id<MTLBuffer>>* shard_bufs;
    NSMutableArray<id<MTLBuffer>>* aux_bufs; /* For any unaligned small tensors */

    /* Compiled Compute Pipelines */
    id<MTLComputePipelineState> pso_q4_mm;
    id<MTLComputePipelineState> pso_q4_mm_t4;
    id<MTLComputePipelineState> pso_q8_mm;
    id<MTLComputePipelineState> pso_embed;
    id<MTLComputePipelineState> pso_rmsnorm_zero;
    id<MTLComputePipelineState> pso_silu_div4;
    id<MTLComputePipelineState> pso_hc_mix;
    id<MTLComputePipelineState> pso_hc_inject;
    id<MTLComputePipelineState> pso_ple_gate;
    id<MTLComputePipelineState> pso_ple_conv_add;
    id<MTLComputePipelineState> pso_delta_conv;
    id<MTLComputePipelineState> pso_delta_rec;
    id<MTLComputePipelineState> pso_norm_gated_sig;
    id<MTLComputePipelineState> pso_qsa_prep_q;
    id<MTLComputePipelineState> pso_qsa_prep_kv;
    id<MTLComputePipelineState> pso_qsa_attn;
    id<MTLComputePipelineState> pso_moe_topk8;
    id<MTLComputePipelineState> pso_moe_gate_up;
    id<MTLComputePipelineState> pso_moe_down_red;
    id<MTLComputePipelineState> pso_swiglu;

    /* Model Weights */
    MtlQWeight embed_tokens;
    MtlQWeight lm_head;
    MtlHC      final_hc_mixer;
    Qwen4Layer layers[Q4_N_LAYERS];

    /* Persistent Resident Activation Scratch Buffers (sized for Q4_MAX_BATCH tokens) */
    id<MTLBuffer> buf_ids;        /* [B] int32 */
    id<MTLBuffer> buf_hidden;     /* [B, 8192] */
    id<MTLBuffer> buf_normed;     /* [B, 8192] */
    id<MTLBuffer> buf_hc_lr;      /* [B, 256] */
    id<MTLBuffer> buf_hc_up;      /* [B, 8192] */
    id<MTLBuffer> buf_mixed;      /* [B, 2048] */
    id<MTLBuffer> buf_inj;        /* [B, 4] */
    id<MTLBuffer> buf_branch;     /* [B, 2048] */

    id<MTLBuffer> buf_ple_emb;    /* [B, 2048] */
    id<MTLBuffer> buf_ple_keys;   /* [B, 8192] */
    id<MTLBuffer> buf_ple_vals;   /* [B, 2048] */
    id<MTLBuffer> buf_ple_q;      /* [B, 8192] */
    id<MTLBuffer> buf_ple_gated;  /* [B, 8192] */

    id<MTLBuffer> buf_qkv_in;     /* [B, 8192] */
    id<MTLBuffer> buf_qkv_out;    /* [B, 8192] */
    id<MTLBuffer> buf_z;          /* [B, 4096] */
    id<MTLBuffer> buf_a;          /* [B, 32] */
    id<MTLBuffer> buf_b;          /* [B, 32] */
    id<MTLBuffer> buf_attn_y;     /* [B, 4096] */
    id<MTLBuffer> buf_fa_k;       /* [B, 512] */
    id<MTLBuffer> buf_fa_v;       /* [B, 512] */

    id<MTLBuffer> buf_moe_logits; /* [B, 256] */
    id<MTLBuffer> buf_moe_idx;    /* [B, 8] uint32 */
    id<MTLBuffer> buf_moe_w;      /* [B, 8] float */
    id<MTLBuffer> buf_moe_mid;    /* [B, 8, 512] */
    id<MTLBuffer> buf_sh_gate;    /* [B, 512] */
    id<MTLBuffer> buf_sh_up;      /* [B, 512] */
    id<MTLBuffer> buf_sh_out;     /* [B, 2048] */
    id<MTLBuffer> buf_sh_sc;      /* [B, 1] */
    id<MTLBuffer> buf_logits;     /* [248320] float */
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* fn) {
    NSError* err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:fn];
    if (!f) { fprintf(stderr, "[METAL] Missing function %s\n", [fn UTF8String]); return nil; }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!pso) { fprintf(stderr, "[METAL] PSO error %s: %s\n", [fn UTF8String], [[err localizedDescription] UTF8String]); }
    return pso;
}

static MtlRef bind_tensor_ref(Qwen4Engine* eng, const ST_TensorInfo* ti) {
    MtlRef r = { nil, 0 };
    if (!ti) return r;
    if ((ti->file_offset & 3ULL) == 0) {
        r.buf = eng->shard_bufs[ti->shard_idx];
        r.off = (NSUInteger)ti->file_offset;
        return r;
    }
    /* Fallback: copy misaligned small tensor to aligned private/shared MTLBuffer */
    id<MTLBuffer> b = [eng->dev newBufferWithBytes:st_data_ptr(&eng->st, ti)
                                            length:(NSUInteger)ti->nbytes
                                           options:MTLResourceStorageModeShared];
    if (b) {
        [eng->aux_bufs addObject:b];
        r.buf = b;
        r.off = 0;
    }
    return r;
}

static bool bind_ref_name(Qwen4Engine* eng, const char* name, MtlRef* out) {
    const ST_TensorInfo* ti = st_find(&eng->st, name);
    if (!ti) { fprintf(stderr, "[QWEN4] Missing tensor: %s\n", name); return false; }
    *out = bind_tensor_ref(eng, ti);
    return out->buf != nil;
}

static bool bind_qweight(Qwen4Engine* eng, const char* prefix, MtlQWeight* out) {
    ST_QWeight qw;
    if (!st_resolve_qweight(&eng->st, prefix, &qw)) {
        fprintf(stderr, "[QWEN4] Missing QWeight: %s\n", prefix);
        return false;
    }
    out->W = bind_tensor_ref(eng, qw.weight);
    out->S = bind_tensor_ref(eng, qw.scales);
    out->B = bind_tensor_ref(eng, qw.biases);
    out->out_dim  = qw.out_dim;
    out->in_dim   = qw.in_dim;
    out->bits     = qw.bits;
    out->w_stride = (qw.bits == 4U) ? (qw.in_dim / 8U) : (qw.in_dim / 4U);
    out->s_stride = qw.in_dim / 64U;
    return out->W.buf && out->S.buf && out->B.buf;
}

static bool bind_hc(Qwen4Engine* eng, const char* prefix, bool has_inject, MtlHC* out) {
    char name[256];
    out->has_inject = has_inject;
    snprintf(name, sizeof(name), "%s.hc_norm.weight", prefix);
    if (!bind_ref_name(eng, name, &out->hc_norm)) return false;
    snprintf(name, sizeof(name), "%s.input_mix_weight_down", prefix);
    if (!bind_qweight(eng, name, &out->down)) return false;
    snprintf(name, sizeof(name), "%s.input_mix_weight_up", prefix);
    if (!bind_qweight(eng, name, &out->up)) return false;
    if (has_inject) {
        snprintf(name, sizeof(name), "%s.block_inject_weight", prefix);
        if (!bind_qweight(eng, name, &out->inject)) return false;
    }
    return true;
}

/* ========================================================================= */
/* GPU Command Encoders (All Encoded Into ONE Shared Compute Encoder!)       */
/* ========================================================================= */

typedef struct { uint32_t M, N, K, w_stride, s_stride; } QMatParams;
typedef struct { uint32_t rows, G, n_groups; float eps; } NormParams;
typedef struct { uint32_t M, pos_start, max_seq; } QsaPrepParams;

static void enc_qlinear(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    const MtlQWeight* w, id<MTLBuffer> X, NSUInteger x_off,
    id<MTLBuffer> Y, NSUInteger y_off, uint32_t M)
{
    QMatParams p = { M, w->out_dim, w->in_dim, w->w_stride, w->s_stride };
    if (w->bits == 4U && M >= 4U) {
        uint32_t tg_x = (w->out_dim + 3U) / 4U;
        [enc setComputePipelineState:eng->pso_q4_mm_t4];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:w->W.buf offset:w->W.off atIndex:1];
        [enc setBuffer:w->S.buf offset:w->S.off atIndex:2];
        [enc setBuffer:w->B.buf offset:w->B.off atIndex:3];
        [enc setBuffer:Y offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, (M + 3U) / 4U, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else if (w->bits == 4U) {
        uint32_t tg_x = (w->out_dim + 7U) / 8U;
        [enc setComputePipelineState:eng->pso_q4_mm];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:w->W.buf offset:w->W.off atIndex:1];
        [enc setBuffer:w->S.buf offset:w->S.off atIndex:2];
        [enc setBuffer:w->B.buf offset:w->B.off atIndex:3];
        [enc setBuffer:Y offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        uint32_t tg_x = (w->out_dim + 3U) / 4U;
        [enc setComputePipelineState:eng->pso_q8_mm];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:w->W.buf offset:w->W.off atIndex:1];
        [enc setBuffer:w->S.buf offset:w->S.off atIndex:2];
        [enc setBuffer:w->B.buf offset:w->B.off atIndex:3];
        [enc setBuffer:Y offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
}

static void enc_rmsnorm_zero(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> X, MtlRef W, id<MTLBuffer> Y,
    uint32_t rows, uint32_t G, uint32_t n_groups)
{
    NormParams np = { rows, G, n_groups, 1e-6f };
    [enc setComputePipelineState:eng->pso_rmsnorm_zero];
    [enc setBuffer:X offset:0 atIndex:0];
    [enc setBuffer:W.buf offset:W.off atIndex:1];
    [enc setBuffer:Y offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_groups, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_hyper_connection_pre(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    const MtlHC* hc, id<MTLBuffer> hidden, uint32_t M)
{
    /* 1. normed = hc_norm(hidden) */
    enc_rmsnorm_zero(eng, enc, hidden, hc->hc_norm, eng->buf_normed, M, Q4_HIDDEN, 4U);
    /* 2. lr = silu(down(normed) / 4) */
    enc_qlinear(eng, enc, &hc->down, eng->buf_normed, 0, eng->buf_hc_lr, 0, M);
    uint32_t n_lr = M * Q4_HC_LR;
    [enc setComputePipelineState:eng->pso_silu_div4];
    [enc setBuffer:eng->buf_hc_lr offset:0 atIndex:0];
    [enc setBytes:&n_lr length:sizeof(n_lr) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(n_lr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    /* 3. up = up_proj(lr); mixed = mean(sigmoid(up) * normed, axis=-2) */
    enc_qlinear(eng, enc, &hc->up, eng->buf_hc_lr, 0, eng->buf_hc_up, 0, M);
    [enc setComputePipelineState:eng->pso_hc_mix];
    [enc setBuffer:eng->buf_hc_up offset:0 atIndex:0];
    [enc setBuffer:eng->buf_normed offset:0 atIndex:1];
    [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
    [enc setBytes:&M length:sizeof(M) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(Q4_HIDDEN, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    /* 4. Optional injection weights = block_inject_weight(normed) */
    if (hc->has_inject) {
        enc_qlinear(eng, enc, &hc->inject, eng->buf_normed, 0, eng->buf_inj, 0, M);
    }
}

static void enc_hyper_connection_inject(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc, uint32_t M)
{
    [enc setComputePipelineState:eng->pso_hc_inject];
    [enc setBuffer:eng->buf_hidden offset:0 atIndex:0];
    [enc setBuffer:eng->buf_branch offset:0 atIndex:1];
    [enc setBuffer:eng->buf_inj offset:0 atIndex:2];
    [enc setBytes:&M length:sizeof(M) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(Q4_HIDDEN, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

/* ========================================================================= */
/* Engine Lifecycle                                                          */
/* ========================================================================= */

Qwen4Engine* qwen4_engine_open(const char* model_dir, const Qwen4EngineConfig* cfg) {
    if (!model_dir) return nullptr;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[QWEN4] Apple Metal device unavailable!\n");
            return nullptr;
        }

        Qwen4Engine* eng = (Qwen4Engine*)calloc(1, sizeof(Qwen4Engine));
        if (!eng) return nullptr;
        eng->dev = dev;
        eng->queue = [dev newCommandQueue];
        snprintf(eng->gpu_name, sizeof(eng->gpu_name), "%s (Metal Native C23)", [[dev name] UTF8String]);
        eng->max_seq = (cfg && cfg->max_seq_len) ? cfg->max_seq_len : 8192U;

        double t0 = q4_now_ms();
        if (st_model_open_dir(model_dir, &eng->st) != 0) {
            qwen4_engine_close(eng);
            return nullptr;
        }

        bool use_nvme = cfg ? cfg->engram_nvme_direct : true;
        if (st_engram_init(&eng->st, use_nvme, &eng->engram) != 0) {
            fprintf(stderr, "[QWEN4] Failed to initialize 128-shard Engram table\n");
            qwen4_engine_close(eng);
            return nullptr;
        }

        char tok_path[1024];
        snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
        eng->tok = qwen4_tok_load(tok_path);
        if (!eng->tok) {
            fprintf(stderr, "[QWEN4] Failed to load tokenizer: %s\n", tok_path);
            qwen4_engine_close(eng);
            return nullptr;
        }

        /* Compile custom Qwen4 Metal shader library */
        NSMutableString* src = [NSMutableString stringWithUTF8String:kQwen4MetalSrc_Part1];
        [src appendString:[NSString stringWithUTF8String:kQwen4MetalSrc_Part2]];
        [src appendString:[NSString stringWithUTF8String:kQwen4MetalSrc_Part3]];
        [src appendString:[NSString stringWithUTF8String:kQwen4MetalSrc_Part4]];
        [src appendString:[NSString stringWithUTF8String:kQwen4MetalSrc_Part5]];

        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "[QWEN4] Metal shader compile failed: %s\n", [[err localizedDescription] UTF8String]);
            qwen4_engine_close(eng);
            return nullptr;
        }

        eng->pso_q4_mm          = make_pso(dev, lib, @"q4_affine_matmul");
        eng->pso_q4_mm_t4       = make_pso(dev, lib, @"q4_affine_matmul_t4");
        eng->pso_q8_mm          = make_pso(dev, lib, @"q8_affine_matmul");
        eng->pso_embed          = make_pso(dev, lib, @"q4_embed_tile4");
        eng->pso_rmsnorm_zero   = make_pso(dev, lib, @"qwen4_rmsnorm_zero");
        eng->pso_silu_div4      = make_pso(dev, lib, @"qwen4_silu_div4");
        eng->pso_hc_mix         = make_pso(dev, lib, @"qwen4_hc_mix_streams");
        eng->pso_hc_inject      = make_pso(dev, lib, @"qwen4_hc_inject");
        eng->pso_ple_gate       = make_pso(dev, lib, @"qwen4_ple_gate");
        eng->pso_ple_conv_add   = make_pso(dev, lib, @"qwen4_ple_conv1d_add");
        eng->pso_delta_conv     = make_pso(dev, lib, @"qwen4_delta_conv1d");
        eng->pso_delta_rec      = make_pso(dev, lib, @"qwen4_delta_recurrence");
        eng->pso_norm_gated_sig = make_pso(dev, lib, @"qwen4_rmsnorm_gated_sigmoid");
        eng->pso_qsa_prep_q     = make_pso(dev, lib, @"qwen4_qsa_prep_q");
        eng->pso_qsa_prep_kv    = make_pso(dev, lib, @"qwen4_qsa_prep_kv");
        eng->pso_qsa_attn       = make_pso(dev, lib, @"qwen4_qsa_gqa_attn");
        eng->pso_moe_topk8      = make_pso(dev, lib, @"qwen4_moe_topk8");
        eng->pso_moe_gate_up    = make_pso(dev, lib, @"q4_moe_gate_up_silu");
        eng->pso_moe_down_red   = make_pso(dev, lib, @"q4_moe_down_reduce");
        eng->pso_swiglu         = make_pso(dev, lib, @"qwen4_swiglu");
        if (!eng->pso_q4_mm || !eng->pso_moe_down_red || !eng->pso_delta_rec || !eng->pso_qsa_attn) {
            qwen4_engine_close(eng);
            return nullptr;
        }

        /* Zero-copy wrap all SafeTensors shards into MTLBuffers (demand-paged!) */
        eng->shard_bufs = [NSMutableArray arrayWithCapacity:eng->st.n_shards];
        eng->aux_bufs   = [NSMutableArray array];
        size_t ps = (size_t)getpagesize();
        for (size_t i = 0; i < eng->st.n_shards; ++i) {
            size_t alen = (eng->st.shards[i].file_size + ps - 1U) & ~(ps - 1U);
            id<MTLBuffer> sb = [dev newBufferWithBytesNoCopy:(void*)eng->st.shards[i].mmap_base
                                                      length:alen
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
            if (!sb) {
                fprintf(stderr, "[QWEN4] newBufferWithBytesNoCopy failed on shard %zu\n", i);
                qwen4_engine_close(eng);
                return nullptr;
            }
            [eng->shard_bufs addObject:sb];
        }

        /* Bind all Qwen4-35B-A3B tensors */
        bool ok = true;
        ok = ok && bind_qweight(eng, "language_model.model.embed_tokens", &eng->embed_tokens);
        ok = ok && bind_qweight(eng, "language_model.lm_head", &eng->lm_head);
        ok = ok && bind_hc(eng, "language_model.model.hyper_connection_mixer", false, &eng->final_hc_mixer);

        char pfx[256], nm[256];
        for (uint32_t l = 0; l < Q4_N_LAYERS && ok; ++l) {
            Qwen4Layer* ly = &eng->layers[l];
            ly->is_linear = (((l + 1U) % 4U) != 0U);
            ly->has_ple   = (l == 1U);

            snprintf(pfx, sizeof(pfx), "language_model.model.layers.%u.attn_hyper_connection", l);
            ok = ok && bind_hc(eng, pfx, true, &ly->attn_hc);
            snprintf(pfx, sizeof(pfx), "language_model.model.layers.%u.mlp_hyper_connection", l);
            ok = ok && bind_hc(eng, pfx, true, &ly->mlp_hc);

            if (ly->has_ple) {
                ok = ok && bind_qweight(eng, "language_model.model.layers.1.ple.key_proj", &ly->ple_key_proj);
                ok = ok && bind_qweight(eng, "language_model.model.layers.1.ple.value_proj", &ly->ple_val_proj);
                ok = ok && bind_ref_name(eng, "language_model.model.layers.1.ple.norm_key.weight", &ly->ple_norm_key);
                ok = ok && bind_ref_name(eng, "language_model.model.layers.1.ple.norm_query.weight", &ly->ple_norm_query);
                ok = ok && bind_ref_name(eng, "language_model.model.layers.1.ple.norm_conv.weight", &ly->ple_norm_conv);
                ok = ok && bind_ref_name(eng, "language_model.model.layers.1.ple.conv1d.weight", &ly->ple_conv1d_w);
                ly->ple_conv_state = [dev newBufferWithLength:(9U * Q4_HC_DIM * sizeof(float)) options:MTLResourceStorageModeShared];
            }

            if (ly->is_linear) {
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.linear_attn.in_proj_qkv", l); ok = ok && bind_qweight(eng, nm, &ly->lin_qkv);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.linear_attn.in_proj_z", l);   ok = ok && bind_qweight(eng, nm, &ly->lin_z);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.linear_attn.in_proj_a", l);   ok = ok && bind_qweight(eng, nm, &ly->lin_a);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.linear_attn.in_proj_b", l);   ok = ok && bind_qweight(eng, nm, &ly->lin_b);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.linear_attn.out_proj", l);    ok = ok && bind_qweight(eng, nm, &ly->lin_out);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.linear_attn.conv1d.weight", l); ok = ok && bind_ref_name(eng, nm, &ly->lin_conv1d_w);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.linear_attn.A_log", l);         ok = ok && bind_ref_name(eng, nm, &ly->lin_A_log);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.linear_attn.dt_bias", l);       ok = ok && bind_ref_name(eng, nm, &ly->lin_dt_bias);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.linear_attn.norm.weight", l);   ok = ok && bind_ref_name(eng, nm, &ly->lin_norm_w);
                ly->lin_conv_state = [dev newBufferWithLength:(3U * Q4_HC_DIM * sizeof(float)) options:MTLResourceStorageModeShared];
                ly->lin_ssm_state  = [dev newBufferWithLength:(32U * 128U * 128U * sizeof(float)) options:MTLResourceStorageModeShared];
            } else {
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.self_attn.q_proj", l); ok = ok && bind_qweight(eng, nm, &ly->fa_q);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.self_attn.k_proj", l); ok = ok && bind_qweight(eng, nm, &ly->fa_k);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.self_attn.v_proj", l); ok = ok && bind_qweight(eng, nm, &ly->fa_v);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.self_attn.o_proj", l); ok = ok && bind_qweight(eng, nm, &ly->fa_o);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.self_attn.q_norm.weight", l); ok = ok && bind_ref_name(eng, nm, &ly->fa_q_norm);
                snprintf(nm, sizeof(nm), "language_model.model.layers.%u.self_attn.k_norm.weight", l); ok = ok && bind_ref_name(eng, nm, &ly->fa_k_norm);
                ly->fa_k_cache = [dev newBufferWithLength:(2ULL * eng->max_seq * 256U * sizeof(uint16_t)) options:MTLResourceStorageModeShared];
                ly->fa_v_cache = [dev newBufferWithLength:(2ULL * eng->max_seq * 256U * sizeof(uint16_t)) options:MTLResourceStorageModeShared];
            }

            snprintf(nm, sizeof(nm), "language_model.model.layers.%u.mlp.gate", l);                 ok = ok && bind_qweight(eng, nm, &ly->moe_gate);
            snprintf(nm, sizeof(nm), "language_model.model.layers.%u.mlp.switch_mlp.gate_proj", l); ok = ok && bind_qweight(eng, nm, &ly->moe_w_gate);
            snprintf(nm, sizeof(nm), "language_model.model.layers.%u.mlp.switch_mlp.up_proj", l);   ok = ok && bind_qweight(eng, nm, &ly->moe_w_up);
            snprintf(nm, sizeof(nm), "language_model.model.layers.%u.mlp.switch_mlp.down_proj", l); ok = ok && bind_qweight(eng, nm, &ly->moe_w_down);
            snprintf(nm, sizeof(nm), "language_model.model.layers.%u.mlp.shared_expert.gate_proj", l); ok = ok && bind_qweight(eng, nm, &ly->sh_gate);
            snprintf(nm, sizeof(nm), "language_model.model.layers.%u.mlp.shared_expert.up_proj", l);   ok = ok && bind_qweight(eng, nm, &ly->sh_up);
            snprintf(nm, sizeof(nm), "language_model.model.layers.%u.mlp.shared_expert.down_proj", l); ok = ok && bind_qweight(eng, nm, &ly->sh_down);
            snprintf(nm, sizeof(nm), "language_model.model.layers.%u.mlp.shared_expert_gate", l);      ok = ok && bind_qweight(eng, nm, &ly->sh_scalar_gate);
        }

        if (!ok) {
            qwen4_engine_close(eng);
            return nullptr;
        }

        /* Allocate persistent GPU scratch buffers (shared unified memory, zero per-token allocs) */
        const size_t B = Q4_MAX_BATCH;
        eng->buf_ids        = [dev newBufferWithLength:(B * sizeof(int32_t))          options:MTLResourceStorageModeShared];
        eng->buf_hidden     = [dev newBufferWithLength:(B * 8192U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_normed     = [dev newBufferWithLength:(B * 8192U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_hc_lr      = [dev newBufferWithLength:(B * 256U  * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_hc_up      = [dev newBufferWithLength:(B * 8192U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_mixed      = [dev newBufferWithLength:(B * 2048U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_inj        = [dev newBufferWithLength:(B * 4U    * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_branch     = [dev newBufferWithLength:(B * 2048U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_ple_emb    = [dev newBufferWithLength:(B * 2048U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_ple_keys   = [dev newBufferWithLength:(B * 8192U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_ple_vals   = [dev newBufferWithLength:(B * 2048U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_ple_q      = [dev newBufferWithLength:(B * 8192U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_ple_gated  = [dev newBufferWithLength:(B * 8192U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_qkv_in     = [dev newBufferWithLength:(B * 8192U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_qkv_out    = [dev newBufferWithLength:(B * 8192U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_z          = [dev newBufferWithLength:(B * 4096U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_a          = [dev newBufferWithLength:(B * 32U   * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_b          = [dev newBufferWithLength:(B * 32U   * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_attn_y     = [dev newBufferWithLength:(B * 4096U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_fa_k       = [dev newBufferWithLength:(B * 512U  * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_fa_v       = [dev newBufferWithLength:(B * 512U  * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_moe_logits = [dev newBufferWithLength:(B * 256U  * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_moe_idx    = [dev newBufferWithLength:(B * 8U    * sizeof(uint32_t)) options:MTLResourceStorageModeShared];
        eng->buf_moe_w      = [dev newBufferWithLength:(B * 8U    * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_moe_mid    = [dev newBufferWithLength:(B * 8U * 512U * sizeof(float)) options:MTLResourceStorageModeShared];
        eng->buf_sh_gate    = [dev newBufferWithLength:(B * 512U  * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_sh_up      = [dev newBufferWithLength:(B * 512U  * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_sh_out     = [dev newBufferWithLength:(B * 2048U * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_sh_sc      = [dev newBufferWithLength:(B * 1U    * sizeof(float))    options:MTLResourceStorageModeShared];
        eng->buf_logits     = [dev newBufferWithLength:(Q4_VOCAB  * sizeof(float))    options:MTLResourceStorageModeShared];

        qwen4_engine_reset(eng);
        printf("[RCRE-INFER] Loaded Qwen4-35B-A3B-MLX-4bit on %s in %.1f ms\n",
               eng->gpu_name, q4_now_ms() - t0);
        printf("[RCRE-INFER] Engram 20B Table (11.5 GB): %s | Startup RSS: %.1f MB\n",
               use_nvme ? "NVMe Direct F_NOCACHE (Zero-RAM Streaming)" : "Zero-Copy Demand-Paged mmap",
               qwen4_engine_rss_mb());
        fflush(stdout);
        return eng;
    }
}

void qwen4_engine_reset(Qwen4Engine* eng) {
    if (!eng) return;
    eng->cur_pos = 0;
    st_engram_reset(&eng->engram);
    for (uint32_t l = 0; l < Q4_N_LAYERS; ++l) {
        Qwen4Layer* ly = &eng->layers[l];
        if (ly->ple_conv_state) memset([ly->ple_conv_state contents], 0, [ly->ple_conv_state length]);
        if (ly->lin_conv_state) memset([ly->lin_conv_state contents], 0, [ly->lin_conv_state length]);
        if (ly->lin_ssm_state)  memset([ly->lin_ssm_state contents],  0, [ly->lin_ssm_state length]);
    }
}

void qwen4_engine_close(Qwen4Engine* eng) {
    if (!eng) return;
    @autoreleasepool {
        qwen4_tok_free(eng->tok);
        st_model_close(&eng->st);
        eng->shard_bufs = nil;
        eng->aux_bufs = nil;
        free(eng);
    }
}

const Qwen4Tokenizer* qwen4_engine_tokenizer(const Qwen4Engine* eng) { return eng ? eng->tok : nullptr; }
const char*           qwen4_engine_gpu_name(const Qwen4Engine* eng)  { return eng ? eng->gpu_name : "N/A"; }

/* ========================================================================= */
/* Single-Command-Buffer 40-Layer Forward Pass (Chunked Prefill & Decode)    */
/* ========================================================================= */

static int forward_chunk(Qwen4Engine* eng, const int32_t* ids, uint32_t M, bool compute_logits) {
    if (M == 0 || M > Q4_MAX_BATCH) return -1;
    if (eng->cur_pos + M > eng->max_seq) return -1;

    /* 1. Stream 20B PLE/Engram rows on CPU (16 parallel NVMe F_NOCACHE preads/tok!) BEFORE GPU pass */
    if (st_engram_lookup(&eng->engram, ids, M, (float*)[eng->buf_ple_emb contents]) != 0) {
        return -1;
    }
    memcpy([eng->buf_ids contents], ids, M * sizeof(int32_t));

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        /* 2. Token embedding lookup + tile x4 into buf_hidden [M, 8192] */
        [enc setComputePipelineState:eng->pso_embed];
        [enc setBuffer:eng->buf_ids offset:0 atIndex:0];
        [enc setBuffer:eng->embed_tokens.W.buf offset:eng->embed_tokens.W.off atIndex:1];
        [enc setBuffer:eng->embed_tokens.S.buf offset:eng->embed_tokens.S.off atIndex:2];
        [enc setBuffer:eng->embed_tokens.B.buf offset:eng->embed_tokens.B.off atIndex:3];
        [enc setBuffer:eng->buf_hidden offset:0 atIndex:4];
        [enc setBytes:&M length:sizeof(M) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(256, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        /* 3. All 40 Hybrid Decoder Layers in ONE uninterrupted GPU command stream! */
        for (uint32_t l = 0; l < Q4_N_LAYERS; ++l) {
            Qwen4Layer* ly = &eng->layers[l];

            /* 3a. Layer 1 PLE (Engram) Fusion */
            if (ly->has_ple) {
                enc_qlinear(eng, enc, &ly->ple_key_proj, eng->buf_ple_emb, 0, eng->buf_ple_keys, 0, M);
                enc_qlinear(eng, enc, &ly->ple_val_proj, eng->buf_ple_emb, 0, eng->buf_ple_vals, 0, M);
                enc_rmsnorm_zero(eng, enc, eng->buf_ple_keys, ly->ple_norm_key, eng->buf_ple_keys, M, Q4_HIDDEN, 4U);
                enc_rmsnorm_zero(eng, enc, eng->buf_hidden,   ly->ple_norm_query, eng->buf_ple_q,  M, Q4_HIDDEN, 4U);

                [enc setComputePipelineState:eng->pso_ple_gate];
                [enc setBuffer:eng->buf_ple_keys  offset:0 atIndex:0];
                [enc setBuffer:eng->buf_ple_q     offset:0 atIndex:1];
                [enc setBuffer:eng->buf_ple_vals  offset:0 atIndex:2];
                [enc setBuffer:eng->buf_ple_gated offset:0 atIndex:3];
                [enc setBytes:&M length:sizeof(M) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_rmsnorm_zero(eng, enc, eng->buf_ple_gated, ly->ple_norm_conv, eng->buf_normed, M, Q4_HIDDEN, 4U);

                [enc setComputePipelineState:eng->pso_ple_conv_add];
                [enc setBuffer:eng->buf_normed    offset:0 atIndex:0];
                [enc setBuffer:eng->buf_ple_gated offset:0 atIndex:1];
                [enc setBuffer:ly->ple_conv1d_w.buf offset:ly->ple_conv1d_w.off atIndex:2];
                [enc setBuffer:ly->ple_conv_state offset:0 atIndex:3];
                [enc setBuffer:eng->buf_hidden    offset:0 atIndex:4];
                [enc setBytes:&M length:sizeof(M) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(Q4_HC_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* 3b. Attention Hyper-Connection Pre */
            enc_hyper_connection_pre(eng, enc, &ly->attn_hc, eng->buf_hidden, M);

            /* 3c. Token Mixer: Gated DeltaNet (30 layers) OR QSA Full Attention (10 layers) */
            if (ly->is_linear) {
                enc_qlinear(eng, enc, &ly->lin_qkv, eng->buf_mixed, 0, eng->buf_qkv_in, 0, M);
                enc_qlinear(eng, enc, &ly->lin_z,   eng->buf_mixed, 0, eng->buf_z,      0, M);
                enc_qlinear(eng, enc, &ly->lin_a,   eng->buf_mixed, 0, eng->buf_a,      0, M);
                enc_qlinear(eng, enc, &ly->lin_b,   eng->buf_mixed, 0, eng->buf_b,      0, M);

                [enc setComputePipelineState:eng->pso_delta_conv];
                [enc setBuffer:eng->buf_qkv_in      offset:0 atIndex:0];
                [enc setBuffer:ly->lin_conv1d_w.buf offset:ly->lin_conv1d_w.off atIndex:1];
                [enc setBuffer:ly->lin_conv_state   offset:0 atIndex:2];
                [enc setBuffer:eng->buf_qkv_out     offset:0 atIndex:3];
                [enc setBytes:&M length:sizeof(M) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(Q4_HC_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:eng->pso_delta_rec];
                [enc setBuffer:eng->buf_qkv_out    offset:0 atIndex:0];
                [enc setBuffer:eng->buf_a          offset:0 atIndex:1];
                [enc setBuffer:eng->buf_b          offset:0 atIndex:2];
                [enc setBuffer:ly->lin_A_log.buf   offset:ly->lin_A_log.off   atIndex:3];
                [enc setBuffer:ly->lin_dt_bias.buf offset:ly->lin_dt_bias.off atIndex:4];
                [enc setBuffer:ly->lin_ssm_state   offset:0 atIndex:5];
                [enc setBuffer:eng->buf_attn_y     offset:0 atIndex:6];
                [enc setBytes:&M length:sizeof(M) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 32, 32) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                [enc setComputePipelineState:eng->pso_norm_gated_sig];
                [enc setBuffer:eng->buf_attn_y    offset:0 atIndex:0];
                [enc setBuffer:eng->buf_z         offset:0 atIndex:1];
                [enc setBuffer:ly->lin_norm_w.buf offset:ly->lin_norm_w.off atIndex:2];
                [enc setBytes:&M length:sizeof(M) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                enc_qlinear(eng, enc, &ly->lin_out, eng->buf_attn_y, 0, eng->buf_branch, 0, M);
            } else {
                enc_qlinear(eng, enc, &ly->fa_q, eng->buf_mixed, 0, eng->buf_qkv_in, 0, M);
                enc_qlinear(eng, enc, &ly->fa_k, eng->buf_mixed, 0, eng->buf_fa_k,   0, M);
                enc_qlinear(eng, enc, &ly->fa_v, eng->buf_mixed, 0, eng->buf_fa_v,   0, M);

                QsaPrepParams qp = { M, eng->cur_pos, eng->max_seq };
                [enc setComputePipelineState:eng->pso_qsa_prep_q];
                [enc setBuffer:eng->buf_qkv_in    offset:0 atIndex:0];
                [enc setBuffer:ly->fa_q_norm.buf  offset:ly->fa_q_norm.off atIndex:1];
                [enc setBuffer:eng->buf_attn_y    offset:0 atIndex:2]; /* Reuse as Q [M,16,256] */
                [enc setBuffer:eng->buf_z         offset:0 atIndex:3]; /* Reuse as G [M,16,256] */
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:eng->pso_qsa_prep_kv];
                [enc setBuffer:eng->buf_fa_k      offset:0 atIndex:0];
                [enc setBuffer:eng->buf_fa_v      offset:0 atIndex:1];
                [enc setBuffer:ly->fa_k_norm.buf  offset:ly->fa_k_norm.off atIndex:2];
                [enc setBuffer:ly->fa_k_cache     offset:0 atIndex:3];
                [enc setBuffer:ly->fa_v_cache     offset:0 atIndex:4];
                [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:eng->pso_qsa_attn];
                [enc setBuffer:eng->buf_attn_y    offset:0 atIndex:0];
                [enc setBuffer:eng->buf_z         offset:0 atIndex:1];
                [enc setBuffer:ly->fa_k_cache     offset:0 atIndex:2];
                [enc setBuffer:ly->fa_v_cache     offset:0 atIndex:3];
                [enc setBuffer:eng->buf_qkv_out   offset:0 atIndex:4]; /* Reuse first 4096 floats as O_out */
                [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                enc_qlinear(eng, enc, &ly->fa_o, eng->buf_qkv_out, 0, eng->buf_branch, 0, M);
            }

            /* 3d. Attention Hyper-Connection Residual Inject */
            enc_hyper_connection_inject(eng, enc, M);

            /* 3e. MLP Hyper-Connection Pre */
            enc_hyper_connection_pre(eng, enc, &ly->mlp_hc, eng->buf_hidden, M);

            /* 3f. 256-Expert MoE Router + Active Top-8 Experts + Shared Expert */
            enc_qlinear(eng, enc, &ly->moe_gate,       eng->buf_mixed, 0, eng->buf_moe_logits, 0, M);
            enc_qlinear(eng, enc, &ly->sh_scalar_gate, eng->buf_mixed, 0, eng->buf_sh_sc,      0, M);
            enc_qlinear(eng, enc, &ly->sh_gate,        eng->buf_mixed, 0, eng->buf_sh_gate,    0, M);
            enc_qlinear(eng, enc, &ly->sh_up,          eng->buf_mixed, 0, eng->buf_sh_up,      0, M);

            uint32_t sh_n = M * 512U;
            [enc setComputePipelineState:eng->pso_swiglu];
            [enc setBuffer:eng->buf_sh_gate offset:0 atIndex:0];
            [enc setBuffer:eng->buf_sh_up   offset:0 atIndex:1];
            [enc setBytes:&sh_n length:sizeof(sh_n) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(sh_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_qlinear(eng, enc, &ly->sh_down, eng->buf_sh_gate, 0, eng->buf_sh_out, 0, M);

            [enc setComputePipelineState:eng->pso_moe_topk8];
            [enc setBuffer:eng->buf_moe_logits offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_idx    offset:0 atIndex:1];
            [enc setBuffer:eng->buf_moe_w      offset:0 atIndex:2];
            [enc setBytes:&M length:sizeof(M) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:eng->pso_moe_gate_up];
            [enc setBuffer:eng->buf_mixed       offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_idx     offset:0 atIndex:1];
            [enc setBuffer:ly->moe_w_gate.W.buf offset:ly->moe_w_gate.W.off atIndex:2];
            [enc setBuffer:ly->moe_w_gate.S.buf offset:ly->moe_w_gate.S.off atIndex:3];
            [enc setBuffer:ly->moe_w_gate.B.buf offset:ly->moe_w_gate.B.off atIndex:4];
            [enc setBuffer:ly->moe_w_up.W.buf   offset:ly->moe_w_up.W.off   atIndex:5];
            [enc setBuffer:ly->moe_w_up.S.buf   offset:ly->moe_w_up.S.off   atIndex:6];
            [enc setBuffer:ly->moe_w_up.B.buf   offset:ly->moe_w_up.B.off   atIndex:7];
            [enc setBuffer:eng->buf_moe_mid     offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(64, 8, M) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:eng->pso_moe_down_red];
            [enc setBuffer:eng->buf_moe_mid     offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_idx     offset:0 atIndex:1];
            [enc setBuffer:eng->buf_moe_w       offset:0 atIndex:2];
            [enc setBuffer:ly->moe_w_down.W.buf offset:ly->moe_w_down.W.off atIndex:3];
            [enc setBuffer:ly->moe_w_down.S.buf offset:ly->moe_w_down.S.off atIndex:4];
            [enc setBuffer:ly->moe_w_down.B.buf offset:ly->moe_w_down.B.off atIndex:5];
            [enc setBuffer:eng->buf_sh_out      offset:0 atIndex:6];
            [enc setBuffer:eng->buf_sh_sc       offset:0 atIndex:7];
            [enc setBuffer:eng->buf_branch      offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(256, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            /* 3g. MLP Hyper-Connection Residual Inject */
            enc_hyper_connection_inject(eng, enc, M);
        }

        /* 4. Final Hyper-Connection Mixer + 248K LM Head (last token only!) */
        if (compute_logits) {
            enc_hyper_connection_pre(eng, enc, &eng->final_hc_mixer, eng->buf_hidden, M);
            NSUInteger last_off = (NSUInteger)(M - 1U) * Q4_HIDDEN * sizeof(float);
            enc_qlinear(eng, enc, &eng->lm_head, eng->buf_mixed, last_off, eng->buf_logits, 0, 1U);
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    eng->cur_pos += M;
    return 0;
}

int qwen4_engine_forward(Qwen4Engine* eng, const int32_t* token_ids, size_t n_tokens, float* out_logits) {
    if (!eng || !token_ids || n_tokens == 0) return -1;
    size_t pos = 0;
    while (pos < n_tokens) {
        size_t chunk = n_tokens - pos;
        if (chunk > Q4_MAX_BATCH) chunk = Q4_MAX_BATCH;
        bool is_last = (pos + chunk == n_tokens);
        if (forward_chunk(eng, token_ids + pos, (uint32_t)chunk, is_last && out_logits != nullptr) != 0) {
            return -1;
        }
        pos += chunk;
    }
    if (out_logits) {
        memcpy(out_logits, [eng->buf_logits contents], Q4_VOCAB * sizeof(float));
    }
    return 0;
}

static int32_t sample_next_token(
    RCRE_Sampler* sampler, const float* logits, float temperature,
    const int32_t* recent, size_t n_recent)
{
    if (temperature <= 1e-5f || !sampler) {
        int32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < Q4_VOCAB; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = (int32_t)i; }
        }
        return best;
    }
    return rcre_sampler_sample(sampler, logits, recent, n_recent);
}

int qwen4_engine_generate(
    Qwen4Engine* eng,
    const int32_t* prompt_ids,
    size_t n_prompt,
    const Qwen4GenParams* params,
    qwen4_token_cb cb,
    void* ud,
    Qwen4GenStats* out_stats)
{
    if (!eng || !prompt_ids || n_prompt == 0) return -1;
    Qwen4GenParams p = params ? *params : (Qwen4GenParams){
        .max_new_tokens = 256, .temperature = 0.7f, .top_k = 20,
        .top_p = 0.95f, .repeat_penalty = 1.05f, .seed = 42
    };
    if (p.max_new_tokens == 0) p.max_new_tokens = 256;

    qwen4_engine_reset(eng);
    uint64_t eng_bytes_0 = eng->engram.total_bytes_read;
    double   eng_ms_0    = eng->engram.total_read_ms;

    RCRE_Sampler* sampler = (p.temperature > 1e-5f) ? rcre_sampler_create(Q4_VOCAB, (RCRE_SamplerConfig){
        .temperature    = p.temperature,
        .top_k          = p.top_k > 0 ? p.top_k : 20,
        .top_p          = p.top_p > 0.0f ? p.top_p : 0.95f,
        .min_p          = 0.0f,
        .repeat_penalty = p.repeat_penalty > 0.0f ? p.repeat_penalty : 1.05f,
        .repeat_window  = 64,
        .rng_state      = p.seed ? p.seed : 42ULL
    }) : nullptr;

    int32_t* history = (int32_t*)malloc((n_prompt + p.max_new_tokens + 1U) * sizeof(int32_t));
    if (!history) { if (sampler) rcre_sampler_free(sampler); return -1; }
    memcpy(history, prompt_ids, n_prompt * sizeof(int32_t));
    size_t hist_len = n_prompt;

    /* 1. Prefill (chunked up to Q4_MAX_BATCH, zero-copy logits on last chunk) */
    double t_start = q4_now_ms();
    size_t pos = 0;
    while (pos < n_prompt) {
        size_t chunk = n_prompt - pos;
        if (chunk > Q4_MAX_BATCH) chunk = Q4_MAX_BATCH;
        bool is_last = (pos + chunk == n_prompt);
        if (forward_chunk(eng, prompt_ids + pos, (uint32_t)chunk, is_last) != 0) {
            free(history);
            if (sampler) rcre_sampler_free(sampler);
            return -1;
        }
        pos += chunk;
    }
    double t_after_prefill = q4_now_ms();

    const float* logits = (const float*)[eng->buf_logits contents];
    int32_t eos0 = qwen4_tok_eos_id(eng->tok);
    int32_t eos1 = qwen4_tok_im_end_id(eng->tok);

    int32_t next_tok = sample_next_token(sampler, logits, p.temperature,
                                         history + (hist_len > 64 ? hist_len - 64 : 0),
                                         hist_len > 64 ? 64 : hist_len);
    double t_first_tok = q4_now_ms();

    uint32_t gen_count = 0;
    int32_t stop_reason = 1; /* max_tokens */
    char piece_buf[256];

    double t_decode_start = t_first_tok;
    for (uint32_t step = 0; step < p.max_new_tokens; ++step) {
        if (next_tok == eos0 || next_tok == eos1) {
            stop_reason = 0;
            break;
        }
        history[hist_len++] = next_tok;
        gen_count++;

        if (cb) {
            size_t plen = qwen4_tok_decode_piece(eng->tok, next_tok, piece_buf, sizeof(piece_buf));
            if (!cb(next_tok, piece_buf, plen, ud)) {
                stop_reason = 2;
                break;
            }
        }
        if (step + 1U >= p.max_new_tokens) break;
        if (eng->cur_pos + 1U >= eng->max_seq) break;

        if (forward_chunk(eng, &next_tok, 1U, true) != 0) {
            free(history);
            if (sampler) rcre_sampler_free(sampler);
            return -1;
        }
        logits = (const float*)[eng->buf_logits contents];
        next_tok = sample_next_token(sampler, logits, p.temperature,
                                     history + (hist_len > 64 ? hist_len - 64 : 0),
                                     hist_len > 64 ? 64 : hist_len);
    }
    double t_end = q4_now_ms();

    if (out_stats) {
        double prefill_ms = t_after_prefill - t_start;
        double decode_ms  = (gen_count > 1U) ? (t_end - t_decode_start) : 0.0;
        out_stats->prompt_tokens    = (uint32_t)n_prompt;
        out_stats->generated_tokens = gen_count;
        out_stats->prefill_ms       = prefill_ms;
        out_stats->decode_ms        = decode_ms;
        out_stats->ttft_ms          = t_first_tok - t_start;
        out_stats->prefill_tok_s    = (prefill_ms > 0.0) ? ((double)n_prompt * 1000.0 / prefill_ms) : 0.0;
        out_stats->decode_tok_s     = (decode_ms > 0.0 && gen_count > 1U)
                                        ? ((double)(gen_count - 1U) * 1000.0 / decode_ms) : 0.0;
        out_stats->rss_mb           = qwen4_engine_rss_mb();
        out_stats->engram_ms        = eng->engram.total_read_ms - eng_ms_0;
        out_stats->engram_bytes     = eng->engram.total_bytes_read - eng_bytes_0;
        out_stats->stop_reason      = stop_reason;
    }

    free(history);
    if (sampler) rcre_sampler_free(sampler);
    return 0;
}
