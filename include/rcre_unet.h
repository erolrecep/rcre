/**
 * @file rcre_unet.h
 * @brief RCRE General-Purpose Production U-Net Engine (ISO C23)
 *
 * Supports:
 *   - Semantic & medical segmentation (binary & multi-class)
 *   - Image restoration / denoising (with optional global residual skip)
 *   - Full-tape & stage-checkpointed training (for >= 512x512 workloads)
 *   - Zero-grad low-memory ping-pong & overlap-tiled inference
 *   - Multi-threaded BLIS SIMD & optional H6 GPU (Metal/CUDA) offload
 *   - Multi-schema Hugging Face / PyTorch .safetensors I/O (F32/F16/BF16)
 *   - Standard ONNX Protobuf export (onnxruntime-compatible)
 *
 * Strict ISO C23 compliant, zero external dependencies, zero hot-loop mallocs.
 */

#ifndef RCRE_UNET_H
#define RCRE_UNET_H

#ifndef RCRE_H
#define RCRE_BUILDING_FROM_SUBHEADER 1
#include "rcre.h"
#undef RCRE_BUILDING_FROM_SUBHEADER
#endif

#ifndef RCRE_AUTOGRAD_H
#include "rcre_autograd.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RCRE_GpuCtx RCRE_GpuCtx;

#define RCRE_UNET_MAX_DEPTH  5U
#define RCRE_UNET_MAX_PARAMS 256U

/* ========================================================================= */
/* 1. Configuration Enums & Structs                                          */
/* ========================================================================= */

typedef enum : uint8_t {
    RCRE_UNET_DOWN_MAXPOOL = 0,
    RCRE_UNET_DOWN_AVGPOOL = 1,
    RCRE_UNET_DOWN_STRIDED = 2  /* Learned 3x3 stride-2 conv */
} RCRE_UNetDownMode;

typedef enum : uint8_t {
    RCRE_UNET_UP_BILINEAR  = 0, /* Default: checkerboard-free bilinear resize + conv */
    RCRE_UNET_UP_NEAREST   = 1,
    RCRE_UNET_UP_TRANSPOSE = 2  /* Canonical 2x2 stride-2 ConvTranspose2d */
} RCRE_UNetUpMode;

typedef enum : uint8_t {
    RCRE_UNET_NORM_GROUP       = 0, /* Default: batch-size invariant GroupNorm */
    RCRE_UNET_NORM_NONE        = 1, /* Pure Ronneberger (2015) baseline        */
    RCRE_UNET_NORM_BATCH_INFER = 2  /* Inference-only BatchNorm running stats  */
} RCRE_UNetNormMode;

typedef enum : uint8_t {
    RCRE_UNET_ACT_RELU       = 0,
    RCRE_UNET_ACT_SILU       = 1,
    RCRE_UNET_ACT_LEAKY_RELU = 2
} RCRE_UNetActMode;

typedef enum : uint8_t {
    RCRE_UNET_LOSS_BCE_LOGITS      = 0,
    RCRE_UNET_LOSS_BCE_DICE        = 1,
    RCRE_UNET_LOSS_SPATIAL_CE      = 2,
    RCRE_UNET_LOSS_SPATIAL_CE_DICE = 3,
    RCRE_UNET_LOSS_MSE             = 4,
    RCRE_UNET_LOSS_L1              = 5,
    RCRE_UNET_LOSS_CHARBONNIER     = 6
} RCRE_UNetLossType;

typedef enum : uint8_t {
    RCRE_UNET_WS_PARAMS           = 0,
    RCRE_UNET_WS_INFER            = 1,
    RCRE_UNET_WS_TRAIN_FULL       = 2,
    RCRE_UNET_WS_TRAIN_CHECKPOINT = 3
} RCRE_UNetWorkspaceKind;

typedef enum : uint8_t {
    RCRE_UNET_SCHEMA_AUTO            = 0,
    RCRE_UNET_SCHEMA_NATIVE          = 1, /* unet.enc0.conv1.weight ...              */
    RCRE_UNET_SCHEMA_PYTORCH_CLASSIC = 2, /* inc.double_conv.0.weight, down1.*, up1.* */
    RCRE_UNET_SCHEMA_HF_DIFFUSERS    = 3, /* conv_in, down_blocks.*, mid_block.*, up_blocks.* */
    RCRE_UNET_SCHEMA_CUSTOM          = 4  /* Caller-supplied key mapping callback    */
} RCRE_UNetWeightSchema;

typedef const char* (*rcre_unet_key_map_fn)(
    const char* native_key, char* out_buf, size_t buf_cap, void* user_data);

typedef struct RCRE_UNetConfig {
    size_t            in_channels;
    size_t            out_channels;
    size_t            depth;           /* 2..RCRE_UNET_MAX_DEPTH (default 4) */
    size_t            base_channels;   /* Stage 0 channels (e.g. 16, 32, 64) */
    size_t            max_channels;    /* 0 = uncapped; else cap e.g. 512    */
    size_t            num_groups;      /* GroupNorm groups (0 = auto <= 8)   */
    RCRE_UNetDownMode down_mode;
    RCRE_UNetUpMode   up_mode;
    RCRE_UNetNormMode norm_mode;
    RCRE_UNetActMode  act_mode;
    float             leaky_slope;     /* Default 0.01f when ACT_LEAKY_RELU  */
    bool              residual_blocks; /* 1x1 shortcut per DoubleConv block  */
    bool              global_residual; /* out = x + head(dec0) for denoising */
    bool              same_padding;    /* true: pad=1; false: valid pad=0    */
} RCRE_UNetConfig;

typedef struct RCRE_UNetExecOpts {
    RCRE_ThreadPool* pool;              /* Optional threadpool for MT BLIS SGEMM */
    RCRE_GpuCtx*     gpu_ctx;           /* Optional H6 GPU ctx ("metal"/"cuda")  */
    size_t           gpu_min_ops;       /* Min M*N*K FLOPs for GPU (0 = 2M)      */
    bool             checkpoint_stages; /* Stage-level activation checkpointing  */
} RCRE_UNetExecOpts;

typedef struct RCRE_UNetLossOpts {
    RCRE_UNetLossType type;
    float             dice_weight;   /* Weight for Dice term in hybrid losses (default 0.5f) */
    float             dice_smooth;   /* Smoothing constant for Dice (default 1.0f)           */
    float             pos_weight;    /* Positive class weight for BCE (<=0 -> 1.0f)          */
    float             charb_eps;     /* Epsilon for Charbonnier loss (default 1e-3f)         */
    size_t            ignore_index;  /* Mask ignore label (RCRE_NPOS = none)                 */
    const float*      class_weights; /* Optional [out_channels] CE class weights             */
} RCRE_UNetLossOpts;

/* ========================================================================= */
/* 2. Block & Model Structures                                               */
/* ========================================================================= */

typedef struct RCRE_UNetDoubleConv {
    size_t       in_ch;
    size_t       out_ch;
    size_t       num_groups;

    RCRE_Tensor* conv1_w;   /* [out_ch, in_ch, 3, 3]  */
    RCRE_Tensor* conv1_b;   /* [out_ch]               */
    RCRE_Tensor* norm1_w;   /* [out_ch] or NULL       */
    RCRE_Tensor* norm1_b;   /* [out_ch] or NULL       */
    RCRE_Tensor* bn1_mean;  /* [out_ch] (BATCH_INFER) */
    RCRE_Tensor* bn1_var;   /* [out_ch] (BATCH_INFER) */

    RCRE_Tensor* conv2_w;   /* [out_ch, out_ch, 3, 3] */
    RCRE_Tensor* conv2_b;   /* [out_ch]               */
    RCRE_Tensor* norm2_w;   /* [out_ch] or NULL       */
    RCRE_Tensor* norm2_b;   /* [out_ch] or NULL       */
    RCRE_Tensor* bn2_mean;  /* [out_ch] (BATCH_INFER) */
    RCRE_Tensor* bn2_var;   /* [out_ch] (BATCH_INFER) */

    RCRE_Tensor* skip_w;    /* [out_ch, in_ch, 1, 1] if residual_blocks */
    RCRE_Tensor* skip_b;    /* [out_ch]              if residual_blocks */
} RCRE_UNetDoubleConv;

typedef struct RCRE_UNet {
    RCRE_UNetConfig     cfg;
    size_t              stage_ch[RCRE_UNET_MAX_DEPTH];
    size_t              mid_ch;

    RCRE_UNetDoubleConv enc[RCRE_UNET_MAX_DEPTH];
    RCRE_Tensor*        down_w[RCRE_UNET_MAX_DEPTH]; /* Strided 3x3 [C_i, C_i, 3, 3] */
    RCRE_Tensor*        down_b[RCRE_UNET_MAX_DEPTH]; /* [C_i]                        */

    RCRE_UNetDoubleConv mid;

    RCRE_Tensor*        up_w[RCRE_UNET_MAX_DEPTH];   /* ConvTranspose [C_prev, C_i, 2, 2] */
    RCRE_Tensor*        up_b[RCRE_UNET_MAX_DEPTH];   /* [C_i]                             */
    RCRE_UNetDoubleConv dec[RCRE_UNET_MAX_DEPTH];

    RCRE_Tensor*        out_conv_w; /* [out_channels, C_0, 1, 1] */
    RCRE_Tensor*        out_conv_b; /* [out_channels]            */
} RCRE_UNet;

/* ========================================================================= */
/* 3. Lifecycle & Sizing                                                     */
/* ========================================================================= */

RCRE_NODISCARD RCRE_UNetConfig rcre_unet_default_config(size_t in_channels, size_t out_channels);

RCRE_NODISCARD size_t rcre_unet_param_count(const RCRE_UNetConfig* cfg);

RCRE_NODISCARD size_t rcre_unet_workspace_bytes(
    const RCRE_UNetConfig* cfg, size_t batch, size_t height, size_t width,
    RCRE_UNetWorkspaceKind kind);

RCRE_NODISCARD RCRE_UNet* rcre_unet_create(
    RCRE_Arena* persistent_arena, RCRE_UNetConfig cfg, uint64_t* rng);

RCRE_NODISCARD size_t rcre_unet_params(
    const RCRE_UNet* m, RCRE_Tensor** out_params, size_t max_params);

/* ========================================================================= */
/* 4. Forward (Training Tape), Zero-Grad Inference & Tiled Inference         */
/* ========================================================================= */

RCRE_NODISCARD RCRE_Tensor* rcre_unet_forward_ex(
    const RCRE_UNet* m, RCRE_TensorTape* tape, RCRE_Tensor* x,
    const RCRE_UNetExecOpts* opts);

RCRE_NODISCARD RCRE_Tensor* rcre_unet_forward(
    const RCRE_UNet* m, RCRE_TensorTape* tape, RCRE_Tensor* x);

RCRE_NODISCARD int rcre_unet_infer_ex(
    const RCRE_UNet* m, RCRE_Arena* scratch,
    const RCRE_Tensor* x, RCRE_Tensor* out,
    const RCRE_UNetExecOpts* opts);

RCRE_NODISCARD int rcre_unet_infer(
    const RCRE_UNet* m, RCRE_Arena* scratch,
    const RCRE_Tensor* x, RCRE_Tensor* out);

/**
 * @brief Overlap-tile inference with smooth raised-cosine border feathering
 *        for arbitrarily large images (>= 512x512 up to 4K+).
 */
RCRE_NODISCARD int rcre_unet_infer_tiled(
    const RCRE_UNet* m, RCRE_Arena* scratch,
    const RCRE_Tensor* x, RCRE_Tensor* out,
    size_t tile_size, size_t overlap,
    const RCRE_UNetExecOpts* opts);

/* ========================================================================= */
/* 5. Training Steps (Full-Tape & Stage-Level Activation Checkpointing)      */
/* ========================================================================= */

/**
 * @brief Unified training step for both segmentation and restoration.
 *   - For SPATIAL_CE / SPATIAL_CE_DICE: pass `target_masks` ([N*H*W]), `target_tensor` may be NULL.
 *   - For BCE / BCE_DICE / MSE / L1 / CHARBONNIER: pass `target_tensor` ([N, C, H, W]), `target_masks` may be NULL.
 * Returns scalar loss value, or negative on error.
 */
RCRE_NODISCARD float rcre_unet_train_step_ex(
    RCRE_UNet* m,
    RCRE_TensorTape* tape,
    RCRE_TensorOptim* opt,
    const RCRE_Tensor* x,
    const RCRE_Tensor* target_tensor,
    const size_t* target_masks,
    const RCRE_UNetLossOpts* loss_opts,
    float max_grad_norm,
    const RCRE_UNetExecOpts* exec_opts);

RCRE_NODISCARD float rcre_unet_train_step_seg(
    RCRE_UNet* m, RCRE_TensorTape* tape, RCRE_TensorOptim* opt,
    const RCRE_Tensor* x, const RCRE_Tensor* target_binary, const size_t* target_masks,
    RCRE_UNetLossType loss_type, float dice_weight, float max_grad_norm,
    const RCRE_UNetExecOpts* exec_opts);

RCRE_NODISCARD float rcre_unet_train_step_restore(
    RCRE_UNet* m, RCRE_TensorTape* tape, RCRE_TensorOptim* opt,
    const RCRE_Tensor* x_noisy, const RCRE_Tensor* x_clean,
    RCRE_UNetLossType loss_type, float max_grad_norm,
    const RCRE_UNetExecOpts* exec_opts);

/* ========================================================================= */
/* 6. Hugging Face / PyTorch .safetensors & ONNX Interoperability            */
/* ========================================================================= */

RCRE_NODISCARD int rcre_unet_save_safetensors(
    const RCRE_UNet* m, const char* filepath, RCRE_Arena* scratch);

RCRE_NODISCARD int rcre_unet_load_safetensors_ex(
    RCRE_UNet* m, const char* filepath,
    RCRE_UNetWeightSchema schema,
    rcre_unet_key_map_fn custom_map, void* user_data,
    RCRE_Arena* scratch);

RCRE_NODISCARD int rcre_unet_load_safetensors_mem(
    RCRE_UNet* m, const uint8_t* data, size_t size,
    RCRE_UNetWeightSchema schema,
    rcre_unet_key_map_fn custom_map, void* user_data,
    RCRE_Arena* scratch);

RCRE_NODISCARD int rcre_unet_export_onnx(
    const RCRE_UNet* m, const char* filepath, RCRE_Arena* scratch);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_UNET_H */
