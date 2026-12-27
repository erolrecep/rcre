/**
 * @file rcre_codec.h
 * @brief Zero-Dependency Image Codecs (PNG / JPEG / BMP / PPM) & Minimal ONNX Protobuf Runner
 *
 * Part of Recep's Code Run Everywhere (RCRE) v2.0.0.
 * Strict ISO C23 compliant, zero external dependencies (uses rcre_io_mmap_open / write_atomic).
 */

#ifndef RCRE_CODEC_H
#define RCRE_CODEC_H

#include "rcre.h"
#include "rcre_io.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* 1. Zero-Dependency Raster Image Codecs (PPM, BMP, PNG, Baseline JPEG)     */
/* ========================================================================= */

/** Outputs [H, W, C] RCRE_DTYPE_U8 tensor (C=1,3, or 4) in arena. */
RCRE_NODISCARD int rcre_codec_load_ppm(const char* filepath, RCRE_Arena* arena, RCRE_Tensor* out_img);
RCRE_NODISCARD int rcre_codec_save_ppm(const RCRE_Tensor* img, const char* filepath);

RCRE_NODISCARD int rcre_codec_load_bmp(const char* filepath, RCRE_Arena* arena, RCRE_Tensor* out_img);
RCRE_NODISCARD int rcre_codec_save_bmp(const RCRE_Tensor* img, const char* filepath);

RCRE_NODISCARD int rcre_codec_load_png_from_buffer(const void* buf, size_t size, RCRE_Arena* arena, RCRE_Tensor* out_img);
RCRE_NODISCARD int rcre_codec_load_png(const char* filepath, RCRE_Arena* arena, RCRE_Tensor* out_img);
RCRE_NODISCARD int rcre_codec_save_png(const RCRE_Tensor* img, const char* filepath);

RCRE_NODISCARD int rcre_codec_load_jpeg_from_buffer(const void* buf, size_t size, RCRE_Arena* arena, RCRE_Tensor* out_img);
RCRE_NODISCARD int rcre_codec_load_jpeg(const char* filepath, RCRE_Arena* arena, RCRE_Tensor* out_img);
RCRE_NODISCARD int rcre_codec_save_jpeg(const RCRE_Tensor* img, const char* filepath, int quality);

/* ========================================================================= */
/* 2. Minimal Zero-Dependency ONNX Protobuf Inference Subset                 */
/* ========================================================================= */

#define RCRE_ONNX_MAX_NODES   512
#define RCRE_ONNX_MAX_TENSORS 1024
#define RCRE_ONNX_MAX_NAME    128
#define RCRE_ONNX_MAX_INPUTS  6

typedef enum {
    RCRE_ONNX_OP_UNKNOWN = 0,
    RCRE_ONNX_OP_RELU,
    RCRE_ONNX_OP_GEMM,
    RCRE_ONNX_OP_MATMUL,
    RCRE_ONNX_OP_ADD,
    RCRE_ONNX_OP_SOFTMAX,
    RCRE_ONNX_OP_CONV,
    RCRE_ONNX_OP_MAXPOOL,
    RCRE_ONNX_OP_GLOBAL_AVG_POOL,
    /* U-Net & modern vision extensions */
    RCRE_ONNX_OP_AVGPOOL,
    RCRE_ONNX_OP_CONV_TRANSPOSE,
    RCRE_ONNX_OP_RESIZE,
    RCRE_ONNX_OP_CONCAT,
    RCRE_ONNX_OP_GROUP_NORM,
    RCRE_ONNX_OP_BATCH_NORM,
    RCRE_ONNX_OP_INSTANCE_NORM,
    RCRE_ONNX_OP_SIGMOID,
    RCRE_ONNX_OP_LEAKY_RELU,
    RCRE_ONNX_OP_SILU,
    RCRE_ONNX_OP_TANH,
    RCRE_ONNX_OP_MUL,
    RCRE_ONNX_OP_SUB,
    RCRE_ONNX_OP_DIV,
    RCRE_ONNX_OP_CLIP,
    RCRE_ONNX_OP_SLICE,
    RCRE_ONNX_OP_PAD,
    RCRE_ONNX_OP_CONSTANT,
    RCRE_ONNX_OP_IDENTITY,
    RCRE_ONNX_OP_CAST
} RCRE_ONNXOpType;

typedef struct {
    char*    name;
    float*   data;       /* Populated for FLOAT (1) and FLOAT16 (10, auto-converted) */
    int64_t* i64_data;   /* Populated for INT64 (7)                                  */
    int      data_type;  /* ONNX TensorProto.DataType: 1=F32, 7=I64, 10=F16          */
    size_t   dims[4];
    uint8_t  ndim;
    size_t   numel;
} RCRE_ONNXTensor;

typedef struct {
    RCRE_ONNXOpType op;
    char            inputs[RCRE_ONNX_MAX_INPUTS][RCRE_ONNX_MAX_NAME];
    size_t          n_inputs;
    char            output[RCRE_ONNX_MAX_NAME];
    int             stride;
    int             stride_h;
    int             stride_w;
    int             pad;
    int             pad_top;
    int             pad_left;
    int             pad_bottom;
    int             pad_right;
    int             kernel;
    int             kernel_h;
    int             kernel_w;
    int             out_pad_h;
    int             out_pad_w;
    int             trans_b;
    int             axis;
    int             num_groups;
    float           eps;
    float           alpha;
    char            mode[32];       /* "nearest", "linear", "constant"          */
    char            coord_mode[32]; /* "half_pixel", "align_corners", "asymmetric" */
    bool            has_const_val;
    RCRE_ONNXTensor const_val;
} RCRE_ONNXNode;

typedef struct {
    char             input_name[RCRE_ONNX_MAX_NAME];
    char             output_name[RCRE_ONNX_MAX_NAME];
    char             graph_inputs[8][RCRE_ONNX_MAX_NAME];
    size_t           n_graph_inputs;
    RCRE_ONNXTensor* initializers;
    size_t           n_init;
    size_t           init_cap;
    RCRE_ONNXNode*   nodes;
    size_t           n_nodes;
    size_t           node_cap;
} RCRE_ONNXModel;

RCRE_NODISCARD int rcre_onnx_load_buffer(const void* buf, size_t size, RCRE_ONNXModel* out_model);
RCRE_NODISCARD int rcre_onnx_load_file(const char* filepath, RCRE_ONNXModel* out_model);
RCRE_NODISCARD int rcre_onnx_run(const RCRE_ONNXModel* model, const RCRE_Tensor* input,
                                 RCRE_Arena* arena, RCRE_Tensor* output);
void rcre_onnx_free(RCRE_ONNXModel* model);

/** Serializes a 2-layer ONNX protobuf linear/ReLU/Gemm graph into caller buffer for testing. */
RCRE_NODISCARD size_t rcre_onnx_build_mlp_protobuf(
    uint8_t* dst,
    size_t max_bytes,
    const float* w1, const float* b1, size_t in_dim, size_t hid_dim,
    const float* w2, const float* b2, size_t out_dim
);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_CODEC_H */
