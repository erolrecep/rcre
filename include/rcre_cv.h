/**
 * @file rcre_cv.h
 * @brief RCRE Computer Vision Primitives, Geometry, Features, Optical Flow & CNN Operators
 *
 * Public FFI-clean header (C99 / C11 / C23 / C++17 compatible).
 * Part of Recep's Code Run Everywhere (RCRE).
 */

#ifndef RCRE_CV_H
#define RCRE_CV_H

#include "rcre_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Computer Vision Reference Primitives (CV-REQ-01 to CV-REQ-07)             */
/* ========================================================================= */

/**
 * @brief Converts 3-channel RGB image to 1-channel Grayscale using Rec.601 luma.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_rgb_to_gray(const RCRE_Tensor* src, RCRE_Tensor* dst);

/**
 * @brief Swaps color channels between RGB and BGR in-place or into destination.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_bgr_to_rgb(const RCRE_Tensor* src, RCRE_Tensor* dst);

/**
 * @brief Converts 3-channel RGB [0, 1] image to HSV [H in [0, 1), S in [0, 1], V in [0, 1]].
 */
RCRE_API RCRE_NODISCARD int rcre_cv_rgb_to_hsv(const RCRE_Tensor* src, RCRE_Tensor* dst);

/**
 * @brief Converts 3-channel HSV image back to RGB [0, 1].
 */
RCRE_API RCRE_NODISCARD int rcre_cv_hsv_to_rgb(const RCRE_Tensor* src, RCRE_Tensor* dst);

/**
 * @brief Scales a single channel in an image by a multiplier factor.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_scale_channel(RCRE_Tensor* tensor, size_t channel_idx, float scale);

/**
 * @brief Shifts a single channel in an image by a constant offset.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_shift_channel(RCRE_Tensor* tensor, size_t channel_idx, float shift);

/**
 * @brief Clamps tensor values in-place into [min_val, max_val].
 */
RCRE_API RCRE_NODISCARD int rcre_cv_clamp(RCRE_Tensor* tensor, float min_val, float max_val);

/**
 * @brief Resizes an image using Nearest-Neighbor interpolation with continuous subpixel coordinates.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_resize_nn(const RCRE_Tensor* src, RCRE_Tensor* dst);

/**
 * @brief Resizes an image using 4-point Bilinear interpolation with continuous subpixel coordinates.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_resize_bilinear(const RCRE_Tensor* src, RCRE_Tensor* dst);

/**
 * @brief Resampling filters for GM-exact continuous resizing (rcre_cv_resize_gm).
 * Bit-for-bit mathematical ports of GraphicsMagick 1.3.49 resamplers.
 */
typedef enum {
    RCRE_CV_INTERP_NN           = 0,
    RCRE_CV_INTERP_BILINEAR     = 1,
    RCRE_CV_INTERP_GM_POINT     = 10,
    RCRE_CV_INTERP_GM_BOX       = 11,
    RCRE_CV_INTERP_GM_TRIANGLE  = 12,
    RCRE_CV_INTERP_GM_HERMITE   = 13,
    RCRE_CV_INTERP_GM_HANNING   = 14,
    RCRE_CV_INTERP_GM_HAMMING   = 15,
    RCRE_CV_INTERP_GM_BLACKMAN  = 16,
    RCRE_CV_INTERP_GM_GAUSSIAN  = 17,
    RCRE_CV_INTERP_GM_QUADRATIC = 18,
    RCRE_CV_INTERP_GM_CUBIC     = 19,
    RCRE_CV_INTERP_GM_CATROM    = 20,
    RCRE_CV_INTERP_GM_MITCHELL  = 21,
    RCRE_CV_INTERP_GM_LANCZOS   = 22,
    RCRE_CV_INTERP_GM_BESSEL    = 23,
    RCRE_CV_INTERP_GM_SINC      = 24
} RCRE_CV_Interp;

/**
 * @brief GM-exact separable 2D image resampler with 16 continuous windowed filter kernels.
 *
 * Implements GraphicsMagick 1.3.49's HorizontalFilter/VerticalFilter window math,
 * with continuous subpixel coordinates, pass-ordering heuristic, and double-precision
 * filter accumulation. Supports 2D [H, W] and 3D [H, W, C] / [C, H, W] F32 tensors.
 *
 * @param src Source tensor (F32, rank 2 or 3)
 * @param dst Destination tensor (F32, rank 2 or 3 matching src channel count)
 * @param interp GM filter selector (e.g. RCRE_CV_INTERP_GM_LANCZOS, RCRE_CV_INTERP_GM_TRIANGLE)
 * @param arena Optional arena for temporary tap buffers and pass scratchpad (NULL uses malloc/free)
 * @return RCRE_OK on success, or RCRE error code
 */
RCRE_API RCRE_NODISCARD int rcre_cv_resize_gm(const RCRE_Tensor* src, RCRE_Tensor* dst,
                                     RCRE_CV_Interp interp, RCRE_Arena* arena);

/**
 * @brief Separable 2D Gaussian blur with reflection padding.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_gaussian_blur(const RCRE_Tensor* src, RCRE_Tensor* dst, 
                                         float sigma, RCRE_Arena* arena);

/**
 * @brief Computes 3x3 horizontal (dx) and vertical (dy) Sobel spatial derivatives.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_sobel(const RCRE_Tensor* src, RCRE_Tensor* dst_dx, 
                                 RCRE_Tensor* dst_dy, RCRE_Arena* arena);

/**
 * @brief General 2D spatial convolution across channels with edge clamping.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_convolve_2d(const RCRE_Tensor* src, const RCRE_Tensor* kernel,
                                      RCRE_Tensor* dst, bool preserve_channels, RCRE_Arena* arena);

/**
 * @brief Constructs a 2D Box blur filter kernel tensor of size [size, size, 1].
 */
RCRE_API RCRE_NODISCARD int rcre_cv_filter_box(RCRE_Tensor* kernel, int size, RCRE_Arena* arena);

/**
 * @brief Constructs a 3x3 Sharpen filter kernel tensor.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_filter_sharpen(RCRE_Tensor* kernel, RCRE_Arena* arena);

/**
 * @brief Constructs a 3x3 Emboss filter kernel tensor.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_filter_emboss(RCRE_Tensor* kernel, RCRE_Arena* arena);

/**
 * @brief Constructs a 3x3 High-Pass filter kernel tensor.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_filter_highpass(RCRE_Tensor* kernel, RCRE_Arena* arena);

/* --- Feature Detection, Descriptors & Matching --- */

typedef struct RCRE_CV_Point {
    float x;
    float y;
} RCRE_CV_Point;

typedef struct RCRE_CV_Descriptor {
    RCRE_CV_Point pt;
    int len;
    float* data;
} RCRE_CV_Descriptor;

typedef struct RCRE_CV_Match {
    RCRE_CV_Point p;
    RCRE_CV_Point q;
    int idx_a;
    int idx_b;
    float distance;
} RCRE_CV_Match;

/**
 * @brief Computes Harris cornerness response matrix R = det(S) - k * trace(S)^2.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_harris_response(const RCRE_Tensor* src, RCRE_Tensor* dst_r,
                                          float sigma, float k, RCRE_Arena* arena);

/**
 * @brief Performs 2D Non-Maximum Suppression (NMS) over a window radius.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_nms_2d(const RCRE_Tensor* src, RCRE_Tensor* dst,
                                 int window_radius, float threshold);

/**
 * @brief Detects Harris corners and extracts local gradient patch descriptors.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_harris_detect(const RCRE_Tensor* src, float sigma, float threshold,
                                        int nms_radius, RCRE_CV_Descriptor** out_desc,
                                        int* out_count, RCRE_Arena* arena);

/**
 * @brief Matches feature descriptors using Lowe's ratio test and mutual uniqueness.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_match_descriptors(const RCRE_CV_Descriptor* a, int na,
                                            const RCRE_CV_Descriptor* b, int nb,
                                            float ratio_thresh, RCRE_CV_Match** out_matches,
                                            int* out_count, RCRE_Arena* arena);

typedef struct RCRE_ORBKeypoint {
    float    x;
    float    y;
    float    angle;   /* Dominant orientation in radians [-pi, pi] */
    uint32_t score;   /* FAST corner score */
    uint32_t bits[8]; /* 256-bit rotated BRIEF descriptor */
} RCRE_ORBKeypoint;

/** Detects FAST-9 corners on a grayscale/RGB F32 or U8 image and computes intensity-centroid orientation. */
RCRE_API RCRE_NODISCARD int rcre_cv_fast_detect(const RCRE_Tensor* gray_f32, float threshold,
                                       int max_keypoints, RCRE_ORBKeypoint** out_kps,
                                       int* out_count, RCRE_Arena* arena);

/** Computes 256-bit rotated BRIEF binary descriptors at detected ORB keypoints. */
RCRE_API RCRE_NODISCARD int rcre_cv_orb_extract(const RCRE_Tensor* gray_f32, RCRE_ORBKeypoint* kps, int count);

/** Matches two sets of ORB binary descriptors using Hamming distance (popcount) + ratio filter. */
RCRE_API RCRE_NODISCARD int rcre_cv_orb_match(const RCRE_ORBKeypoint* a, int na,
                                     const RCRE_ORBKeypoint* b, int nb,
                                     int max_hamming, RCRE_CV_Match** out_matches,
                                     int* out_count, RCRE_Arena* arena);

/**
 * @brief Draws crosshair markers on an image for detected keypoints.
 */
RCRE_API void rcre_cv_draw_markers(RCRE_Tensor* image, const RCRE_CV_Point* points, int count,
                          float r, float g, float b);

/* --- Homography, RANSAC & Panorama Stitching --- */

/**
 * @brief Computes 3x3 projective homography matrix H via Direct Linear Transformation (DLT).
 */
RCRE_API RCRE_NODISCARD int rcre_cv_compute_homography_dlt(const RCRE_CV_Match* matches, int n,
                                                 float H[3][3], RCRE_Arena* arena);

/**
 * @brief Computes optimal robust homography using RANSAC inlier consensus.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_find_homography_ransac(RCRE_CV_Match* matches, int n,
                                                 float inlier_thresh, int iters, int cutoff,
                                                 float out_H[3][3], int* out_inliers,
                                                 RCRE_Arena* arena);

/**
 * @brief Warps an image using backward projective mapping with bilinear interpolation.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_warp_perspective(const RCRE_Tensor* src, const float H[3][3],
                                           RCRE_Tensor* dst, RCRE_Arena* arena);

/**
 * @brief Projects an image onto a cylinder with focal length f.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_cylindrical_project(const RCRE_Tensor* src, float f,
                                              RCRE_Tensor* dst, RCRE_Arena* arena);

/**
 * @brief End-to-end two-image panorama stitching pipeline.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_stitch_panorama(const RCRE_Tensor* a, const RCRE_Tensor* b,
                                          float f_cylindrical, float sigma, float thresh,
                                          int nms, float inlier_thresh, int iters,
                                          RCRE_Tensor* dst, RCRE_Arena* arena);

/* --- Integral Images & Lucas-Kanade Optical Flow --- */

/**
 * @brief Computes 2D Summed-Area Table (Integral Image) for O(1) box queries.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_integral_image(const RCRE_Tensor* src, RCRE_Tensor* dst_integral);

/**
 * @brief Applies constant-time box filter on an image using its precomputed integral table.
 */
RCRE_API RCRE_NODISCARD int rcre_cv_box_filter_integral(const RCRE_Tensor* integral, RCRE_Tensor* dst,
                                              int box_radius);

/**
 * @brief Computes Lucas-Kanade dense/strided optical flow velocity field [H/s, W/s, 2].
 */
RCRE_API RCRE_NODISCARD int rcre_cv_optical_flow_lk(const RCRE_Tensor* curr, const RCRE_Tensor* prev,
                                          RCRE_Tensor* dst_velocity, int window_size,
                                          int stride, float max_v, RCRE_Arena* arena);

/**
 * @brief Overlays optical flow velocity vectors onto an image.
 */
RCRE_API void rcre_cv_draw_flow(RCRE_Tensor* canvas, const RCRE_Tensor* velocity, int stride, float scale);

/* ========================================================================= */
/* Convolutional Neural Network (CNN) Inference Primitives (NN-REQ-01 to 05) */
/* ========================================================================= */

typedef struct RCRE_Conv2DParams {
    size_t stride_h;
    size_t stride_w;
    size_t pad_h;
    size_t pad_w;
} RCRE_Conv2DParams;

/**
 * @brief Standard 2D Spatial Convolution: [C_in, H_in, W_in] x [C_out, C_in, K_h, K_w] -> [C_out, H_out, W_out].
 */
RCRE_API RCRE_NODISCARD int rcre_nn_conv2d(const RCRE_Tensor* input,
                                  const RCRE_Tensor* weights,
                                  const RCRE_Tensor* bias,
                                  const RCRE_Conv2DParams* params,
                                  RCRE_Tensor* output,
                                  RCRE_Arena* arena);

/**
 * @brief Depthwise 2D Convolution (channel-multiplier = 1):
 *        Convolves each input channel independently with a spatial filter:
 *        [C, H_in, W_in] x [C, 1, K_h, K_w] -> [C, H_out, W_out].
 */
RCRE_API RCRE_NODISCARD int rcre_nn_depthwise_conv2d(const RCRE_Tensor* input,
                                            const RCRE_Tensor* weights,
                                            const RCRE_Tensor* bias,
                                            const RCRE_Conv2DParams* params,
                                            RCRE_Tensor* output,
                                            RCRE_Arena* arena);

/**
 * @brief Pointwise 1x1 Convolution / Channel Projection:
 *        [C_in, H, W] x [C_out, C_in, 1, 1] -> [C_out, H, W].
 */
RCRE_API RCRE_NODISCARD int rcre_nn_pointwise_conv2d(const RCRE_Tensor* input,
                                            const RCRE_Tensor* weights,
                                            const RCRE_Tensor* bias,
                                            RCRE_Tensor* output,
                                            RCRE_Arena* arena);

/**
 * @brief Fused 2D Batch Normalization: y = gamma * (x - mean) / sqrt(var + eps) + beta.
 */
RCRE_API RCRE_NODISCARD int rcre_nn_batchnorm2d(const RCRE_Tensor* input,
                                      const RCRE_Tensor* gamma,
                                      const RCRE_Tensor* beta,
                                      const RCRE_Tensor* mean,
                                      const RCRE_Tensor* var,
                                      float eps,
                                      RCRE_Tensor* output);

/**
 * @brief Fold BatchNorm scale & shift directly into Conv2D weights and bias (Zero-Cost Edge BN).
 */
RCRE_API RCRE_NODISCARD int rcre_nn_fuse_conv_batchnorm(RCRE_Tensor* conv_weight,
                                               RCRE_Tensor* conv_bias,
                                               const RCRE_Tensor* gamma,
                                               const RCRE_Tensor* beta,
                                               const RCRE_Tensor* mean,
                                               const RCRE_Tensor* var,
                                               float eps);

/**
 * @brief Piecewise ReLU6 activation: y = min(max(x, 0), 6.0).
 */
RCRE_API RCRE_NODISCARD int rcre_nn_relu6(const RCRE_Tensor* input, RCRE_Tensor* output);

/**
 * @brief Global Average Pooling 2D: [C, H, W] -> [C, 1, 1].
 */
RCRE_API RCRE_NODISCARD int rcre_nn_global_avgpool(const RCRE_Tensor* input, RCRE_Tensor* output);

/**
 * @brief Fully connected linear projection: output = input * W^T + bias.
 */
RCRE_API RCRE_NODISCARD int rcre_nn_linear(const RCRE_Tensor* input,
                                  const RCRE_Tensor* weights,
                                  const RCRE_Tensor* bias,
                                  RCRE_Tensor* output,
                                  RCRE_Arena* arena);

/**
 * @brief Numerically stable Softmax activation.
 */
RCRE_API RCRE_NODISCARD int rcre_nn_softmax(const RCRE_Tensor* input, RCRE_Tensor* output);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_CV_H */
