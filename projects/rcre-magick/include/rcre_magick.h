/**
 * @file rcre_magick.h
 * @brief RCRE-Magick — Zero-Dependency ISO C23 Image Processing Engine & CLI
 *
 * Built on RCRE v2.7.0 (Arenas, Tensors, ThreadPool, SIMD HAL, e-Means, Prof).
 *
 * Design invariants:
 *   1. Internal pixel format is 64-byte-aligned linear/sRGB RGBA float32
 *      (w * h * 4 floats). One pixel fits exactly in one 128-bit SIMD register
 *      (NEON float32x4_t, WASM v128_t, SSE/AVX lanes) — zero AoS<->SoA overhead.
 *   2. Zero-copy RCRE_Tensor bridge: rm_image_as_tensor() exposes [H, W, 4]
 *      RCRE_DTYPE_F32 RCRE_LAYOUT_HWC in O(1).
 *   3. Bit-depth edge conversion: U8 (0..255) and U16 (0..65535) convert only at
 *      codec boundaries; chained pipelines stay in FP32 with zero quantization drift.
 *   4. Portable concurrency: RCRE_ThreadPool on native hosts, serial fallback under
 *      __EMSCRIPTEN__ so WASM runs on any static host without COOP/COEP headers.
 *   5. Determinism: compiled with -ffp-contract=off across native and WASM targets.
 */

#ifndef RCRE_MAGICK_H
#define RCRE_MAGICK_H

#include "rcre.h"
#include "rcre_codec.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RM_VERSION_MAJOR 1
#define RM_VERSION_MINOR 0
#define RM_VERSION_PATCH 0
#define RM_VERSION_STR   "1.0.0"

/* ========================================================================= */
/* Error Codes & Types                                                       */
/* ========================================================================= */

typedef enum : int {
    RM_OK              =  0,
    RM_ERR_ARG         = -1,
    RM_ERR_MEMORY      = -2,
    RM_ERR_IO          = -3,
    RM_ERR_FORMAT      = -4,
    RM_ERR_UNSUPPORTED = -5,
    RM_ERR_DELEGATE    = -6
} RM_Status;

RCRE_NODISCARD const char* rm_strerror(RM_Status st);

typedef enum : int {
    RM_CS_SRGB   = 0,
    RM_CS_LINEAR = 1,
    RM_CS_GRAY   = 2,
    RM_CS_HSV    = 3
} RM_ColorSpace;

typedef enum : int {
    RM_FILTER_POINT     = RCRE_CV_INTERP_GM_POINT,
    RM_FILTER_BOX       = RCRE_CV_INTERP_GM_BOX,
    RM_FILTER_TRIANGLE  = RCRE_CV_INTERP_GM_TRIANGLE,
    RM_FILTER_HERMITE   = RCRE_CV_INTERP_GM_HERMITE,
    RM_FILTER_HANNING   = RCRE_CV_INTERP_GM_HANNING,
    RM_FILTER_HAMMING   = RCRE_CV_INTERP_GM_HAMMING,
    RM_FILTER_BLACKMAN  = RCRE_CV_INTERP_GM_BLACKMAN,
    RM_FILTER_GAUSSIAN  = RCRE_CV_INTERP_GM_GAUSSIAN,
    RM_FILTER_QUADRATIC = RCRE_CV_INTERP_GM_QUADRATIC,
    RM_FILTER_CUBIC     = RCRE_CV_INTERP_GM_CUBIC,
    RM_FILTER_CATROM    = RCRE_CV_INTERP_GM_CATROM,
    RM_FILTER_MITCHELL  = RCRE_CV_INTERP_GM_MITCHELL,
    RM_FILTER_LANCZOS   = RCRE_CV_INTERP_GM_LANCZOS,
    RM_FILTER_BESSEL    = RCRE_CV_INTERP_GM_BESSEL,
    RM_FILTER_SINC      = RCRE_CV_INTERP_GM_SINC
} RM_Filter;

typedef enum : int {
    RM_MORPH_ERODE  = 0,
    RM_MORPH_DILATE = 1,
    RM_MORPH_OPEN   = 2,
    RM_MORPH_CLOSE  = 3
} RM_MorphOp;

typedef enum : int {
    RM_COMP_OVER     = 0,
    RM_COMP_MULTIPLY = 1,
    RM_COMP_SCREEN   = 2,
    RM_COMP_ADD      = 3
} RM_CompositeOp;

typedef enum : int {
    RM_DISP_AUTO  = 0,
    RM_DISP_KITTY = 1,
    RM_DISP_SIXEL = 2,
    RM_DISP_ANSI  = 3
} RM_DisplayProto;

/* ========================================================================= */
/* Core Image Representation (64-byte-aligned RGBA float32)                  */
/* ========================================================================= */

typedef struct RM_Image {
    float*        data;         /* [h, w, 4] RGBA floats in [0.0f, 1.0f]     */
    uint32_t      w;
    uint32_t      h;
    uint32_t      channels;     /* logical channel count: 1, 3, or 4         */
    uint32_t      bit_depth;    /* edge I/O precision hint: 8 or 16          */
    RM_ColorSpace colorspace;
    bool          arena_backed;
} RM_Image;

RCRE_NODISCARD RM_Status rm_image_create(RM_Image* out, uint32_t w, uint32_t h,
                                         uint32_t channels, uint32_t bit_depth);
RCRE_NODISCARD RM_Status rm_image_create_arena(RM_Image* out, uint32_t w, uint32_t h,
                                               uint32_t channels, uint32_t bit_depth,
                                               RCRE_Arena* arena);
RCRE_NODISCARD RM_Status rm_image_clone(const RM_Image* src, RM_Image* dst);
void rm_image_destroy(RM_Image* img);

/** Zero-copy O(1) view of RM_Image as an RCRE_Tensor ([H, W, 4] F32 HWC). */
RCRE_NODISCARD RCRE_Tensor rm_image_as_tensor(const RM_Image* img);

/** Edge conversions between packed U8/U16 buffers and internal RGBA F32. */
RCRE_NODISCARD RM_Status rm_image_from_u8(RM_Image* out, const uint8_t* src,
                                          uint32_t w, uint32_t h, uint32_t src_ch);
RCRE_NODISCARD RM_Status rm_image_to_u8(const RM_Image* src, uint8_t* dst,
                                        uint32_t dst_ch);
RCRE_NODISCARD RM_Status rm_image_from_u16(RM_Image* out, const uint16_t* src,
                                           uint32_t w, uint32_t h, uint32_t src_ch);
RCRE_NODISCARD RM_Status rm_image_to_u16(const RM_Image* src, uint16_t* dst,
                                         uint32_t dst_ch);

/** IEC 61966-2-1 sRGB <-> Linear transfer conversions. */
void rm_image_to_linear(RM_Image* img, RCRE_ThreadPool* pool);
void rm_image_to_srgb(RM_Image* img, RCRE_ThreadPool* pool);

/** Portable parallel-for wrapper (serial on Emscripten, RCRE_ThreadPool native). */
void rm_parallel_for(RCRE_ThreadPool* pool, size_t count, rcre_task_fn fn, void* arg);

/* ========================================================================= */
/* SIMD Raster Micro-Kernels (src/rm_simd.c)                                 */
/* ========================================================================= */

RCRE_NODISCARD const char* rm_simd_backend_name(void);

void rm_simd_convolve3x3_rows(float* dst, const float* src,
                              uint32_t w, uint32_t h,
                              uint32_t y0, uint32_t y1,
                              const float k[9], bool preserve_alpha);

void rm_simd_convolve3x3_scalar_rows(float* dst, const float* src,
                                     uint32_t w, uint32_t h,
                                     uint32_t y0, uint32_t y1,
                                     const float k[9], bool preserve_alpha);

void rm_simd_blur_h_rows(float* dst, const float* src,
                         uint32_t w, uint32_t y0, uint32_t y1,
                         const float* k, int radius, bool preserve_alpha);

void rm_simd_blur_v_rows(float* dst, const float* src,
                         uint32_t w, uint32_t h,
                         uint32_t y0, uint32_t y1,
                         const float* k, int radius, bool preserve_alpha);

void rm_simd_resample_h_row(float* dst_row, const float* src_row,
                            uint32_t dst_w, int32_t src_w,
                            const int32_t* starts, const int32_t* counts,
                            const float* weights, size_t max_taps);

void rm_simd_resample_v_row(float* dst_row, const float* src,
                            uint32_t w, uint32_t src_h,
                            int32_t start, int32_t count,
                            const float* weights);

/* ========================================================================= */
/* Color & Tone Operators (src/rm_ops_color.c)                               */
/* ========================================================================= */

RCRE_NODISCARD RM_Status rm_op_colorspace(const RM_Image* src, RM_Image* dst,
                                          RM_ColorSpace target, RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_gray2rgb(const RM_Image* src, RM_Image* dst,
                                        RCRE_ThreadPool* pool);
/** GM-exact HSL modulate: pct_b, pct_s, pct_h in percent (100 = identity). */
RCRE_NODISCARD RM_Status rm_op_modulate(const RM_Image* src, RM_Image* dst,
                                        double pct_b, double pct_s, double pct_h,
                                        RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_gamma(const RM_Image* src, RM_Image* dst,
                                     double gamma, RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_level(const RM_Image* src, RM_Image* dst,
                                     float black_pt, float white_pt, double gamma,
                                     RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_contrast(const RM_Image* src, RM_Image* dst,
                                        float amount, RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_negate(const RM_Image* src, RM_Image* dst,
                                      RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_threshold(const RM_Image* src, RM_Image* dst,
                                         float thresh01, RCRE_ThreadPool* pool);
/** Serpentine Floyd-Steinberg error diffusion dithering (levels >= 2 per channel). */
RCRE_NODISCARD RM_Status rm_op_dither_fs(const RM_Image* src, RM_Image* dst,
                                         uint32_t levels);

/** Row-range helpers used by both eager ops and the strip-streaming DAG. */
void rm_row_colorspace(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1, RM_ColorSpace target);
void rm_row_modulate(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1, double pb, double ps, double ph, bool gray);
void rm_row_gamma(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1, float inv_gamma);
void rm_row_level(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1, float b, float wp, float inv_g);
void rm_row_contrast(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1, float amount);
void rm_row_negate(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1);
void rm_row_threshold(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1, float thresh01);

/* ========================================================================= */
/* Filter & Morphology Operators (src/rm_ops_filter.c)                       */
/* ========================================================================= */

/** Builds a GM-exact 1D Gaussian kernel (lattice quadrature) into k[0..2*r]. */
RCRE_NODISCARD int rm_build_gaussian_kernel1d(double sigma, float* out_k, int max_radius);

RCRE_NODISCARD RM_Status rm_op_convolve(const RM_Image* src, RM_Image* dst,
                                        const float* kernel, int ksize,
                                        bool auto_normalize, bool preserve_alpha,
                                        RCRE_ThreadPool* pool);
/** True separable H -> V Gaussian blur (zero RotateImage transpositions). */
RCRE_NODISCARD RM_Status rm_op_blur(const RM_Image* src, RM_Image* dst,
                                    double sigma, RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_sharpen(const RM_Image* src, RM_Image* dst,
                                       double sigma, double amount,
                                       RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_unsharp(const RM_Image* src, RM_Image* dst,
                                       double sigma, double amount, float threshold,
                                       RCRE_ThreadPool* pool);
/** Separable O(r) box morphology (erode / dilate / open / close). */
RCRE_NODISCARD RM_Status rm_op_morphology(const RM_Image* src, RM_Image* dst,
                                          RM_MorphOp op, int radius,
                                          RCRE_ThreadPool* pool);

void rm_morph_h_rows(float* dst, const float* src, uint32_t w, uint32_t y0, uint32_t y1, int radius, bool is_dilate);
void rm_morph_v_rows(float* dst, const float* src, uint32_t w, uint32_t h, uint32_t y0, uint32_t y1, int radius, bool is_dilate);

/* ========================================================================= */
/* Geometry, Compositing & Montage (src/rm_ops_geom.c)                       */
/* ========================================================================= */

RCRE_NODISCARD RM_Filter rm_filter_from_name(const char* name);
RCRE_NODISCARD const char* rm_filter_name(RM_Filter f);

/** 16-filter GM-exact continuous resampler (parallelized across RCRE_ThreadPool). */
RCRE_NODISCARD RM_Status rm_op_resize(const RM_Image* src, RM_Image* dst,
                                      uint32_t dst_w, uint32_t dst_h,
                                      RM_Filter filter, RCRE_Arena* arena,
                                      RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_crop(const RM_Image* src, RM_Image* dst,
                                    uint32_t x, uint32_t y, uint32_t w, uint32_t h);
RCRE_NODISCARD RM_Status rm_op_flip(const RM_Image* src, RM_Image* dst);
RCRE_NODISCARD RM_Status rm_op_flop(const RM_Image* src, RM_Image* dst);
RCRE_NODISCARD RM_Status rm_op_rotate90(const RM_Image* src, RM_Image* dst, int degrees_cw);
RCRE_NODISCARD RM_Status rm_op_rotate(const RM_Image* src, RM_Image* dst,
                                      double degrees_cw, const float bg_rgba[4],
                                      RCRE_ThreadPool* pool);
RCRE_NODISCARD RM_Status rm_op_trim(const RM_Image* src, RM_Image* dst, float tolerance);
RCRE_NODISCARD RM_Status rm_op_extent(const RM_Image* src, RM_Image* dst,
                                      uint32_t new_w, uint32_t new_h,
                                      const float bg_rgba[4]);
RCRE_NODISCARD RM_Status rm_op_border(const RM_Image* src, RM_Image* dst,
                                      uint32_t pad_x, uint32_t pad_y,
                                      const float color_rgba[4]);
RCRE_NODISCARD RM_Status rm_op_flatten(const RM_Image* src, RM_Image* dst,
                                       const float bg_rgba[4]);
RCRE_NODISCARD RM_Status rm_op_composite(const RM_Image* base, const RM_Image* over,
                                         RM_Image* dst, int32_t off_x, int32_t off_y,
                                         RM_CompositeOp op, float opacity);
RCRE_NODISCARD RM_Status rm_op_append(const RM_Image* imgs, size_t count,
                                      RM_Image* dst, bool vertical,
                                      const float bg_rgba[4]);
RCRE_NODISCARD RM_Status rm_op_montage(const RM_Image* imgs, size_t count,
                                       RM_Image* dst, uint32_t cols,
                                       uint32_t tile_w, uint32_t tile_h,
                                       uint32_t gap, const float bg_rgba[4],
                                       RM_Filter filter, RCRE_ThreadPool* pool);

/* ========================================================================= */
/* Palette Quantization via RCRE e-Means (src/rm_ops_palette.c)              */
/* ========================================================================= */

RCRE_NODISCARD RM_Status rm_op_palette(const RM_Image* src, RM_Image* dst,
                                       uint32_t k, float epochs, uint64_t seed,
                                       bool dither, RCRE_ThreadPool* pool);

/* ========================================================================= */
/* Strip-Streaming DAG Pipeline Executor (src/rm_pipeline.c)                 */
/* ========================================================================= */

#define RM_MAX_PIPELINE_STAGES 32

typedef enum : int {
    RM_STAGE_MODULATE = 0,
    RM_STAGE_GAMMA,
    RM_STAGE_LEVEL,
    RM_STAGE_CONTRAST,
    RM_STAGE_NEGATE,
    RM_STAGE_THRESHOLD,
    RM_STAGE_COLORSPACE,
    RM_STAGE_CONVOLVE,
    RM_STAGE_BLUR,
    RM_STAGE_SHARPEN,
    RM_STAGE_MORPHOLOGY,
    RM_STAGE_RESIZE,
    RM_STAGE_CROP,
    RM_STAGE_FLIP,
    RM_STAGE_FLOP,
    RM_STAGE_ROTATE90,
    RM_STAGE_PALETTE,
    RM_STAGE_DITHER
} RM_StageType;

typedef struct RM_Stage {
    RM_StageType type;
    union {
        struct { double b, s, h; } modulate;
        struct { double g; } gamma;
        struct { float black, white; double gamma; } level;
        struct { float amount; } contrast;
        struct { float thresh; } threshold;
        struct { RM_ColorSpace target; } colorspace;
        struct { float k[49]; int ksize; bool auto_norm; bool preserve_alpha; } convolve;
        struct { double sigma; } blur;
        struct { double sigma; double amount; } sharpen;
        struct { RM_MorphOp op; int radius; } morph;
        struct { uint32_t w, h; RM_Filter filter; } resize;
        struct { uint32_t x, y, w, h; } crop;
        struct { int degrees; } rotate90;
        struct { uint32_t k; float epochs; uint64_t seed; bool dither; } palette;
        struct { uint32_t levels; } dither;
    } p;
} RM_Stage;

typedef struct RM_Pipeline {
    RM_Stage stages[RM_MAX_PIPELINE_STAGES];
    size_t   count;
    uint32_t strip_height;  /* default: 64 rows */
} RM_Pipeline;

typedef struct RM_PipelineStats {
    size_t   peak_scratch_bytes;
    size_t   eager_equiv_bytes;
    size_t   strips_processed;
    size_t   fused_segments;
    size_t   barrier_flushes;
    double   elapsed_ms;
} RM_PipelineStats;

void rm_pipeline_init(RM_Pipeline* p);
RCRE_NODISCARD RM_Status rm_pipeline_add(RM_Pipeline* p, RM_Stage stage);
RCRE_NODISCARD RM_Status rm_pipeline_run_stream(const RM_Pipeline* p,
                                                const RM_Image* src,
                                                RM_Image* dst,
                                                RCRE_ThreadPool* pool,
                                                RM_PipelineStats* stats);
RCRE_NODISCARD RM_Status rm_pipeline_run_eager(const RM_Pipeline* p,
                                               const RM_Image* src,
                                               RM_Image* dst,
                                               RCRE_ThreadPool* pool,
                                               RM_PipelineStats* stats);

/* ========================================================================= */
/* Image Codecs & Optional Delegates (src/rm_codec.c)                        */
/* ========================================================================= */

RCRE_NODISCARD const char* rm_delegates_info(void);
RCRE_NODISCARD RM_Status rm_read_image(const char* path, RM_Image* out);
RCRE_NODISCARD RM_Status rm_write_image(const RM_Image* img, const char* path,
                                        int quality, uint32_t bit_depth);

/* ========================================================================= */
/* EXIF Metadata Reader (src/rm_exif.c)                                      */
/* ========================================================================= */

#define RM_EXIF_MAX_TAGS 128

typedef struct RM_ExifTag {
    uint16_t       ifd;     /* 0 = IFD0, 1 = ExifIFD, 2 = GPSIFD */
    uint16_t       tag;
    uint16_t       type;
    uint32_t       count;
    const uint8_t* val;
    size_t         len;
    int            le;
} RM_ExifTag;

typedef struct RM_ExifInfo {
    uint8_t*    raw;
    size_t      raw_size;
    int         le;
    RM_ExifTag  tags[RM_EXIF_MAX_TAGS];
    uint32_t    n_tags;
    bool        has_thumb;
} RM_ExifInfo;

RCRE_NODISCARD RM_Status rm_exif_read_file(const char* path, RM_ExifInfo* out);
void rm_exif_free(RM_ExifInfo* info);
void rm_exif_format(const RM_ExifInfo* info, char* buf, size_t buf_sz);

/* ========================================================================= */
/* ISO/IEC 18004 QR Code Generator (src/rm_qr.c)                             */
/* ========================================================================= */

typedef enum : int {
    RM_QR_L = 0,
    RM_QR_M = 1,
    RM_QR_Q = 2,
    RM_QR_H = 3
} RM_QREcc;

RCRE_NODISCARD RM_Status rm_qr_encode(const char* text, size_t len,
                                      RM_QREcc ecc, uint32_t scale,
                                      uint32_t quiet_zone, RM_Image* out);

/* ========================================================================= */
/* Bitmap Captioning (src/rm_caption.c)                                      */
/* ========================================================================= */

RCRE_NODISCARD RM_Status rm_op_caption(RM_Image* img, const char* text,
                                       int32_t x, int32_t y,
                                       uint32_t scale, const float color_rgba[4]);

/* ========================================================================= */
/* Terminal Display Protocols (src/rm_display.c)                             */
/* ========================================================================= */

RCRE_NODISCARD RM_Status rm_display_terminal(const RM_Image* img,
                                             RM_DisplayProto proto,
                                             uint32_t max_cols);

/* ========================================================================= */
/* CLI Entrypoint Helper (src/rm_cli.c)                                      */
/* ========================================================================= */

int rm_cli_main(int argc, char** argv);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_MAGICK_H */
