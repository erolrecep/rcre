/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file rcre_recon.h
 * @brief RCRE 2D & 3D Image Reconstruction Engine (ISO C23)
 *
 * Zero-dependency, arena-backed, deterministic image reconstruction engine
 * spanning classical inverse problems, non-local/patch denoising & inpainting,
 * variational/Plug-and-Play solvers, Deep Image Prior, unrolled proximal
 * networks, and diffusion posterior sampling.
 *
 * Image Layout Convention:
 *   Contiguous planar CHW float buffers (`channels * height * width`), with
 *   channel c, row y, col x at index `(c * H + y) * W + x`.
 *   Pixel intensities are typically in [0, 1] (`max_val = 1.0f`).
 *
 * Non-Negotiables:
 *   - Zero external dependencies.
 *   - Zero heap allocations inside iterative reconstruction loops (`RCRE_Arena`).
 *   - Bit-identical determinism across runs and `RCRE_ThreadPool` sizes.
 */

#ifndef RCRE_RECON_H
#define RCRE_RECON_H

#include "rcre.h"
#include "rcre_autograd.h"
#include "rcre_gen.h"

typedef struct RCRE_ConvAE RCRE_ConvAE;
typedef struct RCRE_TinyUNet RCRE_TinyUNet;
typedef struct RCRE_DiffSchedule RCRE_DiffSchedule;

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Phase R0: Linear Forward/Adjoint Operator ABI, Metrics & Phantoms         */
/* ========================================================================= */

typedef enum {
    RCRE_RECON_BOUNDARY_REFLECT  = 0, /* Symmetric reflection at borders     */
    RCRE_RECON_BOUNDARY_ZERO     = 1, /* Zero padding outside image domain   */
    RCRE_RECON_BOUNDARY_CIRCULAR = 2  /* Periodic wrap-around (FFT-exact)    */
} RCRE_ReconBoundary;

typedef bool (*rcre_recon_apply_fn)(
    const void* ctx,
    RCRE_Arena* scratch,
    const float* x,
    float* y
);

typedef bool (*rcre_recon_adjoint_fn)(
    const void* ctx,
    RCRE_Arena* scratch,
    const float* r,
    float* x_adj
);

typedef bool (*rcre_recon_pinv_fn)(
    const void* ctx,
    RCRE_Arena* scratch,
    const float* y,
    float* x_pinv
);

/**
 * @brief Unified linear forward/adjoint operator descriptor for y = A(x) + n.
 *
 * Any operator implementing `apply` (A) and `adjoint` (A^T) must satisfy
 * <Ax, y> == <x, A^T y> to floating-point precision. Optional `pinv` provides
 * the Moore-Penrose pseudoinverse A^+ (e.g., for DDNM range-nullspace updates).
 */
typedef struct {
    size_t                channels;
    size_t                in_h;
    size_t                in_w;
    size_t                out_h;
    size_t                out_w;
    size_t                in_size;   /* channels * in_h * in_w               */
    size_t                out_size;  /* channels * out_h * out_w             */
    const void*           ctx;
    rcre_recon_apply_fn   apply;
    rcre_recon_adjoint_fn adjoint;
    rcre_recon_pinv_fn    pinv;      /* Nullable                             */
} RCRE_ReconOp;

/* --- Built-in Operator Contexts ------------------------------------------ */

typedef struct {
    size_t channels;
    size_t height;
    size_t width;
} RCRE_ReconIdentityCtx;

typedef struct {
    size_t             channels;
    size_t             height;
    size_t             width;
    const float*       psf;      /* [kh * kw], caller/arena owned            */
    size_t             kh;       /* Odd kernel height >= 1                   */
    size_t             kw;       /* Odd kernel width  >= 1                   */
    RCRE_ReconBoundary boundary;
} RCRE_ReconBlurCtx;

typedef struct {
    size_t       channels;
    size_t       height;
    size_t       width;
    const float* mask;           /* [height * width], 1=observed, 0=missing  */
} RCRE_ReconMaskCtx;

typedef struct {
    size_t             channels;
    size_t             in_h;
    size_t             in_w;
    size_t             scale;    /* Integer decimation factor >= 1           */
    const float*       psf;      /* Optional pre-blur PSF [kh * kw], or NULL */
    size_t             kh;
    size_t             kw;
    RCRE_ReconBoundary boundary; /* Used when psf != NULL                    */
} RCRE_ReconDownsampleCtx;

/** Initialize Identity operator A = I (A^T = I, A^+ = I). */
RCRE_NODISCARD bool rcre_recon_op_identity_init(
    RCRE_ReconOp* op,
    RCRE_ReconIdentityCtx* ctx,
    size_t channels,
    size_t height,
    size_t width
);

/** Initialize 2D Blur / PSF Convolution operator with exact mathematical adjoint. */
RCRE_NODISCARD bool rcre_recon_op_blur_init(
    RCRE_ReconOp* op,
    RCRE_ReconBlurCtx* ctx,
    size_t channels,
    size_t height,
    size_t width,
    const float* psf,
    size_t kh,
    size_t kw,
    RCRE_ReconBoundary boundary
);

/** Initialize 2D Inpainting Mask operator (exact adjoint and binary pinv). */
RCRE_NODISCARD bool rcre_recon_op_mask_init(
    RCRE_ReconOp* op,
    RCRE_ReconMaskCtx* ctx,
    size_t channels,
    size_t height,
    size_t width,
    const float* mask
);

/**
 * @brief Initialize 2D Integer Downsampling operator.
 *
 * When `psf == NULL`, uses exact `scale x scale` box-average decimation with
 * exact adjoint and exact Moore-Penrose pseudoinverse (`A A^+ = I`).
 * When `psf != NULL`, applies `psf` convolution followed by stride-`scale`
 * subsampling (with exact adjoint).
 */
RCRE_NODISCARD bool rcre_recon_op_downsample_init(
    RCRE_ReconOp* op,
    RCRE_ReconDownsampleCtx* ctx,
    size_t channels,
    size_t in_h,
    size_t in_w,
    size_t scale,
    const float* psf,
    size_t kh,
    size_t kw,
    RCRE_ReconBoundary boundary
);

/** Convenience wrappers calling op->apply / op->adjoint / op->pinv. */
RCRE_NODISCARD bool rcre_recon_op_apply(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* x,
    float* y
);

RCRE_NODISCARD bool rcre_recon_op_adjoint(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* r,
    float* x_adj
);

RCRE_NODISCARD bool rcre_recon_op_pinv(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    float* x_pinv
);

/**
 * @brief Randomized inner-product adjointness check:
 *        |<Ax, y> - <x, A^T y>| / max(|<Ax, y>|, 1.0).
 * Returns negative value on error.
 */
RCRE_NODISCARD double rcre_recon_check_adjoint(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    uint64_t seed
);

/* --- Point Spread Function (PSF) Builders -------------------------------- */

/** Normalized 2D isotropic Gaussian PSF (kh x kw, both odd, sum == 1). */
RCRE_NODISCARD bool rcre_recon_psf_gaussian(
    float* out_psf,
    size_t kh,
    size_t kw,
    float sigma
);

/** Normalized 2D linear motion-blur PSF of given length & angle (degrees). */
RCRE_NODISCARD bool rcre_recon_psf_motion(
    float* out_psf,
    size_t ksize,
    float angle_deg
);

/** Normalized 2D out-of-focus circular disk (pillbox) PSF. */
RCRE_NODISCARD bool rcre_recon_psf_disk(
    float* out_psf,
    size_t ksize,
    float radius
);

/* --- Reconstruction Quality Metrics & Diagnostics ------------------------ */

typedef struct {
    double mse;
    double rmse;
    double nrmse;
    double psnr;
    double ssim;
} RCRE_ReconMetrics;

RCRE_NODISCARD double rcre_recon_mse_f64(const float* ref, const float* est, size_t n);
RCRE_NODISCARD double rcre_recon_psnr_f64(const float* ref, const float* est, size_t n, float max_val);

/**
 * @brief Mean Structural Similarity Index (Wang et al., 2004).
 * Uses an 11x11 Gaussian window (sigma=1.5) when min(H,W) >= 11, or a
 * matched smaller odd window for tiny images, averaged across channels.
 */
RCRE_NODISCARD double rcre_recon_ssim_f64(
    RCRE_Arena* scratch,
    const float* ref,
    const float* est,
    size_t channels,
    size_t height,
    size_t width,
    float max_val
);

RCRE_NODISCARD bool rcre_recon_evaluate(
    RCRE_Arena* scratch,
    const float* ref,
    const float* est,
    size_t channels,
    size_t height,
    size_t width,
    float max_val,
    RCRE_ReconMetrics* out_metrics
);

/** Computes ||A(x) - y||_2 / max(||y||_2, 1e-12) in F64 accumulation. */
RCRE_NODISCARD double rcre_recon_relative_residual_f64(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* x,
    const float* y
);

/* --- Deterministic Synthetic Phantoms & Noise Models --------------------- */

/** Classic modified Shepp-Logan 2D phantom in [0, 1] (single-channel H x W). */
RCRE_NODISCARD bool rcre_recon_phantom_shepp_logan(float* out, size_t height, size_t width);

/**
 * @brief Multi-scale geometric test image (smooth ramp, sharp circles/bars,
 *        and fine sinusoidal stripes) in [0, 1] for C=1 or C=3.
 */
RCRE_NODISCARD bool rcre_recon_phantom_geometric(
    float* out,
    size_t channels,
    size_t height,
    size_t width
);

/** Adds deterministic PCG64 Gaussian noise N(0, sigma^2), optionally clamping to [0, max_val]. */
RCRE_NODISCARD bool rcre_recon_add_gaussian_noise(
    const float* in,
    float* out,
    size_t n,
    float sigma,
    uint64_t seed,
    bool clamp_unit
);

/**
 * @brief Applies deterministic PCG64 Poisson shot noise at `peak_photons`
 *        (`out[i] = Poisson(max(in[i], 0) * peak_photons) / peak_photons`).
 */
RCRE_NODISCARD bool rcre_recon_add_poisson_noise(
    const float* in,
    float* out,
    size_t n,
    float peak_photons,
    uint64_t seed,
    bool clamp_unit
);

/* ========================================================================= */
/* Phase R1: Classical Deconvolution & Non-Local Denoising (Part 1C.1)       */
/* ========================================================================= */

typedef struct {
    size_t max_iters;       /* Default 30                                   */
    float  tv_lambda;       /* Optional Dey-2006 TV damping (0 = pure RL)   */
    float  eps;             /* Denominator floor (default 1e-6f)            */
    float  clip_max;        /* > 0 clamps output to [0, clip_max]           */
    double tol_rel_change;  /* Early stop on ||x_k - x_{k-1}||/||x_k||      */
} RCRE_ReconRLConfig;

typedef struct {
    size_t iters_run;
    double final_rel_change;
    double final_rel_residual;
} RCRE_ReconSolverStats;

/**
 * @brief Richardson-Lucy (and optional TV-damped RL) deconvolution over any
 *        non-negative linear operator `op` (blur, downsample, etc.).
 * `x_init` may be NULL (initializes to uniform positive mean or `y` when sizes match).
 */
RCRE_NODISCARD bool rcre_recon_richardson_lucy(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconRLConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

typedef struct {
    size_t             outer_iters;     /* Alternating x/k rounds (default 12) */
    size_t             img_iters;       /* RL steps per x update (default 5)   */
    size_t             psf_iters;       /* RL steps per k update (default 5)   */
    float              tv_lambda;       /* Mild TV damping on x (default 0.002)*/
    RCRE_ReconBoundary boundary;        /* Default REFLECT                     */
    bool               center_psf;      /* Recenter PSF center-of-mass         */
} RCRE_ReconBlindDeconvConfig;

/**
 * @brief Alternating MAP Blind Deconvolution jointly estimating image `out_x`
 *        and unknown PSF `out_psf` [kh * kw] (non-negative, sum == 1).
 * `psf_init` may be NULL (starts from a mild Gaussian PSF).
 */
RCRE_NODISCARD bool rcre_recon_deconv_blind(
    RCRE_Arena* scratch,
    const float* y,
    size_t channels,
    size_t height,
    size_t width,
    const float* psf_init,
    size_t kh,
    size_t kw,
    float* out_x,
    float* out_psf,
    const RCRE_ReconBlindDeconvConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

typedef struct {
    size_t           patch_rad;   /* Patch half-size (default 2 -> 5x5)        */
    size_t           search_rad;  /* Search window half-size (default 7)       */
    float            h;           /* Filter decay strength (e.g. 1.0*sigma)    */
    float            sigma;       /* Expected noise std (bias correction)      */
    RCRE_ThreadPool* pool;        /* Optional threadpool (bit-identical)       */
} RCRE_ReconNLMConfig;

/**
 * @brief Integral-Image (SAT) Accelerated Non-Local Means Denoiser.
 * Deterministic and bit-identical across serial (`pool == NULL`) and pooled runs.
 */
RCRE_NODISCARD bool rcre_recon_denoise_nlm(
    RCRE_Arena* scratch,
    const float* in,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    const RCRE_ReconNLMConfig* cfg
);

typedef struct {
    float  sigma;          /* Noise standard deviation in same units as image  */
    size_t patch_size;     /* 8 (default) or 4 for tiny images                 */
    size_t search_rad;     /* Search half-window (default 10)                  */
    size_t step;           /* Reference block stride (default 3)               */
    size_t max_group;      /* Power of 2 in {4, 8, 16} (default 16)            */
    float  hard_thresh;    /* 3D hard threshold multiplier (default 2.7f)      */
} RCRE_ReconBM3DConfig;

/**
 * @brief 2-Stage BM3D / CBM3D Collaborative Filtering Denoiser (Dabov et al., 2007).
 * Stage 1: Block matching + 2D DCT / 1D WHT collaborative hard-thresholding.
 * Stage 2: Block matching on basic estimate + collaborative Wiener filtering.
 * For RGB (C=3), performs luminance-chrominance (YCbCr) grouping (CBM3D).
 */
RCRE_NODISCARD bool rcre_recon_denoise_bm3d(
    RCRE_Arena* scratch,
    const float* in,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    const RCRE_ReconBM3DConfig* cfg
);

/* ========================================================================= */
/* Phase R2: Image Inpainting & Multi-Frame Super-Resolution (Part 1C.2)     */
/* ========================================================================= */

/**
 * @brief Telea Fast Marching Method (FMM, 2004) inpainting.
 * `mask[H * W]`: > 0.5f = known pixel, <= 0.5f = missing hole to inpaint.
 * `radius`: neighborhood radius for gradient-weighted transport (default 3).
 */
RCRE_NODISCARD bool rcre_recon_inpaint_telea(
    RCRE_Arena* scratch,
    const float* in,
    const float* mask,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    size_t radius
);

/**
 * @brief Harmonic (order=1, Delta u = 0) or Biharmonic (order=2, Delta^2 u = 0)
 *        PDE inpainting with Dirichlet boundary conditions from known pixels.
 */
RCRE_NODISCARD bool rcre_recon_inpaint_harmonic(
    RCRE_Arena* scratch,
    const float* in,
    const float* mask,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    int order,
    size_t max_iters,
    double tol
);

typedef struct {
    size_t patch_rad;     /* Patch half-size (default 3 -> 7x7)               */
    size_t search_rad;    /* 0 = full-image search; >0 = local search radius  */
} RCRE_ReconCriminisiConfig;

/**
 * @brief Criminisi Exemplar-Based Inpainting (2004): prioritizes boundary
 *        patches by confidence * isophote strength and copies best source patch.
 */
RCRE_NODISCARD bool rcre_recon_inpaint_criminisi(
    RCRE_Arena* scratch,
    const float* in,
    const float* mask,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    const RCRE_ReconCriminisiConfig* cfg
);

typedef struct {
    int32_t* off_y;       /* [H * W] matched source Y coordinate              */
    int32_t* off_x;       /* [H * W] matched source X coordinate              */
    float*   dist;        /* [H * W] patch SSD distance                       */
    size_t   height;
    size_t   width;
} RCRE_ReconPatchMatchNNF;

/**
 * @brief Barnes et al. (2009) Randomized PatchMatch Nearest-Neighbor Field.
 * Finds approximate nearest patches from `src` for every patch in `dst`.
 * Optional `src_valid_mask[H * W]`: if non-NULL, only patches whose full footprint
 * has `mask > 0.5f` are permitted as source candidates.
 */
RCRE_NODISCARD bool rcre_recon_patchmatch_nnf(
    RCRE_Arena* scratch,
    const float* dst,
    const float* src,
    const float* src_valid_mask,
    size_t channels,
    size_t height,
    size_t width,
    size_t patch_rad,
    size_t iters,
    uint64_t seed,
    RCRE_ReconPatchMatchNNF* out_nnf
);

/**
 * @brief Iterative PatchMatch + Patch-Voting Inpainting for textured holes.
 */
RCRE_NODISCARD bool rcre_recon_inpaint_patchmatch(
    RCRE_Arena* scratch,
    const float* in,
    const float* mask,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    size_t patch_rad,
    size_t outer_iters,
    size_t pm_iters,
    uint64_t seed
);

/**
 * @brief Estimates subpixel 2D translation (dy, dx) of `mov` relative to `ref`
 *        such that `ref(y + dy, x + dx) ~= mov(y, x)` (matching MFSR forward warp)
 *        via coarse-to-fine Gauss-Newton Lucas-Kanade alignment.
 */
RCRE_NODISCARD bool rcre_recon_estimate_shift_subpixel(
    RCRE_Arena* scratch,
    const float* ref,
    const float* mov,
    size_t channels,
    size_t height,
    size_t width,
    float* out_dy,
    float* out_dx
);

typedef struct {
    size_t       scale;         /* Upscaling factor (e.g., 2 or 3)           */
    size_t       max_iters;     /* IBP / MAP iterations (default 35)         */
    float        step_size;     /* Gradient step (default 0.6f)              */
    float        huber_lambda;  /* Huber-TV regularization weight (0 = IBP)  */
    float        huber_delta;   /* Huber transition threshold (default 0.02) */
    const float* psf;           /* Optional HR PSF [kh * kw]; NULL = box avg */
    size_t       kh;
    size_t       kw;
    bool         estimate_shifts; /* true if shifts_y/x are NULL             */
} RCRE_ReconMFSRConfig;

/**
 * @brief Multi-Frame Super-Resolution (MFSR) via Iterative Back-Projection
 *        with optional Huber-TV MAP regularization.
 * `frames`: array of `num_frames` LR images [C * lr_h * lr_w].
 * `shifts_y`, `shifts_x`: optional LR subpixel shifts of each frame relative to
 * frame 0 (if NULL and `cfg->estimate_shifts`, estimated automatically).
 * `out_hr`: reconstructed HR image [C * (lr_h * scale) * (lr_w * scale)].
 */
RCRE_NODISCARD bool rcre_recon_mfsr(
    RCRE_Arena* scratch,
    const float* const* frames,
    size_t num_frames,
    const float* shifts_y,
    const float* shifts_x,
    size_t channels,
    size_t lr_h,
    size_t lr_w,
    float* out_hr,
    const RCRE_ReconMFSRConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

/* ========================================================================= */
/* Phase R3: Variational Solvers (ADMM, PDHG) & Plug-and-Play (PnP / RED)    */
/* ========================================================================= */

/**
 * @brief Chambolle (2004) isotropic Total Variation proximal operator:
 *        argmin_u  0.5 * ||u - v||_2^2 + lambda * TV(u)
 */
RCRE_NODISCARD bool rcre_recon_prox_tv(
    RCRE_Arena* scratch,
    const float* v,
    float* out_u,
    size_t channels,
    size_t height,
    size_t width,
    float lambda,
    size_t dual_iters
);

/** Pluggable denoiser callback ABI for Plug-and-Play (PnP) and RED solvers. */
typedef bool (*rcre_recon_denoiser_fn)(
    const void* ctx,
    RCRE_Arena* scratch,
    const float* in,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    float sigma
);

typedef struct {
    rcre_recon_denoiser_fn apply;
    const void*            ctx;
} RCRE_ReconDenoiser;

/* Built-in PnP denoiser adapters */
typedef struct {
    size_t dual_iters;    /* Chambolle TV dual iters (default 20)             */
} RCRE_ReconTVDenoiserCtx;

typedef struct {
    RCRE_ReconNLMConfig base;
} RCRE_ReconNLMDenoiserCtx;

typedef struct {
    RCRE_ReconBM3DConfig base;
} RCRE_ReconBM3DDenoiserCtx;

typedef struct {
    const RCRE_ConvAE* model;
    RCRE_TensorTape*   tape;   /* Tape rewound cleanly on each denoiser call  */
} RCRE_ReconConvAEDenoiserCtx;

RCRE_NODISCARD RCRE_ReconDenoiser rcre_recon_denoiser_tv(const RCRE_ReconTVDenoiserCtx* ctx);
RCRE_NODISCARD RCRE_ReconDenoiser rcre_recon_denoiser_nlm(const RCRE_ReconNLMDenoiserCtx* ctx);
RCRE_NODISCARD RCRE_ReconDenoiser rcre_recon_denoiser_bm3d(const RCRE_ReconBM3DDenoiserCtx* ctx);
RCRE_NODISCARD RCRE_ReconDenoiser rcre_recon_denoiser_convae(const RCRE_ReconConvAEDenoiserCtx* ctx);

typedef struct {
    size_t max_iters;       /* Outer ADMM iterations (default 25)             */
    size_t cg_iters;        /* Inner matrix-free CG iterations (default 15)   */
    float  rho;             /* Penalty parameter (default 0.1f)               */
    float  sigma;           /* Denoiser strength (or TV lambda = rho*sigma)   */
    float  clip_max;        /* > 0 clamps iterate to [0, clip_max]            */
    double tol_rel_change;  /* Stopping tolerance on relative iterate change  */
} RCRE_ReconPnPADMMConfig;

/**
 * @brief Plug-and-Play ADMM (Venkatakrishnan et al., 2013) over any RCRE_ReconOp.
 * Matrix-free CG solves (A^T A + rho I)x = A^T y + rho(z - u); `denoiser` acts
 * as the proximal prior on z = D_sigma(x + u).
 */
RCRE_NODISCARD bool rcre_recon_pnp_admm(
    const RCRE_ReconOp* op,
    RCRE_ReconDenoiser denoiser,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconPnPADMMConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

/** Convenience TV-ADMM wrapper solving min 0.5||Ax-y||^2 + lambda*TV(x). */
RCRE_NODISCARD bool rcre_recon_tv_admm(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    float tv_lambda,
    float rho,
    size_t max_iters,
    RCRE_ReconSolverStats* out_stats
);

typedef struct {
    size_t max_iters;       /* Default 80                                     */
    float  tv_lambda;       /* Isotropic TV weight (default 0.01f)            */
    float  tau;             /* Primal step size (default 0.25f)               */
    float  sigma;           /* Dual step size (default 0.25f)                 */
    float  theta;           /* Over-relaxation parameter (default 1.0f)       */
    float  clip_max;        /* > 0 projects x onto [0, clip_max]              */
} RCRE_ReconPDHGConfig;

/**
 * @brief Chambolle-Pock Primal-Dual Hybrid Gradient (PDHG) TV solver over
 *        any linear operator `op` (requires no inner matrix-free CG solve).
 */
RCRE_NODISCARD bool rcre_recon_tv_pdhg(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconPDHGConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

typedef struct {
    size_t max_iters;       /* Default 30                                     */
    float  step_size;       /* Gradient step tau <= 1/L (default 0.5f)        */
    float  sigma;           /* Denoiser strength                              */
    float  clip_max;        /* > 0 clamps output to [0, clip_max]             */
} RCRE_ReconPnPFISTAConfig;

/**
 * @brief Plug-and-Play FISTA (Kamilov et al., 2017): Nesterov-accelerated
 *        gradient step followed by pluggable denoiser prior.
 */
RCRE_NODISCARD bool rcre_recon_pnp_fista(
    const RCRE_ReconOp* op,
    RCRE_ReconDenoiser denoiser,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconPnPFISTAConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

typedef struct {
    size_t max_iters;       /* Default 30                                     */
    float  lambda;          /* RED prior weight (default 0.05f)               */
    float  step_size;       /* Gradient descent step (default 0.4f)           */
    float  sigma;           /* Denoiser strength                              */
    float  clip_max;        /* > 0 clamps output to [0, clip_max]             */
} RCRE_ReconREDConfig;

/**
 * @brief Regularization by Denoising (RED, Romano et al., 2017):
 *        minimizes 0.5||Ax - y||^2 + 0.5*lambda * x^T(x - D_sigma(x)).
 */
RCRE_NODISCARD bool rcre_recon_red(
    const RCRE_ReconOp* op,
    RCRE_ReconDenoiser denoiser,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init,
    float* out_x,
    const RCRE_ReconREDConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

/* ========================================================================= */
/* Phase R4: Deep Image Prior (DIP) & Unrolled Proximal Networks (ISTA-Net)  */
/* ========================================================================= */

typedef struct {
    size_t   iters;          /* Optimization steps (default 150)             */
    size_t   base_channels;  /* TinyUNet base channels (div by 4, def 8)     */
    float    lr;             /* AdamW learning rate (default 0.01f)          */
    float    reg_noise_std;  /* Input perturbation jitter (default 0.03f)    */
    float    tv_weight;      /* Optional light TV penalty (default 0.0f)     */
    float    ema_decay;      /* Output EMA smoothing in [0, 1) (def 0.90f)   */
    float    max_grad_norm;  /* Gradient clipping threshold (default 2.0f)   */
    uint64_t seed;           /* Deterministic PCG64 seed                     */
} RCRE_ReconDIPConfig;

/**
 * @brief Deep Image Prior (Ulyanov et al., 2018): zero-dataset single-image
 *        reconstruction by optimizing an untrained RCRE_TinyUNet against
 *        any linear forward/adjoint operator `op` on RCRE_TensorTape.
 * Requires `op->in_h` and `op->in_w` to be divisible by 4.
 */
RCRE_NODISCARD bool rcre_recon_dip(
    const RCRE_ReconOp* op,
    RCRE_Arena* scratch,
    const float* y,
    float* out_x,
    const RCRE_ReconDIPConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

#define RCRE_RECON_ISTANET_MAX_STAGES 16
#define RCRE_RECON_ISTANET_PARAMS_PER_STAGE 5

typedef struct {
    size_t channels;         /* Image channels (1 or 3)                      */
    size_t num_stages;       /* Unrolled proximal stages K (1..16, def 4)    */
    size_t hidden_channels;  /* Residual conv proximal width (default 8)     */
    float  step_init;        /* Initial learnable step size rho_k (def 0.5f) */
    bool   clamp_output;     /* Clamp final stage output to [0, 1] at infer  */
} RCRE_ReconISTANetConfig;

typedef struct {
    RCRE_Tensor* rho;        /* [1] learnable gradient descent step size     */
    RCRE_Tensor* conv1_w;    /* [hidden, C, 3, 3]                            */
    RCRE_Tensor* conv1_b;    /* [hidden]                                     */
    RCRE_Tensor* conv2_w;    /* [C, hidden, 3, 3]                            */
    RCRE_Tensor* conv2_b;    /* [C]                                          */
} RCRE_ReconISTAStage;

typedef struct {
    RCRE_ReconISTANetConfig cfg;
    RCRE_ReconISTAStage*    stages; /* [num_stages] arena-allocated          */
} RCRE_ReconISTANet;

RCRE_NODISCARD RCRE_ReconISTANet* rcre_recon_istanet_create(
    RCRE_Arena* arena,
    RCRE_ReconISTANetConfig cfg,
    uint64_t* rng
);

RCRE_NODISCARD size_t rcre_recon_istanet_params(
    const RCRE_ReconISTANet* net,
    RCRE_Tensor** out_params,
    size_t max_params
);

/**
 * @brief Differentiable forward pass of unrolled K-stage ISTA-Net over `op`.
 * Records exact linear-operator gradient steps and residual conv proximal
 * blocks onto `tape`. Returns [1, C, H, W] reconstructed tensor.
 */
RCRE_NODISCARD RCRE_Tensor* rcre_recon_istanet_forward(
    const RCRE_ReconISTANet* net,
    const RCRE_ReconOp* op,
    RCRE_TensorTape* tape,
    RCRE_Arena* scratch,
    const float* y,
    const float* x_init
);

/** One supervised MSE training step for ISTA-Net; returns scalar MSE loss. */
RCRE_NODISCARD float rcre_recon_istanet_train_step(
    RCRE_ReconISTANet* net,
    const RCRE_ReconOp* op,
    RCRE_TensorTape* tape,
    RCRE_Arena* scratch,
    RCRE_TensorOptim* opt,
    const float* y,
    const float* x_gt,
    const float* x_init,
    float max_grad_norm
);

RCRE_NODISCARD bool rcre_recon_istanet_save(
    const RCRE_ReconISTANet* net,
    const char* filepath,
    RCRE_Arena* scratch
);

RCRE_NODISCARD bool rcre_recon_istanet_load(
    RCRE_ReconISTANet* net,
    const char* filepath
);

/* ========================================================================= */
/* Phase R5: Diffusion Posterior Sampling (DDNM & DPS, Part 1D.3)            */
/* ========================================================================= */

typedef struct {
    size_t   ddim_steps;     /* Reverse sampling steps (default 20)          */
    float    eta;            /* DDIM stochasticity (0.0f = deterministic)    */
    float    sigma_y;        /* Measurement noise std (0 = exact DDNM; >0 = DDNM+) */
    bool     model_in_neg1_1;/* true if model trained on [-1,1], false [0,1] */
    uint64_t seed;           /* Deterministic PCG64 seed                     */
} RCRE_ReconDDNMConfig;

/**
 * @brief Denoising Diffusion Null-Space Model (DDNM / DDNM+, Wang et al., 2023).
 * Uses a pretrained RCRE_TinyUNet diffusion prior and enforces range-nullspace
 * consistency x_{0|t} <- x_{0|t} + gamma_t * A^+(y - A x_{0|t}) at every
 * reverse DDIM step. Requires `op->pinv != NULL` (e.g., mask or box downsample).
 */
RCRE_NODISCARD bool rcre_recon_ddnm(
    const RCRE_ReconOp* op,
    const RCRE_TinyUNet* model,
    const RCRE_DiffSchedule* sched,
    RCRE_Arena* scratch,
    const float* y,
    float* out_x,
    const RCRE_ReconDDNMConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

typedef struct {
    size_t   ddim_steps;     /* Reverse sampling steps (default 20)          */
    float    eta;            /* DDIM stochasticity (0.0f = deterministic)    */
    float    zeta;           /* Likelihood guidance step scale (def 0.5f)    */
    float    grad_clip;      /* Max L2 norm of guidance gradient (def 2.0f)  */
    bool     model_in_neg1_1;/* true if model trained on [-1,1], false [0,1] */
    uint64_t seed;           /* Deterministic PCG64 seed                     */
} RCRE_ReconDPSConfig;

/**
 * @brief Diffusion Posterior Sampling (DPS, Chung et al., 2023).
 * Works with ANY linear operator `op` (including general 2D PSF blur without
 * closed-form pseudoinverse) by backpropagating the measurement likelihood
 * gradient d/dx_t ||y - A x_{0|t}(x_t)||_2 through RCRE_TinyUNet on RCRE_TensorTape.
 */
RCRE_NODISCARD bool rcre_recon_dps(
    const RCRE_ReconOp* op,
    const RCRE_TinyUNet* model,
    const RCRE_DiffSchedule* sched,
    RCRE_Arena* scratch,
    const float* y,
    float* out_x,
    const RCRE_ReconDPSConfig* cfg,
    RCRE_ReconSolverStats* out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_RECON_H */
