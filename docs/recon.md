# RCRE Image Reconstruction Engine (`include/rcre_recon.h`, `src/recon/`)

Status: **Phases R0–R5 complete** on branch `rcre-imagereconstruction` (Part 1C + Part 1D).

This document records the architecture, mathematical contracts, verification gates, and measured Apple M1 benchmarks for RCRE's zero-dependency ISO C23 2D Image Reconstruction engine.

---

## 1. Architecture & Non-Negotiables

Every reconstruction algorithm in `src/recon/` adheres to five invariants:

1. **Unified Forward/Adjoint Operator ABI (`RCRE_ReconOp`)**:
   Every linear inverse problem $y = A x + \epsilon$ exposes exact `apply` ($A$), exact `adjoint` ($A^T$, verified via $\langle Ax, y \rangle = \langle x, A^T y \rangle$ to $< 10^{-5}$ F32), and optional Moore–Penrose pseudoinverse `pinv` ($A^\dagger$). One solver works across deblurring, inpainting, super-resolution, and future 2D/3D tomography.
2. **Zero external dependencies**: Pure ISO C23 (`-std=c2x`), amalgamated cleanly into `dist/rcre.h`.
3. **Zero heap allocations in hot loops**: Every iterative solver operates inside `RCRE_Arena` scoped temp checkpoints (`rcre_arena_temp_begin`/`end`), leaving `arena->offset` unchanged on return.
4. **Bit-identical determinism**: Library-wide `-ffp-contract=off`, `PCG64` fixed seeds, and fixed accumulation order across `RCRE_ThreadPool` sizes (verified bit-identical on multi-threaded SAT-NLM, PatchMatch, DIP, DDNM, and DPS).
5. **Sanitizer & Parity Verified**: All 5 new test suites (`test_recon_ops`, `test_recon_deconv_denoise`, `test_recon_inpaint_mfsr`, `test_recon_pnp`, `test_recon_learned`, `test_recon_diff`) plus `projects/rcre_recon_studio` pass Release, ASan+UBSan, TSan, `audit-tests`, and `test-portable`.

---

## 2. Implemented Phases (R0–R5)

| Phase | Files | Algorithms Implemented |
| :---: | :--- | :--- |
| **R0** | `include/rcre_recon.h`, `src/recon/recon_ops.c` | `RCRE_ReconOp` ABI, Identity / 2D Blur PSF (exact adjoint for Reflect/Zero/Circular) / Mask / Box & PSF Downsample operators, Gaussian/Motion/Disk PSFs, Neumaier MSE/PSNR, Wang-2004 SSIM, NRMSE, Shepp–Logan & geometric phantoms, PCG64 Gaussian & Poisson noise |
| **R1** | `src/recon/deconv.c`, `src/recon/denoise.c` | Richardson–Lucy + Dey-2006 TV damping, Alternating Blind Deconvolution (simplex-projected centered PSF), Integral-Image (SAT) Bit-Identical MT Non-Local Means, 2-Stage BM3D / CBM3D (2D DCT + 1D WHT hard thresholding + collaborative Wiener, orthonormal Opponent RGB transform) |
| **R2** | `src/recon/inpaint.c`, `src/recon/mfsr.c` | Telea Fast Marching Method (arena min-heap Eikonal front), Harmonic (Red-Black SOR) & Biharmonic (damped 13-pt stencil) PDE inpainting, Criminisi exemplar inpainting, Barnes et al. PatchMatch NNF & patch-voting inpainting, Gauss–Newton subpixel shift estimation & Multi-Frame Super-Resolution (IBP + Huber-TV MAP) |
| **R3** | `src/recon/pnp.c` | Chambolle (2004) isotropic TV proximal operator ($\tau \le 1/8$), matrix-free CG TV-ADMM, Chambolle–Pock PDHG, `RCRE_ReconDenoiser` plugin ABI (TV, NLM, BM3D, trained `RCRE_ConvAE`), Plug-and-Play ADMM, Plug-and-Play FISTA, and Regularization by Denoising (RED) |
| **R4** | `src/recon/dip.c`, `src/recon/unrolled.c` | Deep Image Prior (DIP) over untrained `RCRE_TinyUNet` + `RCRE_ReconOp` exact adjoint VJP + AdamW + EMA; Unrolled $K$-stage `RCRE_ReconISTANet` with custom differentiable linear-operator gradient-step tape node, residual conv proximal blocks & SafeTensors checkpoint I/O |
| **R5** | `src/recon/diff_recon.c`, `projects/rcre_recon_studio/` | DDNM / DDNM+ (exact range-nullspace diffusion sampling), DPS (full-tape likelihood score guidance through `RCRE_TinyUNet`), and turnkey `rcre-recon-studio` benchmark CLI |

---

## 3. Measured Benchmarks (Apple M1, Clang 21, `-std=c2x -O3 -ffp-contract=off`)

Recorded via `make -C projects/rcre_recon_studio demo` (`64×64` phantoms, **0.63 MB peak Arena HWM**, 0 loop mallocs):

| Task | Algorithm | PSNR | SSIM | Latency |
| :--- | :--- | ---: | ---: | ---: |
| **Denoise ($\sigma = 0.08$)** | Noisy Input | 21.92 dB | 0.5250 | — |
| **Denoise ($\sigma = 0.08$)** | SAT Non-Local Means | 28.71 dB | 0.9435 | 5.23 ms |
| **Denoise ($\sigma = 0.08$)** | BM3D (2-Stage) | 28.75 dB | 0.9055 | 47.52 ms |
| **Deblur (5×5 PSF + noise)** | Blurred + Noisy Input | 17.40 dB | 0.6301 | — |
| **Deblur (5×5 PSF + noise)** | Richardson–Lucy (TV) | 21.21 dB | 0.7550 | 5.16 ms |
| **Deblur (5×5 PSF + noise)** | TV-ADMM | 21.71 dB | 0.8388 | 74.28 ms |
| **Deblur (5×5 PSF + noise)** | Chambolle–Pock PDHG | 20.17 dB | 0.8063 | 46.82 ms |
| **Deblur (5×5 PSF + noise)** | PnP-ADMM (BM3D) | 21.53 dB | 0.7848 | 105.15 ms |
| **Deblur (5×5 PSF + noise)** | Unrolled ISTA-Net (4 stages) | 21.44 dB | 0.7261 | 3.14 ms |
| **Inpaint (50% missing)** | Masked Input | 9.76 dB | 0.1430 | — |
| **Inpaint (50% missing)** | Telea FMM | 21.05 dB | 0.8933 | 0.93 ms |
| **Inpaint (50% missing)** | Harmonic PDE (SOR) | 21.74 dB | 0.9113 | 1.09 ms |
| **Inpaint (50% missing)** | TV-ADMM | 21.13 dB | 0.9168 | 12.54 ms |
| **2× MFSR (4-frame burst)** | IBP + Huber-TV MAP | 31.92 dB | 0.9902 | 4.01 ms |

---

## 4. Next Phases (R6+: Tomography & 3D Reconstruction)

With `RCRE_ReconOp` established, the planned follow-on phases build directly on this foundation:
- **R6 (2D Tomography & CS-MRI)**: Radon Transform + Filtered Back-Projection (FBP), SART/MLEM/OSEM, 2D $k$-space Undersampled FFT Operator (CS-MRI), and Phase Retrieval (Gerchberg–Saxton / Fienup HIO).
- **R7 (3D Volumetric & Surface)**: 3D FDK Cone-Beam CT, 3D TV-ADMM / OSEM, TSDF Volumetric Fusion, Marching Cubes, Screened Poisson Surface Reconstruction, and Photometric Stereo + Frankot–Chellappa.
- **R8 (3D Scene & Differentiable Rendering)**: SfM (8-pt + Triangulation + Bundle Adjustment), ICP, PatchMatch MVS, Instant-NGP Hash-Grid NeRF, and 3D Gaussian Splatting (3DGS).
