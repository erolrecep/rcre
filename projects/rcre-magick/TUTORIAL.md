# RCRE-Magick Tutorial — Real-World Problems, Recipes & Mini GUI App

Welcome to the hands-on problem-solving guide for **`rcre-magick`**, the zero-dependency ISO C23 + WebAssembly SIMD128 image-processing engine built on **RCRE v2.7.0**.

Instead of listing flags in isolation, this tutorial walks through **8 realistic engineering problems** you can solve right now — with verified CLI commands, C23 embedding snippets, and a complete **Multi-Output Photo Pack Studio** tutorial app ([`tutorial_app/`](tutorial_app/)) in both **Browser WASM GUI** and **Native C23** forms.

> **Prerequisite:** Build `rcre-magick` once from `apps/rcre/` (or inside `projects/rcre-magick/`):
> ```bash
> make project_magick_build       # zero-dependency -> projects/rcre-magick/bin/rcre-magick
> make project_magick_delegates   # optional +libpng +libjpeg +libtiff +libwebp -> bin/rcre-magick-full
> ```
> In the CLI snippets below, set:
> ```bash
> RM=projects/rcre-magick/bin/rcre-magick
> ```

---

## Problem 1 — Web & E-Commerce Responsive Media Pipelines

**The problem:** You receive high-resolution product or editorial photos and need crisp, alias-free thumbnails (`25%`, `50%`, `1280×720`) with subtle post-resize sharpening and controlled output quality — without installing a heavyweight runtime or losing sharpness to naive bilinear resizing.

**Why `rcre-magick` fits:**
- Implements all **15 named GraphicsMagick 1.3.x continuous windowed resamplers** (`Lanczos`, `Mitchell`, `Catrom`, `Cubic`, `Triangle`, `Box`, `Point`, `Hermite`, `Hanning`, `Hamming`, `Blackman`, `Gaussian`, `Quadratic`, `Bessel`, `Sinc`) with **51.5–99.99 dB PSNR / ≤ 1 LSB** conformance.
- Uses GM's automatic 2-pass area ordering heuristic inside a `float32` pipeline (zero double-quantization banding).
- Opt-in native delegates (`bin/rcre-magick-full`) unlock fast `libpng`, `libjpeg-turbo`, `libtiff`, and `libwebp` output.

**CLI Solution:**
```bash
# Crisp hero banner (Lanczos-3 + subtle sharpen + quality 88)
$RM convert hero_raw.png -resize 1280x720 -filter lanczos -sharpen 0.8 -quality 88 hero_1280.jpg

# Fast 50% product card thumbnail (Mitchell balances sharpness vs ringing)
$RM convert product.png -resize 50%:mitchell -quality 85 product_card.webp  # use bin/rcre-magick-full for WebP

# Pixel-art / sprite sheet crisp upscale (Point / nearest neighbor, 0 blur)
$RM convert sprite_32.png -resize 400%:point sprite_128.png
```

**Choosing the right filter:**
| Use Case | Recommended Filter | Reason |
| :--- | :--- | :--- |
| Photographic downscaling | `lanczos` | Preserves fine texture and high-frequency detail |
| Balanced web thumbnails | `mitchell` | Minimizes both blur and ringing halos around text/edges |
| Smooth gradients / UI | `catrom` or `cubic` | Clean interpolation without harsh overshoot |
| Pixel art / QR / masks | `point` | Exact hard-edged nearest-neighbor scaling |
| Anti-aliased fast shrink | `box` | Exact rectangular area average |

---

## Problem 2 — Low-RAM High-Resolution Batch Photo Enhancement

**The problem:** Chaining 4–6 filters (`modulate` → `gamma` → `blur` → `contrast` → `convolve`) on 4K or multi-megapixel photos in an eager pipeline allocates full-frame intermediate `float32` buffers at every stage (e.g., **632.8 MB cumulative / 253.1 MB peak** on 4K RGBA FP32). You want identical math with dramatically smaller per-worker scratch memory — and visibility into where time goes.

**Why `rcre-magick` fits:**
- `--stream` (default) uses `rm_pipeline_run_stream()` to fuse contiguous point and local-stencil stages inside **L2/L3-cache-resident horizontal strips** (`RCRE_Arena`), cutting single-worker peak scratch by **40×** (`6.33 MB` vs `253.12 MB` on 4K) with exact top/bottom edge re-clamping (`<= 1e-5` parity with eager execution).
- `--profile trace.json` emits a zero-dependency **Perfetto / Chrome Trace** file you can inspect at `https://ui.perfetto.dev`.

**CLI Solution:**
```bash
# Fused strip-streaming enhancement pipeline + Perfetto trace export
$RM convert photo_4k.png \
    -modulate 108,118,100 \
    -gamma 1.08 \
    -contrast 0.15 \
    -blur 1.0 \
    -convolve "0,-1,0,-1,5,-1,0,-1,0" \
    --stream \
    --profile /tmp/enhance_trace.json \
    photo_enhanced.png

# Honest codec-free timing (use null:, never /dev/null — avoids PNG encode trap!)
$RM convert photo_4k.ppm -blur 3.0 -j 0 null:
```

**C23 API Snippet:**
```c
RM_Pipeline pipe;
rm_pipeline_init(&pipe);
pipe.strip_height = 32;
(void)rm_pipeline_add(&pipe, (RM_Stage){ .type = RM_STAGE_MODULATE, .p.modulate = {108.0, 118.0, 100.0} });
(void)rm_pipeline_add(&pipe, (RM_Stage){ .type = RM_STAGE_GAMMA,    .p.gamma    = {1.08} });
(void)rm_pipeline_add(&pipe, (RM_Stage){ .type = RM_STAGE_BLUR,     .p.blur     = {1.5} });

RM_PipelineStats stats;
(void)rm_pipeline_run_stream(&pipe, &src, &dst, pool, &stats);
printf("Per-worker scratch: %.2f MB (eager equiv: %.2f MB)\n",
       stats.peak_scratch_bytes / 1048576.0, stats.eager_equiv_bytes / 1048576.0);
```

---

## Problem 3 — Deterministic ML & Computer Vision Preprocessing

**The problem:** Training and inference pipelines need identical, deterministic preprocessing (`resize`, `colorspace`, normalization) in both C23 edge devices and Python/server experiments — and passing decoded images into tensors shouldn't incur redundant memory copies.

**Why `rcre-magick` fits:**
- Compiled with `-ffp-contract=off` for cross-machine floating-point reproducibility.
- `rm_image_as_tensor()` exposes `RM_Image` as a `[H, W, 4] RCRE_DTYPE_F32 RCRE_LAYOUT_HWC` `RCRE_Tensor` in **O(1) with zero copies**.
- Built-in linear-light conversion (`-colorspace linear`) avoids gamma-corrupted blending and downsampling.

**CLI Solution:**
```bash
# Produce a normalized, deterministic 224x224 linear-light grayscale dataset sample
$RM convert sample.png -resize 224x224 -filter bicubic -colorspace gray -level 0.05,0.95,1.0 sample_ml.pgm
```
*(Use `-filter cubic` or `-filter lanczos` depending on your model's training recipe.)*

**Zero-Copy C23 Tensor Bridge:**
```c
RM_Image img = {0}, resized = {0};
if (rm_read_image("frame.png", &img) == RM_OK) {
    (void)rm_op_resize(&img, &resized, 224, 224, RM_FILTER_CATROM, nullptr, pool);
    rm_image_to_linear(&resized, pool);

    /* O(1) zero-copy bridge into any RCRE tensor/ML/NN operator */
    RCRE_Tensor t = rm_image_as_tensor(&resized);
    /* t.shape = {224, 224, 4}, t.dtype = RCRE_DTYPE_F32, t.layout = RCRE_LAYOUT_HWC */
    (void)t;

    rm_image_destroy(&resized);
    rm_image_destroy(&img);
}
```

---

## Problem 4 — Document Scanning, OCR Cleanup & Defect Inspection

**The problem:** Photographed receipts, whiteboards, or PCB/surface scans suffer from uneven lighting, dust speckles, faint strokes, and thick blank borders that tank OCR accuracy and defect-detection precision.

**Why `rcre-magick` fits:**
- Separable **O(r)** box morphology (`-erode`, `-dilate`, `-open`, `-close`) removes tiny noise spots or seals broken ink strokes without expensive $O(r^2)$ sweeps.
- Chaining `-colorspace gray` → `-contrast` → `-close` / `-open` → `-threshold` → `-trim` runs cleanly inside a single binary with zero Python/OpenCV install.

**CLI Solution:**
```bash
# Receipt / document OCR binarization: gray -> contrast boost -> close tiny ink gaps -> binarize
$RM convert scan_raw.png \
    -colorspace gray \
    -contrast 0.35 \
    -close 1 \
    -threshold 55% \
    scan_ocr_ready.png

# Industrial defect / mask cleanup: open (remove isolated dust) + edge highlight
$RM convert wafer_gray.png -open 2 -convolve "-1,-1,-1,-1,8,-1,-1,-1,-1" wafer_edges.png
```

---

## Problem 5 — Asset Compression, Color Palettes & Print Halftoning

**The problem:** You want to shrink colorful PNG screenshots/illustrations to a crisp $k$-color palette, create retro posterized artwork, or prepare continuous-tone photos for e-ink displays and thermal/risograph printers.

**Why `rcre-magick` fits:**
- Integrates RCRE's native **`e-means`** mini-batch EMA clustering (`rcre_ml_emeans_fit_ex` + `rcre_ml_emeans_assign`) — far faster than classical Lloyd $k$-means, deterministic at a fixed seed, and preserves alpha untouched.
- Includes **serpentine Floyd-Steinberg error diffusion** (`-dither`) to prevent harsh banding and directional worm artifacts.

**CLI Solution:**
```bash
# Optimal 16-color palette quantization (k=16, epochs=5, seed=1234)
$RM convert illustration.png -palette 16,5,1234 illustration_16c.png

# E-ink / thermal printer 2-level black-and-white halftone dither
$RM convert portrait.png -colorspace gray -dither 2 portrait_eink.png

# Stylized 4-level-per-channel retro poster
$RM convert photo.png -dither 4 photo_retro.png
```

---

## Problem 6 — Photo Auditing, Forensics, Contact Sheets & SSH Previews

**The problem:** On a headless Linux server or SSH session, you need to inspect image dimensions and camera EXIF metadata, stamp labels on outputs, assemble a contact sheet across dozens of frames, and *visually inspect* an image right inside your terminal.

**Why `rcre-magick` fits:**
- Built-in bounds-checked **TIFF (LE/BE) & JPEG APP1 EXIF parser** (`IFD0`, `ExifIFD`, `GPSIFD`).
- Built-in **5×7 bitmap captioning** (zero FreeType dependency).
- Built-in **Kitty, Sixel, and ANSI 256-color half-block** terminal previewer.

**CLI Solution:**
```bash
# Inspect geometry, internal footprint, SIMD backend, codecs & EXIF metadata
$RM info camera_photo.jpg

# Stamp a crisp label directly onto an image
$RM convert frame.png -caption "BUILD 2026-12" frame_labeled.png

# Combine multiple shots into a clean 2-column contact sheet with 12px gaps
$RM montage img1.png img2.png img3.png img4.png -tile 2 -geometry 320x240+12 contact_sheet.png

# Preview any image straight over SSH / terminal
$RM display contact_sheet.png --proto ansi --width 72
```

---

## Problem 7 — Automated Packaging, Badges & Event QR Codes

**The problem:** You want to generate deterministic, standards-compliant QR codes for product labels, conference badges, or build artifacts in CI — without pulling in Node, Python `qrcode`, or external C libraries.

**Why `rcre-magick` fits:**
- Built-in **ISO/IEC 18004 byte-mode QR encoder** (versions 1–10, all four ECC levels `L/M/Q/H`, N1–N4 ISO mask penalty selection).
- You can composite generated QR codes onto any banner or label using `rm_op_composite()` in C23.

**CLI Solution:**
```bash
# High-error-correction QR code suitable for printed packaging
$RM qr "https://github.com/erolrecep/rcre" package_qr.png --level H --scale 8 --qz 4
```

**C23 Badge Composition Snippet:**
```c
RM_Image badge = {0}, qr = {0}, out = {0};
(void)rm_read_image("badge_bg.png", &badge);
(void)rm_qr_encode("https://github.com/erolrecep/rcre", 33, RM_QR_M, 4, 4, &qr);
(void)rm_op_composite(&badge, &qr, &out, 24, 24, RM_COMP_OVER, 1.0f);
(void)rm_write_image(&out, "badge_with_qr.png", 95, 8);
rm_image_destroy(&out); rm_image_destroy(&qr); rm_image_destroy(&badge);
```

---

## Problem 8 — Privacy-First Client-Side Browser Photo Apps (WASM SIMD128)

**The problem:** Users refuse to upload sensitive photos (IDs, medical images, unreleased designs) to a remote server just to resize, blur, quantize, or dither them — and typical WASM image-processing ports ship 10–15 MB downloads.

**Why `rcre-magick` fits:**
- Compiles the **exact same C23 engine** into **`web/rcre_magick.wasm` (`122 KB` raw / `55.3 KB` gzip)** with **WASM SIMD128** active.
- Runs single-threaded with zero `SharedArrayBuffer` / COOP / COEP headers — deployable on GitHub Pages, S3, or any static web host.

**Complete Mini Project — Try It Right Now!**

We built a complete, runnable **Multi-Output Photo Pack Studio** tutorial app in [`tutorial_app/`](tutorial_app/) showing both sides of `rcre-magick`:

1. **Interactive Browser GUI ([`tutorial_app/gui/index.html`](tutorial_app/gui/index.html) + [`app.js`](tutorial_app/gui/app.js)):**
   - Load any local photo (drag-and-drop or file picker) or click **Load Demo Photo**.
   - Generates **6 distinct processed outputs simultaneously** using `web/rcre_magick.wasm` SIMD128 (Web Thumbnail, Vivid Strip-Stream Grade, Editorial B&W Sharpen, `e-Means` Optimal Palette Poster, Stylized Edge/Emboss/Morphology, and Serpentine Floyd-Steinberg Halftone).
   - Displays exact `ms` & `MP/s` telemetry per card, a click-to-inspect **Before/After Zoom Modal**, individual PNG downloads, and **Download All 6 PNGs**.
   ```bash
   make -C projects/rcre-magick/tutorial_app gui
   # Open http://localhost:8090/tutorial_app/gui/
   ```

2. **Native ISO C23 Companion App ([`tutorial_app/photo_pack.c`](tutorial_app/photo_pack.c)):**
   - Performs the exact same 6-output photo pack generation on native silicon using `rcre_magick.h` + `RCRE_ThreadPool`, plus generates a combined 3×2 `00_contact_sheet.png` and prints strip-streaming memory savings.
   ```bash
   make -C projects/rcre-magick/tutorial_app run-native
   # Outputs 00_contact_sheet.png + 01..06_*.png into projects/rcre-magick/tutorial_app/out_demo/
   ```

---

## Quick Decision Guide: `rcre-magick` vs. Full GraphicsMagick

| Need | Best Choice |
| :--- | :--- |
| Fast C23 CLI / embeddable lib for resize, blur, convolve, morphology, HSL, palettes, QR, EXIF | **`rcre-magick`** |
| Client-side browser image processing without server uploads (`55.3 KB` gzip) | **`rcre-magick` (WASM)** |
| Zero-copy preprocessing feeding into ML/tensor pipelines | **`rcre-magick`** |
| Exotic formats (DPX, FITS, WMF, Cineon, PSD, PDF/PostScript, SVG/MVG, X11) | GraphicsMagick / ImageMagick |
| Gigapixel out-of-core disk-swap cache | GraphicsMagick / `libvips` |
