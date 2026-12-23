# RCRE-Magick Guideline — A Zero-Dependency C23 & WASM SIMD128 Image Engine

> **One C23 codebase. Zero mandatory dependencies. Native ARM NEON / AVX2 / WASM SIMD128. 55.3 KB gzipped in the browser.**
>
> `rcre-magick` ([`projects/rcre-magick/`](projects/rcre-magick/)) reimplements the **core image-processing engine** of GraphicsMagick natively on **RCRE v2.7.0** — built for developers, systems engineers, and browser applications that want modern speed, memory safety, determinism, and zero-copy tensor interoperability without dragging in a 286K-SLOC legacy shell.

---

## 1. Why `rcre-magick` Exists (and Honest Engineering Lessons)

Earlier in RCRE's history, we audited **GraphicsMagick 1.3.49** empirically on Apple M5 Max (`18` cores). Two critical truths shaped `rcre-magick`'s design:

1. **Scope honestly:** Roughly ~85% of GraphicsMagick's ~286K SLOC is a 25-year legacy shell (104 rare format coders, X11/PostScript/PDF/MVG drawing, C++/Perl/Tcl bindings, and a 500-symbol ABI). Rewriting that surface from scratch creates CVE and maintenance debt with no architectural win. `rcre-magick` implements the **high-value raster compute core** instead — the operators modern CLI, backend, ML, and browser pipelines actually run every day.
2. **Avoid the `/dev/null` profiling trap:** A naive `gm convert image.png -blur 0x3 /dev/null` benchmark falls back to **single-threaded PNG encoding** (~2.54 s out of ~2.82 s), making a multi-threaded image engine look lock-bound. In reality, GraphicsMagick's in-memory OpenMP path scales cleanly on compute-heavy ops (up to **15.08×** on 18 cores when built with OpenMP and writing to `null:`). Its *actual* bottlenecks are:
   - Homebrew's macOS bottle ships `--disable-openmp` (single-threaded by default).
   - `BlurImage()` performs two full 90°/−90° `RotateImage()` transpositions instead of a direct separable H → V sweep.
   - Core pixel loops are scalar C over AoS `PixelPacket`.

`rcre-magick` solves those structurally while adding capabilities GraphicsMagick does not have:
- **RGBA-in-a-128-bit-register (`float32 × 4`)** — one pixel maps directly onto one NEON `float32x4_t` / WASM `v128_t` register with zero AoS↔SoA transpose overhead.
- **FP32 internal pipeline** — `U8` (`0..255`) and `U16` (`0..65535`) convert strictly at codec boundaries, eliminating cumulative integer banding across chained filters.
- **True separable H → V Gaussian blur** — zero `RotateImage()` transpositions.
- **Fused strip-streaming DAG executor** — executes chained point + stencil stages inside bounded per-worker `RCRE_Arena` strips with exact halo boundary re-clamping.
- **Zero-copy `RCRE_Tensor` bridge** — `rm_image_as_tensor()` exposes `[H, W, 4]` `RCRE_DTYPE_F32` `RCRE_LAYOUT_HWC` in O(1) for ML/e-means pipelines.
- **Single codebase to native CLI and WebAssembly SIMD128** — the browser studio compiles straight to **`55.3 KB` gzip**.

### Deliberately Out of Scope (v1)
Rare legacy format coders (DPX, FITS, WMF, Cineon, PostScript, PDF, SVG/MVG vector drawing), X11 windowing, TrueType font shaping (`-annotate`), and gigapixel disk-swap caches.

---

## 2. Architecture Overview

```mermaid
flowchart LR
    A["Codecs & Optional Delegates<br/>null: · PNM 8/16 · BMP · PNG · JPEG<br/>+opt-in libpng/libjpeg/libtiff/libwebp"] --> B["RM_Image (64B-aligned RGBA F32)<br/>O(1) zero-copy RCRE_Tensor view"]
    B --> C["Strip-Streaming DAG Executor<br/>rm_pipeline.c (halo re-clamping)"]
    C --> D["SIMD Raster Micro-Kernels<br/>NEON 128 · AVX2 · WASM SIMD128 · Scalar"]
    C --> E["Operator Suite<br/>16 GM Filters · Blur · Morph · HSL<br/>e-Means Palette · FS Dither · Geom"]
    D --> F["RCRE_ThreadPool<br/>(serial fallback on WASM)"]
    E --> F
    F --> G["Native CLI (rcre-magick)<br/>convert · info · qr · display · montage · bench"]
    F --> H["Browser Studio (rcre_magick.wasm)<br/>122 KB raw / 55.3 KB gzip"]
```

### Project Layout (`projects/rcre-magick/`)

| File | Responsibility |
| :--- | :--- |
| [`include/rcre_magick.h`](projects/rcre-magick/include/rcre_magick.h) | Complete ISO C23 public ABI (`RCRE_NODISCARD` error codes, images, ops, DAG, codecs, EXIF, QR, display) |
| [`src/rm_image.c`](projects/rcre-magick/src/rm_image.c) | 64-byte aligned arena/heap allocators, `U8`/`U16` edge conversions, sRGB↔Linear, zero-copy `RCRE_Tensor` bridge |
| [`src/rm_simd.c`](projects/rcre-magick/src/rm_simd.c) | Sliding-window 3×3 convolution, separable 1D blur, and resampling kernels (NEON / AVX2 / WASM SIMD128 / Scalar) |
| [`src/rm_ops_color.c`](projects/rcre-magick/src/rm_ops_color.c) | GM-exact HSL `-modulate`, colorspace (Gray/sRGB/Linear/HSV), gamma, level, contrast, negate, threshold, serpentine FS dither |
| [`src/rm_ops_filter.c`](projects/rcre-magick/src/rm_ops_filter.c) | SIMD 3×3 & general odd `K×K` convolve, true separable H→V Gaussian blur, sharpen, unsharp, O(r) separable morphology |
| [`src/rm_ops_geom.c`](projects/rcre-magick/src/rm_ops_geom.c) | Parallel 16-filter GM-exact continuous resampler, crop, flip, flop, rotate90/arbitrary, trim, extent, border, flatten, composite, append, montage |
| [`src/rm_ops_palette.c`](projects/rcre-magick/src/rm_ops_palette.c) | Optimal k-color palette quantization via `rcre_ml_emeans_fit_ex` + `rcre_ml_emeans_assign` |
| [`src/rm_pipeline.c`](projects/rcre-magick/src/rm_pipeline.c) | Strip-streaming DAG adapter delegating fused segments directly to core `src/cv/strip_pipeline.c` (`rcre_cv_strip_pipeline_run`) |
| [`src/rm_codec.c`](projects/rcre-magick/src/rm_codec.c) | `null:` sink, 8/16-bit PNM, RCRE zero-dep BMP/PNG/JPEG, opt-in `libpng`/`libjpeg`/`libtiff`/`libwebp` delegates |
| [`src/rm_exif.c`](projects/rcre-magick/src/rm_exif.c) | Bounds-checked standalone TIFF (LE/BE) & JPEG APP1 EXIF parser (IFD0, ExifIFD, GPSIFD) |
| [`src/rm_qr.c`](projects/rcre-magick/src/rm_qr.c) | ISO/IEC 18004 byte-mode QR code generator (versions 1–10, ECC L/M/Q/H, N1–N4 mask penalty selection) |
| [`src/rm_caption.c`](projects/rcre-magick/src/rm_caption.c) | Zero-dependency 5×7 bitmap font text overlay |
| [`src/rm_display.c`](projects/rcre-magick/src/rm_display.c) | Terminal preview over Kitty, Sixel, and ANSI 256-color half-blocks |
| [`src/rm_cli.c`](projects/rcre-magick/src/rm_cli.c), [`src/main.c`](projects/rcre-magick/src/main.c) | GraphicsMagick-flavored CLI (`convert`, `info`, `qr`, `display`, `montage`, `bench`, `--profile`) |
| [`src/rm_wasm.c`](projects/rcre-magick/src/rm_wasm.c), [`web/index.html`](projects/rcre-magick/web/index.html) | Emscripten SIMD128 export bridge and interactive dark-mode browser studio |
| [`tests/test_magick_unit.c`](projects/rcre-magick/tests/test_magick_unit.c) | 11-suite unit, SIMD parity, determinism, streaming parity, codec, QR & caption gate |
| [`tests/test_gm_conformance.c`](projects/rcre-magick/tests/test_gm_conformance.c) | Automated PSNR & max-LSB conformance suite against `gm convert` |

---

## 3. Quick Start (Build, Test, and Play)

### From the RCRE Home Directory (`apps/rcre/`)

```bash
# 1. Zero-dependency native CLI (works with clang/gcc alone)
make project_magick_build

# 2. Full native CLI with opt-in delegates (+libpng +libjpeg +libtiff +libwebp)
make project_magick_delegates

# 3. Run 11/11 unit tests + 8/8 GraphicsMagick 1.3.x PSNR conformance gates
make project_magick_test

# 4. Run full AddressSanitizer + UndefinedBehaviorSanitizer gate
make project_magick_san

# 5. Run 4K in-process throughput & streaming-vs-eager benchmark
make project_magick_bench

# 6. Build the 55.3 KB gzipped WebAssembly SIMD128 module
make project_magick_wasm
```

*(You can also run `make all`, `make delegates`, `make test`, `make test-delegates`, `make san`, `make bench`, and `make wasm` directly inside `projects/rcre-magick/`.)*

### Launch the Browser Studio Locally

```bash
python3 -m http.server 8080 --directory projects/rcre-magick/web
# Open http://localhost:8080/index.html
```

Features in the browser studio (100% client-side, zero uploads, zero COOP/COEP headers required):
- Built-in procedural **zone-plate + checkerboard** aliasing test pattern and drag-and-drop image upload.
- Live **Before/After split-screen slider** and real-time telemetry (`dims`, `ms`, `MP/s`, active `WASM SIMD128` badge).
- Fused strip-stream pipeline (Brightness/Saturation/Hue, Gamma, Gaussian Blur, 3×3 SIMD Sharpen).
- All 15 named GM-exact continuous resize filters (`Lanczos`, `Mitchell`, `Catrom`, `Cubic`, `Triangle`, `Box`, `Point`, `Hermite`, `Hanning`, `Hamming`, `Blackman`, `Gaussian`, `Quadratic`, `Bessel`, `Sinc`).
- SIMD 3×3 convolution presets, morphology (`Erode`/`Dilate`/`Open`/`Close`), Floyd-Steinberg dithering, **`e-Means` palette quantization**, geometry transforms, ISO QR code generation, and PNG download.

---

## 4. Hands-On CLI Recipes

```bash
RM=projects/rcre-magick/bin/rcre-magick

# Check active SIMD backend, RCRE version, and compiled codec delegates
$RM --version

# Inspect geometry, color space, and EXIF metadata (TIFF LE/BE & JPEG APP1)
$RM info photo.jpg

# Generate a crisp ISO/IEC 18004 QR code (ECC L/M/Q/H)
$RM qr "https://github.com/erolrecep/rcre" rcre_qr.png --level M --scale 6 --qz 4

# High-quality GM-exact Lanczos resize + HSL modulate + gamma + sharpening (fused strip-streaming!)
$RM convert photo.png \
    -resize 1280x720 -filter lanczos \
    -modulate 108,118,100 \
    -gamma 1.05 \
    -sharpen 1.2 \
    --stream \
    output.png

# Optimal 16-color palette quantization powered by RCRE e-means
$RM convert photo.png -palette 16,5,1234 posterized.png

# Compare strip-streaming vs eager execution and export a Perfetto/Chrome trace JSON
$RM convert photo.png -modulate 110,120,95 -blur 2.0 -contrast 0.15 \
    --stream --profile /tmp/magick_trace.json out.png
# Open /tmp/magick_trace.json at https://ui.perfetto.dev

# Tile multiple images into a clean montage grid
$RM montage img1.png img2.png img3.png img4.png -tile 2 -geometry 256x256+12 grid.png

# Preview an image directly in the terminal (Kitty, Sixel, or ANSI half-blocks)
$RM display rcre_qr.png --proto ansi --width 48

# Honest codec-free 4K benchmark sink (matches GM's null: — avoids the /dev/null PNG trap!)
$RM convert input_4k.ppm -blur 3.0 -j 0 null:

# Built-in 4K in-process microbenchmark (T=1 and full ThreadPool)
$RM bench --size 4k -j 0
```

### Embedding `rcre-magick` in C23

```c
#include "rcre_magick.h"

int main(void) {
    RCRE_ThreadPool* pool = rcre_threadpool_create(0);
    RM_Image src = {0}, dst = {0};

    if (rm_read_image("input.png", &src) != RM_OK) return 1;

    /* Zero-copy O(1) RCRE_Tensor view ([H, W, 4] F32 HWC) */
    RCRE_Tensor view = rm_image_as_tensor(&src);
    (void)view;

    /* Build a fused strip-streaming pipeline */
    RM_Pipeline pipe;
    rm_pipeline_init(&pipe);
    (void)rm_pipeline_add(&pipe, (RM_Stage){ .type = RM_STAGE_MODULATE, .p.modulate = {110, 120, 100} });
    (void)rm_pipeline_add(&pipe, (RM_Stage){ .type = RM_STAGE_BLUR,     .p.blur     = {1.5} });
    (void)rm_pipeline_add(&pipe, (RM_Stage){ .type = RM_STAGE_RESIZE,   .p.resize   = {800, 600, RM_FILTER_LANCZOS} });

    RM_PipelineStats stats;
    if (rm_pipeline_run_stream(&pipe, &src, &dst, pool, &stats) == RM_OK) {
        (void)rm_write_image(&dst, "output.png", 90, 8);
        rm_image_destroy(&dst);
    }
    rm_image_destroy(&src);
    rcre_threadpool_destroy(pool);
    return 0;
}
```

---

## 5. Verified Benchmark & Conformance Results

All numbers below were measured on **Apple M5 Max** (macOS, 18 cores / 19 pool participants including main thread, `clang -std=c2x -O3 -ffp-contract=off`, ARM NEON 128-bit RGBA-in-register backend).

### A. Automated Verification Gates

| Gate | Command | Result |
| :--- | :--- | :--- |
| Zero-dependency build | `make project_magick_build` | **0 warnings** (`bin/rcre-magick`) |
| Opt-in delegate build | `make project_magick_delegates` | **0 warnings** (`+libpng +libjpeg +libtiff +libwebp`) |
| Unit tests (zero-dep) | `make project_magick_test` | **11 / 11 PASS** (SIMD vs scalar `≤ 1e-5`, T=1 ≡ T=4 exact, stream ≡ eager `≤ 1e-5`) |
| Unit tests (delegates) | `make -C projects/rcre-magick test-delegates` | **11 / 11 PASS** (incl. 16-bit LZW TIFF & WebP round-trips) |
| Sanitizers (ASan + UBSan) | `make project_magick_san` | **11 / 11 PASS** (**0 leaks, 0 UB**) |
| WASM SIMD128 build | `make project_magick_wasm` | **`122 KB` raw / `55.3 KB` gzip** (`web/rcre_magick.wasm`) |
| Node WASM smoke test | `node` against `web/rcre_magick.js` | **9 / 9 ops PASS** (`SIMD128` active; incl. `e-means` palette & QR) |

### B. GraphicsMagick 1.3.x Conformance (`320×240` 8-bit PPM)

| Case | PSNR (dB) | Max LSB Diff | Status |
| :--- | ---: | ---: | :---: |
| `resize 50% point` | **99.99** | **0** | PASS |
| `resize 50% box` | **52.02** | **1** | PASS |
| `resize 50% triangle` | **51.59** | **1** | PASS |
| `resize 50% cubic` | **51.54** | **1** | PASS |
| `resize 50% catrom` | **51.55** | **1** | PASS |
| `resize 50% mitchell` | **51.55** | **1** | PASS |
| `resize 50% lanczos` | **51.54** | **1** | PASS |
| `modulate 120,130,80` | **50.79** | **4** | PASS |

*(The ~51.5 dB / 1 LSB difference on continuous resize reflects FP32 internal accumulation vs GM's Q16 integer rounding; `modulate` reflects sRGB quantization differences at high saturation.)*

### C. In-Process 4K Kernel Throughput (`3840×2160` = 8.29 MP, RGBA F32)

| Operator | T=1 (ms) | T=1 (MP/s) | T=19 (ms) | T=19 (MP/s) | Scaling |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `convolve 3x3 (SIMD)` | **9.72** | **853.6** | **1.46** | **5,688.1** | 6.66× |
| `blur sigma=3 (separable)` | **99.94** | **83.0** | **9.94** | **834.8** | 10.05× |
| `resize 50% (GM triangle)` | **7.43** | **1,116.0** | **1.80** | **4,615.7** | 4.13× |
| `resize 50% (GM lanczos)` | **21.38** | **387.9** | **2.56** | **3,245.1** | 8.35× |
| `modulate (GM HSL)` | **61.51** | **134.8** | **5.28** | **1,570.3** | 11.65× |

### D. 5-Stage Fused Strip-Streaming vs. Eager (`modulate → conv3x3 → gamma → contrast → conv3x3`, 4K, `strip_h=32`)

| Mode | T=1 Time | T=19 Time | Peak Scratch | Cumulative Intermed |
| :--- | ---: | ---: | ---: | ---: |
| **Eager** | 152.66 ms | 17.57 ms | `253.12 MB` | `632.81 MB` |
| **Stream** (68 strips, 1 fused seg) | 170.22 ms | **17.14 ms** | **`6.33 MB` / worker** (`120.31 MB` total @ 19w) | Bounded per-strip arena |

At `T=1`, streaming cuts peak scratch by **40.0×** (`6.33 MB` vs `253.12 MB`). At `T=19`, streaming is both **slightly faster** (`17.14 ms` vs `17.57 ms`) and uses **2.1× less total peak scratch** across all 19 workers combined.

### E. End-to-End 4K PPM → `null:` CLI Wall Times (vs. Homebrew `gm`)

*Includes full process startup, 24.9 MB 4K PPM disk read, execution, and teardown. Note: Homebrew's `graphicsmagick` bottle is compiled `--disable-openmp` (single-threaded); compare `-j 1` for single-core apples-to-apples and `-j 0` for full-socket latency.*

| Workload | `rcre-magick -j 1` | `rcre-magick -j 0` | Homebrew `gm` (1 thread) |
| :--- | ---: | ---: | ---: |
| Gaussian blur (`σ=3.0` / `0x3`) | **159.7 ms** | **50.4 ms** | 189.2 ms |
| Resize 50% (`Lanczos`) | **53.6 ms** | **31.0 ms** | 68.6 ms |
| HSL modulate (`120,120,100`) | 91.9 ms | **38.7 ms** | 78.2 ms |

### F. Browser WASM SIMD128 Smoke Test (`Node v26.15.1`, `128×96` RGBA)

| Exported Op | Output | Time |
| :--- | :---: | ---: |
| `convolve3x3` | `128×96` | **0.11 ms** |
| `dither` (FS 4-level) | `128×96` | **0.17 ms** |
| `qr` (ISO v2-M) | `148×148` | **0.21 ms** |
| `modulate` (HSL) | `128×96` | **0.33 ms** |
| `resize lanczos` | `64×48` | **0.42 ms** |
| `morphology` (open r=2) | `128×96` | **0.53 ms** |
| `run_pipeline` (fused 4-stage) | `128×96` | **0.64 ms** |
| `blur sigma=2.0` | `128×96` | **1.03 ms** |
| `palette(8)` (`e-means` + FS) | `128×96` | **3.62 ms** |

*(Note: Building WASM also uncovered and fixed a real 32-bit shift-overflow bug in RCRE's `src/ml/e_means_internal.h` where `(size_t)1 << 32` collapsed on `wasm32`, enabling full `e-means` clustering inside WebAssembly.)*

---

## 6. Tutorial & Mini 6-Output GUI Project

For step-by-step, problem-driven examples (web thumbnails, low-RAM 4K strip streaming, ML tensor preprocessing, OCR morphology cleanup, `e-means` palettes, EXIF/contact sheets, QR packaging, and privacy-first browser WASM apps), see:
- **Problem-Solving Tutorial:** [`projects/rcre-magick/TUTORIAL.md`](projects/rcre-magick/TUTORIAL.md)
- **Mini Complete App (1 Photo → 6 Outputs, Browser WASM GUI + Native C23):** [`projects/rcre-magick/tutorial_app/`](projects/rcre-magick/tutorial_app/)
  ```bash
  make -C projects/rcre-magick/tutorial_app gui          # Browser GUI at http://localhost:8090/tutorial_app/gui/
  make -C projects/rcre-magick/tutorial_app run-native   # Native C23 app -> out_demo/00_contact_sheet.png + 01..06_*.png
  ```

---

## 7. Roadmap Ideas to Explore Next

- **NEON/WASM vectorization for `rm_row_modulate` & `rm_row_gamma`:** Replace scalar `powf`/HSL branches with fast polynomial approximations gated to `≤ 1 LSB`.
- **16-bit PNG & TIFF direct SIMD packing:** Fast SIMD byte-swap/widen paths inside `rm_codec.c`.
- **Streaming `libdeflate` / multi-threaded PNG write:** Eliminates Amdahl's Law bottleneck when writing large 4K PNGs from the CLI.
- **Deploy Browser Studio to GitHub Pages:** Link `projects/rcre-magick/web/` directly from `apps/rcre/web/index.html` alongside the existing RCRE playgrounds.
