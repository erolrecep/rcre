# RCRE Production Projects Hub

This directory contains complete, turnkey, plug-and-play production applications built 100% on **RCRE** and C23. 

Unlike the unit benchmarks in `examples/`, each project here is a fully functional, self-contained end-to-end tool designed for immediate real-world deployment.

---

## 📁 Available Projects

| Project | Directory | Purpose | Core RCRE Technologies |
| :--- | :--- | :--- | :--- |
| **`rcre-lens`** | [`reverse_image_search/`](reverse_image_search/) | High-speed reverse image search engine & visual database indexing | Spatial Pyramid Features, Sobel Gradients, HNSW Vector Index |
| **`rcre-facex`** | [`facial_expression_analysis/`](facial_expression_analysis/) | Real-time face detection, 13-point landmarks, FACS Action Units & emotion classification | Skin SAT Integral Image, Valley Tracking, FACS Biomechanics, Softmax |
| **`rcre-mobilenet`** | [`cifar100_mobilenet/`](cifar100_mobilenet/) | Sub-4ms MobileNet CNN training and zero-heap inference on CIFAR-100 | Depthwise Separable Conv, Edge BN Folding, SIMD axpy, Softmax |
| **`rcre-pca`** | [`pca_compression/`](pca_compression/) | Zero-dependency spatial PCA image compression & 8-bit quantization codec | Power Iteration, Deflation, 8-bit Uniform Quant, Web Playground Studio |
| **`rcre-perf`** | [`c_performance/`](c_performance/) | Systems microarchitecture, cache hierarchy, strided view & SIMD benchmark suite | Memory Arenas, ShapeTracker Views, HAL SIMD Dispatch, Perfetto Telemetry |
| **`rcre-sr`** | [`document_super_resolution/`](document_super_resolution/) | Document image super-resolution, Wiener deconvolution, Lanczos-3 & adaptive OCR pipeline | Separable Lanczos-3 / Bicubic, Wiener Deconvolution (2D FFT), Guided Denoise, CLAHE, Otsu & Adaptive Threshold |
| **`rcre-wavelet`** | [`wavelet_compression/`](wavelet_compression/) | Reversible multi-resolution integer wavelet image codec (lossless to 32x lossy) | LeGall 5/3 Integer Lifting, 2D DWT Pyramid, Dead-Zone Quant, Run-Length Codec |
| **`rcre-gbdt`** | [`rcre_gbdt/`](rcre_gbdt/) | second-order regularized regularized second-order gradient boosted decision trees | Quantile Histograms, Newton Updates, Missing NaN Routing, Flat-Array Predictor |
| **`rcre-omnisearch`** | [`omnisearch_hash/`](omnisearch_hash/) | 30M multimodal vector search & LSH hash engine for mixed text and images | L2 Spherical Normalization, Random Hyperplanes, Arena Hash Table, SIMD ADC |
| **`rcre-galton`** | [`rcre_galtonboard/`](rcre_galtonboard/) | High-speed Galton Board (Quincunx) flow simulator, Bernoulli trials & Central Limit Theorem | xoshiro256** PRNG, SIMD Bit-Level Popcount, Dynamic Histograms, Chi-Square Goodness-of-Fit, WebAssembly Canvas2D |
| **`rcre-emeans`** | [`rcre_emeans/`](rcre_emeans/) | Fast mini-batch EMA k-means clustering with scaling-law recipes & dead-cluster revival | EMA Updates, Gumbel-Max Revival, Dual-Kernel Argmin, ThreadPool Determinism |
| **`rcre-manifold`** | [`rcre_manifold/`](rcre_manifold/) | Multi-dimensional manifold learning, UMAP, Barnes-Hut t-SNE & PaCMAP untangling | Fuzzy Simplicial Sets, Barnes-Hut 2D Quadtree, 3-Tier Pair Annealing, WebAssembly |
| **`rcre-gen-studio`** | [`rcre_gen_studio/`](rcre_gen_studio/) | End-to-end generative & vision AI studio (ConvAE, ConvVAE, Diffusion Tiny U-Net, ViT, DiT) | Tensor Tape Autograd, Reparameterization, DDPM/DDIM, Batched MHSA, AdaLN-Zero, PNG/SafeTensors |
| **`rcre-server-bench`** | [`rcre_server_vs_go_benchmark/`](rcre_server_vs_go_benchmark/) | High-performance C23 HTTP/1.1 kqueue reactor vs Go 1.27 web server benchmark | Zero-malloc SPSC kqueue reactor, BM25 Index, GBDT Inference, Arena Allocator |
| **`rcre-cam-stream`** | [`rcre_cam_stream/`](rcre_cam_stream/) | Zero-copy camera stream & live studio with GPU shaders & lock-free SPSC ring buffer | SPSC Atomic Ring, AVFoundation/V4L2 HAL, OpenGL 3.3 Fragment Filters, Snapshot Codec |
| **`rcre-img`** | [`rcre-img/`](rcre-img/) | Zero-dependency C23 zero-dependency raster image engine, CLI, strip-streaming DAG & 55.3 KB WASM SIMD128 studio | RGBA-in-Register NEON/WASM SIMD, 16 GM Filters, Separable Blur, Strip Streaming, e-Means Palette, EXIF, QR, Sixel/Kitty |
| **`rcre-bitnet`** | [`rcre_bitnet/`](rcre_bitnet/) | Native **BitNet b1.58-2B-4T** 1.58-bit ternary LLM inference & STE QAT engine (CPU `TL1` + Apple Metal GPU) | `W1.58A8`, `I2_S` SDOT, Multiply-Free `TL1` LUT, Single-CB Metal (`205.4 tok/s`), `Q8_0` Head, `F16` KV, Llama-3 128K BPE |

---

## 1. `rcre-lens` (Reverse Image Search Engine)

A zero-dependency CLI application to index folders of photos and search visually similar images in sub-millisecond query time.

### Key Capabilities
* **Zero Deep-Learning Dependencies**: No C23, no ONNX, no Python runtimes.
* **Deterministic 64-D Spatial Pyramid Descriptors**: Extracts regional color moments and Sobel contour energies across $4 \times 4$ spatial grid cells.
* **Logarithmic Proximity Graph Retrieval**: Powered by RCRE's in-memory HNSW index.
* **Zero Heap Allocations in Hot Paths**: Feature extraction and vector searching run entirely inside 64-byte aligned linear scratchpad memory arenas (`RCRE_Arena`).

### Quick Start
```bash
# Run the complete test suite (extractor + serializer + HNSW invariants):
make project_lens_test

# Run the automated end-to-end gallery demo:
make project_lens_demo
```

For complete CLI documentation, architecture diagrams, and binary file specifications, see [`projects/reverse_image_search/README.md`](reverse_image_search/README.md).

---

## 2. `rcre-facex` (Facial Landmark & Expression Analysis Engine)

A real-time, zero-dependency computer vision application to detect human faces, localize 13 anthropometric landmarks, compute biomechanical FACS Action Units, and classify 6 affective states (Happy, Sad, Anxious, Panic, Angry, Neutral) at 400+ FPS.

### Key Capabilities
* **Integral Image Skin SAT Detection**: $\mathcal{O}(1)$ rectangular queries via YCbCr chrominance locus gating and multi-scale sliding windows.
* **13-Point Anthropometric Localization**: Sub-pixel dark-valley tracking for pupils, eyebrow ridges, nose apex, and lip contours with Inter-Ocular Distance ($\text{IOD}$) scale normalization.
* **Biomechanical FACS Action Unit Engine**: Scale-invariant Smile Curvature (AU12), Mouth Aspect Ratio (MAR AU26/27), Brow Elevation (AU1+AU2), and Sobel Glabella (AU4) wrinkle energy.
* **Numerically Stable Softmax Emotion Classifier**: High-precision categorical probability distributions with real-time ASCII HUD feedback.
* **Zero Heap Allocations**: 100% linear `RCRE_Arena` memory management with zero-cost frame rewinds.

### Quick Start
```bash
# Run the full 9-invariant verification suite:
make project_facex_test

# Run the automated expression archetype demonstration:
make project_facex_demo
```

---

## 3. `rcre-mobilenet` (MobileNet CIFAR-100 Inference & Training Pipeline)

A zero-heap, sub-4ms MobileNet inference engine and C23 training pipeline on CIFAR-100 ($32 \times 32$ image classification) implemented in ISO C23.

### Key Capabilities
* **Zero-Heap Allocations**: Entire inference graph runs inside linear memory arenas (`RCRE_Arena`) with zero runtime heap allocations.
* **Zero-Cost Edge BatchNorm Folding**: Fuses BatchNorm scale and shift directly into Conv2D and Depthwise Conv weights and biases.
* **SIMD Hardware Acceleration**: Pointwise convolutions accelerated via ARM NEON / AVX2 `axpy_f32`, and linear head accelerated via `dot_f32`.
* **High-Throughput Sub-4ms Latency**: Executes forward pass in ~3.24 ms (>300 FPS) on Apple Silicon CPU.
* **End-to-End Pipeline**: Includes full C23 training script with learning rate scheduling, model checkpointing, weight export, and test sample generation.

### Quick Start
```bash
# Run the automated 10-sample CIFAR-100 demo:
make project_mobilenet_demo

# Run the 50-iteration latency benchmark:
make -C projects/cifar100_mobilenet benchmark
```

For complete CLI documentation, architecture diagrams, and weight formats, see [`projects/cifar100_mobilenet/README.md`](cifar100_mobilenet/README.md).

For complete CLI documentation, mathematical formulas, and rendered pipeline diagrams, see [`projects/facial_expression_analysis/README.md`](facial_expression_analysis/README.md).

---

## 4. `rcre-pca` (PCA Image Compression & Quantization Engine)

A pure C23, zero-dependency dimensionality reduction codec that projects spatial image patches onto principal orthogonal eigenvectors and applies 8-bit uniform scalar quantization.

### Key Capabilities
* **High Compression with Linear Arenas**: Yields $8.8\times$ to $25\times$ compression with $0$ dynamic heap reallocations in loops.
* **Fidelity & Rate-Distortion**: Delivers $33.5\text{ dB}$ to $58.0\text{ dB}$ PSNR with sub-millisecond SIMD inverse reconstruction.
* **Standalone Binary Format (`.rpca`)**: Portable binary bitstream serialization with Little-Endian headers.
* **🌐 Interactive Web Studio**: Test live in your browser with webcam feeds, filesystem storage, error heatmaps, and rate-distortion sweeps at [`web/playground.html`](../web/playground.html) or [live on GitHub Pages](https://erolrecep.github.io/rcre/playground.html#pca-lab-section).

### Quick Start
```bash
# Compile standalone CLI tool:
make -C projects/pca_compression all

# Run automated end-to-end compression & reconstruction demo:
./projects/pca_compression/bin/rcre-pca --demo

# Run rate-distortion benchmark on an image:
./projects/pca_compression/bin/rcre-pca --benchmark [image.bmp] -b 8
```

For complete CLI documentation, mathematical formulas, and benchmark tables, see [`projects/pca_compression/README.md`](pca_compression/README.md).

---

## 5. `rcre-perf` (Hardware Architecture & Systems Performance Suite)

A turnkey, zero-dependency systems benchmarking suite exploring how CPU microarchitectures, cache hierarchies, tensor strides, and SIMD vector execution directly dictate real-world latency.

### Key Capabilities
* **Cache Locality & Streaming**: Quantifies spatial prefetching on Apple Silicon (128-byte cache lines) and x86 (64-byte), demonstrating **6.5x speedups** for row-major vs column-major thrashing.
* **ShapeTracker Strided Views**: Evaluates $\mathcal{O}(1)$ zero-copy transposition view creation (0 ns, 0 bytes memory allocated) vs contiguous memory repacking.
* **SIMD Hardware Acceleration**: Evaluates dynamic HAL micro-kernels (NEON / AVX2 axpy, dot, gemm) delivering **25.6x speedups** and **66+ GFLOPS**.
* **Integrated Profiling Telemetry**: Emits full hardware cycle counts, memory RSS delta, and Chrome Tracing JSON traces for [Perfetto UI](https://ui.perfetto.dev).

### Quick Start
```bash
# Run the live demonstration from the RCRE root:
make project_perf_demo

# Run the test suite:
make project_perf_test

# Run full benchmark with Perfetto trace and interactive HTML export:
make project_perf_bench
```

For complete CLI documentation, architectural deep-dive, and hardware tables, see [`projects/c_performance/README.md`](c_performance/README.md).

---

## 6. `rcre-sr` (Document Image Super-Resolution & OCR Restoration Pipeline)

A zero-dependency ISO C23 document enhancement and arbitrary-scale super-resolution pipeline designed to transform degraded, blurry, or low-resolution document captures into high-contrast, OCR-ready images at 70+ MPix/s.

### Key Capabilities
* **Arbitrary-Scale Separable Resampling**: Implements document-imaging standard Lanczos-3 and Catmull-Rom Bicubic interpolation with precomputed weight tables and zero per-pixel transcendental calls.
* **FFT-Accelerated Wiener Deblurring**: Frequency-domain deconvolution using RCRE's 2D FFT, zero-padded to power-of-two with configurable PSF models (Gaussian camera blur or motion blur).
* **Linear-Time Guided Filtering**: $\mathcal{O}(N)$ edge-preserving denoising via 4 integral images per channel with zero runtime heap allocation.
* **Gated Document Enhancement**: Multi-scale CLAHE, Otsu thresholding, Bradley-Roth adaptive binarization, binary morphology (open/close), and projection-profile deskewing ($\pm 15^\circ$).
* **Gated Execution Policy**: Stages only fire when automated input quality assessment detects blur ($\text{Laplacian variance} < 60$), noise ($\sigma > 3.0$), or low contrast ($\text{range} < 0.55$), ensuring clean documents are never over-processed.
* **High Quality & Test Coverage**: >91% line coverage across all modules, 100% clean under AddressSanitizer and UndefinedBehaviorSanitizer, and verified +3.1% OCR CER improvement on Tesseract.

### Quick Start
```bash
# Run the complete test suite (84 unit & integration checks):
make project_sr_test

# Run the automated end-to-end demo (generate degraded document -> restore -> OCR report):
make project_sr_demo

# Run the arbitrary-scale CLI tool:
./projects/document_super_resolution/bin/sr_cli enhance input.pgm output.pgm --scale 2 --style auto
```

For complete CLI documentation, architecture diagrams, and benchmark tables, see [`projects/document_super_resolution/README.md`](document_super_resolution/README.md).

---

## 7. `rcre-wavelet` (Multi-Resolution Integer Wavelet Image Codec)

A pure C23, zero-dependency reversible image codec implementing the Biorthogonal LeGall 5/3 lifting scheme across multi-scale 2D DWT subband pyramids.

### Key Capabilities
* **100% Bit-Exact Reversible Lossless Mode**: When quantization step $\Delta = 1$, delivers mathematical bit-exact reconstruction ($\text{MSE} = 0.0000, \text{PSNR} = 99.0\text{ dB}$).
* **High Rate-Distortion Lossy Compression**: Up to $32\times$ compression with $> 54\text{ dB}$ PSNR on natural textures without blocking artifacts.
* **Zero Runtime Heap Allocation**: Entire forward/inverse pyramid transforms execute in-place using scratchpad memory arenas (`RCRE_Arena`).
* **Microcontroller-Ready Pure Integer Math**: Eliminates floating-point drift and runs identically on ARM Cortex-M microcontrollers.
* **Standalone Binary Bitstream (`.rdwt`)**: Self-contained 32-byte header with variable-length run-length entropy stream.

### Quick Start
```bash
# Compile standalone CLI tool:
make -C projects/wavelet_compression all

# Run automated end-to-end demo (Lossless vs Lossy verification):
make -C projects/wavelet_compression demo

# Run rate-distortion benchmark on an image:
./projects/wavelet_compression/bin/rcre-wavelet --benchmark [image.bmp]
```

For complete CLI documentation, mathematical formulas, and benchmark tables, see [`projects/wavelet_compression/README.md`](wavelet_compression/README.md).

---

## 8. `rcre-gbdt` (GBDT-Style Gradient Boosted Decision Trees)

A pure C23, zero-dependency second-order gradient boosted decision tree engine implementing regularized Newton updates, histogram-based split finding, missing value default direction learning, and flat-array zero-allocation inference.

### Key Capabilities
* **Second-Order Newton Updates**: Computes analytical gradients and Hessians for squared-error regression, binary logistic classification, and multi-class softmax.
* **Exact $L_1$ and $L_2$ Leaf Regularization**: Analytical soft-thresholding via $\alpha$ and shrinkage via $\lambda$, with $\gamma$ split penalization.
* **Optimal Missing-Value Default Routing**: Evaluates left vs. right gain candidates to learn the optimal default direction for missing values (`NaN`).
* **Subsampling & Early Stopping**: Row and column subsampling with deterministic SplitMix64 PRNG, and automated model truncation at the validation loss minimum.
* **Blistering Flat-Array Inference**: Achieves **1.18 Billion rows/s** ($0.8\,\mu\text{s}$ per row across 82 trees) with $1.79 \times 10^{-7}$ numerical parity against RCRE's native `rcre_ml_gbdt_predict`.
* **Zero Runtime Heap Allocation**: Dataset binning, tree growth, and boosting loop execute within a single linear memory arena (`RCRE_Arena`).
* **Bit-Exact Binary Model Persistence**: 32-byte header `"RCXG"` format storing 24-byte cache-aligned node structs.

### Quick Start
```bash
# Compile library, CLI, tests, and benchmarks:
make -C projects/rcre_gbdt all

# Run complete 55-check verification suite:
make project_gbdt_test

# Run synthetic regression + binary classification demo:
make project_gbdt_demo

# Run scaling, per-stage timing, and RCRE parity benchmarks:
make project_gbdt_bench

# Train on a custom CSV dataset:
./projects/rcre_gbdt/bin/gbdt_cli train data.csv --task binary --label 3 --rounds 50 --depth 4 --eta 0.3 --out model.rcxg
```

For complete design documents, benchmark tables, and CLI guides, see [`projects/rcre_gbdt/gbdt_report.md`](rcre_gbdt/gbdt_report.md).

---

## 9. `rcre-omnisearch` (Multimodal Vector Search & LSH Hash Engine)

A high-performance C23 vector search engine combining Locality-Sensitive Hashing (LSH) with arena-backed open-addressing hash tables to query 30 Million mixed text sentences and images for Top-20 results with zero heap allocations.

### Key Capabilities
* **Unit Hypersphere Normalization**: In-place $L_2$ Spherical Normalization guaranteeing exact equivalence between Cosine Similarity and Euclidean Distance.
* **Locality-Sensitive Hashing (LSH)**: 64 random Gaussian hyperplanes partitioning continuous embedding space into 64-bit signatures.
* **Open-Addressing Hash Table**: Power-of-two table sizing with linear probing and cache-aligned contiguous postings arrays.
* **Hardware SIMD & Popcount**: $> 71\text{ Million SIMD dot products / sec}$ and single-cycle bitwise Hamming distance filtering.
* **Zero Runtime Heap Allocation**: All query structures, visited bitsets, and bounded min-heap priority queues operate inside an `RCRE_Arena`.
* **Sub-Millisecond Retrieval**: $100,000+\text{ QPS}$ query throughput and $< 0.02\text{ ms}$ query latency with $97.25\%+$ Recall@20.

### Quick Start
```bash
# Run unit tests and recall parity verification:
make project_omnisearch_test

# Run multimodal synthesis, index build, and Top-20 query demo:
make project_omnisearch_demo

# Run SIMD and hash table micro-benchmarks:
make project_omnisearch_bench
```

For complete CLI documentation and binary file specifications, see [`projects/omnisearch_hash/README.md`](omnisearch_hash/README.md).

---

## 10. `rcre-galton` (Galton Board Quincunx Flow & CLT Simulator)

A high-throughput ISO C23 simulation engine and interactive visualizer modeling the emergence of the Gaussian Normal Distribution from discrete Bernoulli trials (Central Limit Theorem).

### Key Capabilities
* **Bit-Level SIMD Popcount Saturation**: Hardware popcount over 64-bit `xoshiro256**` words evaluating 64-row lattices at **750+ Million drops/sec** (1.33 ns/drop).
* **Mathematical Parity**: Exact Binomial PMF computed in log-space (`lgamma`) without floating-point overflow, and Pearson Chi-Square Goodness-of-Fit testing with incomplete gamma p-value calculation.
* **Live ANSI Terminal Visualizer**: Interactive terminal animation with colored marble deflection trails, pin lattice, and Unicode vertical block histograms.
* **Portable Web & WebAssembly Visualizer**: Zero-dependency HTML5 Canvas2D / Web Audio visualizer with continuous particle kinematics, restitution, gravity, and live pentatonic audio synthesis.
* **Python 3.15 FastAPI Streaming Service**: Modern asynchronous service with REST APIs, WebSocket real-time drop streaming, and strict Pydantic v2 validation.

### Quick Start
```bash
# Run the C23 AddressSanitizer & UBSan test suite:
make project_galton_test

# Run the 1,000,000-ball Monte-Carlo demo:
make project_galton_demo

# Run the 20,000,000-ball throughput benchmark:
make project_galton_bench
```

For complete documentation, see [`projects/rcre_galtonboard/README.md`](rcre_galtonboard/README.md).

---

## 11. `rcre-emeans` (Fast Mini-Batch EMA k-Means Clustering Engine)

A high-performance C23 implementation of **e-means** (Bessa et al., arXiv:2611.09501, 2026): mini-batch k-means with exponential-moving-average (EMA) centroid updates, a cosine-annealed step schedule, scaling-law batch/step selection, and Gumbel-max dead-cluster revival.

### Key Capabilities
* **Empirical Scaling Laws**: Automatically resolves optimal mini-batch size $B$ and step size $\alpha_0$ from problem parameters $(n, k, d, T)$, switching between throughput and quality regimes ($d \le 16$).
* **Cosine-Annealed EMA Updates**: Dynamic step decay $\alpha(t) = \alpha_0 (0.1 + 0.9 \cdot \frac{1 + \cos(\pi t / M)}{2})$ providing continuous centroid refinement.
* **Gumbel-Max Dead-Cluster Revival**: Starved clusters ($\text{usage} < 0.1 \cdot \text{mean}$) are split from heavy donor clusters using Gumbel-max donor selection with alternating coordinate perturbations ($\pm 10^{-4}$) and bit-collapse separation via `nextafterf`.
* **Dual-Kernel Architecture**:
  * **Exact Kernel ($k \cdot d \le 16,384$)**: Direct $(x - c_j)^2$ calculation with zero matrix scratch, bit-identical to reference and optimal for image palettes ($k=256, d=3$).
  * **GEMM Kernel ($k \cdot d > 16,384$)**: HAL-accelerated matrix multiplication $D = X \cdot C^T$ under a strict 16 MB memory budget, with exact winner evaluation in F64.
* **Pool-Size Invariant Determinism**: Slab partitioning depends strictly on $(m, k, B)$, delivering bit-identical centroids across arbitrary thread pool sizes (1 to 18+ workers).
* **30x–70x Speedups vs. 25-Iter Lloyd**: Quantizes an 8.3M-pixel 4K image to 256 colors in ~1.18 s (30x faster), and clusters 100K 128-D SIFT vectors in 1.14 s (69x faster) with 43.4% lower MSE error.
* **Zero Runtime Heap Allocation**: 100% linear `RCRE_Arena` memory model.

### Quick Start
```bash
# Run the visual 2D cluster demo with real-time ASCII scatter map:
make project_emeans_demo

# Run all 6 automated C test suites (300k+ assertions):
make project_emeans_test

# Run the 4krgb and sift100k benchmarks vs Lloyd-25:
make project_emeans_bench

# Run AddressSanitizer and UndefinedBehaviorSanitizer:
make -C projects/rcre_emeans san
```

For complete documentation, exactness contracts, and benchmark tables, see [`projects/rcre_emeans/README.md`](rcre_emeans/README.md), [`projects/rcre_emeans/docs/exactness.md`](rcre_emeans/docs/exactness.md), and [`projects/rcre_emeans/docs/benchmarks.md`](rcre_emeans/docs/benchmarks.md).

---

## 12. `rcre-manifold` (Multi-Dimensional Manifold Learning & Untangling Engine)

A high-performance ISO C23 implementation of modern non-linear dimensionality reduction and manifold learning algorithms: **UMAP** (McInnes et al. 2018), **Barnes-Hut t-SNE** (van der Maaten 2014), **PaCMAP** (Wang et al., JMLR 2021), and **PCA**. Features interactive WebAssembly / HTML5 Canvas2D untangling visualizations with zero external runtime dependencies.

### Key Capabilities
* **Unified Dimensionality Reduction Suite**: Execute UMAP, Barnes-Hut t-SNE, PaCMAP, or orthogonal PCA projections through a single clean C23 API (`rcre_manifold_*`).
* **UMAP Fuzzy Simplicial Sets**: Smooth local metric space bisection for Riemannian metric tensor $\sigma_i$ satisfying $\sum_j \exp(-\max(0, d_{ij}-\rho_i)/\sigma_i) = \log_2(k)$, symmetric fuzzy union, and cross-entropy SGD with Monte-Carlo negative sampling.
* **Barnes-Hut $\mathcal{O}(N \log N)$ 2D Quadtree**: Fast spatial decomposition with multipole acceptance criteria ($\theta = 0.5$) for low-dimensional Cauchy repulsive forces, combined with early exaggeration ($\times 12$) and momentum schedules.
* **PaCMAP 3-Tier Multi-Scale Annealing**: Dynamic loss scheduling across neighbor pairs, mid-near pairs ($k \dots 6k$), and further pairs, preserving both local cluster boundaries and global inter-cluster topologies.
* **Step-by-Step Interactive Untangling**: Incremental `rcre_manifold_step()` engine allowing real-time animation frames in browser WebAssembly playgrounds or terminal ASCII visualizers.
* **100% Linear Arena Allocation**: Zero heap fragmentation; all graphs, CSR edges, and Quadtree pools are allocated inside 64-byte aligned `RCRE_Arena`.
* **Zero Runtime Dependencies**: No Python, no BLAS/dense direct, no C23, no C++ runtime.

### Quick Start
```bash
# Run the 10-D Gaussian mixture ASCII scatter untangling demonstration:
make project_manifold_demo

# Run the comprehensive verification and cluster separation test suite:
make project_manifold_test

# Run AddressSanitizer and UndefinedBehaviorSanitizer:
make project_manifold_san
```

For complete documentation and interactive web laboratory, see [`projects/rcre_manifold/web/index.html`](rcre_manifold/web/index.html).

---

## 13. `rcre-gen-studio` (Generative & Vision AI Studio: AE, VAE, Diffusion, ViT & DiT)

A pure ISO C23, zero-dependency generative & vision AI suite built directly on `include/rcre_gen.h`, `RCRE_TensorTape`, and 64-byte aligned `RCRE_Arena`s.

### Key Capabilities
* **Phase 1 — Convolutional & Denoising Autoencoder (`RCRE_ConvAE`)**: 2-stage Conv2D encoder/decoder with Gaussian corruption denoising, PSNR evaluation, and `.safetensors` checkpoint export/import.
* **Phase 2 — Convolutional Variational Autoencoder (`RCRE_ConvVAE`)**: $\mu / \log\sigma^2$ heads, differentiable reparameterization trick, $\beta$-annealed ELBO (`MSE + beta * KL`), prior sampling $z \sim \mathcal{N}(0, I)$, and latent-space interpolation.
* **Phase 3 — Diffusion Model (`RCRE_DiffSchedule` + `RCRE_TinyUNet`)**: Linear & Cosine $\beta_t$ schedules, GroupNorm + SiLU + FiLM time-conditioned ResBlocks, U-Net skip connections, ancestral DDPM, and deterministic DDIM sampling.
* **Phase 4 — Vision Transformer (`RCRE_ViT`) & Diffusion Transformer (`RCRE_DiT`)**: Differentiable `patchify`/`unpatchify`, zero-malloc batched multi-head self-attention (`rcre_autograd_mhsa`), ViT classification, and class-conditional DiT with AdaLN-Zero residual gating.
* **Zero-Dep Visual & Checkpoint Output**: Terminal ASCII previews plus lossless PNG sprite grids (`rcre_codec_save_png`) and `.safetensors` checkpoints.

### Quick Start
```bash
# Run full lifecycle demo (train -> compress -> quantize -> infer) across all 5 models:
make project_gen_demo

# Run automated full pipeline (SafeTensors F32, Pruned RCRZ, F16, Q8_0, Q4_0):
make project_gen_pipeline

# Package a standalone single-header edge deployment bundle (+ Dockerfile):
make project_gen_deploy

# Run the core generative & lifecycle unit suite:
make project_gen_test

# Run AddressSanitizer & UBSan verification:
make project_gen_san
```

For full CLI options, quantization tables, HTTP server, and Docker deployment instructions, see [`projects/rcre_gen_studio/README.md`](rcre_gen_studio/README.md) and [`projects/rcre_gen_studio/DEPLOYMENT.md`](rcre_gen_studio/DEPLOYMENT.md).

---

## 14. `rcre-server-bench` (C23 HTTP/1.1 Reactor vs Go Web Server Benchmark)

An apples-to-apples, reproducible systems benchmark suite evaluating an ISO C23 zero-malloc `kqueue` HTTP/1.1 reactor server built on RCRE against Go 1.27 (`net/http`) across both idiomatic and zero-allocation tuned implementations.

### Key Capabilities
* **Shared-Nothing Worker Reactor**: Uses a worker-per-core `kqueue` event loop with non-blocking I/O. In 1-worker mode, `accept()` folds inline; in $N>1$ worker mode, a dedicated non-blocking acceptor dispatches accepted file descriptors round-robin over lock-free SPSC ring buffers with `EVFILT_USER` wakeups.
* **Zero-Malloc Request Hot Path**: Pre-allocated connection tables per worker, slab-pooled 16 KB I/O buffers attached strictly during read/write activity and detached on idle (~96 bytes / idle socket), and per-worker linear scratchpad memory arenas (`RCRE_Arena`) with $\mathcal{O}(1)$ request reset.
* **Integrated Systems Workloads**:
  * **W1 (`GET /health`)**: High-throughput HTTP/1.1 I/O baseline (`text/plain`, `OK`).
  * **W2 (`POST /api/v1/validate`)**: Vectorized RFC 3629 UTF-8 validation (`rcre_str.h`), codepoint counting, and FNV-1a checksums over 4 KB payloads.
  * **W3 (`GET /api/v1/search?q=...&k=10`)**: Stateful Okapi BM25 ranked search (`rcre_nlp.h`) over 10,000 indexed documents.
  * **W4 (`POST /api/v1/infer`)**: Machine learning inference evaluating 64 samples × 16 features through a 100-tree flat GBDT ensemble (`rcre_ml.h`).
  * **W5 (`GET /health` @ high concurrency)**: Connection fan-out scaling ($C \in \{64, 256, 1024, 2048\}$) and steady-state RSS profiling.
* **Cross-Server Conformance & Byte-Exact Parity**: Python test harness (`run_verify.py`) running against all servers concurrently under Clang AddressSanitizer and UBSan.

### Quick Start
```bash
# Build C23 release, ASan/UBSan, and Go server binaries:
make project_server_bench_build

# Run ASan/UBSan safety gate + HTTP/1.1 conformance & parity checks:
make project_server_bench_verify

# Run full automated benchmark matrix (Phases A-D) and generate Markdown report:
make project_server_bench_bench

# Clean compiled binaries and benchmark outputs:
make project_server_bench_clean
```

For full architectural comparison, memory model breakdowns, and benchmark results, see [`projects/rcre_server_vs_go_benchmark/README.md`](rcre_server_vs_go_benchmark/README.md).

---

## 15. `rcre-cam-stream` (Zero-Copy Camera Stream & Live Studio)

A real-time, hardware-accelerated video streaming studio and capture suite built on RCRE and pure ISO C23.

### Key Capabilities
* **Lock-Free Thread Decoupling**: Background capture worker feeding a wait-free / lock-free single-producer single-consumer circular triple-buffer (`rcre_ringbuf.h` backed by `RCRE_Arena`). Render thread always retrieves the freshest frame without blocking on exposure latency.
* **Multi-Platform Hardware Capture**:
  * **macOS**: Native AVFoundation capture with zero-copy `CVPixelBufferRef` tensor adaptation.
  * **Linux**: Video4Linux2 (V4L2) kernel MMAP buffer streaming.
  * **Synthetic Dummy Generator**: Built-in animated test pattern generator for headless CI and containerized environments.
* **Hardware-Accelerated OpenGL 3.3 Core Renderer**:
  * GPU fragment shader pipeline for real-time video filters:
    * **Normal** (Clean Passthrough)
    * **Grayscale** (Luminance preserving)
    * **High Contrast** (Dynamic stretch)
    * **Sepia** (Warm tone matrix)
    * **Color Invert** (Negative image)
  * **Mirror Mode**: Instant horizontal selfie flipping (`M` key or toolbar button).
  * **Freeze Frame**: Pause and resume live video preview without dropping the window.
* **Interactive Control Toolbar & Telemetry HUD**:
  * Floating bottom toolbar with hover animations and click interactions.
  * Real-time metrics HUD: Live FPS counter, frame latency in milliseconds, resolution, and pixel format.
* **Full-Resolution Snapshot Codec**:
  * Instant capture to `snapshots/webcam-snapshot-YYYYMMDD-HHMMSS.bmp` with realistic camera shutter flash animation.

### Quick Start
```bash
# Build release studio binary:
make project_cam_stream_build

# Run automated headless verification (synthetic camera, 60 frames):
make project_cam_stream_demo

# Run live video studio with GUI toolbar and telemetry HUD:
make project_cam_stream_run

# Run under AddressSanitizer and UBSan:
make project_cam_stream_san

# Clean build artifacts:
make project_cam_stream_clean
```

For full documentation and control shortcuts, see [`projects/rcre_cam_stream/README.md`](rcre_cam_stream/README.md).

---

## 16. `rcre-img` (Zero-Dependency C23 Image Engine, CLI & WASM Studio)

A full, production-grade zero-dependency raster image engine built natively on **RCRE v2.7.0** — replacing the archived `rcvc` codebase with a 64-byte-aligned RGBA `float32` internal pipeline, hardware-specialized SIMD128 kernels, true separable Gaussian blur (zero `RotateImage` transpositions), fused strip-streaming DAG execution, opt-in native codecs (`libpng`/`libjpeg`/`libtiff`/`libwebp`), and a **55.3 KB gzipped WebAssembly SIMD128 browser studio**.

### Quick Start
```bash
make project_img_build     # Zero-dependency native CLI (bin/rcre-img)
make project_img_delegates # With +libpng +libjpeg +libtiff +libwebp (bin/rcre-img-full)
make project_img_test      # 11/11 unit tests + 8/8 GM 1.3.x conformance PSNR gates
make project_img_san       # ASan + UBSan clean (0 leaks, 0 UB)
make project_img_bench     # 4K in-process kernel + streaming vs eager benchmark
make project_img_wasm      # Build web/rcre_img.wasm (55.3 KB gzip)
```

For full architecture diagrams, copy-pasteable recipes, measured benchmarks, and the interactive browser studio guide, see [**`docs/image_engine.md`**](../docs/image_engine.md) and [`projects/rcre-img/README.md`](rcre-img/README.md).

---

## 17. `rcre-bitnet` (Native 1.58-bit Ternary LLM Inference & QAT Engine)

A zero-dependency ISO C23 native **BitNet b1.58-2B-4T** inference and QAT training engine built on RCRE's dynamic HAL (`I2_S` SDOT + multiply-free `TL1` 16-row tiled LUT kernels), `RCRE_Arena` linear scratchpad, and optional single-`MTLCommandBuffer` Apple Metal GPU backend.

### Key Capabilities
* **Exact 1.58-bit Ternary Math (`W1.58A8`)**: Ternary weights `{-1, 0, +1}` with per-token dynamic `int8` absmax activation quantization, **SubLN** (`attn_sub_norm`, `ffn_sub_norm`), **Squared-ReLU GLU**, and **NeoX `rotate_half` RoPE**.
* **Dual Zero-Dependency SIMD Backends**: 4-way interleaved `I2_S` (`vdotq_s32` / AVX2) and multiply-free 16-row tiled `TL1` LUT (`vqtbl1q_u8` / `_mm_shuffle_epi8` / `i8x16.swizzle`) with `B=8` batched CPU prefill.
* **Single-CommandBuffer Apple Metal GPU Engine**: 10 MSL compute kernels with `BM=4` tiled ternary prefill and fused `ReLU²` + SubLN + `A8` quantization delivering word-for-word greedy parity with CPU `TL1`.
* **Dual Weight Loaders & Low-Memory Layout**: Hugging Face SafeTensors directory and GGUF v2/v3 (`TQ1_0`/`TQ2_0`/`I2_S`), keeping `BF16` embeddings (`626.2 MB`), `Q8_0` tied `lm_head` (`332.7 MB`), and `F16` KV-cache (`300.0 MB` @ 4096 ctx) alongside the `496.9 MB` 2-bpw ternary body.
* **Pure-C23 Llama-3 128K BPE Tokenizer & Chat Template**: Loads `tokenizer.json` directly (128,000 vocab, 280,147 merges, 256 added tokens) with exact BitNet chat formatting.
* **Native STE QAT Trainer**: Straight-Through Estimator `BitLinear` training step (`rcre_bitnet_qat_step_f32`) for training tiny 1.58-bit models in pure C23.

### Verified Apple M5 Max Summary (`microsoft/bitnet-b1.58-2B-4T`)

| Metric | CPU (`TL1` + `Q8_0` SDOT + `F16` KV) | Apple Metal GPU (Single-CB `I2` + `BM=4` + `F16` KV) | Speedup |
| :--- | :---: | :---: | :---: |
| **Prefill (64 tok)** | `114.3 tok/s` (`560.0 ms`) | **`588.0 tok/s` (`108.8 ms`)** | **`5.14×`** |
| **Decode (short ctx 6–25)** | `51.6 tok/s` | **`205.4 tok/s`** (`4.87 ms/tok`) | **`3.98×`** |
| **Decode (ctx 64–191)** | `45.4 tok/s` (`22.05 ms/tok`) | **`132.8 tok/s`** (`7.53 ms/tok`) | **`2.93×`** |

### Quick Start
```bash
# Build, run parity + decode demo, QAT smoke test, projection benchmark & sanitizers:
make project_bitnet_build
make project_bitnet_demo
make project_bitnet_test
make project_bitnet_bench
make project_bitnet_san

# Run against local microsoft/bitnet-b1.58-2B-4T weights (Metal GPU or CPU TL1):
./projects/rcre_bitnet/rcre-bitnet --model-dir projects/rcre_bitnet/models/bitnet-b1.58-2B-4T --gpu --prompt "The capital of France is" --max-tokens 20 --verify-logits
./projects/rcre_bitnet/rcre-bitnet --model-dir projects/rcre_bitnet/models/bitnet-b1.58-2B-4T --cpu --chat --prompt "Explain what 1.58-bit quantization is in two sentences." --max-tokens 64
./projects/rcre_bitnet/rcre-bitnet --model-dir projects/rcre_bitnet/models/bitnet-b1.58-2B-4T --bench-e2e
```

For full benchmarks, parity verification details, and GGUF usage, see [`projects/rcre_bitnet/README.md`](rcre_bitnet/README.md).







